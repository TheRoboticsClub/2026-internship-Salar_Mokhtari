"""Generate environments/*.xml and the textures from config/environment.yaml.

The upstream G1 model is attached unmodified; only the scene around it is generated.
"""

import mujoco
import numpy as np
from PIL import Image, ImageFilter

from g1_env import ENV_DIR, HEADER, HOME_KEY, SCENE_PATH, TEXTURE_DIR, load_config, vec
from surroundings import surroundings_xml


def write_textures() -> None:
    """Procedural concrete, wood and hazard-tape textures (seeded, so reproducible)."""
    rng = np.random.default_rng(0)
    n = 512

    def noise(radius: float) -> np.ndarray:
        # Tile 3x3 before blurring so that the texture repeats without seams.
        img = Image.fromarray(np.tile(rng.integers(0, 256, (n, n), dtype=np.uint8), (3, 3)))
        a = np.asarray(img.filter(ImageFilter.GaussianBlur(radius)), float)[n : 2 * n, n : 2 * n]
        return (a - a.mean()) / (a.std() + 1e-9)

    concrete = 135 + 7 * noise(24) + 4 * noise(5) + 3 * noise(1)
    concrete[:3, :] = concrete[:, :3] = 85  # slab joints

    # Butcher block: staggered wood staves, each with its own tone and fine grain along x.
    rows, stave = 8, n // 8
    wood = np.empty((n, n, 3))
    base = np.array([196.0, 154.0, 104.0])
    for row in range(rows):
        joint = rng.integers(0, n)
        tones = rng.normal(0, 9, 2)
        tone = np.where((np.arange(n) - joint) % n < n // 2, *tones)
        grain = np.repeat(rng.normal(0, 5, (stave, 1)), n, axis=1)
        shade = tone[None, :] + grain
        shade[0, :] -= 35  # glue lines between staves
        shade[:, [joint, (joint + n // 2) % n]] -= 35
        wood[row * stave : (row + 1) * stave] = base + shade[..., None]
    wood += 2.5 * noise(2)[..., None]

    # Diagonal yellow and black stripes
    diagonal = np.add.outer(np.arange(n), np.arange(n)) % n < n // 2
    hazard = np.where(diagonal[..., None], (240, 190, 20), (25, 25, 25))

    TEXTURE_DIR.mkdir(parents=True, exist_ok=True)
    images = {"concrete": np.repeat(concrete[..., None], 3, axis=2), "wood": wood, "hazard": hazard}
    for name, rgb in images.items():
        Image.fromarray(np.clip(rgb, 0, 255).astype(np.uint8)).save(TEXTURE_DIR / f"{name}.png")


def table_xml(t: dict) -> str:
    """Heavy-duty workbench. The robot works at the front (-x) side."""
    depth, width = t["size"]
    height, thick, leg = t["height"], t["top_thickness"], t["leg_width"]
    under = height - thick  # underside of the tabletop
    lx, ly = depth / 2 - leg / 2 - 0.02, width / 2 - leg / 2 - 0.02  # leg centres
    geoms = []

    def box(name: str, size, pos, material: str, visual: bool = False) -> None:
        """Add a box given its full size and centre."""
        cls = "table_visual" if visual else "table"
        half = vec([v / 2 for v in size])
        geoms.append(f'<geom name="table_{name}" class="{cls}" size="{half}" pos="{vec(pos)}" material="{material}"/>')

    box("top", (depth, width, thick), (0, 0, height - thick / 2), "wood")

    plate = 0.008
    for fb, sx in (("front", -1), ("rear", 1)):
        for lr, sy in (("left", 1), ("right", -1)):
            x, y = sx * lx, sy * ly
            box(f"leg_{fb}_{lr}", (leg, leg, under - plate), (x, y, (under + plate) / 2), "frame")
            box(f"foot_{fb}_{lr}", (leg + 0.03, leg + 0.03, plate), (x, y, plate / 2), "frame")

    # Steel beams under the top
    beam_h, beam_w = 0.05, 0.03
    beam_z = under - beam_h / 2
    for fb, sx in (("front", -1), ("rear", 1)):
        box(f"beam_{fb}", (beam_w, 2 * ly - leg, beam_h), (sx * lx, 0, beam_z), "frame")
    for lr, sy in (("left", 1), ("right", -1)):
        box(f"beam_{lr}", (2 * lx - leg, beam_w, beam_h), (0, sy * ly, beam_z), "frame")
        box(f"rail_{lr}", (2 * lx - leg, beam_w, beam_w), (0, sy * ly, 0.15), "frame")

    # Lower shelf, set back to leave room for the robot's feet
    shelf_depth = 0.6 * depth
    box("shelf", (shelf_depth, 2 * ly - beam_w, 0.02), (depth / 2 - 0.02 - shelf_depth / 2, 0, 0.175), "shelf")

    # Drawer cabinet on the robot's left, clear of the legs and of the right arm
    cab_w, cab_d, cab_h = 0.30, depth - 0.10, 0.36
    cab_y, cab_z = ly - leg / 2 - cab_w / 2, under - beam_h - cab_h / 2
    box("cabinet", (cab_d, cab_w, cab_h), (0, cab_y, cab_z), "cabinet")
    drawers = 3
    pitch = cab_h / drawers
    for k in range(drawers):
        z = cab_z + cab_h / 2 - (k + 0.5) * pitch
        front = -cab_d / 2
        box(f"drawer_{k}", (0.008, cab_w - 0.02, pitch - 0.012), (front - 0.004, cab_y, z), "drawer", visual=True)
        box(f"handle_{k}", (0.012, 0.14, 0.012), (front - 0.014, cab_y, z + 0.02), "handle", visual=True)

    box("label", (0.002, 0.07, 0.025), (-cab_d / 2 - 0.009, cab_y, cab_z + cab_h / 2 - 0.5 * pitch - 0.025), "label", visual=True)

    # Steel edge strips on the short sides of the top, flush with its surface
    for lr, sy in (("left", 1), ("right", -1)):
        box(f"edge_{lr}", (depth, 0.004, thick), (0, sy * (width / 2 + 0.002), height - thick / 2), "handle", visual=True)

    def bolt(pos, axis: int, sign: int) -> None:
        """Hex-style bolt head with a washer, standing on a surface; axis is 0, 1 or 2."""
        for radius, length, material in ((0.009, 0.002, "handle"), (0.006, 0.007, "handle")):
            end = list(pos)
            end[axis] += sign * length
            geoms.append(
                f'<geom class="table_visual" type="cylinder" size="{radius}" '
                f'fromto="{vec([*pos, *end])}" material="{material}"/>'
            )

    for sx in (-1, 1):
        for sy in (-1, 1):
            for dz in (0.012, 0.038):  # beam joints, on the outer faces of the legs
                bolt((sx * (lx + leg / 2), sy * ly, under - dz), 0, sx)
                bolt((sx * lx, sy * (ly + leg / 2), under - dz), 1, sy)
            for d in (-1, 1):  # floor anchors
                bolt((sx * lx + d * (leg / 2 + 0.0075), sy * ly, plate), 2, 1)

    body = "\n      ".join(geoms)
    return f"""{HEADER}<mujoco model="industrial_table">
  <default>
    <default class="table">
      <geom type="box" friction="{vec(t['friction'])}"/>
      <default class="table_visual">
        <geom contype="0" conaffinity="0" group="2"/>
      </default>
    </default>
  </default>

  <asset>
    <texture name="wood" type="2d" file="wood.png"/>
    <material name="wood" texture="wood" texuniform="true" texrepeat="2 2" specular="0.15" shininess="0.3"/>
    <material name="frame" rgba="0.16 0.17 0.19 1" specular="0.4" shininess="0.5"/>
    <material name="shelf" rgba="0.42 0.44 0.47 1" specular="0.4" shininess="0.5"/>
    <material name="cabinet" rgba="0.10 0.24 0.42 1" specular="0.3" shininess="0.4"/>
    <material name="drawer" rgba="0.15 0.34 0.58 1" specular="0.3" shininess="0.4"/>
    <material name="handle" rgba="0.75 0.77 0.80 1" specular="0.8" shininess="0.8"/>
  </asset>

  <worldbody>
    <body name="table" pos="{vec([*t['center'], 0])}">
      {body}
    </body>
  </worldbody>
</mujoco>
"""


def object_xml(o: dict, table_height: float) -> str:
    """Flanged pipe section. The body origin is at mid-height.

    The bore and bolt holes are drawn as dark discs; collision shapes are solid cylinders.
    """
    h, m, t = o["height"], o["mass"], o["flange_thickness"]
    r, flange_r = o["barrel_diameter"] / 2, o["flange_diameter"] / 2
    barrel_h = h - 2 * t
    if barrel_h <= 0 or flange_r <= r:
        raise ValueError("object: flanges must be wider than the barrel and thinner than half the height")
    flange_z = h / 2 - t / 2
    hole_r, hole_ring = 0.23 * (flange_r - r), (r + flange_r) / 2
    skin = 0.0002  # half-thickness of the drawn discs

    parts = [
        f'<geom name="object_barrel" class="object" size="{vec([r, barrel_h / 2])}" mass="{0.56 * m:.6g}" material="painted"/>'
    ]
    for name, sign in (("bottom", -1), ("top", 1)):
        parts.append(
            f'<geom name="object_flange_{name}" class="object" size="{vec([flange_r, t / 2])}" '
            f'pos="0 0 {sign * flange_z:.6g}" mass="{0.22 * m:.6g}" material="machined"/>'
        )
    for z in (-0.25 * barrel_h, 0.25 * barrel_h):
        parts.append(f'<geom class="object_visual" size="{vec([r + 0.0004, 0.004])}" pos="0 0 {z:.6g}" material="marking"/>')
    parts.append(f'<geom class="object_visual" size="{vec([0.9 * r, skin])}" pos="0 0 {h / 2:.6g}" material="marking"/>')
    for sign in (-1, 1):  # weld beads where the barrel meets the flanges
        for k, (grow, length) in enumerate(((0.0030, 0.0015), (0.0015, 0.0030))):
            z = sign * (barrel_h / 2 - length / 2)
            parts.append(f'<geom class="object_visual" size="{vec([r + grow, length / 2])}" pos="0 0 {z:.6g}" material="weld"/>')
    # Raised sealing face on the top flange, just under the bore disc
    parts.append(f'<geom class="object_visual" size="{vec([1.12 * r, skin / 2])}" pos="0 0 {h / 2:.6g}" material="sealing_face"/>')
    # Rating plate, facing away from the robot and slightly to its right
    a = np.radians(-35)
    for size, lift, z, material in (((0.0010, 0.015, 0.012), 0.0, 0.0, "label"),
                                    ((0.0012, 0.011, 0.0012), 0.0002, 0.006, "marking"),
                                    ((0.0012, 0.011, 0.0012), 0.0002, 0.001, "marking"),
                                    ((0.0012, 0.007, 0.0012), 0.0002, -0.004, "marking")):
        d = r + lift
        parts.append(
            f'<geom class="object_visual" type="box" size="{vec(size)}" pos="{vec([d * np.cos(a), d * np.sin(a), z])}" '
            f'euler="0 0 {a:.6g}" material="{material}"/>'
        )
    for z in (-h / 2 + t, h / 2):  # upper face of each flange
        for a in np.arange(6) * np.pi / 3:
            pos = vec([hole_ring * np.cos(a), hole_ring * np.sin(a), z])
            parts.append(f'<geom class="object_visual" size="{vec([hole_r, skin])}" pos="{pos}" material="marking"/>')
    geoms = "\n      ".join(parts)
    return f"""{HEADER}<mujoco model="flanged_pipe">
  <default>
    <default class="object">
      <geom type="cylinder" condim="4" friction="{vec(o['friction'])}"/>
      <default class="object_visual">
        <geom mass="0" contype="0" conaffinity="0" group="2"/>
      </default>
    </default>
  </default>

  <asset>
    <material name="painted" rgba="0.95 0.45 0.05 1" specular="0.4" shininess="0.5"/>
    <material name="weld" rgba="0.45 0.43 0.42 1" specular="0.6" shininess="0.4"/>
    <material name="sealing_face" rgba="0.80 0.82 0.85 1" specular="0.9" shininess="0.9"/>
  </asset>

  <worldbody>
    <body name="object" pos="{vec([*o['position'], table_height + h / 2])}">
      <freejoint name="object_joint"/>
      {geoms}
    </body>
  </worldbody>
</mujoco>
"""


def scene_xml(cfg: dict, keyframe: str = "") -> str:
    p, r = cfg["physics"], cfg["robot"]
    tx, ty = cfg["table"]["center"]
    extra = '\n  <include file="surroundings.xml"/>' if cfg["surroundings"]["enabled"] else ""
    return f"""{HEADER}<mujoco model="g1_industrial_pick_place">
  <compiler angle="radian" texturedir="../assets/textures"/>
  <option timestep="{p['timestep']}" gravity="{vec(p['gravity'])}" integrator="{p['integrator']}"
    cone="{p['cone']}" impratio="{p['impratio']}"/>

  <!-- Initial free-camera view -->
  <statistic center="0.2 0 0.62" extent="1.85"/>
  <visual>
    <global azimuth="145" elevation="-18" offwidth="1920" offheight="1080"/>
    <headlight diffuse="0.35 0.35 0.35" ambient="0.3 0.3 0.3" specular="0.1 0.1 0.1"/>
    <quality shadowsize="4096"/>
    <rgba haze="0.75 0.79 0.83 1"/>
  </visual>

  <asset>
    <model name="g1" file="{r['model']}"/>
    <texture type="skybox" builtin="gradient" rgb1="0.80 0.84 0.88" rgb2="0.35 0.40 0.46" width="512" height="3072"/>
    <texture name="concrete" type="2d" file="concrete.png"/>
    <material name="concrete" texture="concrete" texuniform="true" texrepeat="0.5 0.5" reflectance="0"/>

    <!-- Shared by the included files -->
    <material name="machined" rgba="0.62 0.64 0.67 1" specular="0.9" shininess="0.8"/>
    <material name="marking" rgba="0.08 0.08 0.09 1" specular="0.1" shininess="0.1"/>
    <material name="label" rgba="0.93 0.93 0.90 1" specular="0.2" shininess="0.2"/>
  </asset>

  <worldbody>
    <light name="key_light" pos="-0.8 -1.2 4" dir="0.25 0.3 -1" cutoff="60" exponent="1" diffuse="0.7 0.7 0.7"/>
    <light name="fill_light" pos="1.5 1.5 3" dir="-0.4 -0.4 -1" directional="true" diffuse="0.2 0.2 0.2" castshadow="false"/>
    <geom name="floor" type="plane" size="0 0 0.05" material="concrete" friction="1.0 0.005 0.0001"/>

    <camera name="overview" pos="2.3 -2.0 1.6" mode="targetbody" target="pelvis"/>
    <camera name="side" pos="0.25 -3.0 0.9" xyaxes="1 0 0 0 0.08 1"/>
    <camera name="workspace" pos="{vec([tx + 0.75, ty - 0.55, cfg['table']['height'] + 0.55])}" mode="targetbody" target="object"/>

    <frame name="robot_base">
      <attach model="g1" body="pelvis" prefix=""/>
    </frame>
  </worldbody>

  <include file="table.xml"/>
  <include file="object.xml"/>{extra}
{keyframe}</mujoco>
"""


def home_keyframe(model: mujoco.MjModel, robot: dict) -> str:
    """Build the home keyframe by joint name, independent of the qpos layout."""
    data = mujoco.MjData(model)
    data.joint("floating_base_joint").qpos[:3] = robot["base_position"]
    for name, angle in robot["home_joints"].items():
        lo, hi = model.joint(name).range
        if not lo <= angle <= hi:
            raise ValueError(f"{name}: {angle} is outside [{lo:.3f}, {hi:.3f}]")
        data.joint(name).qpos[0] = angle
    ctrl = [data.qpos[model.jnt_qposadr[j]] for j in model.actuator_trnid[:, 0]]
    return f"""
  <keyframe>
    <key name="{HOME_KEY}"
      qpos="{vec(data.qpos)}"
      ctrl="{vec(ctrl)}"/>
  </keyframe>
"""


def main() -> None:
    cfg = load_config()
    write_textures()
    ENV_DIR.mkdir(exist_ok=True)
    (ENV_DIR / "table.xml").write_text(table_xml(cfg["table"]))
    (ENV_DIR / "object.xml").write_text(object_xml(cfg["object"], cfg["table"]["height"]))

    (ENV_DIR / "surroundings.xml").write_text(surroundings_xml(cfg))

    # First pass compiles the scene so that the keyframe can be built by joint name.
    SCENE_PATH.write_text(scene_xml(cfg))
    model = mujoco.MjModel.from_xml_path(str(SCENE_PATH))
    SCENE_PATH.write_text(scene_xml(cfg, home_keyframe(model, cfg["robot"])))
    model = mujoco.MjModel.from_xml_path(str(SCENE_PATH))
    print(f"Built {SCENE_PATH}")
    print(f"  bodies={model.nbody} joints={model.njnt} actuators={model.nu} nq={model.nq} nv={model.nv}")


if __name__ == "__main__":
    main()

"""MJCF for the factory cell around the robot: floor markings, fence, rack and bench items.

Everything here is fixed in place, so it adds no degrees of freedom. Items on the bench
stay at y > 0.15, which leaves the area in front of the right arm free.
"""

import numpy as np

from g1_env import HEADER, vec


class Parts:
    """Collects geoms. Solid parts collide; visual parts are only drawn."""

    def __init__(self) -> None:
        self.geoms: list[str] = []

    def add(self, kind: str, half_size, pos, material: str, solid: bool = True, extra: str = "") -> None:
        cls = "fixture" if solid else "fixture_visual"
        self.geoms.append(
            f'<geom class="{cls}" type="{kind}" size="{vec(half_size)}" pos="{vec(pos)}" material="{material}" {extra}/>'
        )

    def box(self, size, pos, material: str, solid: bool = True, extra: str = "") -> None:
        """Box given its full size and centre."""
        self.add("box", [s / 2 for s in size], pos, material, solid, extra)

    def rod(self, start, end, radius: float, material: str, solid: bool = False) -> None:
        cls = "fixture" if solid else "fixture_visual"
        self.geoms.append(
            f'<geom class="{cls}" type="cylinder" size="{radius:.6g}" fromto="{vec([*start, *end])}" material="{material}"/>'
        )

    def body(self, name: str, pos=(0, 0, 0)) -> str:
        geoms = "\n      ".join(self.geoms)
        return f'<body name="{name}" pos="{vec(pos)}">\n      {geoms}\n    </body>'


def floor_markings(x: list, y: list) -> str:
    """Hazard tape around the cell and a yellow outline where the robot stands."""
    p, w, t = Parts(), 0.08, 0.002
    cx, cy, lx, ly = sum(x) / 2, sum(y) / 2, x[1] - x[0], y[1] - y[0]
    for xe in x:
        p.box((w, ly + w, t), (xe, cy, 0), "hazard", solid=False)
    for ye in y:
        p.box((lx - w, w, t), (cx, ye, 0), "hazard", solid=False)
    half_x, half_y, line = 0.28, 0.35, 0.04
    for s in (-1, 1):
        if s < 0:  # the table side stays open
            p.box((line, 2 * half_y + line, t), (s * half_x, 0, 0), "safety_yellow", solid=False)
        p.box((2 * half_x, line, t), (0, s * half_y, 0), "safety_yellow", solid=False)
    return p.body("floor_markings")


def fence(x: list, y: list, height: float) -> str:
    """Safety fence behind the robot and on its left. The other two sides stay open."""
    p = Parts()
    offset, post, bottom = 0.12, 0.05, 0.12
    corner = (x[0] - offset, y[1] + offset)
    for start, end in (((corner[0], y[0]), corner), (corner, (x[1], corner[1]))):
        start, end = np.array(start), np.array(end)
        length = np.linalg.norm(end - start)
        along = (end - start) / length
        n = round(length)  # panels about 1 m wide
        for i in range(n + 1):
            c = start + along * length * i / n
            p.box((post, post, height), (*c, height / 2), "safety_yellow")
            p.box((0.12, 0.12, 0.01), (*c, 0.005), "safety_yellow")
        for z in (bottom, height - 0.03):
            p.rod((*start, z), (*end, z), 0.012, "dark_steel")
        for z in np.arange(bottom + 0.2, height - 0.1, 0.2):
            p.rod((*start, z), (*end, z), 0.003, "dark_steel")
        for d in np.arange(0.1, length, 0.1):
            c = start + along * d
            p.rod((*c, bottom), (*c, height - 0.03), 0.0025, "dark_steel")
        # One hidden box per side stops the robot, instead of colliding with every wire.
        size = np.abs(end - start) + 0.02
        p.box((*size, height), (*(start + end) / 2, height / 2), "dark_steel", extra='group="3"')
    return p.body("fence")


def rack(x: list, y: list) -> str:
    """Storage rack along the left fence, with bins, cartons and pipe stock."""
    p = Parts()
    w, d, h, post = 1.2, 0.40, 1.60, 0.04
    levels = (0.15, 0.70, 1.25)
    for sx in (-1, 1):
        for sy in (-1, 1):
            p.box((post, post, h), (sx * (w - post) / 2, sy * (d - post) / 2, h / 2), "rack_blue")
        for z in (0.45, 1.0, 1.5):
            p.box((post / 2, d - 2 * post, post), (sx * (w - post) / 2, 0, z), "rack_blue", solid=False)
    for z in levels:
        p.box((w - 0.01, d - 0.01, 0.025), (0, 0, z), "grey_steel")
        p.box((w - 2 * post, 0.025, 0.06), (0, -d / 2 + 0.012, z - 0.01), "safety_orange", solid=False)
    top = [z + 0.0125 for z in levels]
    # Bottom: pipe stock. Middle: bins. Top: cartons.
    for k, (py, pz) in enumerate([(-0.10, 0), (0, 0), (0.10, 0), (-0.05, 1), (0.05, 1)]):
        z = top[0] + 0.045 + pz * 0.078
        p.rod((-0.48, py, z), (0.42 - 0.03 * k, py, z), 0.044, "machined", solid=True)
    for k, bx in enumerate((-0.40, -0.13, 0.14, 0.41)):
        color = ("bin_red", "bin_blue", "bin_blue", "bin_green")[k]
        p.box((0.22, 0.28, 0.15), (bx, 0, top[1] + 0.075), color)
        p.box((0.19, 0.25, 0.002), (bx, 0, top[1] + 0.150), "marking", solid=False)
        p.box((0.10, 0.002, 0.05), (bx, -0.141, top[1] + 0.09), "label", solid=False)
    for bx, size in ((-0.36, (0.36, 0.28, 0.24)), (0.06, (0.32, 0.26, 0.18)), (0.40, (0.26, 0.28, 0.28))):
        p.box(size, (bx, 0, top[2] + size[2] / 2), "carton")
        p.box((size[0] + 0.001, 0.05, size[2] + 0.001), (bx, 0, top[2] + size[2] / 2), "tape", solid=False)
        p.box((0.09, 0.002, 0.06), (bx, -size[1] / 2 - 0.001, top[2] + size[2] * 0.55), "label", solid=False)
    return p.body("rack", (x[0] + 0.1 + w / 2, y[1] - 0.08 - d / 2, 0))


def bench_items(table: dict) -> str:
    """Vise, parts bin and hand tools on the robot's left side of the bench."""
    p = Parts()
    left = table["size"][1] / 2

    # Bench vise, opening towards the robot
    vx, vy = -0.10, left - 0.14
    p.box((0.16, 0.10, 0.025), (vx, vy, 0.0125), "vise_green")
    p.box((0.09, 0.06, 0.045), (vx + 0.02, vy, 0.045), "vise_green")
    p.box((0.04, 0.12, 0.055), (vx + 0.045, vy, 0.0925), "vise_green")
    p.box((0.035, 0.12, 0.055), (vx - 0.035, vy, 0.0925), "vise_green")
    for jx in (vx + 0.021, vx - 0.0135):
        p.box((0.008, 0.12, 0.025), (jx, vy, 0.110), "machined", solid=False)
    p.rod((vx - 0.10, vy, 0.075), (vx + 0.04, vy, 0.075), 0.011, "machined", solid=True)
    p.rod((vx - 0.092, vy - 0.06, 0.075), (vx - 0.092, vy + 0.06, 0.075), 0.005, "machined", solid=True)
    for s in (-1, 1):
        p.add("sphere", [0.009], (vx - 0.092, vy + s * 0.06, 0.075), "machined", solid=False)
        p.rod((vx + 0.065, vy + s * 0.038, 0.025), (vx + 0.065, vy + s * 0.038, 0.032), 0.007, "machined")

    # Open parts bin with nuts and bolts
    bx, by, bw, bd, bh, t = 0.13, left - 0.16, 0.18, 0.20, 0.08, 0.005
    p.box((bw, bd, t), (bx, by, t / 2), "bin_blue")
    for s in (-1, 1):
        p.box((t, bd, bh), (bx + s * (bw - t) / 2, by, bh / 2), "bin_blue")
        p.box((bw, t, bh), (bx, by + s * (bd - t) / 2, bh / 2), "bin_blue")
    rng = np.random.default_rng(1)
    for _ in range(28):
        c = np.array([bx + rng.uniform(-0.065, 0.065), by + rng.uniform(-0.075, 0.075), rng.uniform(0.012, 0.030)])
        a, tilt = rng.uniform(0, 2 * np.pi), rng.uniform(-0.3, 0.3)
        v = 0.014 * np.array([np.cos(a), np.sin(a), tilt])
        p.rod(c - v, c + v, 0.004, "machined")
        p.rod(c + v, c + 1.4 * v, 0.0075, "machined")

    # Open-ended wrench: shank, two heads, two jaws each
    wy = 0.19
    p.box((0.13, 0.014, 0.006), (0.12, wy, 0.004), "machined")
    for s in (-1, 1):
        hx = 0.12 + s * 0.072
        p.add("cylinder", [0.015, 0.004], (hx, wy, 0.004), "machined")
        for side in (-1, 1):
            p.box((0.020, 0.008, 0.008), (hx + s * 0.016, wy + side * 0.0095, 0.004), "machined")

    # Screwdriver
    sy = 0.235
    p.rod((0.05, sy, 0.013), (0.14, sy, 0.013), 0.013, "bin_red", solid=True)
    p.rod((0.14, sy, 0.013), (0.23, sy, 0.013), 0.0035, "machined", solid=True)

    return p.body("bench_items", (*table["center"], table["height"]))


def surroundings_xml(cfg: dict) -> str:
    s = cfg["surroundings"]
    x, y = s["cell_x"], s["cell_y"]
    bodies = "\n\n    ".join(
        [floor_markings(x, y), fence(x, y, s["fence_height"]), rack(x, y), bench_items(cfg["table"])]
    )
    return f"""{HEADER}<mujoco model="surroundings">
  <default>
    <default class="fixture">
      <geom friction="0.8 0.005 0.0001"/>
      <default class="fixture_visual">
        <geom contype="0" conaffinity="0" group="2"/>
      </default>
    </default>
  </default>

  <asset>
    <texture name="hazard" type="2d" file="hazard.png"/>
    <material name="hazard" texture="hazard" texuniform="true" texrepeat="5 5" specular="0.1" shininess="0.1"/>
    <material name="safety_yellow" rgba="0.95 0.75 0.05 1" specular="0.3" shininess="0.4"/>
    <material name="safety_orange" rgba="0.90 0.38 0.08 1" specular="0.3" shininess="0.4"/>
    <material name="dark_steel" rgba="0.10 0.10 0.11 1" specular="0.3" shininess="0.4"/>
    <material name="grey_steel" rgba="0.55 0.57 0.60 1" specular="0.4" shininess="0.5"/>
    <material name="rack_blue" rgba="0.10 0.25 0.55 1" specular="0.3" shininess="0.4"/>
    <material name="vise_green" rgba="0.10 0.33 0.27 1" specular="0.4" shininess="0.5"/>
    <material name="bin_blue" rgba="0.12 0.35 0.70 1" specular="0.3" shininess="0.3"/>
    <material name="bin_red" rgba="0.75 0.12 0.10 1" specular="0.3" shininess="0.3"/>
    <material name="bin_green" rgba="0.15 0.50 0.25 1" specular="0.3" shininess="0.3"/>
    <material name="carton" rgba="0.68 0.50 0.32 1" specular="0.05" shininess="0.05"/>
    <material name="tape" rgba="0.80 0.68 0.48 1" specular="0.3" shininess="0.3"/>
  </asset>

  <worldbody>
    {bodies}
  </worldbody>
</mujoco>
"""

"""Headless physical checks of the scene. Exits with status 1 if any check fails."""

import sys

import mujoco
import numpy as np

from g1_env import load_scene, reset_home

REQUIRED_BODIES = ["pelvis", "torso_link", "table", "object"] + [
    f"{s}_{b}" for s in ("left", "right")
    for b in ("knee_link", "ankle_roll_link", "elbow_link", "wrist_yaw_link",
              "hand_thumb_2_link", "hand_index_1_link", "hand_middle_1_link")
]
HAND_JOINTS = [f"{s}_hand_{f}_joint" for s in ("left", "right")
               for f in ("thumb_0", "thumb_1", "thumb_2", "index_0", "index_1", "middle_0", "middle_1")]
RIGHT_ARM = [f"right_{j}_joint" for j in ("shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow",
                                          "wrist_roll", "wrist_pitch", "wrist_yaw")]
PALM_OFFSET = np.array([0.14, 0.03, 0.0])  # point between the fingers, in right_wrist_yaw_link

model, data = load_scene()
failures = 0


def check(name: str, ok: bool, detail: str = "") -> None:
    global failures
    failures += not ok
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f"  ({detail})" if detail else ""))


def step(seconds: float) -> None:
    for _ in range(round(seconds / model.opt.timestep)):
        mujoco.mj_step(model, data)


def contacts() -> set[frozenset[str]]:
    """Pairs in contact: 'robot', or the body name for table, object and floor (world)."""
    robot_root = model.body("pelvis").id
    def owner(geom: int) -> str:
        body = model.geom_bodyid[geom]
        return "robot" if model.body_rootid[body] == robot_root else model.body(body).name
    return {frozenset(owner(g) for g in c.geom) for c in data.contact[: data.ncon]}


def pose_error() -> tuple[float, float]:
    """Pelvis horizontal drift [m] and tilt from vertical [deg]."""
    up = data.body("pelvis").xmat[8]
    return np.linalg.norm(data.body("pelvis").xpos[:2]), np.degrees(np.arccos(np.clip(up, -1, 1)))


def names(kind) -> set[str]:
    count = {mujoco.mjtObj.mjOBJ_BODY: model.nbody, mujoco.mjtObj.mjOBJ_JOINT: model.njnt}[kind]
    return {mujoco.mj_id2name(model, kind, i) for i in range(count)}


# --- Model structure
missing = set(REQUIRED_BODIES) - names(mujoco.mjtObj.mjOBJ_BODY)
check("Required bodies exist", not missing, f"missing: {missing}" if missing else f"{model.nbody} bodies")
missing = set(HAND_JOINTS) - names(mujoco.mjtObj.mjOBJ_JOINT)
actuated = set(model.actuator_trnid[:, 0])
check("All 14 finger joints exist and are actuated",
      not missing and all(model.joint(j).id in actuated for j in HAND_JOINTS), f"{model.nu} actuators in total")

# --- Initial state
pairs = contacts()
bad = {p for p in pairs if "robot" in p and p != frozenset({"robot", "world"})}
bad |= {p for p in pairs if "object" in p and p != frozenset({"object", "table"})}
check("No unintended initial collisions", not bad, str([sorted(p) for p in bad]) if bad else "")

# --- 10 s of undisturbed physics
table_pos, object_pos = data.body("table").xpos.copy(), data.body("object").xpos.copy()
max_drift = max_tilt = max_vel = 0.0
for _ in range(100):
    step(0.1)
    drift, tilt = pose_error()
    max_drift, max_tilt = max(max_drift, drift), max(max_tilt, tilt)
    max_vel = max(max_vel, np.abs(data.qvel).max())
warnings = sum(w.number for w in data.warning)
check("Simulation stable for 10 s", np.isfinite(data.qpos).all() and warnings == 0 and max_vel < 1,
      f"max |qvel| {max_vel:.3f}, warnings {warnings}")
check("Robot stays standing unassisted", max_drift < 0.02 and max_tilt < 2 and data.body("pelvis").xpos[2] > 0.77,
      f"drift {max_drift * 1000:.1f} mm, tilt {max_tilt:.2f} deg")
check("Table does not move", np.allclose(data.body("table").xpos, table_pos))
moved = np.linalg.norm(data.body("object").xpos - object_pos)
pairs = contacts()
check("Object rests on the table", moved < 0.002 and frozenset({"object", "table"}) in pairs, f"moved {moved * 1000:.2f} mm")
check("Feet are in contact with the floor", frozenset({"robot", "world"}) in pairs)

# --- Gravity and contact response of the object
rest_z = data.body("object").xpos[2]
data.joint("object_joint").qpos[2] += 0.10
step(0.1)
fall = rest_z + 0.10 - data.body("object").xpos[2]
check("Object falls under gravity", abs(fall - 0.5 * 9.81 * 0.1**2) < 0.005, f"{fall * 1000:.0f} mm in 0.1 s")
step(1.5)
check("Object lands and rests on the tabletop", abs(data.body("object").xpos[2] - rest_z) < 0.002)


def push(force: float, seconds: float) -> float:
    """Push the object sideways at mid-height; return its largest tilt [deg] in the next second."""
    reset_home(model, data)
    step(0.5)
    data.body("object").xfrc_applied[1] = force
    step(seconds)
    data.body("object").xfrc_applied[1] = 0.0
    tilt = 0.0
    for _ in range(100):
        step(0.01)
        tilt = max(tilt, np.degrees(np.arccos(np.clip(data.body("object").xmat[8], -1, 1))))
    return tilt


tilt = push(1.0, 0.3)
check("Object stays upright under a light push (1 N)", tilt < 2, f"tilt {tilt:.1f} deg")
tilt = push(5.0, 0.3)
check("Object topples under a strong push (5 N)", tilt > 45, f"tilt {tilt:.0f} deg")

# --- Robot against table and object: sweep the right arm through them (geometry only)
reset_home(model, data)
seen = set()
for pitch in np.linspace(-1.2, 0.4, 17):
    for elbow in np.linspace(-0.5, 1.3, 19):
        data.joint("right_shoulder_pitch_joint").qpos[0] = pitch
        data.joint("right_shoulder_roll_joint").qpos[0] = 0.1
        data.joint("right_elbow_joint").qpos[0] = elbow
        mujoco.mj_forward(model, data)
        seen |= contacts()
check("Robot collides with table and object when it should",
      {frozenset({"robot", "table"}), frozenset({"robot", "object"})} <= seen)

# --- Reach: position-only IK of the right arm, with legs and waist fixed
reset_home(model, data)
target = data.body("object").xpos.copy()
joints = [model.joint(j).id for j in RIGHT_ARM]
qadr, dadr, limits = model.jnt_qposadr[joints], model.jnt_dofadr[joints], model.jnt_range[joints]
hand = model.body("right_wrist_yaw_link").id
jac = np.zeros((3, model.nv))
for _ in range(300):
    mujoco.mj_kinematics(model, data)
    mujoco.mj_comPos(model, data)
    palm = data.xpos[hand] + data.xmat[hand].reshape(3, 3) @ PALM_OFFSET
    mujoco.mj_jac(model, data, jac, None, palm, hand)
    A = jac[:, dadr]
    dq = A.T @ np.linalg.solve(A @ A.T + 1e-3 * np.eye(3), target - palm)
    data.qpos[qadr] = np.clip(data.qpos[qadr] + dq, limits[:, 0], limits[:, 1])
error = np.linalg.norm(target - palm)
mujoco.mj_forward(model, data)
check("Bench items do not block that reach", frozenset({"robot", "bench_items"}) not in contacts())
check("Object is within right-arm reach", error < 0.005, f"position-only IK error {error * 1000:.1f} mm")

print(f"\n{failures} check(s) failed" if failures else "\nAll checks passed")
sys.exit(bool(failures))

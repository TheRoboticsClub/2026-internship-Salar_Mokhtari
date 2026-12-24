# Unitree G1 Industrial Pick-and-Place Environment (MuJoCo)

A Unitree G1 with three-fingered hands stands in front of an industrial workbench
with a flanged pipe section on it as the object to manipulate. A small factory cell
(floor markings, safety fence, storage rack) surrounds them.

**Status: milestone 1, environment only.** There is no grasping controller, motion
planning or learning. The robot holds its home posture with the position actuators
that come with the model.

## Run

```bash
conda activate mujoco                    # or: pip install -r requirements.txt
cd unitree_g1_pick_place
python scripts/visualize.py              # interactive viewer, open until you close it
python scripts/validate.py               # 15 physical checks, no window
python scripts/build_environment.py      # regenerate the XML after editing the config
```

| Viewer control | Action |
|---|---|
| Left-drag / right-drag / scroll | Rotate / pan / zoom |
| Space | Pause or resume (`--paused` starts paused) |
| Backspace | Reset to the home pose |
| Tab / Shift+Tab | Show or hide the left / right panel (joint and actuator sliders are on the right) |
| Double-click a body, then Ctrl + right-drag | Pull it with the mouse |
| `[` and `]`, Esc | Cycle fixed cameras (`overview`, `side`, `workspace`), back to free camera |

## Layout

World frame: x forward (robot to table), y to the robot's left, z up. The origin is on
the floor between the feet. Units are metres and kilograms.

| Item | Value |
|---|---|
| Robot pelvis | (0, 0, 0.792), facing +x; about 1.32 m tall, 34.4 kg |
| Tabletop | 0.50 deep x 1.20 wide x 0.04 thick, centre (0.43, 0), top surface at z = 0.75 |
| Table build | Wood top on a steel frame, lower shelf at z = 0.18, drawer cabinet on the robot's left |
| Bench items | Vise, parts bin, wrench and screwdriver, all at y > 0.15 (robot's left); the right side is clear |
| Cell | x from -1.2 to 1.6, y from -1.5 to 1.5; 1.5 high fence behind the robot and on its left |
| Table front edge | x = 0.18, 4 cm in front of the toes |
| Object (flanged pipe section) | 0.21 tall, barrel 0.060 and flanges 0.090 in diameter, 0.50 kg, centre (0.38, -0.05, 0.855), friction 1.0 |
| Physics | 2 ms step, gravity -9.81, `implicitfast`, elliptic friction cone |

Why these numbers: with the legs and waist still, the G1's palm reaches only about 0.40 m
forward at this height. A bench of normal depth would put its centre out of reach, so
this one is shallow and close. The object is 7 cm from the tabletop centre, towards the
robot's right hand.

## Robot

29 body joints + 14 finger joints = 43 position actuators, plus a free-floating base.
Actuator names equal joint names.

| Group | Joints |
|---|---|
| Each leg (6) | `hip_pitch`, `hip_roll`, `hip_yaw`, `knee`, `ankle_pitch`, `ankle_roll` |
| Waist (3) | `waist_yaw`, `waist_roll`, `waist_pitch` |
| Each arm (7) | `shoulder_pitch`, `shoulder_roll`, `shoulder_yaw`, `elbow`, `wrist_roll`, `wrist_pitch`, `wrist_yaw` |
| Each hand (7) | `hand_thumb_0/1/2`, `hand_index_0/1`, `hand_middle_0/1` |

Full names follow `left_hand_index_0_joint`. The head has no joints on the G1.

```python
from g1_env import load_scene          # run from scripts/
model, data = load_scene()
data.actuator("right_hand_index_0_joint").ctrl = 0.8   # target angle in rad
```

## Structure

```text
assets/g1/                    upstream model, unmodified (see SOURCE.md)
assets/textures/              generated concrete, wood and hazard-tape textures
config/environment.yaml       all dimensions, positions and physics parameters
environments/                 GENERATED scene.xml, table.xml, object.xml, surroundings.xml
scripts/g1_env.py             loading and reset helpers
scripts/build_environment.py  config -> XML
scripts/surroundings.py       factory cell and bench items
scripts/visualize.py          interactive viewer
scripts/validate.py           physical checks
```

To remove the factory cell, for example for faster training runs, set
`surroundings: enabled: false` in the YAML and rebuild.

Edit the YAML, not the files in `environments/`: the build overwrites them.

## Known limits

- The fence, rack, vise, bin and tools are fixed in place. Only the robot and the object move.
- The table is fixed to the floor, so it cannot tip or slide. Its drawers do not open.
- The robot stands because stiff position actuators hold its joints. There is no balance
  controller, so a strong push or a fast arm motion can make it fall.
- The object's bore and bolt holes are only drawn; its collision shape is solid.
- The reach check covers palm position only, not grasp orientation or arm collisions.
- The upstream actuator gains (kp = 500 on every joint) are not tuned to the real robot.
  Revisit them before any sim-to-real work, especially for the fingers.

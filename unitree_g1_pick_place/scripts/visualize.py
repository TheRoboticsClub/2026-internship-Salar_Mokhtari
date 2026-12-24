"""Open the interactive MuJoCo viewer. It stays open until you close the window.

    python scripts/visualize.py             # physics running
    python scripts/visualize.py --paused    # start paused; SPACE toggles

Mouse: left-drag rotate, right-drag pan, scroll zoom.
Double-click a body to select it, then Ctrl + right-drag to pull it.
Keys: SPACE pause/resume, BACKSPACE reset to the home pose,
      TAB / SHIFT+TAB show the left / right panel.
"""

import argparse
import time

import mujoco
import mujoco.viewer

from g1_env import load_scene, reset_home

KEY_SPACE, KEY_BACKSPACE = 32, 259


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--paused", action="store_true", help="start with physics paused")
    parser.add_argument("--duration", type=float, help="close automatically after N seconds (for testing)")
    args = parser.parse_args()

    model, data = load_scene()
    state = {"paused": args.paused, "reset": False}

    def on_key(key: int) -> None:
        if key == KEY_SPACE:
            state["paused"] = not state["paused"]
        elif key == KEY_BACKSPACE:
            state["reset"] = True

    start = time.perf_counter()
    with mujoco.viewer.launch_passive(
        model, data, key_callback=on_key, show_left_ui=False, show_right_ui=False
    ) as viewer:
        with viewer.lock():  # the passive viewer does not apply the scene's initial view itself
            mujoco.mjv_defaultFreeCamera(model, viewer.cam)
        print("Viewer open. Close the window to exit.", flush=True)
        # Pair a wall-clock instant with a simulation time to run in real time.
        wall0, sim0 = time.perf_counter(), data.time
        last_time = data.time
        while viewer.is_running():
            frame_start = time.perf_counter()
            if args.duration and frame_start - start > args.duration:
                break
            with viewer.lock():
                # data.time going backwards means the viewer's own Reset button was used.
                if state["reset"] or data.time < last_time:
                    reset_home(model, data)
                    state["reset"] = False
                    wall0, sim0 = frame_start, data.time
                if state["paused"]:
                    wall0, sim0 = frame_start, data.time
                else:
                    target = sim0 + frame_start - wall0
                    if target - data.time > 0.1:  # fell behind: skip ahead, don't spiral
                        wall0, sim0 = frame_start, data.time
                        target = sim0 + model.opt.timestep
                    while data.time < target:
                        mujoco.mj_step(model, data)
                last_time = data.time
            viewer.sync()
            time.sleep(max(0.0, 1 / 60 - (time.perf_counter() - frame_start)))
        print(f"Simulated {data.time:.1f} s. Pelvis height {data.body('pelvis').xpos[2]:.3f} m.")


if __name__ == "__main__":
    main()

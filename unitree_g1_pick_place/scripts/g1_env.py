"""Shared helpers: project paths, config, and loading the scene in its home pose."""

from pathlib import Path

import mujoco
import yaml

ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = ROOT / "config" / "environment.yaml"
ENV_DIR = ROOT / "environments"
SCENE_PATH = ENV_DIR / "scene.xml"
TEXTURE_DIR = ROOT / "assets" / "textures"
HOME_KEY = "home"


def load_config() -> dict:
    return yaml.safe_load(CONFIG_PATH.read_text())


def reset_home(model: mujoco.MjModel, data: mujoco.MjData) -> None:
    """Reset to the home keyframe (robot standing, object on the table)."""
    mujoco.mj_resetDataKeyframe(model, data, model.key(HOME_KEY).id)
    mujoco.mj_forward(model, data)


def load_scene() -> tuple[mujoco.MjModel, mujoco.MjData]:
    if not SCENE_PATH.exists():
        raise SystemExit("scene.xml not found. Run: python scripts/build_environment.py")
    model = mujoco.MjModel.from_xml_path(str(SCENE_PATH))
    data = mujoco.MjData(model)
    reset_home(model, data)
    return model, data

"""StackCubeColored for the FR3: stack the red cube on the green cube with tighter tolerances."""

from env.fr3_table_env import load_task_config
from mani_skill.utils.registration import register_env
from tasks.extra.stack_cube.task import StackCubeFR3Env

CONFIG = load_task_config(__file__)


@register_env("StackCubeColoredFR3-v1", max_episode_steps=CONFIG["episode"]["max_episode_steps"])
class StackCubeColoredFR3Env(StackCubeFR3Env):
    """Stack the configured cube A color (red) on cube B color (green)."""

    config = CONFIG

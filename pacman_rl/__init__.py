"""Grid Pac-Man environment for CS175 (approximate Q-learning vs. DQN)."""

from gymnasium.envs.registration import register

from .env import ACTIONS, CHANNEL_NAMES, DEFAULT_REWARDS, PacmanEnv
from .layouts import HELDOUT_LAYOUTS, TRAIN_LAYOUTS, Layout, get_layout, parse_layout

register(id="PacmanRL-v0", entry_point="pacman_rl.env:PacmanEnv")

__all__ = [
    "ACTIONS",
    "CHANNEL_NAMES",
    "DEFAULT_REWARDS",
    "HELDOUT_LAYOUTS",
    "TRAIN_LAYOUTS",
    "Layout",
    "PacmanEnv",
    "get_layout",
    "parse_layout",
]

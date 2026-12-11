"""Experiment D uses Ghost 20 with a 5000-point bonus for clearing the maze.

    python -m pacman_rl.dqn_experiment_d --device cuda:0
"""

from dataclasses import dataclass, field

from .dqn_reward_shaping import run
from .dqn_reward_shaping_ghost_20 import DQNConfig as Ghost20Config


@dataclass
class DQNConfig(Ghost20Config):
    clear_board: float = field(default=5000.0, init=False)


if __name__ == "__main__":
    run(DQNConfig(), name="experiment_d_ghost_20_clear_5000")

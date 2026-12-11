"""Run reward_shaping_ghost_0 with a 0-point reward per scared ghost.

    python -m pacman_rl.dqn_reward_shaping_ghost_0 --device cuda:0
"""

from dataclasses import dataclass, field

from .dqn_reward_shaping import ShapingConfig, run


@dataclass
class DQNConfig(ShapingConfig):
    ghost_reward: float = field(default=0.0, init=False)


if __name__ == "__main__":
    run(DQNConfig())

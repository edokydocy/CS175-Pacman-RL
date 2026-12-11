"""Stock DQN with a food reward that grows as the board is cleared."""

import argparse
from dataclasses import dataclass
from pathlib import Path

from . import dqn
from .env import PacmanEnv


@dataclass(kw_only=True)
class ShapingConfig(dqn.DQNConfig):
    steps: int = 140_000
    eps_fraction: float = 90_000 / 140_000
    ghost_reward: float
    first_food: float = 20.0
    last_food: float = 100.0
    exponent: int = 4
    clear_board: float = 1000.0


class ShapingEnv(PacmanEnv):
    def __init__(self, cfg: ShapingConfig):
        super().__init__(cfg.layouts, ghost_policy=cfg.ghost_policy, obs_shape=cfg.obs_shape,
                         rewards={"eat_ghost": cfg.ghost_reward, "clear_board": cfg.clear_board})
        self.cfg = cfg

    def reset(self, **kwargs):
        obs, info = super().reset(**kwargs)
        self.total_food = info["food_left"]
        self.rewards["food"] = self.cfg.first_food
        return obs, info

    def step(self, action):
        # Set the value before pickup. Only PacmanEnv awards it, once per pellet.
        eaten = self.total_food - int(self.food.sum())
        progress = eaten / max(1, self.total_food - 1)
        cfg = self.cfg
        self.rewards["food"] = cfg.first_food + (cfg.last_food - cfg.first_food) * progress ** cfg.exponent
        return super().step(action)


class DQNTrainer(dqn.DQNTrainer):
    def __init__(self, cfg: ShapingConfig):
        super().__init__(cfg)
        self.env = ShapingEnv(cfg)


def run(cfg: ShapingConfig, *, name: str | None = None, trainer_type=DQNTrainer):
    if name is None:
        name = f"reward_shaping_ghost_{cfg.ghost_reward:g}"
    parser = argparse.ArgumentParser(description=name)
    parser.add_argument("--layout", nargs="+", default=cfg.layouts)
    parser.add_argument("--ghosts", choices=["random", "chase"], default=cfg.ghost_policy)
    parser.add_argument("--steps", type=int, default=cfg.steps)
    parser.add_argument("--seed", type=int, default=cfg.seed)
    parser.add_argument("--eps-fraction", type=float, default=cfg.eps_fraction)
    parser.add_argument("--device", default=cfg.device)
    parser.add_argument("--out", type=Path, default=Path("runs") / name)
    args = parser.parse_args()
    cfg.layouts = args.layout
    cfg.ghost_policy = args.ghosts
    cfg.steps = args.steps
    cfg.seed = args.seed
    cfg.eps_fraction = args.eps_fraction
    cfg.device = args.device
    trainer_type(cfg).run(args.out)

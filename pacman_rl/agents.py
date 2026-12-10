"""Baseline agents from the proposal: random and greedy reflex.

Both read the environment directly (``env.unwrapped``) instead of the grid
observation, the same way the linear Q-learning agent's features will.
"""

from __future__ import annotations

import numpy as np

from .env import PacmanEnv


class RandomAgent:
    """Picks uniformly among the moves that don't walk into a wall."""

    def __init__(self, seed: int | None = None):
        self.rng = np.random.default_rng(seed)

    def act(self, env: PacmanEnv) -> int:
        return int(self.rng.choice(np.flatnonzero(env.action_masks())))


class GreedyAgent:
    """Reflex agent: heads for the nearest food unless a ghost is close.

    Scores each legal move by distance to the nearest food, with a large
    penalty for ending up within ``danger`` moves of an active (not scared)
    ghost. Scared ghosts count as food.
    """

    def __init__(self, danger: int = 2, seed: int | None = None):
        self.danger = danger
        self.rng = np.random.default_rng(seed)

    def act(self, env: PacmanEnv) -> int:
        lay = env.layout
        targets = [tuple(p) for p in np.argwhere(env.food | env.capsules)]
        threats, prey = [], []
        for g in env.active_ghosts():
            (prey if g.scared else threats).append(g.pos)
        targets += prey

        best, best_actions = None, []
        for a in np.flatnonzero(env.action_masks()):
            pos = env.next_position(a)
            score = min((lay.distance(pos, t) for t in targets), default=0)
            ghost_dist = min((lay.distance(pos, g) for g in threats), default=99)
            if ghost_dist <= self.danger:
                score += 1000 - 100 * ghost_dist
            if best is None or score < best:
                best, best_actions = score, [a]
            elif score == best:
                best_actions.append(a)
        return int(self.rng.choice(best_actions))

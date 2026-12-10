"""Hand-designed features for the linear Q-learning agent.

Each feature describes what happens if Pac-Man takes ``action`` from the
current state, so Q(s, a) = w . f(s, a). Values are kept small (roughly 0-1,
then divided by ``SCALE``) so the TD updates stay stable with rewards in the
hundreds.
"""

from __future__ import annotations

import numpy as np

from .env import PacmanEnv

FEATURE_NAMES = (
    "bias",
    "closest_food",  # maze distance to the nearest pellet, normalized
    "eats_food",  # this move eats a pellet (only counted when no ghost is close)
    "ghosts_1_step",  # active ghosts that could reach Pac-Man's new tile next step
    "ghosts_2_steps",  # active ghosts within 2 moves of the new tile
    "scared_ghost_near",  # 1 / (1 + distance) to the nearest scared ghost, if within 8 moves
)
NUM_FEATURES = len(FEATURE_NAMES)
SCALE = 10.0


def extract(env: PacmanEnv, action: int) -> np.ndarray:
    lay = env.layout
    pos = env.next_position(action)
    dist = lay.distances_from(pos)  # distance to every open tile
    open_mask = lay.open
    norm = float(sum(lay.shape))

    f = np.zeros(NUM_FEATURES, dtype=np.float64)
    f[0] = 1.0

    ghost_d, scared_d = [], []
    for g in env.active_ghosts():
        d = lay.distance(pos, g.pos)
        (scared_d if g.scared else ghost_d).append(d)
    f[3] = sum(d <= 1 for d in ghost_d)
    f[4] = sum(d <= 2 for d in ghost_d)

    if not f[3] and env.food[pos]:
        f[2] = 1.0

    food_d = dist[env.food[open_mask]]
    if food_d.size:
        f[1] = food_d.min() / norm

    if scared_d and min(scared_d) <= 8:
        f[5] = 1.0 / (1.0 + min(scared_d))

    return f / SCALE


def extract_all(env: PacmanEnv) -> np.ndarray:
    """Features for all 4 actions, shape (4, NUM_FEATURES)."""
    return np.stack([extract(env, a) for a in range(4)])

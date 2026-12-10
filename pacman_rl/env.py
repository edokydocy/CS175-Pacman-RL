"""Grid Pac-Man as a Gymnasium environment.

Ported from the web game (github.com/Chenchips468/pacmangame, game.js):
same classic maze, one-tile-per-move movement, side tunnel, staggered ghost
release from the house, and ghosts that wander without reversing. Added for
the project: power capsules, scared ghosts, an optional chasing ghost policy,
and the reward scheme from the proposal.

One env step = Pac-Man moves one tile. Ghosts move at a fraction of that
speed (the web game moves them every 21 frames vs. Pac-Man's 16, about 0.75).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from .layouts import Layout, UNREACHABLE, get_layout

ACTIONS = ("up", "down", "left", "right")
OPPOSITE = (1, 0, 3, 2)

# Observation channels.
WALLS, FOOD, CAPSULES, PACMAN, GHOSTS, SCARED_GHOSTS = range(6)
CHANNEL_NAMES = ("walls", "food", "capsules", "pacman", "ghosts", "scared_ghosts")

DEFAULT_REWARDS = {
    "food": 10.0,
    "capsule": 0.0,
    "eat_ghost": 200.0,
    "clear_board": 500.0,
    "step": -1.0,
    "caught": -500.0,
}

# Points shown as the in-game score (arcade-style, separate from the reward).
SCORE_POINTS = {"food": 10, "capsule": 50, "eat_ghost": 200}


@dataclass
class Ghost:
    start: tuple[int, int]
    pos: tuple[int, int]
    direction: int
    in_house: bool
    release_step: int = 0
    scared_timer: int = 0
    speed_acc: float = 0.0

    @property
    def scared(self) -> bool:
        return self.scared_timer > 0


class PacmanEnv(gym.Env):
    """Pac-Man on a tile grid.

    Actions: 0 up, 1 down, 2 left, 3 right. Moving into a wall leaves Pac-Man
    where he is (use ``action_masks()`` to rule those moves out).

    Observation: float32 array (6, H, W) with channels walls, food, capsules,
    Pac-Man, active ghosts, scared ghosts. Mazes smaller than the observation
    size are padded with walls, so one network can play every maze.
    """

    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 8}

    def __init__(
        self,
        layout: str | Layout | Sequence[str | Layout] = "classic",
        *,
        ghost_policy: str = "random",
        chase_prob: float = 0.8,
        num_ghosts: int | None = None,
        ghost_speed: float = 0.75,
        scared_ghost_speed: float = 0.5,
        scared_time: int = 40,
        ghost_release_interval: int = 8,
        lives: int = 1,
        max_steps: int | None = None,
        rewards: dict | None = None,
        obs_shape: tuple[int, int] | None = None,
        render_mode: str | None = None,
    ):
        if ghost_policy not in ("random", "chase"):
            raise ValueError("ghost_policy must be 'random' or 'chase'")
        if render_mode is not None and render_mode not in self.metadata["render_modes"]:
            raise ValueError(f"render_mode must be one of {self.metadata['render_modes']}")

        names = [layout] if isinstance(layout, (str, Layout)) else list(layout)
        self.layouts = [get_layout(x) if isinstance(x, str) else x for x in names]
        self.ghost_policy = ghost_policy
        self.chase_prob = chase_prob
        self.num_ghosts = num_ghosts
        self.ghost_speed = ghost_speed
        self.scared_ghost_speed = scared_ghost_speed
        self.scared_time = scared_time
        self.ghost_release_interval = ghost_release_interval
        self.start_lives = lives
        self.max_steps_override = max_steps
        self.rewards = {**DEFAULT_REWARDS, **(rewards or {})}
        unknown = set(self.rewards) - set(DEFAULT_REWARDS)
        if unknown:
            raise ValueError(f"unknown reward keys: {sorted(unknown)}")
        self.render_mode = render_mode

        if obs_shape is None:
            obs_shape = (max(l.shape[0] for l in self.layouts), max(l.shape[1] for l in self.layouts))
        for l in self.layouts:
            if l.shape[0] > obs_shape[0] or l.shape[1] > obs_shape[1]:
                raise ValueError(f"layout {l.name!r} {l.shape} does not fit obs_shape {obs_shape}")
        self.obs_shape = tuple(obs_shape)

        self.action_space = spaces.Discrete(4)
        self.observation_space = spaces.Box(0.0, 1.0, (6, *self.obs_shape), dtype=np.float32)

        self.layout: Layout = self.layouts[0]
        self._renderer = None

    # ------------------------------------------------------------------ API

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)
        options = options or {}
        if "layout" in options:
            chosen = options["layout"]
            self.layout = get_layout(chosen) if isinstance(chosen, str) else chosen
        else:
            self.layout = self.layouts[self.np_random.integers(len(self.layouts))]
        lay = self.layout

        self.food = lay.food.copy()
        self.capsules = lay.capsules.copy()
        self.lives = self.start_lives
        self.steps = 0
        self.score = 0
        self.won = False
        self.game_over = False
        starts = lay.ghost_starts if self.num_ghosts is None else lay.ghost_starts[: self.num_ghosts]
        self.ghosts = [Ghost(start=s, pos=s, direction=0, in_house=bool(lay.house[s])) for s in starts]
        self._reset_positions()

        food_total = int(self.food.sum() + self.capsules.sum())
        self.max_steps = self.max_steps_override or max(200, 5 * food_total)
        return self._obs(), self._info()

    def step(self, action):
        if self.game_over:
            raise RuntimeError("step() called after the episode ended; call reset()")
        action = int(action)
        if not 0 <= action < 4:
            raise ValueError(f"invalid action {action}")
        lay, R = self.layout, self.rewards
        self.steps += 1
        reward = R["step"]
        terminated = False

        # 1. Pac-Man moves.
        nxt = lay.step(self.pacman, action)
        if lay.open[nxt]:
            self.pacman = nxt
            self.pacman_dir = action

        # 2. Pac-Man eats.
        if self.food[self.pacman]:
            self.food[self.pacman] = False
            reward += R["food"]
            self.score += SCORE_POINTS["food"]
        if self.capsules[self.pacman]:
            self.capsules[self.pacman] = False
            reward += R["capsule"]
            self.score += SCORE_POINTS["capsule"]
            for g in self.ghosts:
                g.scared_timer = self.scared_time
                g.direction = OPPOSITE[g.direction]

        # 3. Pac-Man runs into a ghost, then the ghosts move and may run into him.
        delta, caught = self._collide()
        reward += delta
        if not caught:
            for g in self.ghosts:
                self._move_ghost(g)
            delta, caught = self._collide()
            reward += delta

        if caught:
            reward += R["caught"]
            self.lives -= 1
            if self.lives <= 0:
                terminated = True
            else:
                self._reset_positions()
        elif not self.food.any():
            reward += R["clear_board"]
            self.won = True
            terminated = True

        for g in self.ghosts:
            if g.scared_timer > 0:
                g.scared_timer -= 1

        truncated = not terminated and self.steps >= self.max_steps
        self.game_over = terminated or truncated
        if self.render_mode == "human":
            self.render()
        return self._obs(), float(reward), terminated, truncated, self._info()

    def action_masks(self) -> np.ndarray:
        """Bool array of length 4: True where the move is not into a wall."""
        mask = np.zeros(4, dtype=bool)
        mask[self.layout.legal_actions(self.pacman)] = True
        return mask

    def render(self):
        if self.render_mode is None:
            gym.logger.warn("render() called without a render_mode")
            return None
        from .render import Renderer

        if self._renderer is None:
            self._renderer = Renderer(human=self.render_mode == "human", fps=self.metadata["render_fps"])
        return self._renderer.draw(self)

    def close(self):
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None

    # -------------------------------------------------------- helpers for agents

    def next_position(self, action: int) -> tuple[int, int]:
        """Where Pac-Man would end up after ``action`` (ignoring ghosts)."""
        nxt = self.layout.step(self.pacman, action)
        return nxt if self.layout.open[nxt] else self.pacman

    def active_ghosts(self) -> list[Ghost]:
        """Ghosts that are out of the house (the ones that can reach Pac-Man)."""
        return [g for g in self.ghosts if not g.in_house]

    # ------------------------------------------------------------- internals

    def _reset_positions(self):
        """Start (or restart after losing a life) with everyone at their spawn."""
        self.pacman = self.layout.pacman_start
        self.pacman_dir = 3
        rank = 0
        for g in self.ghosts:
            g.pos = g.start
            g.direction = 0
            g.scared_timer = 0
            g.speed_acc = 0.0
            g.in_house = bool(self.layout.house[g.start])
            if g.in_house:
                rank += 1
                g.release_step = self.steps + rank * self.ghost_release_interval

    def _collide(self) -> tuple[float, bool]:
        reward, caught = 0.0, False
        for g in self.ghosts:
            if g.pos != self.pacman:
                continue
            if g.scared:
                reward += self.rewards["eat_ghost"]
                self.score += SCORE_POINTS["eat_ghost"]
                self._send_home(g)
            else:
                caught = True
        return reward, caught

    def _send_home(self, g: Ghost):
        g.pos = g.start
        g.scared_timer = 0
        g.speed_acc = 0.0
        g.in_house = bool(self.layout.house[g.start])
        g.release_step = self.steps + self.ghost_release_interval

    def _move_ghost(self, g: Ghost):
        if self.steps < g.release_step:  # waiting in the house, or just eaten
            return
        g.speed_acc += self.scared_ghost_speed if g.scared else self.ghost_speed
        if g.speed_acc < 1.0:
            return
        g.speed_acc -= 1.0
        lay = self.layout

        if g.in_house:
            # Walk out of the house toward the nearest open tile.
            here = lay.exit_distance[g.pos]
            for a in range(4):
                nxt = lay.step(g.pos, a)
                if not lay.walls[nxt] and lay.exit_distance[nxt] < here:
                    g.pos, g.direction = nxt, a
                    break
            g.in_house = not lay.open[g.pos]
            return

        options = [a for a in lay.legal_actions(g.pos) if a != OPPOSITE[g.direction]]
        if not options:  # dead end: turning around is the only way out
            options = lay.legal_actions(g.pos)

        if self.ghost_policy == "chase" and self.np_random.random() < self.chase_prob:
            dists = [lay.distance(lay.step(g.pos, a), self.pacman) for a in options]
            target = max(dists) if g.scared else min(dists)
            options = [a for a, d in zip(options, dists) if d == target]

        a = options[self.np_random.integers(len(options))]
        g.pos, g.direction = lay.step(g.pos, a), a

    def _obs(self) -> np.ndarray:
        return observe(self, self.obs_shape)

    def _info(self) -> dict:
        return {
            "score": self.score,
            "lives": self.lives,
            "food_left": int(self.food.sum()),
            "won": self.won,
            "steps": self.steps,
            "layout": self.layout.name,
            "action_mask": self.action_masks(),
        }


def observe(env: PacmanEnv, shape: tuple[int, int]) -> np.ndarray:
    """The 6-channel grid for ``env``'s current state, padded with walls to
    ``shape``. Lets a network trained at one size play any maze that fits."""
    h, w = env.layout.shape
    if h > shape[0] or w > shape[1]:
        raise ValueError(f"layout {env.layout.name!r} {env.layout.shape} does not fit {shape}")
    obs = np.zeros((6, *shape), dtype=np.float32)
    obs[WALLS] = 1.0  # padding outside the maze counts as wall
    obs[WALLS, :h, :w] = ~env.layout.open
    obs[FOOD, :h, :w] = env.food
    obs[CAPSULES, :h, :w] = env.capsules
    obs[(PACMAN, *env.pacman)] = 1.0
    for g in env.ghosts:
        if not g.in_house:
            obs[(SCARED_GHOSTS if g.scared else GHOSTS, *g.pos)] = 1.0
    return obs


__all__ = [
    "observe","PacmanEnv", "ACTIONS", "CHANNEL_NAMES", "DEFAULT_REWARDS", "UNREACHABLE"]

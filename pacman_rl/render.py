"""Drawing for the Pac-Man environment.

Colors and shapes follow the web game. Frames are drawn with numpy, so
``rgb_array`` works without pygame; pygame is only needed for the window.
"""

from __future__ import annotations

import math

import numpy as np

TILE = 16
BLACK = (0, 0, 0)
WALL_BLUE = (25, 25, 166)  # #1919A6, the web game's wall color
DOOR_PINK = (255, 184, 222)
YELLOW = (255, 255, 0)
WHITE = (255, 255, 255)
SCARED_BLUE = (33, 33, 222)
GHOST_COLORS = ((255, 0, 0), (255, 184, 255), (0, 255, 255), (255, 184, 82))

_yy, _xx = np.mgrid[0:TILE, 0:TILE] + 0.5
_CX = _CY = TILE / 2


def _disk(cx, cy, r):
    return (_xx - cx) ** 2 + (_yy - cy) ** 2 <= r * r


_DOT = _disk(_CX, _CY, 2)
_CAPSULE = _disk(_CX, _CY, 5)


def _pacman_sprite(direction: int, mouth: float) -> np.ndarray:
    body = _disk(_CX, _CY, TILE / 2)
    facing = {0: -math.pi / 2, 1: math.pi / 2, 2: math.pi, 3: 0.0}[direction]
    angle = np.arctan2(_yy - _CY, _xx - _CX) - facing
    angle = (angle + math.pi) % (2 * math.pi) - math.pi
    return body & (np.abs(angle) > mouth)


def _ghost_sprite() -> np.ndarray:
    r = TILE / 2
    top = _disk(_CX, _CY - 2, r) & (_yy <= _CY - 2)
    skirt = (_yy > _CY - 2) & (np.abs(_xx - _CX) <= r)
    wave = _yy > TILE - 3 + 3 * np.sin(_xx * math.pi * 3 / TILE) ** 2
    return top | (skirt & ~wave)


_PACMAN = {(d, m): _pacman_sprite(d, m) for d in range(4) for m in (0.05, 0.4)}
_GHOST = _ghost_sprite()
_EYES = _disk(_CX - 3, _CY - 2, 3) | _disk(_CX + 3, _CY - 2, 3)
_PUPIL_OFFSETS = {0: (0, -1), 1: (0, 1), 2: (-1, 0), 3: (1, 0)}
_PUPILS = {
    d: _disk(_CX - 3 + dx, _CY - 2 + dy, 1.5) | _disk(_CX + 3 + dx, _CY - 2 + dy, 1.5)
    for d, (dx, dy) in _PUPIL_OFFSETS.items()
}


def draw_frame(env) -> np.ndarray:
    """Return an (H*16, W*16, 3) uint8 picture of the current game."""
    lay = env.layout
    h, w = lay.shape
    img = np.zeros((h * TILE, w * TILE, 3), dtype=np.uint8)

    def tile(r, c):
        return img[r * TILE : (r + 1) * TILE, c * TILE : (c + 1) * TILE]

    for r, c in np.argwhere(lay.walls):
        tile(r, c)[:] = WALL_BLUE
    for r, c in np.argwhere(lay.door):
        tile(r, c)[6:9, :] = DOOR_PINK
    for r, c in np.argwhere(env.food):
        tile(r, c)[_DOT] = YELLOW
    for r, c in np.argwhere(env.capsules):
        tile(r, c)[_CAPSULE] = YELLOW

    mouth = 0.4 if env.steps % 2 == 0 else 0.05
    tile(*env.pacman)[_PACMAN[(env.pacman_dir, mouth)]] = YELLOW

    for i, g in enumerate(env.ghosts):
        t = tile(*g.pos)
        if g.scared:
            flashing = g.scared_timer <= 10 and env.steps % 2 == 1
            t[_GHOST] = WHITE if flashing else SCARED_BLUE
            t[_PUPILS[1]] = SCARED_BLUE if flashing else WHITE
        else:
            t[_GHOST] = GHOST_COLORS[i % len(GHOST_COLORS)]
            t[_EYES] = WHITE
            t[_PUPILS[g.direction]] = BLACK
    return img


class Renderer:
    def __init__(self, human: bool, fps: int):
        self.human = human
        self.fps = fps
        self.window = None
        self.clock = None

    def draw(self, env):
        frame = draw_frame(env)
        if not self.human:
            return frame

        import pygame

        h, w = frame.shape[:2]
        scale = max(1, 560 // max(h, w))
        if self.window is None:
            pygame.init()
            pygame.display.init()
            self.window = pygame.display.set_mode((w * scale, h * scale))
            self.clock = pygame.time.Clock()
        pygame.event.pump()
        surface = pygame.surfarray.make_surface(frame.swapaxes(0, 1))
        if scale > 1:
            surface = pygame.transform.scale(surface, (w * scale, h * scale))
        if self.window.get_size() != surface.get_size():
            self.window = pygame.display.set_mode(surface.get_size())
        self.window.blit(surface, (0, 0))
        status = "WIN" if env.won else ("GAME OVER" if env.lives <= 0 else "")
        pygame.display.set_caption(
            f"Pac-Man RL  |  {env.layout.name}  score {env.score}  lives {env.lives}  {status}"
        )
        pygame.display.flip()
        self.clock.tick(self.fps)
        return None

    def close(self):
        if self.window is not None:
            import pygame

            pygame.display.quit()
            pygame.quit()
            self.window = None

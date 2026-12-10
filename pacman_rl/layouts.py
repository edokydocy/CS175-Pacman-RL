"""Maze layouts for the Pac-Man environment.

Layout characters:
    %   wall
    .   food pellet
    o   power capsule
    P   Pac-Man start
    G   ghost start outside the ghost house (active right away)
    H   ghost start inside the ghost house (released over time)
    =   ghost-house door (ghosts can leave through it; nobody can enter)
    ' ' empty floor

Rows must all be the same width. A path off one edge of the grid wraps to the
other edge, which is how the side tunnel in the classic maze works.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from functools import cached_property
from pathlib import Path

import numpy as np

# Up, down, left, right. Index order matches the environment's actions.
DELTAS = ((-1, 0), (1, 0), (0, -1), (0, 1))

UNREACHABLE = np.iinfo(np.int16).max


# The maze from the web game (github.com/Chenchips468/pacmangame, game.js).
# Food follows the web game's rule (every open tile except the ghost-house
# block). The four corner capsules are new: the web game has none.
CLASSIC = """
%%%%%%%%%%%%%%%%%%%%%%%%%%%%
%o...........%%...........o%
%.%%%%.%%%%%.%%.%%%%%.%%%%.%
%.%%%%.%%%%%.%%.%%%%%.%%%%.%
%.%%%%.%%%%%.%%.%%%%%.%%%%.%
%..........................%
%.%%%%.%%.%%%%%%%%.%%.%%%%.%
%.%%%%.%%.%%%%%%%%.%%.%%%%.%
%......%%....%%....%%......%
%%%%%%.%%%%%.%%.%%%%%.%%%%%%
%%%%%%.%%%%% %% %%%%%.%%%%%%
%%%%%%.%%..   G  ..%%.%%%%%%
%%%%%%.%%.%%%==%%%.%%.%%%%%%
%%%%%%.%%.%      %.%%.%%%%%%
..........% H H H%..........
%%%%%%.%%.%      %.%%.%%%%%%
%%%%%%.%%.%%%%%%%%.%%.%%%%%%
%%%%%%.%%..........%%.%%%%%%
%%%%%%.%%.%%%%%%%%.%%.%%%%%%
%%%%%%.%%.%%%%%%%%.%%.%%%%%%
%............%%............%
%.%%%%.%%%%%.%%.%%%%%.%%%%.%
%.%%%%.%%%%%.%%.%%%%%.%%%%.%
%...%%........P.......%%...%
%%%.%%.%%.%%%%%%%%.%%.%%.%%%
%%%.%%.%%.%%%%%%%%.%%.%%.%%%
%......%%....%%....%%......%
%.%%%%%%%%%%.%%.%%%%%%%%%%.%
%.%%%%%%%%%%.%%.%%%%%%%%%%.%
%o........................o%
%%%%%%%%%%%%%%%%%%%%%%%%%%%%
"""

SMALL = """
%%%%%%%
%P....%
%.%%%.%
%.....%
%.%%%.%
%....G%
%%%%%%%
"""

MEDIUM = """
%%%%%%%%%%%%%%%%%%%%
%o.......%%.......o%
%.%%%%%%.%%.%%%%%%.%
%.%......G.......%.%
%.%.%%%%%%%%%%%%.%.%
%........%%........%
%.%.%%%%%%%%%%%%.%.%
%.%.......G......%.%
%.%%%%%%.%%.%%%%%%.%
%........P.........%
%%%%%%%%%%%%%%%%%%%%
"""

# Held-out mazes: never used for training, only for testing generalization.
HELDOUT_A = """
%%%%%%%%%%%%%%%%%%%%
%o....%......%....o%
%.%%%.%.%%%%.%.%%%.%
%.%.....%..%.....%.%
%.%.%%%.%..%.%%%.%.%
%....G..........G..%
%.%%%.%%%..%%%.%%%.%
%.....%..P.....%...%
%.%%%.%.%%%%%%.%.%.%
%..................%
%%%%%%%%%%%%%%%%%%%%
"""

HELDOUT_B = """
%%%%%%%%%%%%%%%%%%%%%
%o........%........o%
%.%%%.%%%.%.%%%.%%%.%
%.%...............%.%
%.%.%%%.%%=%%.%%%.%.%
......%.%HHH%.%......
%.%.%%%.%%%%%.%%%.%.%
%.%.......P.......%.%
%.%%%.%%%.%.%%%.%%%.%
%...................%
%%%%%%%%%%%%%%%%%%%%%
"""

LAYOUT_TEXT = {
    "small": SMALL,
    "medium": MEDIUM,
    "classic": CLASSIC,
    "heldout_a": HELDOUT_A,
    "heldout_b": HELDOUT_B,
}

TRAIN_LAYOUTS = ("small", "medium", "classic")
HELDOUT_LAYOUTS = ("heldout_a", "heldout_b")


@dataclass(eq=False)
class Layout:
    name: str
    walls: np.ndarray  # bool (H, W)
    door: np.ndarray  # bool (H, W)
    house: np.ndarray  # bool (H, W): ghost-house interior
    food: np.ndarray  # bool (H, W)
    capsules: np.ndarray  # bool (H, W)
    pacman_start: tuple[int, int]
    ghost_starts: list[tuple[int, int]] = field(default_factory=list)

    @property
    def shape(self) -> tuple[int, int]:
        return self.walls.shape

    @cached_property
    def open(self) -> np.ndarray:
        """Tiles Pac-Man and released ghosts can stand on."""
        return ~self.walls & ~self.door & ~self.house

    def step(self, pos: tuple[int, int], action: int) -> tuple[int, int]:
        """The tile one move away, wrapping around the grid edges."""
        h, w = self.shape
        dr, dc = DELTAS[action]
        return ((pos[0] + dr) % h, (pos[1] + dc) % w)

    def legal_actions(self, pos: tuple[int, int]) -> list[int]:
        return [a for a in range(4) if self.open[self.step(pos, a)]]

    @cached_property
    def _index(self) -> np.ndarray:
        idx = np.full(self.shape, -1, dtype=np.int32)
        cells = np.argwhere(self.open)
        idx[cells[:, 0], cells[:, 1]] = np.arange(len(cells))
        return idx

    @cached_property
    def _distances(self) -> np.ndarray:
        """All-pairs maze distance (BFS) between open tiles."""
        cells = [tuple(c) for c in np.argwhere(self.open)]
        idx = self._index
        n = len(cells)
        dist = np.full((n, n), UNREACHABLE, dtype=np.int16)
        for i, src in enumerate(cells):
            row = dist[i]
            row[i] = 0
            queue = deque([src])
            while queue:
                cur = queue.popleft()
                d = row[idx[cur]] + 1
                for a in range(4):
                    nxt = self.step(cur, a)
                    j = idx[nxt]
                    if j >= 0 and row[j] == UNREACHABLE:
                        row[j] = d
                        queue.append(nxt)
        return dist

    def distance(self, a: tuple[int, int], b: tuple[int, int]) -> int:
        """Shortest-path length between two open tiles (moves, not pixels)."""
        i, j = self._index[a], self._index[b]
        if i < 0 or j < 0:
            return int(UNREACHABLE)
        return int(self._distances[i, j])

    def distances_from(self, pos: tuple[int, int]) -> np.ndarray:
        """Maze distance from ``pos`` to every open tile, in the order of
        ``grid[layout.open]`` (row-major), so ``d[food[layout.open]]`` gives
        the distances to every pellet."""
        return self._distances[self._index[pos]]

    @cached_property
    def exit_distance(self) -> np.ndarray:
        """Distance from each non-wall tile to the nearest open tile.

        Ghosts inside the house walk downhill on this map to get out.
        """
        dist = np.full(self.shape, UNREACHABLE, dtype=np.int32)
        queue = deque()
        for r, c in np.argwhere(self.open):
            dist[r, c] = 0
            queue.append((r, c))
        while queue:
            cur = queue.popleft()
            for a in range(4):
                nxt = self.step(cur, a)
                if not self.walls[nxt] and dist[nxt] == UNREACHABLE:
                    dist[nxt] = dist[cur] + 1
                    queue.append(nxt)
        return dist


def parse_layout(text: str, name: str = "custom") -> Layout:
    lines = [line for line in text.strip("\n").split("\n")]
    width = max(len(line) for line in lines)
    if any(len(line) != width for line in lines):
        raise ValueError(f"layout {name!r}: every row must be {width} characters wide")

    shape = (len(lines), width)
    walls = np.zeros(shape, dtype=bool)
    door = np.zeros(shape, dtype=bool)
    food = np.zeros(shape, dtype=bool)
    capsules = np.zeros(shape, dtype=bool)
    pacman_start = None
    ghost_starts: list[tuple[int, int]] = []
    house_seeds: list[tuple[int, int]] = []

    for r, line in enumerate(lines):
        for c, ch in enumerate(line):
            if ch == "%":
                walls[r, c] = True
            elif ch == "=":
                door[r, c] = True
            elif ch == ".":
                food[r, c] = True
            elif ch == "o":
                capsules[r, c] = True
            elif ch == "P":
                if pacman_start is not None:
                    raise ValueError(f"layout {name!r}: more than one P")
                pacman_start = (r, c)
            elif ch == "G":
                ghost_starts.append((r, c))
            elif ch == "H":
                ghost_starts.append((r, c))
                house_seeds.append((r, c))
            elif ch != " ":
                raise ValueError(f"layout {name!r}: unknown character {ch!r}")
    if pacman_start is None:
        raise ValueError(f"layout {name!r}: no P (Pac-Man start)")

    # The house is everything reachable from an H start without crossing a
    # wall or the door.
    house = np.zeros(shape, dtype=bool)
    queue = deque(house_seeds)
    for seed in house_seeds:
        house[seed] = True
    h, w = shape
    while queue:
        r, c = queue.popleft()
        for dr, dc in DELTAS:
            nxt = ((r + dr) % h, (c + dc) % w)
            if not walls[nxt] and not door[nxt] and not house[nxt]:
                house[nxt] = True
                queue.append(nxt)
    if house[pacman_start]:
        raise ValueError(f"layout {name!r}: the ghost house is not closed off by walls and a door")

    return Layout(name, walls, door, house, food, capsules, pacman_start, ghost_starts)


def get_layout(name_or_path: str) -> Layout:
    """Look up a built-in layout by name, or load one from a text file."""
    if name_or_path in LAYOUT_TEXT:
        return parse_layout(LAYOUT_TEXT[name_or_path], name_or_path)
    path = Path(name_or_path)
    if path.exists():
        return parse_layout(path.read_text(), path.stem)
    known = ", ".join(LAYOUT_TEXT)
    raise KeyError(f"unknown layout {name_or_path!r} (built-in: {known})")

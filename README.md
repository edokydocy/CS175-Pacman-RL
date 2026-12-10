# CS175 Pac-Man RL

Grid Pac-Man as a [Gymnasium](https://gymnasium.farama.org/) environment, for comparing
approximate Q-learning (hand-designed features) with a DQN, plus a DQN kickstarted
from the linear agent.

The game is a Python port of William's web game
([Chenchips468/pacmangame](https://github.com/Chenchips468/pacmangame)): same maze,
one-tile moves, side tunnel, ghosts released from the house one by one, and ghosts that
wander without turning around. New for the project: power capsules, scared ghosts that
can be eaten, an optional chasing ghost policy, and the proposal's rewards.

## Setup

See `requirements.txt`, then:

```bash
.venv/bin/python -m pytest tests            # check the environment
.venv/bin/python -m pacman_rl.play          # play with the arrow keys
.venv/bin/python -m pacman_rl.play --agent greedy --layout medium
```

## Using the environment

```python
import gymnasium as gym
import pacman_rl  # registers PacmanRL-v0

env = gym.make("PacmanRL-v0", layout="classic", ghost_policy="random")
obs, info = env.reset(seed=0)
obs, reward, terminated, truncated, info = env.step(env.action_space.sample())
info["action_mask"]  # which of up/down/left/right don't hit a wall
```

| | |
|---|---|
| Actions | 0 up, 1 down, 2 left, 3 right. Walking into a wall leaves Pac-Man in place. |
| Observation | `float32 (6, H, W)`: walls, food, capsules, Pac-Man, active ghosts, scared ghosts. Smaller mazes are padded with walls up to `obs_shape`. |
| Rewards | +10 food, +200 scared ghost, +500 clear the board, −1 per step, −500 caught (change with `rewards={...}`). |
| Episode end | Board cleared, out of lives (`lives=1` by default), or `max_steps`. |
| Ghosts | `ghost_policy="random"` (the web game) or `"chase"` (moves toward Pac-Man with probability `chase_prob`, away when scared). |

### Mazes

`pacman_rl/layouts.py` holds the mazes as text (`%` wall, `.` food, `o` capsule, `P` Pac-Man,
`G` ghost, `H` ghost in the house, `=` house door).

| Name | Size | Ghosts | Use |
|---|---|---|---|
| `small` | 7×7 | 1 | training |
| `medium` | 20×11 | 2 | training |
| `classic` | 28×31 | 4 | training (the web game's maze) |
| `heldout_a`, `heldout_b` | 20×11, 21×11 | 2, 3 | testing only |

To train one network on several mazes, pass a list, e.g.
`PacmanEnv(["small", "medium", "classic"], obs_shape=(31, 28))`. Each reset picks one at random,
or pick one with `env.reset(options={"layout": "heldout_a"})`.

### For the linear agent

Features can read the game state directly from `env.unwrapped`: `pacman`, `ghosts`
(each has `pos`, `scared`, `in_house`), `food`, `capsules`, `layout.distance(a, b)`
(maze distance), and `next_position(action)`. `pacman_rl/agents.py` has the random and
greedy baselines as examples.

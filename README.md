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

## Linear Q-learning agent

Q(s, a) = w · f(s, a) with the features in `pacman_rl/features.py`: bias, distance to the
nearest food, whether the move eats food (only when no ghost is next to it), ghosts within
1 and 2 moves, and closeness to a scared ghost.

```bash
# train (writes runs/linear_medium_random_s0/: weights.json, curve.csv, curve.png)
.venv/bin/python -m pacman_rl.linear_agent --layout medium --episodes 500 --seed 0

# evaluate with exploration off, on the training maze and unseen mazes
.venv/bin/python -m pacman_rl.evaluate --agent linear \
    --weights runs/linear_medium_random_s0/weights.json \
    --layout medium classic heldout_a heldout_b
```

`pacman_rl/evaluate.py` is the one evaluation for every agent (`--agent random | greedy | linear | dqn`):
100 games with fixed seeds, reporting win rate, mean ± std return, score and steps.

First results (trained on `medium` only, 500 games, seed 0; 100 test games per maze):

| Ghosts | Agent | medium | classic | heldout_a | heldout_b |
|---|---|---|---|---|---|
| random | Random | 0.00 | 0.00 | 0.00 | 0.00 |
| random | Greedy | 0.87 | 0.86 | 0.90 | 0.82 |
| random | Linear Q | 0.83 | 0.88 | 0.88 | 0.80 |
| chase | Greedy | 0.09 | 0.12 | 0.39 | 0.20 |
| chase | Linear Q (1000 games) | 0.09 | 0.05 | 0.32 | 0.09 |

Win rates. The linear agent learns within the first few dozen games and transfers to mazes it
never saw; it scores higher than greedy because it learns to chase scared ghosts.
Chasing ghosts are hard for both, which is where the DQN has room to do better.

## DQN

`pacman_rl/dqn.py`: a CNN (3 conv layers → 256 → 4 Q-values) on the 6-channel grid, padded
to 31×28 so one network can play every maze. Training uses a replay buffer (100k transitions,
bit-packed), a target network (synced every 2k steps), Double DQN targets, Huber loss, rewards
scaled by 0.01, ε decaying from 1 to 0.05 over the first 30% of steps, and action masking
(walls are never chosen or used as targets). `--dueling` switches to a dueling head.

```bash
# train (writes runs/dqn_medium_random_s0/: model.pt, curve.csv, eval.csv, curve.png)
.venv/bin/python -m pacman_rl.dqn --layout medium --steps 300000 --seed 0

.venv/bin/python -m pacman_rl.evaluate --agent dqn \
    --weights runs/dqn_medium_random_s0/model.pt --layout medium classic heldout_a heldout_b
```

Device: picks CUDA, then Apple's MPS, then CPU (`--device` to override). Training updates run
there; moves are picked by a CPU copy of the network, because one-state forward passes are faster
on CPU. On an Apple Silicon Mac 300k steps take about 20 minutes. `DQNTrainer.compute_loss` is
where the kickstarting loss will go.

To keep training a saved run (here up to 1M total steps):

```bash
.venv/bin/python -m pacman_rl.dqn --resume runs/dqn_medium_random_s0/model.pt --steps 1000000
```

First DQN results (trained on medium, random ghosts, seed 0; 100 test games per maze):

| Agent | Training | medium | classic | heldout_a | heldout_b |
|---|---|---|---|---|---|
| Linear Q | 500 games (~5 s) | 0.83 (1415) | 0.88 (3367) | 0.88 (1718) | 0.80 (1790) |
| DQN | 300k steps (~27 min) | 0.00 (658) | 0.00 (−307) | 0.00 (257) | 0.00 (280) |
| DQN | 1M steps (~1.5 h) | 0.21 (899) | 0.00 (−189) | 0.00 (13) | 0.00 (402) |

Win rate (mean return). At 300k steps the DQN clears about 87% of the pellets but never
finds the last few far-away ones (the linear agent's `closest_food` feature gives it that for
free). It first wins a game around 560k steps and reaches 21% at 1M, but it doesn't transfer
to mazes it never trained on. That slow start and poor transfer are what kickstarting from the
linear agent is meant to fix.

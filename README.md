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

## Trained models and results

The trained agents are in `models/`, so you can test them without retraining. Each was
trained on `medium` with random ghosts and seed 0. The `.pt` files hold only the network
weights and settings, not the optimizer state, so they can't resume training.

| File | Agent | Wins on `medium` (100 test games) |
|---|---|---:|
| `models/linear_q.json` | Linear Q-learning, 500 games | 83% |
| `models/dqn_300k.pt` | DQN, 300k steps | 0% |
| `models/dqn_1m.pt` | DQN, 1M steps | 21% |
| `models/dqn_kickstarted_300k.pt` | Kickstarted DQN, 300k steps | 17% |

```bash
.venv/bin/python -m pacman_rl.evaluate --agent dqn --weights models/dqn_1m.pt \
    --layout medium classic heldout_a heldout_b
```

`results/` has the data behind our report:

- `test_results.csv`: every agent on every maze (100 games each, seeds 10000–10099).
  It lists win rate, mean return, score, steps, share of pellets eaten and timeouts.
- `training/`: the training logs. `*_eval.csv` holds the 20-game checks every 10k steps,
  `*_episodes.csv` one row per training game, and `linear_q_curve.csv` the linear agent's
  500 games.
- `figures/`: the report's figures (mazes, learning curves, win rates).

The reward-shaping models (A–D) are not included. See
[Reproducing the comparison](#reproducing-the-comparison) to retrain them.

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

## Reward Shaping DQN

At 300k steps, the stock DQN ate about 87% of the pellets on `medium` but cleared the board
in 0 of 100 games. We tested whether changing the training rewards could help the same CNN
finish the maze. In the original game, eating one scared ghost pays as much as eating 20
pellets. The last pellet also pays the same +10 as the first, even when reaching it means
crossing a long stretch of empty cells.

We made each pellet worth more as the board emptied. If Pac-Man has already eaten `k` of
the 93 pellets on `medium`, the next pellet pays **20 + 80 × (k / 92)⁴**. That gives +20
for the first pellet, +25 halfway through, and +100 for the last, plus a separate bonus
for clearing the board. We kept the step cost (−1), capture penalty (−500), observations,
network and Double DQN updates unchanged.

### Comparing the rewards

A and B isolate the reward for eating a scared ghost. B, C and D hold that reward at +20
and vary the clear bonus. All four use the same increasing pellet reward.

| Run | Scared ghost | Clear bonus | Wins at 140k | Mean pellets left at 140k | Code and tests |
|---|---:|---:|---:|---:|---|
| A | 0 | +1,000 | 5% | 8.40 | [`dqn_reward_shaping_ghost_0`](pacman_rl/dqn_reward_shaping_ghost_0.py) · [test A](tests/test_dqn_reward_shaping_ghost_0.py) |
| B | +20 | +1,000 | **22%** | 7.14 | [`dqn_reward_shaping_ghost_20`](pacman_rl/dqn_reward_shaping_ghost_20.py) · [test B](tests/test_dqn_reward_shaping_ghost_20.py) |
| C | +20 | +2,000 | 10% | 9.27 | [`dqn_experiment_c`](pacman_rl/dqn_experiment_c.py) · [test C](tests/test_dqn_experiment_c.py) |
| D | +20 | +5,000 | 1% | 6.37 | [`dqn_experiment_d`](pacman_rl/dqn_experiment_d.py) · [test D](tests/test_dqn_experiment_d.py) |

In the 140k pilot, D left the fewest pellets on average but was caught in 72 of 100 games.
B cleared the board most often. We therefore used win rate as the main measure and kept
all four settings for the 300k comparison.

### Results at 300k steps

We trained each 300k run from scratch on `medium` with random ghosts and seed 0. As in the
stock 300k run, ε decayed from 1 to 0.05 over the first 90k steps. We evaluated the final
checkpoint with exploration off in the original game, using 100 games per maze (seeds
10000–10099). This keeps returns comparable across reward schemes. The 20-game checks
during training use different seeds.

| Run on `medium` | Training time | Wins | Mean return | Mean pellets left | Timeout | Caught |
|---|---:|---:|---:|---:|---:|---:|
| Stock DQN | ~27 min | 0% | 658 | — | — | — |
| A | 16 min 49 s | **69%** | 1,101.90 | 6.03 | 4% | 27% |
| B | 15 min 24 s | 66% | 1,109.40 | 4.55 | 1% | 33% |
| C | 16 min 57 s | 43% | 756.31 | 10.40 | 14% | 43% |
| D | 17 min 02 s | 44% | 815.58 | 4.99 | 11% | 45% |

The stock row uses the results reported above. Dashes mark metrics that were not reported.

**Hardware and timing.** The stock DQN ran on an Apple silicon Mac. A–D shared one
NVIDIA GeForce RTX 3080 Ti Laptop GPU, with up to four runs training concurrently.
Each A–D time includes the periodic 20-game evaluations and excludes the separate
100-game tests. Hardware and GPU sharing affect elapsed time, so these timings cannot
establish a speedup from reward shaping. We compare win rates at the same 300k-step budget.

The two +1,000 variants won the most games. At a fixed +20 per ghost, increasing the
clear bonus from +1,000 to +2,000 or +5,000 coincided with more captures and timeouts.
B and D ate almost the same number of pellets per game (88.45 and 88.01), yet B finished
22 more boards. A won three more games than B. With just one training seed per setting,
that small gap is weak evidence for choosing between 0 and +20 per ghost.

**Transfer to unseen mazes.** Across the four variants, none of the 1,200 games on
`classic`, `heldout_a` and `heldout_b` ended in a win. Reward shaping helped the agents
finish the training maze, but we saw no improvement in win rate on unseen layouts.

### Reproducing the comparison

```bash
python -m pacman_rl.reward_study train 300k
python -m pacman_rl.reward_study evaluate 300k
```

Append `--variants ghost20_clear1000` to both commands to run B alone. Each variant has
its own directory under `runs/reward_study/`. The shared reward logic is in
[`dqn_reward_shaping.py`](pacman_rl/dqn_reward_shaping.py). The
[study runner](pacman_rl/reward_study.py) handles training and evaluation for all four
variants. Its [tests](tests/test_reward_study.py) check the settings, checkpoint handling
and agreement with the stock evaluation.

## Kickstarted DQN (our method)

The DQN trains with an extra loss, `L = L_TD + λ(t) · L_kick`. `L_kick` is the cross-entropy
between the frozen linear agent's chosen move and the DQN's softmax over legal moves
(Q / 0.1). The weight λ starts at 1 and fades linearly to 0 over the first 25% of training;
after that it's plain DQN.

```bash
.venv/bin/python -m pacman_rl.dqn --layout medium --steps 300000 --seed 0 \
    --teacher runs/linear_medium_random_s0/weights.json
```

Options for ablations: `--no-fade` (constant λ, pure imitation), `--kick-lambda`,
`--kick-fraction` (how long the teacher lasts), and any linear `weights.json` as the teacher
(weak vs. strong teacher).

First result (medium, random ghosts, seed 0; test win rate over 20 games during training):

| Step | 40k | 60k | 70k | 80k | 140k | 240k | 300k |
|---|---|---|---|---|---|---|---|
| λ | 0.47 | 0.20 | 0.07 | 0 | 0 | 0 | 0 |
| Kickstarted DQN | 0.30 | **0.70** | 0.60 | 0.00 | 0.05 | 0.20 | 0.25 |
| Plain DQN | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |

The teacher gets the DQN winning within 40k steps (the plain DQN's first win came around 560k).
But when λ reaches 0 the win rate collapses to 0, then recovers slowly. After 300k steps, on 100
test games, it wins 17% on medium (plain DQN at 300k: 0%; at 1M: 21%) and still 0% on the
held-out mazes. Next: a slower fade and a constant-λ run to see whether the collapse can be avoided.

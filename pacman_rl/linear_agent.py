"""Approximate (linear) Q-learning: Q(s, a) = w . f(s, a).

Train:
    python -m pacman_rl.linear_agent --layout medium --episodes 500 --seed 0

This writes runs/linear_<layout>_s<seed>/ with weights.json, curve.csv and
curve.png. Evaluate the saved weights with pacman_rl.evaluate.
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np

from . import features
from .env import PacmanEnv


class LinearQAgent:
    def __init__(
        self,
        alpha: float = 0.05,
        gamma: float = 0.95,
        epsilon: float = 0.05,
        weights: np.ndarray | None = None,
        seed: int | None = None,
    ):
        self.alpha = alpha
        self.gamma = gamma
        self.epsilon = epsilon
        self.w = np.zeros(features.NUM_FEATURES) if weights is None else np.asarray(weights, float)
        self.rng = np.random.default_rng(seed)

    # Q-values ---------------------------------------------------------------

    def q_values(self, env: PacmanEnv) -> np.ndarray:
        """Q(s, a) for all 4 actions; moves into walls get -inf."""
        q = features.extract_all(env) @ self.w
        q[~env.action_masks()] = -np.inf
        return q

    def greedy_action(self, env: PacmanEnv) -> int:
        q = self.q_values(env)
        best = np.flatnonzero(q == q.max())
        return int(self.rng.choice(best))

    def act(self, env: PacmanEnv) -> int:
        """Epsilon-greedy over legal moves (set epsilon=0 to evaluate)."""
        if self.rng.random() < self.epsilon:
            return int(self.rng.choice(np.flatnonzero(env.action_masks())))
        return self.greedy_action(env)

    # Learning ---------------------------------------------------------------

    def update(self, f_sa: np.ndarray, reward: float, next_max_q: float) -> float:
        """One TD update; returns the TD error."""
        delta = reward + self.gamma * next_max_q - f_sa @ self.w
        self.w += self.alpha * delta * f_sa
        return float(delta)

    def run_episode(self, env: PacmanEnv, learn: bool = True, seed: int | None = None) -> dict:
        env.reset(seed=seed)
        total, done, info = 0.0, False, {}
        while not done:
            a = self.act(env)
            f_sa = features.extract(env, a)
            _, r, terminated, truncated, info = env.step(a)
            total += r
            done = terminated or truncated
            if learn:
                next_max = 0.0 if terminated else float(self.q_values(env).max())
                self.update(f_sa, r, next_max)
        return {"return": total, "score": info["score"], "won": info["won"], "steps": info["steps"]}

    # Saving -----------------------------------------------------------------

    def save(self, path: str | Path, **extra):
        data = {"features": list(features.FEATURE_NAMES), "weights": self.w.tolist(), **extra}
        Path(path).write_text(json.dumps(data, indent=2))

    @classmethod
    def load(cls, path: str | Path, epsilon: float = 0.0, seed: int | None = None) -> "LinearQAgent":
        data = json.loads(Path(path).read_text())
        if data["features"] != list(features.FEATURE_NAMES):
            raise ValueError(f"{path} was trained with different features: {data['features']}")
        return cls(weights=data["weights"], epsilon=epsilon, seed=seed)


def train(
    layouts: list[str],
    episodes: int,
    seed: int,
    out: Path,
    alpha: float,
    gamma: float,
    epsilon: float,
    ghost_policy: str,
):
    out.mkdir(parents=True, exist_ok=True)
    env = PacmanEnv(layouts, ghost_policy=ghost_policy)
    env.reset(seed=seed)  # seeds the env's RNG; later resets continue from it
    agent = LinearQAgent(alpha=alpha, gamma=gamma, epsilon=epsilon, seed=seed)

    rows, start = [], time.time()
    for ep in range(1, episodes + 1):
        stats = agent.run_episode(env)
        rows.append({"episode": ep, "layout": env.layout.name, **stats})
        if ep % max(1, episodes // 10) == 0 or ep == episodes:
            recent = rows[-max(1, episodes // 10) :]
            print(
                f"ep {ep:5d}  return {np.mean([r['return'] for r in recent]):8.1f}  "
                f"win {np.mean([r['won'] for r in recent]):.2f}  "
                f"({time.time() - start:.0f}s)  w = {np.round(agent.w, 1).tolist()}"
            )

    agent.save(
        out / "weights.json",
        layouts=layouts,
        episodes=episodes,
        seed=seed,
        alpha=alpha,
        gamma=gamma,
        epsilon=epsilon,
        ghost_policy=ghost_policy,
    )
    with open(out / "curve.csv", "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    plot_curve(rows, out / "curve.png", title=f"Linear Q-learning on {', '.join(layouts)} (seed {seed})")
    print(f"saved {out}/weights.json, curve.csv, curve.png")
    return agent


def plot_curve(rows: list[dict], path: Path, title: str, window: int = 50):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    returns = np.array([r["return"] for r in rows])
    wins = np.array([r["won"] for r in rows], dtype=float)
    k = min(window, len(rows))

    def smooth(x):  # trailing mean; the first k-1 points average what exists so far
        c = np.cumsum(np.insert(x, 0, 0.0))
        n = np.minimum(np.arange(1, len(x) + 1), k)
        return (c[1:] - c[np.arange(1, len(x) + 1) - n]) / n

    x = np.arange(1, len(rows) + 1)

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(7, 5), sharex=True)
    ax1.plot(np.arange(1, len(rows) + 1), returns, alpha=0.2, color="tab:blue")
    ax1.plot(x, smooth(returns), color="tab:blue")
    ax1.set_ylabel("return")
    ax1.set_title(title)
    ax2.plot(x, smooth(wins), color="tab:green")
    ax2.set_ylabel(f"win rate ({k}-ep avg)")
    ax2.set_ylim(-0.02, 1.02)
    ax2.set_xlabel("episode")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--layout", nargs="+", default=["medium"], help="one or more layouts to train on")
    p.add_argument("--episodes", type=int, default=500)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--alpha", type=float, default=0.05)
    p.add_argument("--gamma", type=float, default=0.95)
    p.add_argument("--epsilon", type=float, default=0.05)
    p.add_argument("--ghosts", choices=["random", "chase"], default="random")
    p.add_argument("--out", type=Path, default=None)
    args = p.parse_args()
    out = args.out or Path("runs") / f"linear_{'+'.join(args.layout)}_{args.ghosts}_s{args.seed}"
    train(args.layout, args.episodes, args.seed, out, args.alpha, args.gamma, args.epsilon, args.ghosts)


if __name__ == "__main__":
    main()

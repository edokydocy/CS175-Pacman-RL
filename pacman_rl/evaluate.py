"""Evaluate an agent with learning and exploration turned off.

    python -m pacman_rl.evaluate --agent greedy --layout medium heldout_a
    python -m pacman_rl.evaluate --agent linear --weights runs/linear_medium_random_s0/weights.json \
        --layout medium heldout_a heldout_b --episodes 100

Every agent (baselines, linear, DQN later) goes through ``evaluate()`` with
the same seeds, so the numbers are directly comparable.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .env import PacmanEnv


def evaluate(agent, layout: str, episodes: int = 100, seed: int = 10_000, ghost_policy: str = "random", **env_kwargs) -> dict:
    """Play ``episodes`` games; game i uses seed ``seed + i``."""
    env = PacmanEnv(layout, ghost_policy=ghost_policy, **env_kwargs)
    returns, scores, wins, steps = [], [], [], []
    for i in range(episodes):
        env.reset(seed=seed + i)
        total, done = 0.0, False
        while not done:
            _, r, terminated, truncated, info = env.step(agent.act(env))
            total += r
            done = terminated or truncated
        returns.append(total)
        scores.append(info["score"])
        wins.append(info["won"])
        steps.append(info["steps"])
    return {
        "layout": layout,
        "ghosts": ghost_policy,
        "episodes": episodes,
        "win_rate": float(np.mean(wins)),
        "return_mean": float(np.mean(returns)),
        "return_std": float(np.std(returns)),
        "score_mean": float(np.mean(scores)),
        "steps_mean": float(np.mean(steps)),
    }


def make_agent(name: str, weights: str | None, seed: int):
    if name == "random":
        from .agents import RandomAgent

        return RandomAgent(seed=seed)
    if name == "greedy":
        from .agents import GreedyAgent

        return GreedyAgent(seed=seed)
    if name == "linear":
        from .linear_agent import LinearQAgent

        if not weights:
            raise SystemExit("--agent linear needs --weights path/to/weights.json")
        return LinearQAgent.load(weights, epsilon=0.0, seed=seed)
    if name == "dqn":
        from .dqn import DQNAgent

        if not weights:
            raise SystemExit("--agent dqn needs --weights path/to/model.pt")
        return DQNAgent.load(weights, epsilon=0.0, seed=seed)
    raise SystemExit(f"unknown agent {name!r}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--agent", choices=["random", "greedy", "linear", "dqn"], required=True)
    p.add_argument("--weights", help="weights file for learned agents")
    p.add_argument("--layout", nargs="+", default=["medium"])
    p.add_argument("--episodes", type=int, default=100)
    p.add_argument("--seed", type=int, default=10_000, help="first game seed (keep the same across agents)")
    p.add_argument("--ghosts", choices=["random", "chase"], default="random")
    p.add_argument("--json", type=Path, help="also save the results here")
    args = p.parse_args()

    results = []
    print(f"{'layout':<11} {'win rate':>8} {'return':>17} {'score':>8} {'steps':>7}")
    for layout in args.layout:
        agent = make_agent(args.agent, args.weights, args.seed)
        res = evaluate(agent, layout, args.episodes, args.seed, args.ghosts)
        res["agent"] = args.agent
        results.append(res)
        print(
            f"{layout:<11} {res['win_rate']:>8.2f} {res['return_mean']:>9.1f} ± {res['return_std']:<6.1f}"
            f"{res['score_mean']:>8.0f} {res['steps_mean']:>7.0f}"
        )
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()

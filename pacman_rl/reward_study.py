"""Run the four reward variants at the same budgets as the stock DQN.

    python -m pacman_rl.reward_study train 300k --device cuda:0
    python -m pacman_rl.reward_study train 1M --device cuda:0
    python -m pacman_rl.reward_study evaluate 300k
    python -m pacman_rl.reward_study evaluate 1M

Supply --variants to select a subset. The 1M stage resumes the matching 300k
checkpoint in a separate directory, following the stock --resume protocol.
"""

import argparse
import json
import shutil
from dataclasses import asdict
from pathlib import Path
from statistics import mean

import torch

from .dqn_experiment_c import DQNConfig as ExperimentC
from .dqn_experiment_d import DQNConfig as ExperimentD
from .dqn_reward_shaping import DQNTrainer
from .dqn_reward_shaping_ghost_0 import DQNConfig as Ghost0
from .dqn_reward_shaping_ghost_20 import DQNConfig as Ghost20
from .env import PacmanEnv
from .evaluate import make_agent

VARIANTS = {
    "ghost20_clear1000": Ghost20,
    "ghost0_clear1000": Ghost0,
    "ghost20_clear2000": ExperimentC,
    "ghost20_clear5000": ExperimentD,
}
BUDGETS = {"300k": 300_000, "1M": 1_000_000}
LAYOUTS = ("medium", "classic", "heldout_a", "heldout_b")


def config(variant, budget, device):
    return VARIANTS[variant](
        steps=BUDGETS[budget], device=device, eps_fraction=0.3,
        eps_decay_steps=90_000 if budget == "1M" else None,
    )


def check_model(path, variant, budget):
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    expected = asdict(config(variant, budget, ckpt["config"]["device"]))
    # Checkpoints saved before kickstarting was added lack its settings; they trained with the defaults.
    kick_defaults = {k: v for k, v in expected.items() if k == "teacher" or k.startswith("kick_")}
    saved = {**kick_defaults, **ckpt["config"]}
    if ckpt["step"] != expected["steps"] or saved != expected:
        raise ValueError(f"{path} is not the completed {variant} {budget} checkpoint")
    if "optimizer" not in ckpt or "target" not in ckpt:
        raise ValueError(f"{path} lacks optimizer or target state")


def train(root, variant, budget, device):
    out = root / variant / budget
    source = root / variant / "300k"
    if budget == "1M":
        check_model(source / "model.pt", variant, "300k")
    out.mkdir(parents=True, exist_ok=False)
    trainer = DQNTrainer(config(variant, budget, device))
    start = 0
    if budget == "1M":
        start = trainer.load_checkpoint(source / "model.pt")
        for name in ("curve.csv", "eval.csv"):
            if (source / name).exists():  # curve.csv appears after the first full episode
                shutil.copyfile(source / name, out / name)
    trainer.run(out, start_step=start)


def play_games(agent, layout, episodes=100, seed=10_000):
    """Evaluate in the original environment, with the same seeds as evaluate.py."""
    env = PacmanEnv(layout, ghost_policy="random")
    games = []
    for i in range(episodes):
        _, initial = env.reset(seed=seed + i)
        total = 0.0
        while True:
            _, reward, terminated, truncated, info = env.step(agent.act(env))
            total += reward
            if terminated or truncated:
                break
        games.append(dict(
            seed=seed + i, won=info["won"], caught=terminated and not info["won"],
            timeout=truncated, food_left=info["food_left"],
            food_eaten=initial["food_left"] - info["food_left"], steps=info["steps"],
            episode_return=total, score=info["score"],
        ))
    env.close()
    return {"layout": layout, "ghosts": "random", "games": games,
            "mean": {key: mean(g[key] for g in games) for key in games[0] if key != "seed"}}


def evaluate(out, variant, budget):
    path = out / "model.pt"
    check_model(path, variant, budget)
    for layout in LAYOUTS:
        result = play_games(make_agent("dqn", path, seed=10_000), layout)
        result.update(checkpoint_step=BUDGETS[budget], variant=variant)
        (out / f"{layout}_eval100.json").write_text(json.dumps(result, indent=2))
        print(variant, budget, layout, result["mean"], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("train", "evaluate"))
    parser.add_argument("budget", choices=BUDGETS)
    parser.add_argument("--variants", nargs="+", choices=VARIANTS, default=list(VARIANTS))
    parser.add_argument("--root", type=Path, default=Path("runs/reward_study"))
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()
    torch.set_num_threads(1)
    for variant in args.variants:
        if args.action == "train":
            train(args.root, variant, args.budget, args.device)
        else:
            evaluate(args.root / variant / args.budget, variant, args.budget)


if __name__ == "__main__":
    main()

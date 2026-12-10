"""Play the environment with the arrow keys, or watch a baseline agent.

    python -m pacman_rl.play                          # you play the classic maze
    python -m pacman_rl.play --agent greedy --layout medium
    python -m pacman_rl.play --agent random --episodes 3 --ghosts chase
"""

from __future__ import annotations

import argparse

from .agents import GreedyAgent, RandomAgent
from .env import PacmanEnv
from .layouts import LAYOUT_TEXT

KEYS = {"up": 0, "down": 1, "left": 2, "right": 3}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--layout", default="classic", help=f"one of {', '.join(LAYOUT_TEXT)}, or a layout file")
    p.add_argument("--agent", choices=["human", "random", "greedy"], default="human")
    p.add_argument("--ghosts", choices=["random", "chase"], default="random")
    p.add_argument("--lives", type=int, default=3)
    p.add_argument("--episodes", type=int, default=1)
    p.add_argument("--fps", type=int, default=8)
    p.add_argument("--seed", type=int, default=None)
    args = p.parse_args()

    import pygame

    env = PacmanEnv(args.layout, ghost_policy=args.ghosts, lives=args.lives, render_mode="human")
    env.metadata = {**env.metadata, "render_fps": args.fps}
    agent = {"random": RandomAgent, "greedy": GreedyAgent}.get(args.agent, lambda seed: None)(seed=args.seed)

    for ep in range(args.episodes):
        env.reset(seed=None if args.seed is None else args.seed + ep)
        env.render()
        wanted = env.pacman_dir
        done = False
        while not done:
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    env.close()
                    return
                if event.type == pygame.KEYDOWN:
                    name = pygame.key.name(event.key)
                    if name in KEYS:
                        wanted = KEYS[name]
            if agent is None:
                # Like the web game: keep going straight until the turn you
                # asked for opens up.
                mask = env.action_masks()
                action = wanted if mask[wanted] else env.pacman_dir
            else:
                action = agent.act(env)
            _, _, terminated, truncated, info = env.step(action)
            done = terminated or truncated
        print(f"episode {ep + 1}: score {info['score']}  won {info['won']}  steps {info['steps']}")
        pygame.time.wait(1200)
    env.close()


if __name__ == "__main__":
    main()

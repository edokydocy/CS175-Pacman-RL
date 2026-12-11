from dataclasses import asdict

import numpy as np
import torch

from pacman_rl import PacmanEnv, parse_layout
from pacman_rl.dqn_reward_shaping import DQNTrainer, ShapingEnv
from pacman_rl.dqn_reward_shaping_ghost_0 import DQNConfig as GhostZero
from pacman_rl.dqn_reward_shaping_ghost_20 import DQNConfig
from pacman_rl.evaluate import make_agent


def test_only_ghost_reward_differs():
    zero, twenty = asdict(GhostZero()), asdict(DQNConfig())
    assert zero.pop("ghost_reward") == 0 and twenty.pop("ghost_reward") == 20
    assert zero == twenty
    assert twenty["steps"] == 140_000 and twenty["steps"] * twenty["eps_fraction"] == 90_000


def test_ghost_twenty_keeps_score_and_food_schedule_independent():
    env = ShapingEnv(DQNConfig())
    env.reset(seed=0, options={"layout": parse_layout("%%%%%%%\n%Po..G%\n%%%%%%%")})
    env.ghosts[0].pos = (1, 2)
    env.ghost_speed = 0
    _, reward, done, _, info = env.step(3)
    assert reward == 19 and not done
    assert info["score"] == 250
    assert [env.step(3)[1] for _ in range(2)] == [19, 1099]


def test_reward_checkpoint_uses_stock_evaluation(tmp_path):
    cfg = DQNConfig(layouts=["small"], steps=40, learning_starts=8, batch_size=4,
                    buffer_size=32, eval_episodes=1, device="cpu")
    trained = DQNTrainer(cfg).run(tmp_path)
    path = tmp_path / "model.pt"
    assert torch.load(path, weights_only=True)["config"]["ghost_reward"] == 20
    loaded = make_agent("dqn", path, seed=0)
    env = PacmanEnv("medium")
    env.reset(seed=0)
    np.testing.assert_allclose(loaded.q_values(env), trained.q_values(env))

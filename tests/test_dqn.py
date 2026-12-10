import numpy as np
import torch

from pacman_rl import PacmanEnv, parse_layout
from pacman_rl.dqn import DQNAgent, DQNConfig, DQNTrainer, QNetwork, ReplayBuffer
from pacman_rl.env import observe


def test_network_output_shape():
    for dueling in (False, True):
        net = QNetwork((31, 28), dueling=dueling)
        assert net(torch.zeros(5, 6, 31, 28)).shape == (5, 4)


def test_replay_buffer_round_trip():
    env = PacmanEnv("medium", obs_shape=(31, 28))
    obs, _ = env.reset(seed=0)
    buf = ReplayBuffer(10, (31, 28), seed=0)
    next_obs, r, te, *_ = env.step(3)
    buf.add(obs, 3, r, next_obs, te, env.action_masks())
    o, a, rew, no, d, m = buf.sample(4, "cpu")
    assert torch.equal(o[0], torch.as_tensor(obs)) and torch.equal(no[0], torch.as_tensor(next_obs))
    assert a[0] == 3 and rew[0] == r and m[0].tolist() == env.action_masks().tolist()


def test_observe_pads_any_maze():
    env = PacmanEnv("heldout_b")
    env.reset(seed=0)
    obs = observe(env, (31, 28))
    assert obs.shape == (6, 31, 28) and obs[0, 11:, :].all()


def test_agent_never_picks_walls():
    env = PacmanEnv(parse_layout("%%%%\n%P.%\n%%%%"))
    env.reset(seed=0)
    agent = DQNAgent(QNetwork((31, 28)), (31, 28))
    assert all(agent.act(env) == 3 for _ in range(10))


def test_short_training_run_saves_and_loads(tmp_path):
    cfg = DQNConfig(layouts=["small"], steps=600, learning_starts=100, eval_every=300, eval_episodes=2,
                    buffer_size=1000, device="cpu")
    DQNTrainer(cfg).run(tmp_path)
    for name in ("model.pt", "curve.csv", "eval.csv"):
        assert (tmp_path / name).exists()
    agent = DQNAgent.load(tmp_path / "model.pt")
    env = PacmanEnv("classic")
    env.reset(seed=0)
    assert 0 <= agent.act(env) < 4  # a network trained on one maze can play another

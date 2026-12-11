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
    o, a, rew, no, d, m, cur_m, ta = buf.sample(4, "cpu")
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


def test_kick_weight_fades():
    cfg = DQNConfig(layouts=["small"], steps=1000, kick_fraction=0.5, device="cpu",
                    teacher=None)
    assert DQNTrainer(cfg).kick_weight(0) == 0.0  # no teacher, no kick


def test_kickstart_pulls_student_toward_teacher(tmp_path):
    from pacman_rl.linear_agent import train

    train(["small"], episodes=40, seed=0, out=tmp_path / "teacher", alpha=0.05, gamma=0.95,
          epsilon=0.05, ghost_policy="random")
    cfg = DQNConfig(layouts=["small"], steps=3000, learning_starts=200, eval_every=3000, eval_episodes=2,
                    buffer_size=5000, device="cpu", teacher=str(tmp_path / "teacher" / "weights.json"),
                    kick_fade=False, eps_fraction=0.5)
    trainer = DQNTrainer(cfg)
    assert trainer.kick_weight(0) == 1.0 and trainer.kick_weight(2999) == 1.0
    trainer.run(tmp_path / "student")
    # After training mostly on imitation, the student agrees with the teacher on most states.
    env = PacmanEnv("small")
    agree = total = 0
    for seed in range(5):
        env.reset(seed=seed)
        for _ in range(15):
            a_t = trainer.teacher.greedy_action(env)
            a_s = trainer.agent.act(env)
            agree += a_s == a_t
            total += 1
            _, _, te, tr, _ = env.step(a_t)
            if te or tr:
                break
    assert agree / total > 0.7

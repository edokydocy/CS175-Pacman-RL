import numpy as np

from pacman_rl import PacmanEnv, parse_layout
from pacman_rl import features
from pacman_rl.evaluate import evaluate
from pacman_rl.linear_agent import LinearQAgent, train


def test_features_shape_and_meaning():
    env = PacmanEnv(parse_layout("%%%%%%%\n%P.  G%\n%%%%%%%"))
    env.reset(seed=0)
    f = features.extract_all(env) * features.SCALE
    assert f.shape == (4, features.NUM_FEATURES)
    right = dict(zip(features.FEATURE_NAMES, f[3]))
    assert right["bias"] == 1 and right["eats_food"] == 1
    assert right["ghosts_1_step"] == 0 and right["ghosts_2_steps"] == 0
    left = dict(zip(features.FEATURE_NAMES, f[2]))  # wall: stays put, food is 1 away
    assert left["eats_food"] == 0 and left["closest_food"] > 0


def test_ghost_feature_suppresses_food():
    env = PacmanEnv(parse_layout("%%%%%%\n%P.G %\n%%%%%%"))
    env.reset(seed=0)
    f = dict(zip(features.FEATURE_NAMES, features.extract(env, 3) * features.SCALE))
    assert f["ghosts_1_step"] == 1 and f["eats_food"] == 0


def test_q_values_mask_walls():
    env = PacmanEnv(parse_layout("%%%%\n%P.%\n%%%%"))
    env.reset(seed=0)
    q = LinearQAgent().q_values(env)
    assert np.isinf(q[:3]).all() and np.isfinite(q[3])


def test_training_beats_random_and_round_trips(tmp_path):
    agent = train(["small"], episodes=60, seed=0, out=tmp_path, alpha=0.05, gamma=0.95, epsilon=0.05, ghost_policy="random")
    assert (tmp_path / "weights.json").exists() and (tmp_path / "curve.png").exists()
    loaded = LinearQAgent.load(tmp_path / "weights.json")
    assert np.allclose(loaded.w, agent.w)
    res = evaluate(loaded, "small", episodes=20)
    assert res["win_rate"] >= 0.8

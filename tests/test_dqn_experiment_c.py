from dataclasses import asdict

from pacman_rl import parse_layout
from pacman_rl.dqn_experiment_c import DQNConfig
from pacman_rl.dqn_reward_shaping import ShapingEnv
from pacman_rl.dqn_reward_shaping_ghost_20 import DQNConfig as Ghost20Config


def test_experiment_c_only_changes_clear_bonus():
    cfg = DQNConfig()
    assert asdict(cfg) == {**asdict(Ghost20Config()), "clear_board": 2000.0}
    env = ShapingEnv(cfg)
    env.reset(seed=0, options={"layout": parse_layout("%%%%%%\n%P...%\n%%%%%%")})
    assert [env.step(3)[1] for _ in range(2)] == [19, 24]
    _, reward, terminated, truncated, info = env.step(3)
    assert terminated and info["won"] and not truncated
    assert reward == 2000 + 100 - 1 and info["score"] == 30

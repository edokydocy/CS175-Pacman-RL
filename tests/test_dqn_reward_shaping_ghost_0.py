import pytest

from pacman_rl import parse_layout
from pacman_rl.dqn_reward_shaping import ShapingEnv
from pacman_rl.dqn_reward_shaping_ghost_0 import DQNConfig


def test_food_curve_counts_only_pellets_and_resets_per_board():
    env = ShapingEnv(DQNConfig())
    board = parse_layout("%%%%%%%%\n%P.o ..%\n%%%%%%%%")
    env.reset(seed=0, options={"layout": board})
    # Pellet rewards of 20, 25 and 100, with step cost and a final 1000 bonus.
    assert [env.step(3)[1] for _ in range(5)] == pytest.approx([19, -1, -1, 24, 1099])
    assert env.won and env.score == 80
    env.reset(options={"layout": parse_layout("%%%%%\n%P..%\n%%%%%")})
    assert env.step(3)[1] == 19
    assert env.step(3)[1] == 1099


def test_ghost_zero_preserves_arcade_points():
    env = ShapingEnv(DQNConfig())
    env.reset(seed=0, options={"layout": parse_layout("%%%%%%\n%Po.G%\n%%%%%%")})
    env.ghosts[0].pos = (1, 2)
    _, reward, done, _, info = env.step(3)
    assert reward == -1 and not done
    assert info["score"] == 250

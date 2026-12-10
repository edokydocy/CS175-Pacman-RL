import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env

from pacman_rl import PacmanEnv, get_layout, parse_layout
from pacman_rl.agents import GreedyAgent
from pacman_rl.env import FOOD, GHOSTS, PACMAN, SCARED_GHOSTS, WALLS
from pacman_rl.layouts import LAYOUT_TEXT, UNREACHABLE


@pytest.mark.parametrize("name", list(LAYOUT_TEXT))
def test_layout_is_connected(name):
    lay = get_layout(name)
    start = lay.pacman_start
    for r, c in np.argwhere(lay.open):
        assert lay.distance(start, (r, c)) < UNREACHABLE, f"{name}: tile {(r, c)} unreachable"
    # Every ghost in the house has a way out.
    for g in lay.ghost_starts:
        assert lay.exit_distance[g] < UNREACHABLE


def test_gymnasium_api():
    check_env(PacmanEnv("classic"))


def test_observation_padding_fits_all_mazes():
    env = PacmanEnv(["small", "classic"])
    assert env.observation_space.shape == (6, 31, 28)
    obs, _ = env.reset(seed=0, options={"layout": "small"})
    assert obs.shape == (6, 31, 28)
    assert obs[WALLS, 20:, :].all()  # padding is wall
    assert obs[PACMAN].sum() == 1


def test_wall_move_stays_put():
    env = PacmanEnv(parse_layout("%%%%\n%P.%\n%%%%"))
    env.reset(seed=0)
    assert list(env.action_masks()) == [False, False, False, True]
    _, reward, *_ = env.step(0)  # up is a wall
    assert env.pacman == (1, 1)
    assert reward == -1


def test_eating_food_and_clearing_board():
    env = PacmanEnv(parse_layout("%%%%%\n%P..%\n%%%%%"))
    env.reset(seed=0)
    _, r1, term1, *_ = env.step(3)
    _, r2, term2, _, info = env.step(3)
    assert r1 == 10 - 1 and not term1
    assert r2 == 10 - 1 + 500 and term2 and info["won"]


def test_caught_by_ghost():
    env = PacmanEnv(parse_layout("%%%%%\n%P.G%\n%%%%%"), ghost_speed=1.0)
    env.reset(seed=0)
    _, reward, terminated, _, info = env.step(3)
    assert terminated and not info["won"]
    assert reward == -1 + 10 - 500


def test_lives_reset_positions():
    env = PacmanEnv(parse_layout("%%%%%%\n%P..G%\n%%%%%%"), ghost_speed=1.0, lives=2)
    env.reset(seed=0)
    env.step(3)
    _, _, terminated, _, info = env.step(3)
    assert not terminated and info["lives"] == 1
    assert env.pacman == (1, 1)


def test_capsule_scares_and_ghost_can_be_eaten():
    env = PacmanEnv(parse_layout("%%%%%%%\n%Po..G%\n%%%%%%%"), ghost_speed=1.0, scared_ghost_speed=1.0)
    obs, _ = env.reset(seed=0)
    assert obs[GHOSTS].sum() == 1
    obs, *_ = env.step(3)  # eat the capsule
    assert obs[SCARED_GHOSTS].sum() == 1 and obs[GHOSTS].sum() == 0
    rewards = []
    for _ in range(3):
        _, r, terminated, *_ = env.step(3)
        rewards.append(r)
        if terminated:
            break
    assert 200 - 1 + 10 in rewards  # ate the ghost (and a pellet)
    assert env.score >= 200


def test_tunnel_wraps():
    env = PacmanEnv(parse_layout("%%%%\nP.. \n%%%%"))
    env.reset(seed=0)
    env.step(2)  # left off the edge
    assert env.pacman == (1, 3)


def test_ghosts_leave_the_house():
    env = PacmanEnv("classic", ghost_speed=1.0)
    env.reset(seed=0)
    rng = np.random.default_rng(0)
    for _ in range(60):
        _, _, term, trunc, _ = env.step(rng.choice(np.flatnonzero(env.action_masks())))
        if term or trunc:
            break
    assert all(not g.in_house for g in env.ghosts) or term


def test_seeding_is_deterministic():
    def run(seed):
        env = PacmanEnv("medium", ghost_policy="chase")
        env.reset(seed=seed)
        agent = GreedyAgent(seed=seed)
        trace = []
        for _ in range(100):
            obs, r, te, tr, _ = env.step(agent.act(env))
            trace.append((r, obs[GHOSTS].tobytes()))
            if te or tr:
                break
        return trace

    assert run(3) == run(3)


def test_render_rgb_array():
    env = PacmanEnv("classic", render_mode="rgb_array")
    env.reset(seed=0)
    frame = env.render()
    assert frame.shape == (31 * 16, 28 * 16, 3) and frame.dtype == np.uint8
    assert env.food.sum() == env.reset(seed=0)[0][FOOD].sum()

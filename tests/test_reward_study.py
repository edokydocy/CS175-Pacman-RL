from dataclasses import asdict

import pytest
import torch

from pacman_rl import reward_study as study
from pacman_rl.agents import RandomAgent
from pacman_rl.evaluate import evaluate


def test_variants_match_stock_budgets_and_fixed_exploration():
    assert len(study.VARIANTS) == 4
    for name in study.VARIANTS:
        a, b = (study.config(name, budget, "cpu") for budget in ("300k", "1M"))
        assert f"ghost{a.ghost_reward:g}_clear{a.clear_board:g}" == name
        assert a.steps == 300_000 and a.eps_fraction * a.steps == 90_000
        assert asdict(b) == {**asdict(a), "steps": 1_000_000, "eps_decay_steps": 90_000}
        assert (a.first_food, a.last_food, a.exponent) == (20, 100, 4)


def test_resume_rejects_wrong_or_partial_run(tmp_path):
    path = tmp_path / "model.pt"
    name = "ghost20_clear1000"
    cfg = study.config(name, "300k", "cpu")
    torch.save(dict(step=cfg.steps, config=asdict(cfg), target={}, optimizer={}), path)
    study.check_model(path, name, "300k")
    with pytest.raises(ValueError):
        study.check_model(path, "ghost20_clear2000", "300k")
    torch.save(dict(step=140_000, config=asdict(cfg), target={}, optimizer={}), path)
    with pytest.raises(ValueError):
        study.check_model(path, name, "300k")


def test_detailed_eval_matches_stock():
    result = study.play_games(RandomAgent(seed=0), "medium", episodes=8)
    stock = evaluate(RandomAgent(seed=0), "medium", episodes=8)
    assert result["mean"]["episode_return"] == stock["return_mean"]
    assert result["mean"]["won"] == stock["win_rate"]
    assert result["mean"]["score"] == stock["score_mean"]
    for game in result["games"]:
        assert sum(game[k] for k in ("won", "caught", "timeout")) == 1
        assert game["food_left"] + game["food_eaten"] == 93


def test_two_stages_preserve_first_checkpoint(tmp_path, monkeypatch):
    monkeypatch.setattr(study, "BUDGETS", {"300k": 12, "1M": 24})
    name = "ghost20_clear1000"
    original = study.config

    def tiny_config(*args):
        cfg = original(*args)
        cfg.buffer_size, cfg.batch_size, cfg.learning_starts = 16, 4, 4
        cfg.eval_episodes = 1
        return cfg

    monkeypatch.setattr(study, "config", tiny_config)
    study.train(tmp_path, name, "300k", "cpu")
    first = tmp_path / name / "300k" / "model.pt"
    before = first.read_bytes()
    study.train(tmp_path, name, "1M", "cpu")
    final = tmp_path / name / "1M"
    study.check_model(final / "model.pt", name, "1M")
    assert first.read_bytes() == before
    assert [row.split(",")[0] for row in (final / "eval.csv").read_text().splitlines()] == [
        "step", "12", "24"
    ]
    with pytest.raises(FileExistsError):
        study.train(tmp_path, name, "300k", "cpu")

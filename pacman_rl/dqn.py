"""Deep Q-network on the 6-channel grid.

A small CNN reads the padded maze grid and outputs Q-values for the 4 moves.
Training uses experience replay, a target network, Double DQN targets, Huber
loss, and action masking (moves into walls are never chosen and never used
as bootstrap targets).

Train:
    python -m pacman_rl.dqn --layout medium --steps 300000 --seed 0

Kickstarting (our method): pass a trained linear agent as --teacher. Early in
training an extra loss pushes the DQN toward the teacher's chosen moves, and
its weight fades from --kick-lambda to 0 over --kick-fraction of training:

    python -m pacman_rl.dqn --layout medium --steps 300000 --seed 0 \
        --teacher runs/linear_medium_random_s0/weights.json

This writes runs/dqn_<layout>_<ghosts>_s<seed>/ with model.pt, curve.csv,
eval.csv and curve.png. Evaluate with:
    python -m pacman_rl.evaluate --agent dqn --weights runs/.../model.pt --layout medium heldout_a
"""

from __future__ import annotations

import argparse
import csv
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .env import PacmanEnv, observe

DEFAULT_OBS_SHAPE = (31, 28)  # big enough for every built-in maze


# ----------------------------------------------------------------- network


class QNetwork(nn.Module):
    def __init__(self, obs_shape=DEFAULT_OBS_SHAPE, n_actions: int = 4, dueling: bool = False):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(6, 32, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, 64, 3, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(64, 64, 3, stride=2, padding=1),
            nn.ReLU(),
            nn.Flatten(),
        )
        with torch.no_grad():
            flat = self.conv(torch.zeros(1, 6, *obs_shape)).shape[1]
        self.dueling = dueling
        self.head = nn.Sequential(nn.Linear(flat, 256), nn.ReLU(), nn.Linear(256, n_actions))
        if dueling:
            self.value = nn.Sequential(nn.Linear(flat, 256), nn.ReLU(), nn.Linear(256, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.conv(x)
        if not self.dueling:
            return self.head(h)
        adv = self.head(h)
        return self.value(h) + adv - adv.mean(dim=1, keepdim=True)


def masked(q: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Set Q-values of illegal moves to -inf."""
    return q.masked_fill(~mask, float("-inf"))


# ----------------------------------------------------------- replay buffer


class ReplayBuffer:
    """Stores grids bit-packed (the channels are all 0/1), ~8x less memory."""

    def __init__(self, capacity: int, obs_shape, seed: int | None = None):
        self.capacity = capacity
        self.obs_size = 6 * obs_shape[0] * obs_shape[1]
        self.obs_shape = (6, *obs_shape)
        packed = (self.obs_size + 7) // 8
        self.obs = np.zeros((capacity, packed), dtype=np.uint8)
        self.next_obs = np.zeros((capacity, packed), dtype=np.uint8)
        self.actions = np.zeros(capacity, dtype=np.int64)
        self.rewards = np.zeros(capacity, dtype=np.float32)
        self.dones = np.zeros(capacity, dtype=np.float32)
        self.next_masks = np.zeros((capacity, 4), dtype=bool)
        self.masks = np.zeros((capacity, 4), dtype=bool)
        self.teacher_actions = np.full(capacity, -1, dtype=np.int64)  # -1: no teacher
        self.pos = 0
        self.size = 0
        self.rng = np.random.default_rng(seed)

    def add(self, obs, action, reward, next_obs, done, next_mask, mask=None, teacher_action=-1):
        i = self.pos
        self.masks[i] = True if mask is None else mask
        self.teacher_actions[i] = teacher_action
        self.obs[i] = np.packbits(obs.astype(bool).ravel())
        self.next_obs[i] = np.packbits(next_obs.astype(bool).ravel())
        self.actions[i] = action
        self.rewards[i] = reward
        self.dones[i] = done
        self.next_masks[i] = next_mask
        self.pos = (self.pos + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def _unpack(self, packed):
        flat = np.unpackbits(packed, axis=1, count=self.obs_size)
        return flat.reshape(len(packed), *self.obs_shape).astype(np.float32)

    def sample(self, batch_size: int, device):
        idx = self.rng.integers(self.size, size=batch_size)
        t = lambda x: torch.as_tensor(x, device=device)
        return (
            t(self._unpack(self.obs[idx])),
            t(self.actions[idx]),
            t(self.rewards[idx]),
            t(self._unpack(self.next_obs[idx])),
            t(self.dones[idx]),
            t(self.next_masks[idx]),
            t(self.masks[idx]),
            t(self.teacher_actions[idx]),
        )


# ------------------------------------------------------------------- agent


class DQNAgent:
    """Plays with a trained network. ``act(env)`` matches the other agents."""

    def __init__(self, net: QNetwork, obs_shape, device="cpu", epsilon: float = 0.0, seed: int | None = None):
        self.net = net.to(device)
        self.obs_shape = tuple(obs_shape)
        self.device = device
        self.epsilon = epsilon
        self.rng = np.random.default_rng(seed)

    def q_values(self, env: PacmanEnv) -> np.ndarray:
        obs = torch.as_tensor(observe(env, self.obs_shape), device=self.device).unsqueeze(0)
        mask = torch.as_tensor(env.action_masks(), device=self.device).unsqueeze(0)
        with torch.no_grad():
            return masked(self.net(obs), mask)[0].cpu().numpy()

    def act(self, env: PacmanEnv) -> int:
        if self.rng.random() < self.epsilon:
            return int(self.rng.choice(np.flatnonzero(env.action_masks())))
        q = self.q_values(env)
        return int(self.rng.choice(np.flatnonzero(q == q.max())))

    @classmethod
    def load(cls, path, device="cpu", epsilon: float = 0.0, seed: int | None = None) -> "DQNAgent":
        ckpt = torch.load(path, map_location=device, weights_only=False)
        cfg = ckpt["config"]
        net = QNetwork(tuple(cfg["obs_shape"]), dueling=cfg["dueling"])
        net.load_state_dict(ckpt["model"])
        net.eval()
        return cls(net, cfg["obs_shape"], device, epsilon, seed)


# ---------------------------------------------------------------- training


@dataclass
class DQNConfig:
    layouts: list[str] = field(default_factory=lambda: ["medium"])
    ghost_policy: str = "random"
    steps: int = 300_000
    seed: int = 0
    obs_shape: tuple[int, int] = DEFAULT_OBS_SHAPE
    lr: float = 2.5e-4
    gamma: float = 0.99
    batch_size: int = 64
    buffer_size: int = 100_000
    learning_starts: int = 5_000
    train_every: int = 4
    target_update: int = 2_000
    eps_start: float = 1.0
    eps_end: float = 0.05
    eps_fraction: float = 0.3  # share of training spent decaying epsilon
    eps_decay_steps: int | None = None  # overrides eps_fraction (set when resuming)
    reward_scale: float = 0.01  # rewards are in the hundreds; keep targets near 1
    double: bool = True
    dueling: bool = False
    grad_clip: float = 10.0
    eval_every: int = 10_000
    eval_episodes: int = 20
    actor_sync: int = 100  # steps between copying GPU weights to the CPU actor
    device: str = "auto"
    # Kickstarting
    teacher: str | None = None  # path to a linear agent's weights.json
    kick_lambda: float = 1.0  # starting weight of the kickstart loss
    kick_fraction: float = 0.25  # share of training over which the weight fades to 0
    kick_decay_steps: int | None = None  # overrides kick_fraction (set when resuming)
    kick_fade: bool = True  # False keeps the weight constant (ablation: pure imitation)
    kick_temperature: float = 0.1  # student softmax temperature, in scaled-reward units


def pick_device(name: str) -> str:
    if name != "auto":
        return name
    if torch.cuda.is_available():
        return "cuda"
    return "mps" if torch.backends.mps.is_available() else "cpu"


class DQNTrainer:
    def __init__(self, cfg: DQNConfig):
        self.cfg = cfg
        self.device = pick_device(cfg.device)
        torch.manual_seed(cfg.seed)
        self.rng = np.random.default_rng(cfg.seed)
        self.env = PacmanEnv(cfg.layouts, ghost_policy=cfg.ghost_policy, obs_shape=cfg.obs_shape)
        self.online = QNetwork(cfg.obs_shape, dueling=cfg.dueling).to(self.device)
        self.target = QNetwork(cfg.obs_shape, dueling=cfg.dueling).to(self.device)
        self.target.load_state_dict(self.online.state_dict())
        self.target.eval()
        self.opt = torch.optim.Adam(self.online.parameters(), lr=cfg.lr)
        self.buffer = ReplayBuffer(cfg.buffer_size, cfg.obs_shape, seed=cfg.seed)
        # Moves are picked by a CPU copy of the network: one-state forward
        # passes are much faster on CPU than on a GPU, while the batched
        # training updates run on the GPU. The copy syncs every actor_sync steps.
        self.actor = QNetwork(cfg.obs_shape, dueling=cfg.dueling) if self.device != "cpu" else self.online
        self.sync_actor()
        self.agent = DQNAgent(self.actor, cfg.obs_shape, "cpu", seed=cfg.seed)
        self.teacher = None
        if cfg.teacher:
            from .linear_agent import LinearQAgent

            self.teacher = LinearQAgent.load(cfg.teacher, epsilon=0.0, seed=cfg.seed)
        self.step = 0
        self.last_kick_loss = 0.0

    def kick_weight(self, step: int) -> float:
        """lambda(t): starts at kick_lambda and fades linearly to 0."""
        if self.teacher is None:
            return 0.0
        if not self.cfg.kick_fade:
            return self.cfg.kick_lambda
        decay = self.cfg.kick_decay_steps or self.cfg.kick_fraction * self.cfg.steps
        return self.cfg.kick_lambda * max(0.0, 1.0 - step / max(1, decay))

    def sync_actor(self):
        if self.actor is not self.online:
            self.actor.load_state_dict({k: v.cpu() for k, v in self.online.state_dict().items()})

    def epsilon(self, step: int) -> float:
        decay = self.cfg.eps_decay_steps or self.cfg.eps_fraction * self.cfg.steps
        frac = min(1.0, step / max(1, decay))
        return self.cfg.eps_start + frac * (self.cfg.eps_end - self.cfg.eps_start)

    def compute_loss(self, batch) -> torch.Tensor:
        """TD loss, plus the kickstart loss while its weight is above 0."""
        obs, actions, rewards, next_obs, dones, next_masks, masks, teacher_actions = batch
        cfg = self.cfg
        q_all = self.online(obs)
        q = q_all.gather(1, actions.unsqueeze(1)).squeeze(1)
        with torch.no_grad():
            next_q_target = self.target(next_obs)
            if cfg.double:
                best = masked(self.online(next_obs), next_masks).argmax(dim=1, keepdim=True)
                next_q = next_q_target.gather(1, best).squeeze(1)
            else:
                next_q = masked(next_q_target, next_masks).max(dim=1).values
            target = rewards * cfg.reward_scale + cfg.gamma * (1.0 - dones) * next_q
        loss = F.smooth_l1_loss(q, target)

        lam = self.kick_weight(self.step)
        self.last_kick_loss = 0.0
        has_teacher = teacher_actions >= 0
        if lam > 0 and has_teacher.any():
            # Cross-entropy between the teacher's chosen move and softmax(Q / T)
            # over the student's legal moves.
            logits = masked(q_all[has_teacher] / cfg.kick_temperature, masks[has_teacher])
            kick = F.cross_entropy(logits, teacher_actions[has_teacher])
            self.last_kick_loss = float(kick)
            loss = loss + lam * kick
        return loss

    def learn(self):
        batch = self.buffer.sample(self.cfg.batch_size, self.device)
        loss = self.compute_loss(batch)
        self.opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.online.parameters(), self.cfg.grad_clip)
        self.opt.step()
        return float(loss)

    def evaluate(self, step: int) -> list[dict]:
        from .evaluate import evaluate

        self.sync_actor()
        self.actor.eval()
        self.agent.epsilon = 0.0
        rows = []
        for layout in self.cfg.layouts:
            res = evaluate(self.agent, layout, self.cfg.eval_episodes, seed=50_000, ghost_policy=self.cfg.ghost_policy)
            rows.append({"step": step, "layout": layout, "win_rate": res["win_rate"], "return_mean": res["return_mean"]})
        self.actor.train()
        return rows

    def load_checkpoint(self, path: Path) -> int:
        """Load weights (and optimizer state, if saved) to continue a run.
        Returns the step the checkpoint was saved at."""
        ckpt = torch.load(path, map_location=self.device, weights_only=False)
        self.online.load_state_dict(ckpt["model"])
        self.target.load_state_dict(ckpt.get("target", ckpt["model"]))
        if "optimizer" in ckpt:
            self.opt.load_state_dict(ckpt["optimizer"])
        self.sync_actor()
        return int(ckpt["step"])

    def run(self, out: Path, start_step: int = 0):
        cfg = self.cfg
        out.mkdir(parents=True, exist_ok=True)
        env, buffer = self.env, self.buffer
        ep_rows, eval_rows = _read_csv(out / "curve.csv"), _read_csv(out / "eval.csv")
        if start_step:
            ep_rows = [r for r in ep_rows if r["step"] <= start_step]
            eval_rows = [r for r in eval_rows if r["step"] <= start_step]
            print(f"resuming at step {start_step} (replay buffer refills for {cfg.learning_starts} steps)")
        else:
            ep_rows, eval_rows = [], []
        print(f"training on {self.device}: {cfg.layouts}, up to {cfg.steps} steps")
        obs, _ = env.reset(seed=cfg.seed + start_step)
        ep_return, losses = 0.0, []
        episode = ep_rows[-1]["episode"] if ep_rows else 0
        start = time.time()

        for step in range(start_step + 1, cfg.steps + 1):
            self.agent.epsilon = self.epsilon(step)
            self.step = step
            mask = env.action_masks()
            teacher_action = self.teacher.greedy_action(env) if self.teacher is not None else -1
            action = self.agent.act(env)
            next_obs, reward, terminated, truncated, info = env.step(action)
            buffer.add(obs, action, reward, next_obs, terminated, env.action_masks(), mask, teacher_action)
            obs = next_obs
            ep_return += reward

            if terminated or truncated:
                episode += 1
                ep_rows.append(
                    {"episode": episode, "step": step, "layout": info["layout"], "return": ep_return,
                     "score": info["score"], "won": info["won"], "steps": info["steps"]}
                )
                obs, _ = env.reset()
                ep_return = 0.0

            if buffer.size >= cfg.learning_starts and step % cfg.train_every == 0:
                losses.append(self.learn())
            if step % cfg.actor_sync == 0:
                self.sync_actor()
            if step % cfg.target_update == 0:
                self.target.load_state_dict(self.online.state_dict())

            if step % cfg.eval_every == 0 or step == cfg.steps:
                rows = self.evaluate(step)
                eval_rows += rows
                recent = ep_rows[-50:]
                wins = " ".join(f"{r['layout']} {r['win_rate']:.2f}" for r in rows)
                kick = f"kick {self.kick_weight(step):.2f}/{self.last_kick_loss:.3f}  " if self.teacher else ""
                print(
                    f"step {step:7d}  eps {self.epsilon(step):.2f}  {kick}"
                    f"train return {np.mean([r['return'] for r in recent]) if recent else 0:7.1f}  "
                    f"eval win {wins}  loss {np.mean(losses[-500:]) if losses else 0:.4f}  "
                    f"({time.time() - start:.0f}s)",
                    flush=True,
                )
                self.save(out / "model.pt", step)
                self._write(out, ep_rows, eval_rows, quiet=True)  # so progress can be checked mid-run

        self._write(out, ep_rows, eval_rows)
        return self.agent

    def save(self, path: Path, step: int):
        torch.save(
            {"model": self.online.state_dict(), "target": self.target.state_dict(),
             "optimizer": self.opt.state_dict(), "config": asdict(self.cfg), "step": step},
            path,
        )

    def _write(self, out: Path, ep_rows, eval_rows, quiet: bool = False):
        for name, rows in (("curve.csv", ep_rows), ("eval.csv", eval_rows)):
            if rows:
                with open(out / name, "w", newline="") as fh:
                    w = csv.DictWriter(fh, fieldnames=rows[0].keys())
                    w.writeheader()
                    w.writerows(rows)
        if ep_rows:
            from .linear_agent import plot_curve

            name = "Kickstarted DQN" if self.teacher else "DQN"
            plot_curve(ep_rows, out / "curve.png",
                       title=f"{name} on {', '.join(self.cfg.layouts)} (seed {self.cfg.seed})", window=100)
        if not quiet:
            print(f"saved {out}/model.pt, curve.csv, eval.csv, curve.png")


def _read_csv(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with open(path, newline="") as fh:
        rows = list(csv.DictReader(fh))
    for r in rows:
        for k, v in r.items():
            if k == "layout":
                continue
            r[k] = v == "True" if v in ("True", "False") else (float(v) if "." in v else int(v))
    return rows


def main():
    d = DQNConfig()
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--layout", nargs="+", default=d.layouts)
    p.add_argument("--ghosts", choices=["random", "chase"], default=d.ghost_policy)
    p.add_argument("--steps", type=int, default=d.steps)
    p.add_argument("--seed", type=int, default=d.seed)
    p.add_argument("--lr", type=float, default=d.lr)
    p.add_argument("--gamma", type=float, default=d.gamma)
    p.add_argument("--batch-size", type=int, default=d.batch_size)
    p.add_argument("--buffer-size", type=int, default=d.buffer_size)
    p.add_argument("--eps-fraction", type=float, default=d.eps_fraction)
    p.add_argument("--target-update", type=int, default=d.target_update)
    p.add_argument("--no-double", action="store_true", help="plain DQN targets instead of Double DQN")
    p.add_argument("--dueling", action="store_true")
    p.add_argument("--eval-every", type=int, default=d.eval_every)
    p.add_argument("--device", default=d.device, help="auto, cpu, cuda or mps")
    p.add_argument("--teacher", help="linear agent weights.json to kickstart from")
    p.add_argument("--kick-lambda", type=float, default=d.kick_lambda)
    p.add_argument("--kick-fraction", type=float, default=d.kick_fraction)
    p.add_argument("--kick-temperature", type=float, default=d.kick_temperature)
    p.add_argument("--no-fade", action="store_true", help="keep the kickstart weight constant (ablation)")
    p.add_argument("--out", type=Path, default=None)
    p.add_argument("--resume", type=Path, help="model.pt to keep training; --steps is then the new total")
    a = p.parse_args()

    if a.resume:
        ckpt = torch.load(a.resume, map_location="cpu", weights_only=False)
        saved = ckpt["config"]
        saved["obs_shape"] = tuple(saved["obs_shape"])
        old_decay = saved.get("eps_decay_steps") or saved["eps_fraction"] * saved["steps"]
        old_kick = saved.get("kick_decay_steps") or saved.get("kick_fraction", 0.25) * saved["steps"]
        cfg = DQNConfig(**{**saved, "steps": a.steps, "eps_decay_steps": int(old_decay),
                           "kick_decay_steps": int(old_kick), "device": a.device})
        trainer = DQNTrainer(cfg)
        step = trainer.load_checkpoint(a.resume)
        if a.steps <= step:
            raise SystemExit(f"checkpoint is already at step {step}; pass a larger --steps")
        trainer.run(a.out or a.resume.parent, start_step=step)
        return
    cfg = DQNConfig(
        layouts=a.layout, ghost_policy=a.ghosts, steps=a.steps, seed=a.seed, lr=a.lr, gamma=a.gamma,
        batch_size=a.batch_size, buffer_size=a.buffer_size, eps_fraction=a.eps_fraction,
        target_update=a.target_update, double=not a.no_double, dueling=a.dueling,
        eval_every=a.eval_every, device=a.device, teacher=a.teacher, kick_lambda=a.kick_lambda,
        kick_fraction=a.kick_fraction, kick_temperature=a.kick_temperature, kick_fade=not a.no_fade,
    )
    kind = "dqn" if not a.teacher else ("dqn_kick" if not a.no_fade else "dqn_kick_nofade")
    out = a.out or Path("runs") / f"{kind}_{'+'.join(a.layout)}_{a.ghosts}_s{a.seed}"
    DQNTrainer(cfg).run(out)


if __name__ == "__main__":
    main()

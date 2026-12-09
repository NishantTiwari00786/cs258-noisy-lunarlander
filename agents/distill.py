"""S4/S5 (Simarpal): history student, behavior cloning, then DAgger.

The student never sees the true state. Its input is the last 8 noisy observations
(5 values each) and the last 8 actions as one-hot vectors (4 values each), 72
numbers, zero-padded at the start of an episode. The 8 actions are the ones
taken before the current observation. The label at every step is the teacher's
greedy action on info["true_state"].

Behavior cloning rolls out the teacher. DAgger rolls out the student and asks
the teacher what it would have done there. The saved file is the best greedy
mean on validation seeds 2000-2099. Seeds 1000-1099 are never used.
"""
import os
import random
import time
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import tyro
from torch.nn import functional as F

import config
from agents.ppo import Agent, layer_init, make_env

OBS_DIM = 5
N_ACTIONS = 4
HISTORY = config.HISTORY_LEN
IN_DIM = HISTORY * OBS_DIM + HISTORY * N_ACTIONS  # 40 + 32 = 72

TEACHERS = {
    1: "models/A_none_1.pt",
    2: "models/A_none_m20_2.pt",
    3: "models/A_none_3_last.pt",
}
TEST_SEEDS = range(1000, 1100)


@dataclass
class Args:
    seed: int = 1
    """train seed, also selects the teacher when --teacher is empty"""
    noise: str = "med"
    """noise level from config.NOISE: none | low | med | high"""
    teacher: str = ""
    """teacher weights; default is the locked file for this seed"""
    bc_episodes: int = 200
    """teacher episodes collected for behavior cloning"""
    bc_epochs: int = 30
    """supervised epochs on the behavior-cloning set"""
    bc_eval_every: int = 10
    """validate the student every this many behavior-cloning epochs"""
    dagger_iters: int = 4
    """DAgger rounds after behavior cloning"""
    dagger_episodes: int = 80
    """student episodes collected in each DAgger round"""
    dagger_epochs: int = 10
    """supervised epochs after each DAgger round, on the aggregated set"""
    batch_size: int = 256
    learning_rate: float = 1e-3
    val_seed0: int = 2000
    """first validation seed; never the 1000-1099 test seeds"""
    val_episodes: int = 100
    collect_seed0: int = 0
    """first rollout seed; 0 means 3000 + (seed - 1) * 2000"""
    cuda: bool = True


class History:
    """Oldest at index 0, newest at the end. Actions lag observations by one step."""

    def __init__(self):
        self.obs = np.zeros((HISTORY, OBS_DIM), dtype=np.float32)
        self.act = np.zeros((HISTORY, N_ACTIONS), dtype=np.float32)

    def push_obs(self, obs):
        self.obs[:-1] = self.obs[1:]
        self.obs[-1] = obs

    def push_action(self, action):
        self.act[:-1] = self.act[1:]
        self.act[-1] = 0.0
        self.act[-1, int(action)] = 1.0

    def vector(self):
        return np.concatenate((self.obs.reshape(-1), self.act.reshape(-1)))


class Student(nn.Module):
    def __init__(self):
        super().__init__()
        self.actor = nn.Sequential(
            layer_init(nn.Linear(IN_DIM, 64)),
            nn.Tanh(),
            layer_init(nn.Linear(64, 64)),
            nn.Tanh(),
            layer_init(nn.Linear(64, N_ACTIONS), std=0.01),
        )

    def act(self, feat, device):
        x = torch.as_tensor(feat, dtype=torch.float32, device=device).unsqueeze(0)
        with torch.no_grad():
            return int(self.actor(x).argmax(dim=-1).item())


def _reject_test_seeds(seed0, n, name):
    used = range(seed0, seed0 + n)
    if set(used) & set(TEST_SEEDS):
        raise RuntimeError(f"{name} seeds {seed0}..{seed0 + n - 1} overlap the test set 1000-1099")


def _teacher_action(teacher, true_state, device):
    x = torch.as_tensor(true_state, dtype=torch.float32, device=device).unsqueeze(0)
    with torch.no_grad():
        return int(teacher.actor(x).argmax(dim=-1).item())


def load_teacher(path, device):
    env = make_env(config.ENV_ID, 0, False, "teacher", "true", "none")()
    spaces = type("S", (), {})()
    spaces.single_observation_space = env.observation_space
    spaces.single_action_space = env.action_space
    teacher = Agent(spaces).to(device)
    teacher.load_state_dict(torch.load(path, map_location=device, weights_only=True))
    teacher.eval()
    env.close()
    for p in teacher.parameters():
        p.requires_grad_(False)
    return teacher


def collect(env, teacher, student, n_episodes, seed0, device, follow):
    """Labels are always the teacher's greedy action. `follow` chooses who flies."""
    _reject_test_seeds(seed0, n_episodes, follow)
    xs, ys, returns = [], [], []
    for ep in range(n_episodes):
        obs, info = env.reset(seed=seed0 + ep)
        if "true_state" not in info:
            raise RuntimeError("noisy wrapper did not provide info['true_state']")
        hist = History()
        hist.push_obs(obs)
        done, ep_r = False, 0.0
        while not done:
            label = _teacher_action(teacher, info["true_state"], device)
            feat = hist.vector()
            action = label if follow == "teacher" else student.act(feat, device)
            xs.append(feat.copy())
            ys.append(label)
            obs, r, term, trunc, info = env.step(action)
            ep_r += float(r)
            done = bool(term or trunc)
            hist.push_action(action)
            if not done:
                hist.push_obs(obs)
        returns.append(ep_r)
        print(f"collect follow={follow} episode={ep + 1}/{n_episodes} return={ep_r:.1f}", flush=True)
    return xs, ys, returns


def validate(student, env, seed0, episodes, device):
    _reject_test_seeds(seed0, episodes, "validation")
    student.eval()
    total = 0.0
    for ep in range(episodes):
        obs, _ = env.reset(seed=seed0 + ep)
        hist = History()
        hist.push_obs(obs)
        done, ep_r = False, 0.0
        while not done:
            action = student.act(hist.vector(), device)
            obs, r, term, trunc, _ = env.step(action)
            ep_r += float(r)
            done = bool(term or trunc)
            hist.push_action(action)
            if not done:
                hist.push_obs(obs)
        total += ep_r
    student.train()
    return total / episodes


def fit(student, optimizer, xs, ys, epochs, batch_size, device, tag):
    x = torch.as_tensor(np.stack(xs), dtype=torch.float32, device=device)
    y = torch.as_tensor(np.asarray(ys), dtype=torch.int64, device=device)
    n = x.shape[0]
    student.train()
    last_loss, last_acc = 0.0, 0.0
    for epoch in range(1, epochs + 1):
        perm = torch.randperm(n, device=device)
        total_loss, correct = 0.0, 0
        for start in range(0, n, batch_size):
            idx = perm[start:start + batch_size]
            logits = student.actor(x[idx])
            loss = F.cross_entropy(logits, y[idx])
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(student.parameters(), 0.5)
            optimizer.step()
            total_loss += float(loss.item()) * idx.numel()
            correct += int((logits.argmax(dim=-1) == y[idx]).sum().item())
        last_loss, last_acc = total_loss / n, correct / n
        print(f"{tag} epoch={epoch}/{epochs} loss={last_loss:.4f} acc={last_acc:.3f} n={n}", flush=True)
    return last_loss, last_acc


def _save(student, path):
    if os.path.basename(path).startswith("A_"):
        raise RuntimeError(f"refusing to overwrite a teacher: {path}")
    torch.save(student.state_dict(), path)
    print(f"saved {path}", flush=True)


def train(args):
    if args.noise not in config.NOISE:
        raise RuntimeError(f"unknown noise {args.noise}")
    teacher_path = args.teacher or TEACHERS.get(args.seed, "")
    if not teacher_path:
        raise RuntimeError("pass --teacher, or use seed 1, 2, or 3")
    collect_seed0 = args.collect_seed0 or (3000 + (args.seed - 1) * 2000)
    _reject_test_seeds(args.val_seed0, args.val_episodes, "validation")
    _reject_test_seeds(collect_seed0, args.bc_episodes, "behavior cloning")

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() and args.cuda else "cpu")

    run_name = f"{config.ENV_ID}__distill__{args.noise}__{args.seed}__{int(time.time())}"
    os.makedirs("models", exist_ok=True)
    os.makedirs(f"runs/{run_name}", exist_ok=True)
    bc_path = f"models/D-bc_{args.noise}_{args.seed}.pt"
    dagger_path = f"models/D_{args.noise}_{args.seed}.pt"

    teacher = load_teacher(teacher_path, device)
    student = Student().to(device)
    optimizer = optim.Adam(student.parameters(), lr=args.learning_rate, eps=1e-5)
    env = make_env(config.ENV_ID, 0, False, run_name, "noisy", args.noise)()
    print(
        f"student in={IN_DIM} history={HISTORY} noise={args.noise} seed={args.seed} "
        f"teacher={teacher_path} device={device}",
        flush=True,
    )
    assert student.actor[0].weight.shape == (64, IN_DIM)

    print(f"phase=bc episodes={args.bc_episodes} seed0={collect_seed0}", flush=True)
    xs, ys, rets = collect(env, teacher, student, args.bc_episodes, collect_seed0, device, "teacher")
    print(f"bc collect mean_return={float(np.mean(rets)):.1f}", flush=True)

    best_bc, done_epochs = -float("inf"), 0
    while done_epochs < args.bc_epochs:
        n_epochs = min(args.bc_eval_every, args.bc_epochs - done_epochs)
        start_epoch = done_epochs + 1
        done_epochs += n_epochs
        fit(student, optimizer, xs, ys, n_epochs, args.batch_size, device, f"bc[{start_epoch}-{done_epochs}]")
        val = validate(student, env, args.val_seed0, args.val_episodes, device)
        print(f"phase=bc epochs={done_epochs} val_return={val:.1f}", flush=True)
        if val > best_bc:
            best_bc = val
            _save(student, bc_path)
            print(f"new best bc val_return={val:.1f}", flush=True)

    student.load_state_dict(torch.load(bc_path, map_location=device, weights_only=True))
    optimizer = optim.Adam(student.parameters(), lr=args.learning_rate, eps=1e-5)
    _save(student, dagger_path)
    best_d = best_bc
    print(f"phase=dagger starts from bc val_return={best_bc:.1f}", flush=True)

    for rnd in range(1, args.dagger_iters + 1):
        seed0 = collect_seed0 + 20000 + (rnd - 1) * args.dagger_episodes
        print(f"phase=dagger round={rnd}/{args.dagger_iters} seed0={seed0}", flush=True)
        new_x, new_y, rets = collect(env, teacher, student, args.dagger_episodes, seed0, device, "student")
        print(f"dagger round={rnd} student_mean_return={float(np.mean(rets)):.1f}", flush=True)
        xs.extend(new_x)
        ys.extend(new_y)
        fit(student, optimizer, xs, ys, args.dagger_epochs, args.batch_size, device, f"dagger[{rnd}]")
        val = validate(student, env, args.val_seed0, args.val_episodes, device)
        print(f"phase=dagger round={rnd} val_return={val:.1f}", flush=True)
        if val > best_d:
            best_d = val
            _save(student, dagger_path)
            print(f"new best dagger val_return={val:.1f}", flush=True)

    _save(student, f"runs/{run_name}/agent.pt")
    env.close()
    print(f"done bc_val={best_bc:.1f} dagger_val={best_d:.1f} bc={bc_path} dagger={dagger_path}", flush=True)
    return bc_path, dagger_path


if __name__ == "__main__":
    train(tyro.cli(Args))

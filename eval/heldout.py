"""Held-out evaluation for A / B / C / D models.

Score = mean return on seeds 1000-1099, one episode per seed, argmax action every step.
Landed = return >= 200. Crashed = final reward exactly -100.
A, B, and C read one observation. D reads the last 8 noisy observations and the last 8 actions.
The env is built with the same make_env used in training, so the wrapping matches the model.

Usage:  python -m eval.heldout models/C_*.pt
"""
import csv
import os
import sys
import types

import numpy as np
import torch

import config
from agents.ppo import Agent, make_env

MODE = {
    "A": "true", "B": "noisy", "C": "ekf", "D": "noisy",
    "A-asym": "true", "B-asym": "noisy", "C-asym": "ekf",
}


def parse(path):
    # models/C_med_1.pt -> agent "C", noise "med", seed 1
    agent, noise, seed = os.path.basename(path)[:-3].rsplit("_", 2)
    return agent, noise, int(seed)


def _load_pilot(path, env, agent_name):
    state = torch.load(path, map_location="cpu", weights_only=True)
    if agent_name == "D":
        from agents.distill import Student
        student = Student()
        student.load_state_dict(state)
        student.eval()
        return student
    spaces = types.SimpleNamespace(single_observation_space=env.observation_space,
                                   single_action_space=env.action_space)
    agent = Agent(spaces)
    # only the actor (the pilot) is evaluated; asym critics read the 8-d true state, so skip critic weights
    agent.actor.load_state_dict({k[len("actor."):]: v for k, v in state.items() if k.startswith("actor.")})
    agent.eval()
    return agent


def _action(pilot, obs, hist, agent_name):
    if agent_name == "D":
        return pilot.act(hist.vector(), "cpu")
    with torch.no_grad():
        return int(pilot.actor(torch.tensor(obs, dtype=torch.float32)).argmax())


def evaluate(path, episodes=100, seed0=1000):
    agent_name, noise, seed = parse(path)
    obs_mode = MODE[agent_name]
    env = make_env(config.ENV_ID, 0, False, "eval", obs_mode, noise)()
    pilot = _load_pilot(path, env, agent_name)

    rows = []
    for ep in range(episodes):
        obs, info = env.reset(seed=seed0 + ep)
        hist = None
        if agent_name == "D":
            from agents.distill import History
            hist = History()
            hist.push_obs(obs)
        done, total, last_r, fuel, sq_err, n = False, 0.0, 0.0, 0.0, 0.0, 0
        while not done:
            action = _action(pilot, obs, hist, agent_name)
            obs, r, term, trunc, info = env.step(action)
            if hist is not None:
                hist.push_action(action)
            total += r
            last_r = r
            fuel += 0.3 if action == 2 else (0.03 if action in (1, 3) else 0.0)  # the game's own fuel cost
            if obs_mode == "ekf":
                sq_err += np.sum((obs[:2] - info["true_state"][:2]) ** 2)
                n += 2
            done = term or trunc
            if hist is not None and not done:
                hist.push_obs(obs)
        rows.append({
            "agent": agent_name, "noise": noise, "seed": seed, "episode": seed0 + ep,
            "return": round(total, 2), "landed": int(total >= 200), "crashed": int(last_r == -100),
            "fuel": round(fuel, 2), "ekf_rmse": round(float(np.sqrt(sq_err / n)), 4) if n else "",
        })
    env.close()
    return rows


if __name__ == "__main__":
    paths = sys.argv[1:]
    if not paths:
        sys.exit("usage: python -m eval.heldout models/C_*.pt")
    all_rows = []
    print(f"{'model':28s} {'mean':>8s} {'std':>7s} {'landed':>7s} {'crashed':>8s}")
    for p in sorted(paths):
        rows = evaluate(p)
        all_rows += rows
        R = np.array([r["return"] for r in rows])
        print(f"{os.path.basename(p):28s} {R.mean():8.1f} {R.std():7.1f} "
              f"{sum(r['landed'] for r in rows):6d}% {sum(r['crashed'] for r in rows):7d}%")
    os.makedirs("results", exist_ok=True)
    out = "results/heldout.csv"
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()))
        w.writeheader()
        w.writerows(all_rows)
    print("saved", out)
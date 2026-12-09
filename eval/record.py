"""Record one test episode of a trained model as a GIF (for the presentation).

Usage:  python -m eval.record models/C-asym_high_1.pt --seed 1004
Writes  results/clips/<model>_seed<seed>.gif and prints the return.
Use the same --seed for every agent so the clips show the same episode.
Works for A, B, C and D: it flies each model exactly the way eval/heldout.py does.
"""
import argparse
import os

import gymnasium as gym
import numpy as np
from PIL import Image

import config
from envs.noisy_wrapper import NoisySensorWrapper
from envs.ekf_wrapper import EKFWrapper
from eval.heldout import MODE, parse, _load_pilot, _action


def make_render_env(obs_mode, noise):
    env = gym.make(config.ENV_ID, render_mode="rgb_array")
    if obs_mode in ("noisy", "ekf"):
        sx, sy, sa = config.NOISE[noise]
        env = NoisySensorWrapper(env, sx, sy, sa)
        if obs_mode == "ekf":
            env = EKFWrapper(env, sx, sy, sa)
    return env


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--seed", type=int, default=1004)
    ap.add_argument("--seconds", type=float, default=6.0, help="longest clip; longer episodes are sped up to fit")
    a = ap.parse_args()

    agent_name, noise, _ = parse(a.model)
    env = make_render_env(MODE[agent_name], noise)
    pilot = _load_pilot(a.model, env, agent_name)

    obs, info = env.reset(seed=a.seed)
    hist = None
    if agent_name == "D":
        from agents.distill import History
        hist = History()
        hist.push_obs(obs)

    frames, total, done, k, r = [], 0.0, False, 0, 0.0
    while not done:
        if k % 2 == 0:  # the game runs at 50 steps/s, so every 2nd step = 25 fps real time
            frames.append(Image.fromarray(env.render()))
        action = _action(pilot, obs, hist, agent_name)
        obs, r, term, trunc, info = env.step(action)
        if hist is not None:
            hist.push_action(action)
        total += r
        done = term or trunc
        if hist is not None and not done:
            hist.push_obs(obs)
        k += 1
    frames.append(Image.fromarray(env.render()))
    env.close()

    max_frames = int(a.seconds * 25) - 12  # leave room to hold the last frame
    if len(frames) > max_frames:  # speed up long episodes so the clip stays short
        idx = np.linspace(0, len(frames) - 1, max_frames).round().astype(int)
        frames = [frames[i] for i in idx]
    frames += [frames[-1]] * 12  # hold the final frame for about half a second

    os.makedirs("results/clips", exist_ok=True)
    out = f"results/clips/{os.path.basename(a.model)[:-3]}_seed{a.seed}.gif"
    frames[0].save(out, save_all=True, append_images=frames[1:], duration=40, loop=0)
    outcome = "landed" if total >= 200 else ("crashed" if r == -100 else "neither")
    print(f"{out}: return {total:.1f} ({outcome}), {k} steps, {len(frames) * 0.04:.1f} s clip")


if __name__ == "__main__":
    main()
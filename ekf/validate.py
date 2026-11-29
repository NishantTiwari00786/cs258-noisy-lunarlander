"""N4 (Nishant): EKF validation, estimate vs truth plots and RMSE per noise level."""

import csv
import numpy as np
import gymnasium as gym
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from gymnasium.envs.box2d.lunar_lander import heuristic
import config
from envs.noisy_wrapper import NoisySensorWrapper
from ekf.ekf import EKF

NAMES = ["x", "y", "vx", "vy", "angle", "spin"]


def run(level, episodes=50, seed0=1000):
    sx, sy, sa = config.NOISE[level]
    env = NoisySensorWrapper(gym.make(config.ENV_ID), sx, sy, sa)
    ekf = EKF(max(sx, 1e-4), max(sy, 1e-4), max(sa, 1e-4))   # tiny floor so "none" noise doesn't divide by zero
    rows = []
    for ep in range(episodes):
        obs, info = env.reset(seed=seed0 + ep)
        ekf.reset(obs)
        done, k, touched = False, 0, False
        while not done:
            action = heuristic(env.unwrapped, info["true_state"])   # pilot flies on the truth; the EKF only sees noise
            new_obs, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated
            k += 1
            contact = obs[3] > 0 or obs[4] > 0 or new_obs[3] > 0 or new_obs[4] > 0
            ekf.predict(action, contact)
            ekf.update(new_obs)
            ekf.ground_update(new_obs[3] > 0, new_obs[4] > 0)
            touched = touched or contact
            ts = info["true_state"]
            phase = 0 if not touched else (1 if contact else 2)   # 0 = in air before touchdown, 1 = touching, 2 = after a bounce
            rows.append([ep, k, phase, *ts[:6], *new_obs[:3], *ekf.s])
            obs = new_obs
    return np.array(rows)


def rmse(a, b):
    return np.sqrt(np.mean((a - b) ** 2, axis=0))


def summarize(level, R):
    k, phase = R[:, 1], R[:, 2]
    true, raw, est = R[:, 3:9], R[:, 9:12], R[:, 12:18]
    warm = k > 20                                            # skip the first 20 steps while velocity is still unknown
    out = {"level": level}
    out.update({f"raw_{n}": v for n, v in zip(["x", "y", "angle"], rmse(raw[warm], true[warm][:, [0, 1, 4]]))})
    out.update({f"ekf_air_{n}": v for n, v in zip(NAMES, rmse(est[warm & (phase == 0)], true[warm & (phase == 0)]))})
    out.update({f"ekf_all_{n}": v for n, v in zip(NAMES, rmse(est[warm], true[warm]))})
    return out


def plot_episode(R, level, ep=0, path="results/ekf_episode.png"):
    E = R[R[:, 0] == ep]
    t = E[:, 1]
    fig, axes = plt.subplots(3, 1, figsize=(8, 8), sharex=True)
    for ax, (name, ti, ri) in zip(axes, [("y (height)", 4, 10), ("vy (never measured)", 6, None), ("spin (never measured)", 8, None)]):
        ax.plot(t, E[:, ti], color="C0", label="true", linewidth=2)
        if ri is not None:
            ax.plot(t, E[:, ri], ".", color="C1", markersize=3, alpha=0.5, label="noisy reading")
        ax.plot(t, E[:, ti + 9], color="C2", label="EKF estimate")
        ax.set_ylabel(name)
        ax.legend(loc="best", fontsize=8)
    axes[-1].set_xlabel("step")
    fig.suptitle(f"EKF on one landing, noise level: {level}")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    print("saved", path)


if __name__ == "__main__":
    results = []
    for level in ["none", "low", "med", "high"]:
        R = run(level)
        s = summarize(level, R)
        results.append(s)
        print(f"{level:5s} raw(x,y,angle)={np.round([s['raw_x'], s['raw_y'], s['raw_angle']], 4)}  "
              f"EKF in-air(x,y,vx,vy,angle,spin)={np.round([s['ekf_air_' + n] for n in NAMES], 4)}")
        if level == "med":
            plot_episode(R, level)
    with open("results/ekf_validation.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(results[0].keys()))
        w.writeheader()
        w.writerows(results)
    print("saved results/ekf_validation.csv")
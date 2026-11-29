"""N4 (Nishant): can the hand-written pilot land using the EKF's estimates instead of the true state?"""
import numpy as np
import gymnasium as gym
from gymnasium.envs.box2d.lunar_lander import heuristic
import config
from envs.noisy_wrapper import NoisySensorWrapper
from ekf.ekf import EKF


def landing_rate(level, pilot_input, episodes=100, seed0=1000):
    sx, sy, sa = config.NOISE[level]
    env = NoisySensorWrapper(gym.make(config.ENV_ID), sx, sy, sa)
    ekf = EKF(max(sx, 1e-4), max(sy, 1e-4), max(sa, 1e-4))
    returns = []
    for ep in range(episodes):
        obs, info = env.reset(seed=seed0 + ep)
        ekf.reset(obs)
        done, total = False, 0.0
        while not done:
            if pilot_input == "true":
                s = info["true_state"]                          # perfect information
            else:
                s = np.array([*ekf.s[:6], obs[3], obs[4]])      # EKF estimate + leg flags
            action = heuristic(env.unwrapped, s)
            new_obs, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated
            total += reward
            contact = obs[3] > 0 or obs[4] > 0 or new_obs[3] > 0 or new_obs[4] > 0
            ekf.predict(action, contact)
            ekf.update(new_obs)
            ekf.ground_update(new_obs[3] > 0, new_obs[4] > 0)
            obs = new_obs
        returns.append(total)
    returns = np.array(returns)
    return (returns >= 200).mean(), returns.mean()


if __name__ == "__main__":
    for level in ["none", "low", "med", "high"]:
        t = landing_rate(level, "true")
        e = landing_rate(level, "ekf")
        print(f"{level:5s} true state: landed {100*t[0]:3.0f}% (mean {t[1]:6.1f})   "
              f"EKF: landed {100*e[0]:3.0f}% (mean {e[1]:6.1f})")
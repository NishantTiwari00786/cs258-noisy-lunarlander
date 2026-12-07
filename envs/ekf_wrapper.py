"""N5 (Nishant): runs the EKF inside each env step. Obs = 6 estimates + 2 leg flags."""

import numpy as np
import gymnasium as gym
from ekf.ekf import EKF


class EKFWrapper(gym.Wrapper):
    """Sits on top of NoisySensorWrapper. Runs the EKF and returns
    [x, y, vx, vy, angle, spin, left_leg, right_leg]."""

    def __init__(self, env, sigma_x, sigma_y, sigma_angle):
        super().__init__(env)
        self.ekf = EKF(max(sigma_x, 1e-4), max(sigma_y, 1e-4), max(sigma_angle, 1e-4))  # floor so "none" noise doesn't divide by zero

        low = np.array([-np.inf] * 6 + [0, 0], dtype=np.float32)   # estimates unbounded, legs 0..1
        high = np.array([np.inf] * 6 + [1, 1], dtype=np.float32)
        self.observation_space = gym.spaces.Box(low=low, high=high, dtype=np.float32)

        self.prev_legs = np.zeros(2)   # legs from the previous step

    def _make_obs(self, obs):
        # 6 filter estimates + 2 legs from the noisy reading
        return np.concatenate([self.ekf.s, obs[3:5]]).astype(np.float32)

    def reset(self, *, seed=None, options=None):
        obs, info = self.env.reset(seed=seed, options=options)
        self.ekf.reset(obs)                  # start the filter from the first reading
        self.prev_legs = obs[3:5].copy()
        return self._make_obs(obs), info

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)

        # contact if any leg was down before OR after this step (same rule as sysid)
        contact = bool(self.prev_legs.any() or obs[3] > 0 or obs[4] > 0)

        self.ekf.predict(action, contact)    # physics forward one step
        self.ekf.update(obs)                 # correct with noisy x, y, angle
        self.ekf.ground_update(obs[3] > 0, obs[4] > 0)

        self.prev_legs = obs[3:5].copy()
        return self._make_obs(obs), reward, terminated, truncated, info
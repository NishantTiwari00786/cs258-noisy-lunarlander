"""Tests for the N5 EKF wrapper. Run with: python -m tests.test_ekf_wrapper"""

import numpy as np
import gymnasium as gym
from gymnasium.envs.box2d.lunar_lander import heuristic
import config
from envs.noisy_wrapper import NoisySensorWrapper
from envs.ekf_wrapper import EKFWrapper


def make(level):
    sx, sy, sa = config.NOISE[level]
    return EKFWrapper(NoisySensorWrapper(gym.make(config.ENV_ID), sx, sy, sa), sx, sy, sa)


def test_shapes():
    env = make("med")
    obs, info = env.reset(seed=0)
    assert obs.shape == (8,) and obs.dtype == np.float32
    assert env.observation_space.contains(obs)
    obs, *_ = env.step(0)
    assert obs.shape == (8,)
    print("ok shapes")


def test_true_state_passes_through():
    env = make("med")
    obs, info = env.reset(seed=0)
    assert "true_state" in info
    obs, r, term, trunc, info = env.step(0)
    assert "true_state" in info
    print("ok true_state in info")


def test_legs_match_truth():
    env = make("med")
    obs, info = env.reset(seed=0)
    done = False
    while not done:
        obs, r, term, trunc, info = env.step(env.action_space.sample())
        assert np.array_equal(obs[6:8], info["true_state"][6:8])
        done = term or trunc
    print("ok legs match truth")


def test_full_episode_no_nan():
    for level in ["none", "low", "med", "high"]:
        env = make(level)
        obs, info = env.reset(seed=1)
        done = False
        while not done:
            obs, r, term, trunc, info = env.step(env.action_space.sample())
            assert np.all(np.isfinite(obs)), f"NaN/inf at level {level}"
            done = term or trunc
    print("ok no NaN at any noise level")


def test_estimate_beats_raw_noise():
    # heuristic pilot flies on truth; the wrapper's x,y should be closer to truth than the noise sigma
    env = make("med")
    sigma = config.NOISE["med"][0]
    errs = []
    for ep in range(5):
        obs, info = env.reset(seed=100 + ep)
        done, k = False, 0
        while not done:
            action = heuristic(env.unwrapped, info["true_state"])
            obs, r, term, trunc, info = env.step(action)
            k += 1
            if k > 20:
                errs.append(obs[:2] - info["true_state"][:2])
            done = term or trunc
    rmse = np.sqrt(np.mean(np.square(errs)))
    assert rmse < sigma, f"EKF rmse {rmse:.4f} not below noise {sigma}"
    print(f"ok EKF x,y rmse {rmse:.4f} < raw noise {sigma}")


if __name__ == "__main__":
    test_shapes()
    test_true_state_passes_through()
    test_legs_match_truth()
    test_full_episode_no_nan()
    test_estimate_beats_raw_noise()
    print("all passed")
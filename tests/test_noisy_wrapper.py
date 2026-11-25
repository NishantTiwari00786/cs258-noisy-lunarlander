"""Tests for N1: the noisy sensor wrapper. Run from the repo root: python -m tests.test_noisy_wrapper"""
import numpy as np
import gymnasium as gym
from envs.noisy_wrapper import NoisySensorWrapper

ENV_ID = "LunarLander-v3"
AGENT_IDX = [0, 1, 4, 6, 7]  # x, y, angle, left leg, right leg


def make(sx, sy, sa):
    return NoisySensorWrapper(gym.make(ENV_ID), sx, sy, sa)


def test_shapes():
    env = make(0.05, 0.05, 0.05)
    obs, info = env.reset(seed=0)
    assert obs.shape == (5,), f"reset obs shape {obs.shape}"
    assert info["true_state"].shape == (8,), "reset true_state shape"
    obs, reward, terminated, truncated, info = env.step(0)
    assert obs.shape == (5,), f"step obs shape {obs.shape}"
    assert info["true_state"].shape == (8,), "step true_state shape"
    assert env.observation_space.shape == (5,), "observation_space shape"
    print("test_shapes passed")


def test_zero_noise_matches_truth():
    env = make(0.0, 0.0, 0.0)
    obs, info = env.reset(seed=0)
    assert np.allclose(obs, info["true_state"][AGENT_IDX]), "reset: zero noise should equal the truth"
    for _ in range(50):
        obs, reward, terminated, truncated, info = env.step(env.action_space.sample())
        assert np.allclose(obs, info["true_state"][AGENT_IDX]), "step: zero noise should equal the truth"
        if terminated or truncated:
            break
    print("test_zero_noise_matches_truth passed")


def test_true_state_is_a_copy():
    env = make(0.05, 0.05, 0.05)
    obs, info = env.reset(seed=0)
    true_before = info["true_state"].copy()
    obs += 100.0  # changing what the agent sees must not change the stored truth
    assert np.array_equal(info["true_state"], true_before), "true_state changed when obs changed"
    print("test_true_state_is_a_copy passed")


def test_same_seed_same_noise():
    env = make(0.05, 0.05, 0.05)
    a, _ = env.reset(seed=5)
    a_steps = [env.step(0)[0] for _ in range(10)]
    b, _ = env.reset(seed=5)
    b_steps = [env.step(0)[0] for _ in range(10)]
    assert np.array_equal(a, b), "same seed gave different reset noise"
    assert all(np.array_equal(x, y) for x, y in zip(a_steps, b_steps)), "same seed gave different step noise"
    c, _ = env.reset(seed=6)
    assert not np.array_equal(a, c), "different seeds gave identical noise"
    print("test_same_seed_same_noise passed")


def test_noise_size():
    sigmas = np.array([0.1, 0.2, 0.05])  # x, y, angle on purpose different
    env = make(*sigmas)
    obs, info = env.reset(seed=0)
    diffs = []
    for _ in range(3000):
        diffs.append(obs[:3] - info["true_state"][[0, 1, 4]])
        obs, reward, terminated, truncated, info = env.step(env.action_space.sample())
        if terminated or truncated:
            obs, info = env.reset()
    measured = np.std(np.array(diffs), axis=0)
    assert np.allclose(measured, sigmas, rtol=0.1), f"measured noise {measured} vs set {sigmas}"
    print(f"test_noise_size passed (measured {np.round(measured, 3)}, set {sigmas})")


if __name__ == "__main__":
    test_shapes()
    test_zero_noise_matches_truth()
    test_true_state_is_a_copy()
    test_same_seed_same_noise()
    test_noise_size()
    print("All wrapper tests passed")
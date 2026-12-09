"""The asymmetric trainer keeps the true state out of the pilot network.

Run with: python -m tests.test_ppo_asym
"""
import os

import gymnasium as gym
import numpy as np
import torch

from agents.ppo import make_env
from agents.ppo_asym import Args, AsymAgent, train, true_states


def _vec(mode, noise, n=2, seed=0):
    envs = gym.vector.SyncVectorEnv(
        [make_env("LunarLander-v3", i, False, "asym-test", mode, noise) for i in range(n)],
        autoreset_mode=gym.vector.AutoresetMode.SAME_STEP,
    )
    obs, infos = envs.reset(seed=seed)
    return envs, obs, infos


def test_true_state_survives_autoreset():
    envs, obs, infos = _vec("noisy", "med", n=2, seed=1)
    done = np.zeros(2, dtype=bool)
    for _ in range(1500):
        obs, _, term, trunc, infos = envs.step(np.array([2, 2]))
        state = true_states(obs, infos)
        assert obs.shape == (2, 5) and state.shape == (2, 8)
        done = np.logical_or(done, np.logical_or(term, trunc))
        if done.all():
            break
    assert done.all(), "no episode finished, so autoreset was not checked"
    envs.close()
    print("ok true state stays batched across autoreset")


def test_true_state_is_available_and_separate():
    envs, obs, infos = _vec("noisy", "high")
    state = true_states(obs, infos)
    assert obs.shape == (2, 5)
    assert state.shape == (2, 8)
    assert not np.allclose(obs, state[:, [0, 1, 4, 6, 7]])
    envs.close()

    envs, obs, infos = _vec("ekf", "high")
    state = true_states(obs, infos)
    assert obs.shape == (2, 8) and state.shape == (2, 8)
    assert not np.allclose(obs, state)
    envs.close()

    envs, obs, infos = _vec("true", "none")
    state = true_states(obs, infos)
    assert state.shape == (2, 8)
    assert np.allclose(obs, state)
    envs.close()
    print("ok true state is separate from the pilot observation")


def test_actor_ignores_true_state():
    agent = AsymAgent(obs_dim=5, state_dim=8, n_actions=4)
    obs = torch.randn(4, 5)
    state = torch.randn(4, 8)
    action, logprob, entropy, value = agent.get_action_and_value(obs, state)
    _, logprob2, entropy2, value2 = agent.get_action_and_value(obs, state + 10, action=action)
    assert torch.allclose(logprob, logprob2)
    assert torch.allclose(entropy, entropy2)
    assert not torch.allclose(value, value2)
    assert agent.actor[0].weight.shape == (64, 5)
    assert agent.critic[0].weight.shape == (64, 8)
    print("ok actor ignores the true state")


def _short(mode, noise, actor_in):
    path = train(Args(
        obs_mode=mode,
        noise=noise,
        seed=9,
        total_timesteps=256,
        num_envs=2,
        num_steps=64,
        num_minibatches=2,
        update_epochs=2,
        eval_every=2,
        val_episodes=1,
        val_seed0=2100,
        cuda=False,
    ))
    try:
        sd = torch.load(path, map_location="cpu", weights_only=True)
        assert tuple(sd["actor.0.weight"].shape) == (64, actor_in)
        assert tuple(sd["critic.0.weight"].shape) == (64, 8)
    finally:
        if os.path.exists(path):
            os.remove(path)
    print(f"ok short {mode} update, actor_in={actor_in}")


if __name__ == "__main__":
    test_true_state_is_available_and_separate()
    test_true_state_survives_autoreset()
    test_actor_ignores_true_state()
    _short("noisy", "high", 5)
    _short("ekf", "high", 8)
    _short("true", "none", 8)
    print("all asymmetric tests passed")

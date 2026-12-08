# S2: asymmetric actor-critic PPO.
# The actor is the pilot and only receives the observation for --obs-mode
# (true 8, noisy 5, or EKF 8). The critic is the coach and always reads the
# true 8-d state from info["true_state"]. The actor network never receives that
# vector. At obs-mode true the observation is the true state, so both see it.
import os
import random
import time
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import tyro
from torch.distributions.categorical import Categorical
from torch.utils.tensorboard import SummaryWriter

from agents.ppo import layer_init, make_env, validate


@dataclass
class Args:
    exp_name: str = os.path.basename(__file__)[: -len(".py")]
    """the name of this experiment"""
    seed: int = 1
    """seed of the experiment"""
    torch_deterministic: bool = True
    """if toggled, `torch.backends.cudnn.deterministic=False`"""
    cuda: bool = True
    """if toggled, cuda will be enabled by default"""
    track: bool = False
    """if toggled, this experiment will be tracked with Weights and Biases"""
    wandb_project_name: str = "cleanRL"
    """the wandb's project name"""
    wandb_entity: str = None
    """the entity (team) of wandb's project"""
    capture_video: bool = False
    """whether to capture videos of the agent performances (check out `videos` folder)"""

    env_id: str = "LunarLander-v3"
    """the id of the environment"""
    obs_mode: str = "noisy"
    """what the actor sees: true | noisy | ekf. The critic always sees the true state."""
    noise: str = "med"
    """noise level from config.NOISE: none | low | med | high"""
    total_timesteps: int = 1000000
    """total timesteps of the experiments"""
    learning_rate: float = 2.5e-4
    """the learning rate of the optimizer"""
    num_envs: int = 4
    """the number of parallel game environments"""
    num_steps: int = 128
    """the number of steps to run in each environment per policy rollout"""
    anneal_lr: bool = True
    """Toggle learning rate annealing for policy and value networks"""
    gamma: float = 0.99
    """the discount factor gamma"""
    gae_lambda: float = 0.95
    """the lambda for the general advantage estimation"""
    num_minibatches: int = 4
    """the number of mini-batches"""
    update_epochs: int = 4
    """the K epochs to update the policy"""
    norm_adv: bool = True
    """Toggles advantages normalization"""
    clip_coef: float = 0.2
    """the surrogate clipping coefficient"""
    clip_vloss: bool = True
    """Toggles whether or not to use a clipped loss for the value function, as per the paper."""
    ent_coef: float = 0.01
    """coefficient of the entropy"""
    vf_coef: float = 0.5
    """coefficient of the value function"""
    max_grad_norm: float = 0.5
    """the maximum norm for the gradient clipping"""
    target_kl: float = None
    """the target KL divergence threshold"""
    eval_every: int = 25
    """run the validation check every this many iterations"""
    val_seed0: int = 2000
    """first validation seed; never the 1000-1099 test seeds"""
    val_episodes: int = 20
    """number of validation episodes per check"""
    init_checkpoint: str = ""
    """optional weights to load before training"""

    batch_size: int = 0
    """the batch size (computed in runtime)"""
    minibatch_size: int = 0
    """the mini-batch size (computed in runtime)"""
    num_iterations: int = 0
    """the number of iterations (computed in runtime)"""


def true_states(obs, infos):
    """Batched true state aligned with obs. Plain LunarLander has no info key, and the obs is already the true state."""
    obs = np.asarray(obs, dtype=np.float32)
    if isinstance(infos, dict) and "true_state" in infos:
        state = np.asarray(infos["true_state"], dtype=np.float32)
        if state.ndim == 1 and state.shape == (8,) and obs.shape[0] == 1:
            state = state.reshape(1, 8)
        if state.shape == (obs.shape[0], 8):
            return state
    if obs.shape[-1] != 8:
        raise RuntimeError(f"missing true_state for observations of shape {obs.shape}")
    return obs


class AsymAgent(nn.Module):
    """Actor reads the pilot's observation. Critic reads the 8-d true state."""

    def __init__(self, obs_dim, state_dim, n_actions):
        super().__init__()
        self.obs_dim = int(obs_dim)
        self.state_dim = int(state_dim)
        self.critic = nn.Sequential(
            layer_init(nn.Linear(self.state_dim, 64)),
            nn.Tanh(),
            layer_init(nn.Linear(64, 64)),
            nn.Tanh(),
            layer_init(nn.Linear(64, 1), std=1.0),
        )
        self.actor = nn.Sequential(
            layer_init(nn.Linear(self.obs_dim, 64)),
            nn.Tanh(),
            layer_init(nn.Linear(64, 64)),
            nn.Tanh(),
            layer_init(nn.Linear(64, n_actions), std=0.01),
        )

    def get_value(self, state):
        return self.critic(state)

    def get_action_and_value(self, obs, state, action=None):
        logits = self.actor(obs)
        probs = Categorical(logits=logits)
        if action is None:
            action = probs.sample()
        return action, probs.log_prob(action), probs.entropy(), self.critic(state)


def train(args):
    import gymnasium as gym

    args.batch_size = int(args.num_envs * args.num_steps)
    args.minibatch_size = int(args.batch_size // args.num_minibatches)
    args.num_iterations = args.total_timesteps // args.batch_size
    run_name = f"{args.env_id}__{args.exp_name}__{args.obs_mode}__{args.noise}__{args.seed}__{int(time.time())}"
    if args.track:
        import wandb

        wandb.init(
            project=args.wandb_project_name,
            entity=args.wandb_entity,
            sync_tensorboard=True,
            config=vars(args),
            name=run_name,
            monitor_gym=True,
            save_code=True,
        )
    writer = SummaryWriter(f"runs/{run_name}")
    writer.add_text(
        "hyperparameters",
        "|param|value|\n|-|-|\n%s" % ("\n".join([f"|{key}|{value}|" for key, value in vars(args).items()])),
    )

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.backends.cudnn.deterministic = args.torch_deterministic

    device = torch.device("cuda" if torch.cuda.is_available() and args.cuda else "cpu")

    envs = gym.vector.SyncVectorEnv(
        [make_env(args.env_id, i, args.capture_video, run_name, args.obs_mode, args.noise) for i in range(args.num_envs)],
        autoreset_mode=gym.vector.AutoresetMode.SAME_STEP,
    )
    assert isinstance(envs.single_action_space, gym.spaces.Discrete), "only discrete action space is supported"

    obs_dim = int(np.prod(envs.single_observation_space.shape))
    n_actions = int(envs.single_action_space.n)
    agent = AsymAgent(obs_dim, 8, n_actions).to(device)
    optimizer = optim.Adam(agent.parameters(), lr=args.learning_rate, eps=1e-5)

    base = {"true": "A", "noisy": "B", "ekf": "C"}[args.obs_mode]
    agent_name = f"{base}-asym"
    noise_name = "none" if args.obs_mode == "true" else args.noise
    os.makedirs("models", exist_ok=True)
    best_path = f"models/{agent_name}_{noise_name}_{args.seed}.pt"
    val_env = make_env(args.env_id, 0, False, run_name, args.obs_mode, args.noise)()
    best_val = -float("inf")
    if args.init_checkpoint:
        agent.load_state_dict(torch.load(args.init_checkpoint, map_location=device, weights_only=True))
        print(f"loaded {args.init_checkpoint}")
        best_val = validate(agent, val_env, args.val_seed0, args.val_episodes, device)
        torch.save(agent.state_dict(), best_path)
        print(f"initial val_return={best_val:.1f}, saved {best_path}")

    obs = torch.zeros((args.num_steps, args.num_envs, obs_dim), device=device)
    states = torch.zeros((args.num_steps, args.num_envs, 8), device=device)
    actions = torch.zeros((args.num_steps, args.num_envs) + envs.single_action_space.shape, device=device)
    logprobs = torch.zeros((args.num_steps, args.num_envs), device=device)
    rewards = torch.zeros((args.num_steps, args.num_envs), device=device)
    dones = torch.zeros((args.num_steps, args.num_envs), device=device)
    values = torch.zeros((args.num_steps, args.num_envs), device=device)

    global_step = 0
    start_time = time.time()
    next_obs_np, infos = envs.reset(seed=args.seed)
    next_state_np = true_states(next_obs_np, infos)
    next_obs = torch.as_tensor(next_obs_np, dtype=torch.float32, device=device)
    next_state = torch.as_tensor(next_state_np, dtype=torch.float32, device=device)
    next_done = torch.zeros(args.num_envs, device=device)
    print(f"asym actor_in={obs_dim} critic_in=8 obs_mode={args.obs_mode} noise={noise_name} device={device}")
    if args.obs_mode == "noisy" and obs_dim != 5:
        raise RuntimeError(f"noisy actor should read 5 sensors, got {obs_dim}")
    if args.obs_mode != "true" and next_obs.shape[-1] == 8 and torch.allclose(next_obs, next_state):
        raise RuntimeError("actor observation equals the true state; the asymmetric split is broken")

    for iteration in range(1, args.num_iterations + 1):
        if args.anneal_lr:
            frac = 1.0 - (iteration - 1.0) / args.num_iterations
            optimizer.param_groups[0]["lr"] = frac * args.learning_rate

        for step in range(0, args.num_steps):
            global_step += args.num_envs
            obs[step] = next_obs
            states[step] = next_state
            dones[step] = next_done

            with torch.no_grad():
                action, logprob, _, value = agent.get_action_and_value(next_obs, next_state)
                values[step] = value.flatten()
            actions[step] = action
            logprobs[step] = logprob

            next_obs_np, reward, terminations, truncations, infos = envs.step(action.cpu().numpy())
            next_state_np = true_states(next_obs_np, infos)
            next_done = np.logical_or(terminations, truncations)
            rewards[step] = torch.as_tensor(reward, dtype=torch.float32, device=device).view(-1)
            next_obs = torch.as_tensor(next_obs_np, dtype=torch.float32, device=device)
            next_state = torch.as_tensor(next_state_np, dtype=torch.float32, device=device)
            next_done = torch.as_tensor(next_done, dtype=torch.float32, device=device)

            if "final_info" in infos and "episode" in infos["final_info"]:
                ep = infos["final_info"]["episode"]
                for i in np.where(infos["final_info"]["_episode"])[0]:
                    print(f"global_step={global_step}, episodic_return={ep['r'][i]}")
                    writer.add_scalar("charts/episodic_return", ep["r"][i], global_step)
                    writer.add_scalar("charts/episodic_length", ep["l"][i], global_step)

        with torch.no_grad():
            next_value = agent.get_value(next_state).reshape(1, -1)
            advantages = torch.zeros_like(rewards)
            lastgaelam = 0
            for t in reversed(range(args.num_steps)):
                if t == args.num_steps - 1:
                    nextnonterminal = 1.0 - next_done
                    nextvalues = next_value
                else:
                    nextnonterminal = 1.0 - dones[t + 1]
                    nextvalues = values[t + 1]
                delta = rewards[t] + args.gamma * nextvalues * nextnonterminal - values[t]
                advantages[t] = lastgaelam = delta + args.gamma * args.gae_lambda * nextnonterminal * lastgaelam
            returns = advantages + values

        b_obs = obs.reshape((-1, obs_dim))
        b_states = states.reshape((-1, 8))
        b_logprobs = logprobs.reshape(-1)
        b_actions = actions.reshape((-1,) + envs.single_action_space.shape)
        b_advantages = advantages.reshape(-1)
        b_returns = returns.reshape(-1)
        b_values = values.reshape(-1)

        b_inds = np.arange(args.batch_size)
        clipfracs = []
        for epoch in range(args.update_epochs):
            np.random.shuffle(b_inds)
            for start in range(0, args.batch_size, args.minibatch_size):
                end = start + args.minibatch_size
                mb_inds = b_inds[start:end]

                _, newlogprob, entropy, newvalue = agent.get_action_and_value(
                    b_obs[mb_inds], b_states[mb_inds], b_actions.long()[mb_inds]
                )
                logratio = newlogprob - b_logprobs[mb_inds]
                ratio = logratio.exp()

                with torch.no_grad():
                    old_approx_kl = (-logratio).mean()
                    approx_kl = ((ratio - 1) - logratio).mean()
                    clipfracs += [((ratio - 1.0).abs() > args.clip_coef).float().mean().item()]

                mb_advantages = b_advantages[mb_inds]
                if args.norm_adv:
                    mb_advantages = (mb_advantages - mb_advantages.mean()) / (mb_advantages.std() + 1e-8)

                pg_loss1 = -mb_advantages * ratio
                pg_loss2 = -mb_advantages * torch.clamp(ratio, 1 - args.clip_coef, 1 + args.clip_coef)
                pg_loss = torch.max(pg_loss1, pg_loss2).mean()

                newvalue = newvalue.view(-1)
                if args.clip_vloss:
                    v_loss_unclipped = (newvalue - b_returns[mb_inds]) ** 2
                    v_clipped = b_values[mb_inds] + torch.clamp(
                        newvalue - b_values[mb_inds],
                        -args.clip_coef,
                        args.clip_coef,
                    )
                    v_loss_clipped = (v_clipped - b_returns[mb_inds]) ** 2
                    v_loss_max = torch.max(v_loss_unclipped, v_loss_clipped)
                    v_loss = 0.5 * v_loss_max.mean()
                else:
                    v_loss = 0.5 * ((newvalue - b_returns[mb_inds]) ** 2).mean()

                entropy_loss = entropy.mean()
                loss = pg_loss - args.ent_coef * entropy_loss + v_loss * args.vf_coef

                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(agent.parameters(), args.max_grad_norm)
                optimizer.step()

            if args.target_kl is not None and approx_kl > args.target_kl:
                break

        y_pred, y_true = b_values.cpu().numpy(), b_returns.cpu().numpy()
        var_y = np.var(y_true)
        explained_var = np.nan if var_y == 0 else 1 - np.var(y_true - y_pred) / var_y

        writer.add_scalar("charts/learning_rate", optimizer.param_groups[0]["lr"], global_step)
        writer.add_scalar("losses/value_loss", v_loss.item(), global_step)
        writer.add_scalar("losses/policy_loss", pg_loss.item(), global_step)
        writer.add_scalar("losses/entropy", entropy_loss.item(), global_step)
        writer.add_scalar("losses/old_approx_kl", old_approx_kl.item(), global_step)
        writer.add_scalar("losses/approx_kl", approx_kl.item(), global_step)
        writer.add_scalar("losses/clipfrac", np.mean(clipfracs), global_step)
        writer.add_scalar("losses/explained_variance", explained_var, global_step)
        print("SPS:", int(global_step / (time.time() - start_time)))
        writer.add_scalar("charts/SPS", int(global_step / (time.time() - start_time)), global_step)

        if iteration % args.eval_every == 0 or iteration == args.num_iterations:
            val = validate(agent, val_env, args.val_seed0, args.val_episodes, device)
            writer.add_scalar("charts/val_return", val, global_step)
            if val > best_val:
                best_val = val
                torch.save(agent.state_dict(), best_path)
                print(f"global_step={global_step}, new best val_return={val:.1f}, saved {best_path}")

    final_path = f"runs/{run_name}/agent.pt"
    torch.save(agent.state_dict(), final_path)
    print(f"saved final weights {final_path}; best val_return={best_val:.1f} in {best_path}")
    val_env.close()
    envs.close()
    writer.close()
    return best_path


if __name__ == "__main__":
    train(tyro.cli(Args))

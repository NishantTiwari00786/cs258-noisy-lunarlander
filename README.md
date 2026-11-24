# CS258: Learning to Land with Noisy Sensors

PPO + EKF vs. teacher-student distillation on LunarLander with noisy observations.
Nishant Tiwari, Simarpal Singh

## Conventions (agree before changing)
- Env: `LunarLander-v3`, discrete actions, default reward
- Noisy obs: noisy x, y, angle + 2 leg flags (5 values)
- True state: `info["true_state"]` (8 values), only for critic, teacher, EKF error
- EKF obs: 6 estimates + 2 leg flags (8 values)
- Student input: last 8 noisy obs + last 8 actions (one-hot), zero-padded
- Seeds: train 1, 2, 3; eval episodes seeded 1000-1099
- Models: `models/{agent}_{noise}_{seed}.pt`, e.g. `C-asym_med_2.pt`
- Results CSV: agent, noise, seed, episode, return, landed, crashed, fuel, ekf_rmse
- Git: one branch per task ID (e.g. `n1-wrapper`), merge to main when it runs end to end

## Layout
envs/    wrappers (N1, N5)
ekf/     system ID, EKF, validation (N2-N4)
agents/  PPO, asymmetric PPO, distillation (S1, S2, S4, S5)
eval/    evaluation (E1)

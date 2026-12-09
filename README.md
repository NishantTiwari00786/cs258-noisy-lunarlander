# CS258: Learning to Land with Noisy Sensors

Kalman filtering vs. teacher-student distillation on Gymnasium's LunarLander, when the agent only gets noisy position and angle readings and never sees its velocity.
Nishant Tiwari, Simarpal Singh · CS 258 Reinforcement Learning, UC Riverside, Fall 2026

## The four agents

| Agent | What the pilot sees | How it is trained |
| --- | --- | --- |
| A · Teacher | True 8-value state | PPO |
| B · Raw PPO | 5 noisy readings (x, y, angle + 2 legs) | PPO, asymmetric critic |
| C · PPO + EKF | EKF estimate of 6 states + 2 legs | PPO, regular or asymmetric critic |
| D · Distilled student | Last 8 noisy readings + last 8 actions | Behavior cloning, then DAgger, from A |

Noise levels (Gaussian std on x, y and angle): none 0.0, low 0.01, medium 0.04, high 0.10.

## Results

Mean return on 100 unseen test episodes (seeds 1000–1099, greedy actions), landing rate in brackets, averaged over 3 training seeds. 200 = solved. Full per-seed table: `results/comparison.csv`.

| Agent | No noise | Low | Medium | High |
| --- | --- | --- | --- | --- |
| A · Teacher | 236 (85%) | – | – | – |
| B · Raw PPO | −162 (0%) | −137 (1%) | −106 (0%) | −85 (0%) |
| C · EKF, regular critic | – | 150 (53%) | 144 (51%) | 173 (66%) |
| C · EKF, asymmetric critic | – | 211 (78%) | 217 (81%) | 211 (78%) |
| D · Distilled student | 234 (86%) | 201 (74%) | 70 (24%) | 10 (8%) |

- The EKF agent is the only one above 200 at every noise level.
- The student matches the teacher without noise but breaks down as noise grows.
- B never lands, even with no noise: the missing velocity is the core problem.
- The asymmetric critic adds about 60 points to C at the same training budget.
- Behavior cloning alone (`D-bc` in `results/heldout_D.csv`) crashes almost every time; DAgger fixes that.

## Setup

```
conda create -n cs258 python=3.11
conda activate cs258
pip install -r requirements.txt
```

Run everything from the repo root with `python -m ...`.

Trained weights are in `checkpoints/`. The scripts read and write `models/` (git-ignored), so copy them first:

```
mkdir -p models data
cp checkpoints/*.pt models/
```

## Reproducing the results

### 1. Tests

```
python -m tests.test_noisy_wrapper
python -m tests.test_ekf_wrapper
python -m tests.test_ppo_asym
python -m tests.test_distill
```

### 2. The EKF (agent C's filter)

```
python -m ekf.sysid          # fit the lander's physics from 20,000 random-action steps -> ekf/physics_params.json
python -m ekf.validate       # EKF accuracy per noise level -> results/ekf_validation.csv, results/ekf_episode.png
python -m ekf.landing_check  # hand-coded pilot flying on the true state vs. on the EKF estimate
```

`ekf/physics_params.json` is already committed, so `ekf.sysid` only needs to run to refit it.

### 3. Training

All PPO runs use 4 environments × 512-step rollouts. The submitted model is the best greedy checkpoint on validation seeds 2000–2019, saved to `models/{agent}_{noise}_{seed}.pt`. Final weights go to `runs/`.

Agent C, regular critic (N7):
```
python -m agents.ppo --obs-mode ekf --noise med --seed 1 --total-timesteps 20000000 --num-steps 512
```

Agent C, asymmetric critic (N6):
```
python -m agents.ppo_asym --obs-mode ekf --noise med --seed 1 --total-timesteps 20000000 --num-steps 512
```

Agent B:
```
python -m agents.ppo_asym --obs-mode noisy --noise med --seed 1 --total-timesteps 20000000 --num-steps 512
```

Agent A (teacher):
```
python -m agents.ppo --obs-mode true --seed 1 --total-timesteps 5000000 --num-steps 512
```
The three teachers needed different budgets to pass 200: seed 1 passed at 5M steps, seed 2 needed 20M, and seed 3 was trained further from its best checkpoint with `--init-checkpoint`.

Agent D (behavior cloning, then 4 DAgger rounds):
```
python -m agents.distill --noise med --seed 1 --teacher models/A_none_1.pt
```
Saves `models/D-bc_{noise}_{seed}.pt` (cloning only) and `models/D_{noise}_{seed}.pt` (after DAgger).

Repeat each command for `--noise low|med|high` and `--seed 1|2|3`. Many runs fit on one laptop at once if each gets one CPU thread:
```
OMP_NUM_THREADS=1 python -m agents.ppo ... &
```

### 4. Evaluation

```
python -m eval.heldout models/C-asym_*.pt   # any mix of A, B, C, C-asym and D files; writes results/heldout.csv
python -m eval.compare                      # builds results/comparison.csv from the per-agent result files
```

### 5. Landing clips

```
python -m eval.record models/C-asym_high_1.pt --seed 1002
```
Writes a GIF of at most 6 seconds to `results/clips/`. Use the same `--seed` for every agent to compare them on the same episode.

## Layout

```
config.py      shared settings: environment, noise levels, seeds, history length
envs/          noisy sensor wrapper (N1), EKF wrapper (N5)
ekf/           system identification, EKF, validation, landing check (N2–N4)
agents/        PPO (A, C), asymmetric-critic PPO (B, C-asym), distillation (D)
eval/          held-out evaluation, comparison table, clip recorder
checkpoints/   trained weights for every agent, noise level and seed
results/       evaluation CSVs, EKF validation plot, landing clips
tests/         unit tests
```

## Conventions

- Env: `LunarLander-v3`, discrete actions, default reward
- Noisy obs: noisy x, y, angle + 2 leg flags (5 values)
- True state: `info["true_state"]` (8 values), only for critics, the teacher and EKF error
- EKF obs: 6 estimates + 2 leg flags (8 values)
- Student input: last 8 noisy obs + last 8 actions (one-hot), zero-padded
- Seeds: train 1, 2, 3; validation 2000+; test 1000–1099 (never used for training or model selection)
- Models: `models/{agent}_{noise}_{seed}.pt`, e.g. `C-asym_med_2.pt`

PPO code adapted from [CleanRL](https://github.com/vwxyzjn/cleanrl) (MIT License).
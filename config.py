"""Shared settings. Everyone imports from here so we never disagree on values."""
ENV_ID = "LunarLander-v3"
NOISE = {"low": None, "med": None, "high": None}  # Gaussian std, set after the first noise test
TRAIN_SEEDS = [1, 2, 3]
EVAL_SEEDS = list(range(1000, 1100))
HISTORY_LEN = 8  # student input: last 8 noisy obs + last 8 actions

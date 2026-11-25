"""Shared settings. Everyone imports from here so we never disagree on values."""
ENV_ID = "LunarLander-v3"
NOISE = {"low": None, "med": None, "high": None}  # Gaussian std, set after the first noise test
TRAIN_SEEDS = [1, 2, 3]
EVAL_SEEDS = list(range(1000, 1100))
HISTORY_LEN = 8  # student input: last 8 noisy obs + last 8 actions
NOISE = {
    "none": (0.0, 0.0, 0.0),
    "low":  (0.01, 0.01, 0.01),
    "med":  (0.04, 0.04, 0.04),
    "high": (0.10, 0.10, 0.10),
}  # (sigma_x, sigma_y, sigma_angle) in observation units; first guess, recheck after agent B runs
"""Chapter 5 comparison. One row per pilot, noise level, and seed.

Reads the official greedy scores on flights 1000-1099. Does not rescore.
B is the saved-checkpoint summary. A, C, C-asym, and D are per-flight files.
D-bc rows are left out. C at 40M is left out, because that budget is twice the others.

Usage: python -m eval.compare
"""
import csv
import math
import os
from collections import defaultdict

NOISE_ORDER = {"none": 0, "low": 1, "med": 2, "high": 3}
AGENT_ORDER = {"A": 0, "B": 1, "C": 2, "C-asym": 3, "D": 4}


def _rows(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def _from_flights(path, agent_keep=None):
    grouped = defaultdict(list)
    landed = defaultdict(int)
    crashed = defaultdict(int)
    for row in _rows(path):
        agent = row["agent"]
        if agent_keep is not None and agent not in agent_keep:
            continue
        key = (agent, row["noise"], int(row["seed"]))
        grouped[key].append(float(row["return"]))
        landed[key] += int(row["landed"])
        crashed[key] += int(row["crashed"])
    out = []
    for key, values in grouped.items():
        n = len(values)
        mean = sum(values) / n
        var = sum((v - mean) ** 2 for v in values) / (n - 1)
        sem = math.sqrt(var) / math.sqrt(n)
        ordered = sorted(values)
        mid = ordered[n // 2] if n % 2 else (ordered[n // 2 - 1] + ordered[n // 2]) / 2
        agent, noise, seed = key
        out.append({
            "agent": agent, "noise": noise, "seed": seed, "n": n,
            "mean": round(mean, 2), "ci_low": round(mean - 1.96 * sem, 2),
            "ci_high": round(mean + 1.96 * sem, 2), "median": round(mid, 2),
            "landed": landed[key], "crashed": crashed[key], "passes": int(mean >= 200),
        })
    return out


def _from_b(path):
    out = []
    for row in _rows(path):
        if row["kind"] != "checkpoint":
            continue
        mean = float(row["mean"])
        out.append({
            "agent": "B", "noise": row["noise"], "seed": int(row["seed"]), "n": 100,
            "mean": round(mean, 2), "ci_low": round(float(row["ci_low"]), 2),
            "ci_high": round(float(row["ci_high"]), 2), "median": round(float(row["median"]), 2),
            "landed": int(row["landed"]), "crashed": int(row["crashed"]),
            "passes": int(mean >= 200),
        })
    return out


def load():
    rows = []
    rows += _from_flights("results/heldout_A.csv", {"A"})
    rows += _from_b("results/heldout_B_asym.csv")
    rows += _from_flights("results/heldout_C_20M_best.csv", {"C"})
    rows += _from_flights("results/heldout_Casym_20M_best.csv", {"C-asym"})
    rows += _from_flights("results/heldout_D.csv", {"D"})
    rows.sort(key=lambda r: (AGENT_ORDER[r["agent"]], NOISE_ORDER[r["noise"]], r["seed"]))
    return rows


def main():
    os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    rows = load()
    os.makedirs("results", exist_ok=True)
    out = "results/comparison.csv"
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"{'agent':8s} {'noise':6s} {'seed':>4s} {'mean':>8s} {'95% interval':>22s} {'landed':>7s} {'crashed':>8s}")
    for r in rows:
        span = f"{r['ci_low']:.1f} to {r['ci_high']:.1f}"
        print(f"{r['agent']:8s} {r['noise']:6s} {r['seed']:4d} {r['mean']:8.1f} {span:>22s} {r['landed']:7d} {r['crashed']:8d}")
    print("saved", out)


if __name__ == "__main__":
    main()

import csv
import math
import sys

sys.dont_write_bytecode = True
import run_bspline as pilot
import numpy as np
from scipy.special import ndtr, ndtri, roots_hermitenorm

OUTPUT = pilot.HERE / "output_oracle"


def oracle_features(z):
    eps = np.finfo(float).eps
    mu = ndtri(np.clip(z / 2, eps, 1 - eps)).sum(axis=1, keepdims=True) / 9
    scale_z = ndtr(z.mean(axis=1, keepdims=True) - 1)
    nodes, weights = roots_hermitenorm(48)
    g10 = mu + math.sqrt(5 / 9) * nodes
    x2 = 2 * ndtr(g10)

    # Split at G9 = 0 analytically conditional on G10, then integrate over G10.
    mean9 = mu + (g10 - mu) / 10
    p1 = ndtr(mean9 / math.sqrt(11 / 20))
    sigma0 = x2 / 2 + scale_z
    w0 = (1 - p1) / sigma0
    w1 = p1 / (sigma0 + 0.5)
    total = w0 + w1
    numerators = np.column_stack((w1 @ weights, (x2 * total) @ weights))
    return numerators / (total @ weights)[:, None]


def summarize(config):
    summary = []
    for n in config["sample_sizes"]:
        rows = []
        for path in sorted(OUTPUT.glob(f"n_{n}/rep_*.csv")):
            with path.open(newline="") as stream:
                rows.extend(csv.DictReader(stream))
        count = len(rows)
        if not count:
            continue
        scale = math.sqrt(int(n * config["train_fraction"]))
        for j, truth in enumerate(config["theta_true"], 1):
            coef = f"theta_{j}"
            base = np.array([float(r[f"base_{coef}"]) for r in rows]) - truth
            aug = np.array([float(r[f"aug_after_{coef}"]) for r in rows]) - truth
            for method, errors in (("baseline", base), ("augmented", aug),
                                   ("aug_minus_base", aug - base)):
                bias = errors.mean()
                mcse = errors.std(ddof=1) / math.sqrt(count) if count > 1 else math.nan
                summary.append({
                    "n": n, "replications": count, "coefficient": coef, "method": method,
                    "bias": bias, "scaled_bias": scale * bias,
                    "mcse": mcse, "scaled_mcse": scale * mcse,
                })
    if not summary:
        raise SystemExit("No saved replications.")
    path = OUTPUT / "summary.csv"
    pilot.write_csv(path, summary)
    print(path.read_text(encoding="utf-8"), end="")


if __name__ == "__main__":
    pilot.OUTPUT = OUTPUT
    pilot.spline_basis = oracle_features
    pilot.summarize = summarize
    pilot.main()

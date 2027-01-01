"""Estimator E: exact 2D median regression on X with frozen baseline NN nuisance (before clipping)."""
import csv
import json
import math
import sys
from pathlib import Path

sys.dont_write_bytecode = True
import numpy as np
from run_oracle_diag import solve_qr

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OUTPUT = HERE / "outputs"
sys.path.insert(0, str(ROOT))
from storage import write_csv


def main():
    config = json.loads((ROOT / "simulation_config.json").read_text(encoding="utf-8"))
    truth = np.asarray(config["theta_true"], dtype=np.float64)
    rep_rows = []
    summary_rows = []

    for n in config["sample_sizes"]:
        n_rows = []
        for rep in range(config["replications"]):
            folder = ROOT / f"outputs_n{n}_rep{rep:03d}" / f"n_{n}" / f"replication_{rep:03d}"
            strong = folder / "strong"
            with (strong / "estimates.csv").open(newline="", encoding="utf-8") as stream:
                baseline, = (r for r in csv.DictReader(stream)
                             if r["stage"] == "after_clipping" and r["is_final"].lower() == "true")
            with np.load(folder / "shared_data.npz") as data:
                if not np.array_equal(data["theta_true"], truth):
                    raise ValueError(f"Unexpected theta_true in {folder}")
                X = data["X"]
                train = data["train_idx"]
            with np.load(strong / "data.npz") as data:
                Y = data["Y"]
            with np.load(strong / "predictions.npz") as data:
                m_base = data["before_clipping_m_hat"]

            N = len(train)
            theta_E = solve_qr(X[train], Y[train] - m_base[train], tau=0.5)
            row = {
                "n": n, "N": N, "rep": rep,
                "base_theta_1": float(baseline["theta_1"]),
                "base_theta_2": float(baseline["theta_2"]),
                "E_theta_1": float(theta_E[0]),
                "E_theta_2": float(theta_E[1]),
            }
            n_rows.append(row)
            rep_rows.append(row)

        count = len(n_rows)
        N = int(n * config["train_fraction"])
        scale = math.sqrt(N)
        for j, t_val in enumerate(truth, 1):
            coef = f"theta_{j}"
            base_arr = np.array([r[f"base_{coef}"] for r in n_rows])
            e_arr = np.array([r[f"E_{coef}"] for r in n_rows])
            for method, errors in (
                ("baseline", base_arr - t_val),
                ("E", e_arr - t_val),
                ("E_minus_baseline", e_arr - base_arr),
            ):
                bias = float(errors.mean())
                mcse = float(errors.std(ddof=1) / math.sqrt(count)) if count > 1 else math.nan
                summary_rows.append({
                    "n": n, "N": N, "replications": count,
                    "coefficient": coef, "method": method,
                    "bias": bias, "scaled_bias": scale * bias,
                    "mcse": mcse, "scaled_mcse": scale * mcse,
                })

    OUTPUT.mkdir(parents=True, exist_ok=True)
    write_csv(OUTPUT / "E_replications.csv", rep_rows)
    write_csv(OUTPUT / "E_summary.csv", summary_rows)
    print((OUTPUT / "E_summary.csv").read_text(encoding="utf-8"), end="")


if __name__ == "__main__":
    main()

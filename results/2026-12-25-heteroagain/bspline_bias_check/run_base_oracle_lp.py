"""Exact-LP diagnostics using the frozen unaugmented baseline NN nuisance (before clipping).

Computes on the strong heteroskedastic (d=2) DGP:
  - E:           2D LP on X, same training sample (N = 0.8n)
  - E_indep:     2D LP on X, independent test sample (first N rows)
  - E_indep_int: 3D LP on (X, 1), independent test sample (first N rows)
  - B_base:      4D LP on (X, phi_1*, phi_2*) (no intercept), same training sample
  - C_base:      4D LP on (X, phi_1*, phi_2*) (no intercept), independent test sample (first N rows)
"""
import csv
import json
import math
import sys
from pathlib import Path

sys.dont_write_bytecode = True
import numpy as np
import run_oracle as oracle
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
                X, Z = data["X"], data["Z"]
                train = data["train_idx"]
                test_X, test_Z = data["test_X"], data["test_Z"]
            with np.load(strong / "data.npz") as data:
                Y, test_Y = data["Y"], data["test_Y"]
            with np.load(strong / "predictions.npz") as data:
                m_base = data["before_clipping_m_hat"]
                m_base_test = data["test_before_clipping_m_hat"]

            N = len(train)
            phi_train = oracle.oracle_features(Z[train])
            phi_test = oracle.oracle_features(test_Z[:N])
            y_tr = Y[train] - m_base[train]
            y_te = test_Y[:N] - m_base_test[:N]
            ones = np.ones(N, dtype=np.float64)

            theta_E = solve_qr(X[train], y_tr, tau=0.5)
            theta_E_indep = solve_qr(test_X[:N], y_te, tau=0.5)
            theta_E_indep_int = solve_qr(np.column_stack((test_X[:N], ones)), y_te, tau=0.5)[:2]
            theta_B_base = solve_qr(np.column_stack((X[train], phi_train)), y_tr, tau=0.5)[:2]
            theta_C_base = solve_qr(np.column_stack((test_X[:N], phi_test)), y_te, tau=0.5)[:2]

            row = {
                "n": n, "N": N, "rep": rep,
                "base_theta_1": float(baseline["theta_1"]), "base_theta_2": float(baseline["theta_2"]),
                "E_theta_1": float(theta_E[0]), "E_theta_2": float(theta_E[1]),
                "E_indep_theta_1": float(theta_E_indep[0]), "E_indep_theta_2": float(theta_E_indep[1]),
                "E_indep_int_theta_1": float(theta_E_indep_int[0]), "E_indep_int_theta_2": float(theta_E_indep_int[1]),
                "B_base_theta_1": float(theta_B_base[0]), "B_base_theta_2": float(theta_B_base[1]),
                "C_base_theta_1": float(theta_C_base[0]), "C_base_theta_2": float(theta_C_base[1]),
            }
            n_rows.append(row)
            rep_rows.append(row)

        count = len(n_rows)
        N = int(n * config["train_fraction"])
        scale = math.sqrt(N)
        for j, t_val in enumerate(truth, 1):
            coef = f"theta_{j}"
            base_a = np.array([r[f"base_{coef}"] for r in n_rows])
            e_a = np.array([r[f"E_{coef}"] for r in n_rows])
            ei_a = np.array([r[f"E_indep_{coef}"] for r in n_rows])
            eii_a = np.array([r[f"E_indep_int_{coef}"] for r in n_rows])
            bb_a = np.array([r[f"B_base_{coef}"] for r in n_rows])
            cb_a = np.array([r[f"C_base_{coef}"] for r in n_rows])
            for method, errors in (
                ("baseline", base_a - t_val),
                ("E", e_a - t_val),
                ("E_indep", ei_a - t_val),
                ("E_indep_int", eii_a - t_val),
                ("B_base", bb_a - t_val),
                ("C_base", cb_a - t_val),
                ("E_indep_minus_E", ei_a - e_a),
                ("B_base_minus_E", bb_a - e_a),
                ("C_base_minus_B_base", cb_a - bb_a),
                ("C_base_minus_E_indep", cb_a - ei_a),
                ("C_base_minus_E_indep_int", cb_a - eii_a),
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
    write_csv(OUTPUT / "base_oracle_lp_replications.csv", rep_rows)
    write_csv(OUTPUT / "base_oracle_lp_summary.csv", summary_rows)
    print((OUTPUT / "base_oracle_lp_summary.csv").read_text(encoding="utf-8"), end="")


if __name__ == "__main__":
    main()
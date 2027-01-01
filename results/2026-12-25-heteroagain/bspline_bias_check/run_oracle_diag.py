"""Oracle A/B/C/D diagnostic: joint Adam vs exact linear QR, same vs independent sample, true nuisance."""
import argparse
import csv
import json
import math
import sys

sys.dont_write_bytecode = True
import run_oracle as oracle
import numpy as np
import torch
from scipy.optimize import linprog
from scipy.sparse import csr_matrix, eye, hstack

pilot = oracle.pilot
HERE = pilot.HERE
ROOT = pilot.ROOT
OUTPUT = HERE / "output_oracle_diag"
METHODS = ("baseline", "A", "B", "C", "D")
PAIRS = (("A_minus_baseline", "A", "baseline"), ("B_minus_A", "B", "A"),
         ("C_minus_B", "C", "B"), ("D_minus_C", "D", "C"))


def solve_qr(W, r, tau=0.5):
    """Exact linear quantile regression min sum rho_tau(r - W b) by linear programming."""
    n, p = W.shape
    A_eq = hstack([csr_matrix(W), eye(n), -eye(n)], format="csr")
    c = np.concatenate((np.zeros(p), np.full(n, tau), np.full(n, 1 - tau)))
    bounds = [(None, None)] * p + [(0, None)] * (2 * n)
    try:
        res = linprog(c, A_eq=A_eq, b_eq=r, bounds=bounds, method="highs")
    except ValueError:  # Older SciPy without HiGHS.
        res = linprog(c, A_eq=A_eq, b_eq=r, bounds=bounds, method="interior-point")
    if not res.success:
        raise RuntimeError(f"Quantile regression LP failed: {res.message}")
    return res.x[:p]


@torch.no_grad()
def nuisance(base, x, z_std):
    base.eval()
    return base(torch.zeros_like(x), z_std).flatten().double().numpy()


def run(n, rep, config):
    folder = ROOT / f"outputs_n{n}_rep{rep:03d}" / f"n_{n}" / f"replication_{rep:03d}"
    strong = folder / "strong"
    meta = json.loads((strong / "metadata.json").read_text(encoding="utf-8"))
    prep = meta["preprocessing"]
    with (strong / "estimates.csv").open(newline="") as stream:
        baseline, = (r for r in csv.DictReader(stream)
                     if r["stage"] == "after_clipping" and r["is_final"].lower() == "true")
    with np.load(folder / "shared_data.npz") as data:
        if not np.array_equal(data["theta_true"], config["theta_true"]):
            raise ValueError(f"Unexpected theta_true in {folder}")
        X, Z = data["X"], data["Z"]
        x, z_std = pilot.transform_inputs(X, Z, prep, "cpu")
        train, valid = data["train_idx"], data["validation_idx"]
        test_X, test_Z, test_m = data["test_X"], data["test_Z"], data["test_m_true"]
    with np.load(strong / "data.npz") as data:
        Y = data["Y"]
        y = torch.as_tensor(Y[:, None], dtype=torch.float32)
        test_Y = data["test_Y"]
    N = len(train)

    # A: oracle-augmented network, best validation checkpoint before clipping.
    phi = oracle.oracle_features(Z)
    features = torch.cat((z_std, torch.as_tensor(phi, dtype=torch.float32)), dim=1)
    split = pilot.Split((x[train], features[train], y[train]),
                        (x[valid], features[valid], y[valid]), prep)
    base = pilot.build_model(meta["architecture"], meta["seeds"])
    net = pilot.AugmentedNet(base, phi.shape[1])
    pilot.fit(net, split, meta["hyperparameters"], meta["seeds"], config["adam"])
    theta_A = np.array(pilot.theta(base))
    a_A = net.spline_linear.weight.detach().flatten().double().numpy()
    m_train = nuisance(base, x[train], z_std[train])

    test_x, test_z_std = pilot.transform_inputs(test_X, test_Z, prep, "cpu")
    m_test = nuisance(base, test_x, test_z_std)
    phi_test = oracle.oracle_features(test_Z)

    # B, C, D: exact 4-dimensional QR of (theta, a) with frozen nuisance offset.
    W_train = np.column_stack((X[train], phi[train]))
    W_test = np.column_stack((test_X[:N], phi_test[:N]))
    beta_B = solve_qr(W_train, Y[train] - m_train)
    theta_B, a_B = beta_B[:2], beta_B[2:]
    theta_C = solve_qr(W_test, test_Y[:N] - m_test[:N])[:2]
    theta_D = solve_qr(W_test, test_Y[:N] - test_m[:N])[:2]

    err_A = m_test + phi_test @ a_A - test_m
    err_B = m_test + phi_test @ a_B - test_m
    row = {"n": n, "rep": rep, "N": N,
           "base_theta_1": baseline["theta_1"], "base_theta_2": baseline["theta_2"]}
    for name, est in (("A", theta_A), ("B", theta_B), ("C", theta_C), ("D", theta_D)):
        row[f"{name}_theta_1"] = est[0]
        row[f"{name}_theta_2"] = est[1]
    row["nuisance_l2_A"] = float(np.sqrt(np.mean(err_A ** 2)))
    row["nuisance_l3_A"] = float(np.mean(np.abs(err_A) ** 3) ** (1.0 / 3.0))
    row["nuisance_l2_B"] = float(np.sqrt(np.mean(err_B ** 2)))
    row["nuisance_l3_B"] = float(np.mean(np.abs(err_B) ** 3) ** (1.0 / 3.0))
    return row


def summarize(config):
    summary, nuisance_summary = [], []
    for n in config["sample_sizes"]:
        rows = []
        for path in sorted(OUTPUT.glob(f"n_{n}/rep_*.csv")):
            with path.open(newline="") as stream:
                rows.extend(csv.DictReader(stream))
        count = len(rows)
        if not count:
            continue
        N = int(n * config["train_fraction"])
        scale = math.sqrt(N)
        for j, truth in enumerate(config["theta_true"], 1):
            coef = f"theta_{j}"
            est = {m: np.array([float(r[f"{'base' if m == 'baseline' else m}_{coef}"])
                                for r in rows]) for m in METHODS}
            items = [(m, est[m] - truth) for m in METHODS]
            items += [(name, est[a] - est[b]) for name, a, b in PAIRS]
            for method, errors in items:
                bias = errors.mean()
                mcse = errors.std(ddof=1) / math.sqrt(count) if count > 1 else math.nan
                summary.append({
                    "n": n, "N": N, "replications": count,
                    "coefficient": coef, "method": method,
                    "bias": bias, "scaled_bias": scale * bias,
                    "mcse": mcse, "scaled_mcse": scale * mcse,
                })
        nuisance_summary.append({
            "n": n, "replications": count,
            "mean_nuisance_l2_A": np.mean([float(r["nuisance_l2_A"]) for r in rows]),
            "mean_nuisance_l3_A": np.mean([float(r["nuisance_l3_A"]) for r in rows]),
            "mean_nuisance_l2_B": np.mean([float(r["nuisance_l2_B"]) for r in rows]),
            "mean_nuisance_l3_B": np.mean([float(r["nuisance_l3_B"]) for r in rows]),
        })
    if not summary:
        raise SystemExit("No saved replications.")
    path = OUTPUT / "summary.csv"
    pilot.write_csv(path, summary)
    print(path.read_text(encoding="utf-8"), end="")
    path = OUTPUT / "nuisance_summary.csv"
    pilot.write_csv(path, nuisance_summary)
    print(path.read_text(encoding="utf-8"), end="")


def main():
    config = json.loads((ROOT / "simulation_config.json").read_text(encoding="utf-8"))
    sizes = config["sample_sizes"]
    reps = range(config["replications"])
    parser = argparse.ArgumentParser()
    parser.add_argument("--sample-sizes", type=int, nargs="+", choices=sizes, default=sizes)
    parser.add_argument("--replication-indices", type=int, nargs="+", choices=reps, default=reps)
    parser.add_argument("--summarize", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    if args.summarize:
        summarize(config)
        return
    for n in args.sample_sizes:
        folder = OUTPUT / f"n_{n}"
        folder.mkdir(parents=True, exist_ok=True)
        for rep in args.replication_indices:
            path = folder / f"rep_{rep:03d}.csv"
            if path.exists():
                continue
            print(f"n={n} rep={rep:03d} fitting", flush=True)
            pilot.write_csv(path, [run(n, rep, config)])


if __name__ == "__main__":
    main()

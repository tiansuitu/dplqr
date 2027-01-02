"""Feasible B-spline augmentation in the cross-fitted Stage-2 exact LP (strong heteroskedastic DGP).

Frozen unaugmented baseline NN nuisance (before clipping), no NN retraining. For each basis B_K(Z):
  (theta_K, a_K) = argmin sum_{i in I_2} rho_0.5(Y_i - m_hat(Z_i) - X_i' theta - a' B_K(Z_i)),
where I_2 is the independent second-stage sample (first N = len(train_idx) test rows), as in
run_base_oracle_lp.py (C_base). Spline knots and standardisation use first-stage training Z only.

Specifications (q = dim(Z)); F0-F5 are not strictly nested in the listed order:
  F0 intercept | F1 + linear Z | F2 additive cubic B-splines (4 per coord) | F3 (6 per coord)
  F4 F2 + pairwise products of standardised Z | F5 F3 + pairwise products
  Oracle intercept + phi*_1(Z) + phi*_2(Z)
Simulation-only diagnostics: density-weighted projection error d_K, remaining oracle orthogonal
score (from LP duals, only if KKT-verified), initial/final nuisance L2 errors.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.dont_write_bytecode = True
for _name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
              "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ.setdefault(_name, "1")

import numpy as np
from scipy.linalg import qr
from scipy.optimize import linprog
from scipy.sparse import csr_matrix, eye, hstack

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import run_oracle as oracle  # noqa: E402  (existing oracle LFD calculation)

SIZES = (1000, 2000, 3000, 5000)
REPS = tuple(range(50))
SPEC = "strong"
METHODS = ("F0", "F1", "F2", "F3", "F4", "F5", "Oracle")
SPLINE_COUNTS = {"F2": 4, "F3": 6, "F4": 4, "F5": 6}
DEGREE = 3
T3_DENSITY_AT_ZERO = 2.0 / (math.pi * math.sqrt(3.0))  # standard t(3) density at 0


# ----------------------------------------------------------------- LP solver
def solve_qr(W, r, tau=0.5):
    """Exact linear quantile regression (same LP as run_oracle_diag.solve_qr); also returns duals."""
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
    dual = getattr(getattr(res, "eqlin", None), "marginals", None)
    return res.x[:p], (None if dual is None else np.asarray(dual, dtype=np.float64))


def quantile_subgradient(W, r, beta, dual, tau=0.5, tol=1e-6):
    """LP-compatible subgradient s with W' s = 0, tau-1 <= s_i <= tau, from equality duals.

    Tries both signs of the dual vector and accepts the one satisfying the KKT conditions,
    including s_i = tau (resp. tau-1) at strictly positive (resp. negative) residuals.
    Returns None if unavailable or unverified.
    """
    if dual is None or len(dual) != len(r):
        return None
    resid = r - W @ beta
    scale = max(1.0, float(np.max(np.abs(r))))
    rtol = 1e-7 * scale
    col = np.maximum(1.0, np.abs(W).sum(axis=0))
    for s in (dual, -dual):
        if s.min() < tau - 1 - tol or s.max() > tau + tol:
            continue
        if np.max(np.abs(W.T @ s) / col) > tol:
            continue
        if np.any(np.abs(s[resid > rtol] - tau) > tol):
            continue
        if np.any(np.abs(s[resid < -rtol] - (tau - 1)) > tol):
            continue
        return s
    return None


# ----------------------------------------------------------------- B-splines
def bspline_1d(x, knots, degree=DEGREE):
    """Cox-de Boor recursion (as in run_bspline.spline_basis). x must lie in the boundary knots."""
    knots = np.asarray(knots, dtype=np.float64)
    xc = x[:, None]
    basis = ((knots[:-1] <= xc) & (xc < knots[1:])).astype(np.float64)
    last = np.nonzero(knots[:-1] < knots[1:])[0][-1]
    basis[x >= knots[-1], :] = 0.0
    basis[x >= knots[-1], last] = 1.0  # include the right boundary knot
    for d in range(1, degree + 1):
        widths = knots[d:] - knots[:-d]
        scaled = basis / np.where(widths > 0, widths, 1.0)
        basis = ((xc - knots[:-d - 1]) * scaled[:, :-1]
                 + (knots[d + 1:] - xc) * scaled[:, 1:])
    return basis


class BasisSpec:
    """Basis functions of Z built from first-stage training covariates only."""

    def __init__(self, z_train):
        self.q = z_train.shape[1]
        self.mean = z_train.mean(axis=0)
        sd = z_train.std(axis=0)
        self.sd = np.where(sd > 0, sd, 1.0)
        self.knots = {}
        for k in sorted(set(SPLINE_COUNTS.values())):
            per_coord = []
            for j in range(self.q):
                col = z_train[:, j]
                n_int = k - DEGREE - 1
                inner = (np.quantile(col, np.arange(1, n_int + 1) / (n_int + 1))
                         if n_int > 0 else np.empty(0))
                per_coord.append(np.concatenate((np.repeat(col.min(), DEGREE + 1), inner,
                                                 np.repeat(col.max(), DEGREE + 1))))
            self.knots[k] = per_coord

    def additive_splines(self, z, k):
        blocks = []
        for j in range(self.q):
            knots = self.knots[k][j]
            # Stable boundary extrapolation: clamp to the training boundary knots.
            xj = np.clip(z[:, j], knots[0], knots[-1])
            blocks.append(bspline_1d(xj, knots)[:, 1:])  # drop one constant per coordinate
        return np.column_stack(blocks)

    def build(self, method, z, phi=None):
        ones = np.ones((len(z), 1))
        zs = (z - self.mean) / self.sd
        if method == "F0":
            return ones
        if method == "F1":
            return np.column_stack((ones, zs))
        if method in ("F2", "F3"):
            return np.column_stack((ones, self.additive_splines(z, SPLINE_COUNTS[method])))
        if method in ("F4", "F5"):
            pairs = [zs[:, j] * zs[:, k] for j in range(self.q) for k in range(j + 1, self.q)]
            return np.column_stack((ones, self.additive_splines(z, SPLINE_COUNTS[method]),
                                    *pairs))
        if method == "Oracle":
            return np.column_stack((ones, phi))
        raise ValueError(method)


def independent_columns(B, rtol=1e-10):
    """Column-pivoted QR: indices of a maximal independent subset of columns (original order)."""
    _, R, piv = qr(B, mode="economic", pivoting=True)
    diag = np.abs(np.diag(R))
    rank = int(np.sum(diag > rtol * diag[0])) if len(diag) and diag[0] > 0 else 0
    return np.sort(piv[:rank])


# ----------------------------------------------------------------- one task
def replication_folder(root, n, rep):
    return root / f"outputs_n{n}_rep{rep:03d}" / f"n_{n}" / f"replication_{rep:03d}"


def run_task(root, n, rep, config):
    root = Path(root)
    folder = replication_folder(root, n, rep)
    strong = folder / SPEC
    with np.load(folder / "shared_data.npz") as data:
        if not np.array_equal(data["theta_true"], config["theta_true"]):
            raise ValueError(f"Unexpected theta_true in {folder}")
        Z, train = data["Z"], data["train_idx"]
        test_X, test_Z, test_m = data["test_X"], data["test_Z"], data["test_m_true"]
    with np.load(strong / "data.npz") as data:
        test_Y, sigma, test_sigma = data["test_Y"], data["sigma"], data["test_sigma"]
    with np.load(strong / "predictions.npz") as data:
        m_test = data["test_before_clipping_m_hat"].astype(np.float64)

    N = len(train)
    if len(test_Z) < N:
        raise ValueError("Not enough independent test rows")
    tau = float(config["tau"])
    X2, Z2, Y2 = test_X[:N], test_Z[:N], test_Y[:N]
    m2, m0_2 = m_test[:N], test_m[:N]
    r2 = Y2 - m2
    Zh, mh, m0h = test_Z[N:], m_test[N:], test_m[N:]  # held-out independent rows

    spec = BasisSpec(Z[train])
    phi_train = oracle.oracle_features(Z[train])
    phi2 = oracle.oracle_features(Z2)
    phi_h = oracle.oracle_features(Zh) if len(Zh) else None
    # True conditional density of Y at its conditional median: t(3) density / scale.
    w_train = T3_DENSITY_AT_ZERO / sigma[train]
    w2 = T3_DENSITY_AT_ZERO / test_sigma[:N]
    p = X2.shape[1]

    rows = []
    for method in METHODS:
        B_tr = spec.build(method, Z[train], phi_train)
        B2 = spec.build(method, Z2, phi2)
        Bh = spec.build(method, Zh, phi_h) if len(Zh) else None
        nominal = B2.shape[1]
        keep = independent_columns(B2)
        B_tr, B2 = B_tr[:, keep], B2[:, keep]
        Bh = Bh[:, keep] if Bh is not None else None
        W = np.column_stack((X2, B2))
        design_rank = int(np.linalg.matrix_rank(W))

        beta, dual = solve_qr(W, r2, tau)
        theta, a = beta[:p], beta[p:]

        # Diagnostic 1: density-weighted projection of phi* onto B_K, fitted on first stage.
        sw = np.sqrt(w_train)[:, None]
        coef = np.linalg.lstsq(sw * B_tr, sw * phi_train, rcond=None)[0]
        err = phi2 - B2 @ coef
        d_K = math.sqrt(float(np.sum(w2 * np.sum(err ** 2, axis=1)) / np.sum(w2)))

        # Diagnostic 2: remaining oracle orthogonal score.
        s = quantile_subgradient(W, r2, beta, dual, tau)
        if s is None:
            score = [math.nan] * p
        else:
            score = (math.sqrt(N) * ((X2 - phi2) * s[:, None]).mean(axis=0)).tolist()

        # Diagnostic 3: nuisance L2 errors.
        row = {
            "n": n, "N": N, "rep": rep, "method": method, "q": spec.q,
            "nominal_K": nominal, "effective_K": int(len(keep)), "design_rank": design_rank,
            "design_cols": int(W.shape[1]),
            "d_K": d_K, "score_kkt_ok": s is not None,
        }
        for j in range(p):
            row[f"theta_{j + 1}"] = float(theta[j])
            row[f"score_scaled_{j + 1}"] = float(score[j])
        row["nuisance_l2_initial_I2"] = float(np.sqrt(np.mean((m2 - m0_2) ** 2)))
        row["nuisance_l2_final_I2"] = float(np.sqrt(np.mean((m2 + B2 @ a - m0_2) ** 2)))
        if Bh is not None:
            row["nuisance_l2_initial_holdout"] = float(np.sqrt(np.mean((mh - m0h) ** 2)))
            row["nuisance_l2_final_holdout"] = float(np.sqrt(np.mean((mh + Bh @ a - m0h) ** 2)))
        else:
            row["nuisance_l2_initial_holdout"] = math.nan
            row["nuisance_l2_final_holdout"] = math.nan
        rows.append(row)
    return rows


def task_path(out, n, rep):
    return out / "tasks" / f"n{n}_rep{rep:03d}.json"


def run_and_save(args):
    root, out, n, rep, config, overwrite = args
    path = task_path(Path(out), n, rep)
    if path.exists() and not overwrite:
        return f"n={n} rep={rep:03d} exists, skipped"
    rows = run_task(root, n, rep, config)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with tmp.open("w", encoding="utf-8", newline="\n") as stream:
        json.dump(rows, stream, allow_nan=True)
    os.replace(tmp, path)
    return f"n={n} rep={rep:03d} done"


# ----------------------------------------------------------------- summary
def write_csv(path, rows):
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with tmp.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    os.replace(tmp, path)


def mc(errors, scale):
    count = len(errors)
    mean = float(np.mean(errors))
    sd = float(np.std(errors, ddof=1)) if count > 1 else math.nan
    mcse = sd / math.sqrt(count) if count > 1 else math.nan
    return {"bias": mean, "scaled_bias": scale * mean, "mc_sd": sd,
            "scaled_mc_sd": scale * sd, "mcse": mcse, "scaled_mcse": scale * mcse}


def summarize(out, config):
    out = Path(out)
    truth = np.asarray(config["theta_true"], dtype=np.float64)
    rep_rows = []
    for n in SIZES:
        for rep in REPS:
            path = task_path(out, n, rep)
            if path.is_file():
                rep_rows.extend(json.loads(path.read_text(encoding="utf-8")))
    if not rep_rows:
        raise SystemExit(f"No task files in {out / 'tasks'}")
    rep_rows.sort(key=lambda r: (r["n"], r["rep"], METHODS.index(r["method"])))
    write_csv(out / "bspline_lp_replications.csv", rep_rows)

    summary, diag = [], []
    for n in SIZES:
        rows_n = [r for r in rep_rows if r["n"] == n]
        if not rows_n:
            continue
        by = {m: {r["rep"]: r for r in rows_n if r["method"] == m} for m in METHODS}
        for m in METHODS:
            if not by[m]:
                continue
            rs = list(by[m].values())
            N = int(rs[0]["N"])
            scale = math.sqrt(N)
            common = sorted(set(by[m]) & set(by["F0"])), sorted(set(by[m]) & set(by["Oracle"]))
            for j, t_val in enumerate(truth, 1):
                key = f"theta_{j}"
                est = np.array([r[key] for r in rs])
                row = {"n": n, "N": N, "replications": len(rs), "coefficient": key, "method": m}
                row.update(mc(est - t_val, scale))
                for ref, reps in zip(("F0", "Oracle"), common):
                    d = np.array([by[m][k][key] - by[ref][k][key] for k in reps])
                    stats = mc(d, scale) if len(d) else None
                    row[f"diff_vs_{ref}_scaled"] = stats["scaled_bias"] if stats else math.nan
                    row[f"diff_vs_{ref}_scaled_mcse"] = stats["scaled_mcse"] if stats else math.nan
                summary.append(row)
            diag.append({
                "n": n, "N": N, "replications": len(rs), "method": m,
                "nominal_K": rs[0]["nominal_K"],
                "effective_K_min": min(r["effective_K"] for r in rs),
                "effective_K_max": max(r["effective_K"] for r in rs),
                "design_rank_deficient_reps": sum(r["design_rank"] < r["design_cols"] for r in rs),
                "mean_d_K": float(np.mean([r["d_K"] for r in rs])),
                "score_kkt_ok_reps": sum(bool(r["score_kkt_ok"]) for r in rs),
                **{f"mean_score_scaled_{j}": float(np.nanmean([r[f"score_scaled_{j}"] for r in rs]))
                   if any(r[f"score_scaled_{j}"] is not None and not math.isnan(r[f"score_scaled_{j}"])
                          for r in rs) else math.nan for j in (1, 2)},
                **{f"mean_{k}": float(np.mean([r[k] for r in rs])) for k in (
                    "nuisance_l2_initial_I2", "nuisance_l2_final_I2",
                    "nuisance_l2_initial_holdout", "nuisance_l2_final_holdout")},
            })
    write_csv(out / "bspline_lp_summary.csv", summary)
    write_csv(out / "bspline_lp_diagnostics_summary.csv", diag)
    print((out / "bspline_lp_summary.csv").read_text(encoding="utf-8"), end="")
    print((out / "bspline_lp_diagnostics_summary.csv").read_text(encoding="utf-8"), end="")


# ----------------------------------------------------------------- CLI
def main():
    grid = [(n, rep) for n in SIZES for rep in REPS]
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--root", type=Path, default=HERE.parent,
                        help="experiment folder containing outputs_n*_rep***")
    parser.add_argument("--output-dir", type=Path, default=HERE / "outputs_bspline_lp")
    parser.add_argument("--sample-sizes", type=int, nargs="+", choices=SIZES, default=list(SIZES))
    parser.add_argument("--reps", type=int, nargs="+", choices=REPS, default=list(REPS))
    parser.add_argument("--task-id", type=int, default=None,
                        help=f"Slurm array index 0..{len(grid) - 1} over (n, rep), n-major")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--overwrite", action="store_true", help="recompute existing task files")
    parser.add_argument("--summarize", action="store_true", help="only merge task files")
    parser.add_argument("--no-summarize", action="store_true")
    args = parser.parse_args()

    root = args.root.resolve()
    out = args.output_dir.resolve()
    config = json.loads((root / "simulation_config.json").read_text(encoding="utf-8"))
    if args.summarize:
        summarize(out, config)
        return

    if args.task_id is not None:
        if not 0 <= args.task_id < len(grid):
            raise SystemExit(f"--task-id must be in 0..{len(grid) - 1}")
        tasks = [grid[args.task_id]]
    else:
        tasks = [(n, rep) for n, rep in grid if n in args.sample_sizes and rep in args.reps]

    jobs = [(str(root), str(out), n, rep, config, args.overwrite) for n, rep in tasks]
    if args.workers > 1 and len(jobs) > 1:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            for msg in pool.map(run_and_save, jobs):
                print(msg, flush=True)
    else:
        for job in jobs:
            print(run_and_save(job), flush=True)

    if args.task_id is None and not args.no_summarize:
        summarize(out, config)


if __name__ == "__main__":
    main()

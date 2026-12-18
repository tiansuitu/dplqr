r"""Combine the per-replication checkpoints in this folder into one CSV,
add oracle inference metrics, and draw oracle diagnostic plots.

The simulation (simulate_dplqr.py) saves one PyTorch checkpoint per replication,
named outputs/n<n>_rep<rep>.pt. Each checkpoint holds the run config, the
generated data (including U), the theta path over epochs (theta, shape
[epochs, 2]) and the check loss per epoch.

combined_results.csv has one row per replication with:
  - the source file and the config stored in the checkpoint (n, rep, seeds, ...)
  - the final estimate theta1, theta2 (theta after the last epoch), check_loss_final
  - convergence diagnostics (loss at epoch 1, min loss and its epoch,
    max |theta| change over the last 10 epochs)
  - oracle inference columns (see below)
  - the full theta path: theta1_ep001.., theta2_ep001..
  - the full check-loss path: check_loss_ep001..

Oracle inference (DGP: theta_0 = (1, -1), tau = 0.5, eps ~ N(0, 0.1^2), so
f_0(0) = 1/(0.1 sqrt(2 pi)) and tau (1 - tau) / f_0^2 = pi / 200):
  Method A, oracle plug-in Eq. (14): Omega_hat = sample covariance of the saved U
    (ddof=1), Sigma_hat = (pi / 200) Omega_hat^{-1}, SE_j = sqrt(Sigma_jj / n).
  Method B, full population oracle: Omega = 0.0075 I_2, Sigma = (2 pi / 3) I_2,
    SE_j = sqrt((2 pi / 3) / n).
  95% CI: theta_hat_j +/- z SE_j with z = NormalDist().inv_cdf(0.975).

oracle_diagnostics.png (3x2): theta trajectories over epochs, sqrt(n)-scaled
error histograms against the oracle N(0, 2 pi / 3), final 95% coverage under
Methods A and B, and population-oracle coverage over epochs.

Raw generated data (X, Z, Y, ...), optimizer state and nuisance weights stay in
the .pt files; they are not tabular per-replication results.

Re-running is safe: the output CSV is never read as input and is replaced.

Usage (PowerShell):
  & "C:\Users\Tiansui Tu\Documents\GitHub\dplqr\.venv\Scripts\python.exe" -B combine_results.py
  optional: --input-dir DIR   folder to scan recursively (default: this folder)
            --output FILE     output CSV (default: <this folder>/combined_results.csv)
            --no-paths        omit the per-epoch theta/loss columns
            --no-plots        do not write oracle_diagnostics.png
            --plot FILE       plot path (default: <this folder>/oracle_diagnostics.png)
"""

from __future__ import annotations

import argparse
import csv
import math
import re
import sys
from pathlib import Path
from statistics import NormalDist

sys.dont_write_bytecode = True  # never leave a __pycache__ folder behind

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
DEFAULT_OUTPUT_NAME = "combined_results.csv"
DEFAULT_PLOT_NAME = "oracle_diagnostics.png"
NAME_RE = re.compile(r"^n(?P<n>\d+)_rep(?P<rep>\d+)\.pt$")

THETA0 = np.array([1.0, -1.0])
TAU = 0.5
SIGMA_EPS = 0.1
F0 = 1.0 / (SIGMA_EPS * math.sqrt(2.0 * math.pi))
ORACLE_FACTOR = TAU * (1.0 - TAU) / F0**2          # = pi / 200
SIGMA_POP = 2.0 * math.pi / 3.0                    # asymptotic variance, both coordinates
ORACLE_SD = math.sqrt(SIGMA_POP)                   # ~ 1.4472
Z95 = NormalDist().inv_cdf(0.975)


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--input-dir", type=Path, default=HERE,
                   help="folder scanned recursively for .pt checkpoints (default: folder of this script)")
    p.add_argument("--output", type=Path, default=None,
                   help=f"output CSV (default: <folder of this script>/{DEFAULT_OUTPUT_NAME})")
    p.add_argument("--no-paths", action="store_true",
                   help="omit the per-epoch theta and check-loss columns")
    p.add_argument("--no-plots", action="store_true",
                   help=f"do not write {DEFAULT_PLOT_NAME}")
    p.add_argument("--plot", type=Path, default=None,
                   help=f"plot path (default: <folder of this script>/{DEFAULT_PLOT_NAME})")
    return p.parse_args(argv)


def find_checkpoints(input_dir: Path, output: Path):
    files, skipped = [], []
    out_resolved = output.resolve()
    for f in sorted(input_dir.rglob("*")):
        if not f.is_file():
            continue
        if f.resolve() == out_resolved:
            continue
        if f.suffix.lower() == ".pt" and NAME_RE.match(f.name):
            files.append(f)
        else:
            skipped.append(f)
    return files, skipped


def scalar(v):
    if isinstance(v, (tuple, list)):
        return "-".join(str(x) for x in v)
    return v


def oracle_metrics(theta_hat: np.ndarray, U: np.ndarray, n: int):
    """Per-replication oracle SEs and 95% coverage indicators."""
    err = theta_hat - THETA0
    omega_hat = np.cov(U, rowvar=False, ddof=1)
    sigma_plugin = ORACLE_FACTOR * np.linalg.inv(omega_hat)
    se_plugin = np.sqrt(np.diag(sigma_plugin) / n)
    se_pop = np.full(2, math.sqrt(SIGMA_POP / n))
    out = {}
    for j in (0, 1):
        out[f"theta{j + 1}_err"] = float(err[j])
    for j in (0, 1):
        out[f"sqrt_n_err{j + 1}"] = float(math.sqrt(n) * err[j])
    for j in (0, 1):
        out[f"se_oracle_plugin_{j + 1}"] = float(se_plugin[j])
    for j in (0, 1):
        out[f"cover95_oracle_plugin_{j + 1}"] = int(abs(err[j]) <= Z95 * se_plugin[j])
    for j in (0, 1):
        out[f"se_oracle_pop_{j + 1}"] = float(se_pop[j])
    for j in (0, 1):
        out[f"cover95_oracle_pop_{j + 1}"] = int(abs(err[j]) <= Z95 * se_pop[j])
    return out


def row_from_checkpoint(path: Path, input_dir: Path, include_paths: bool):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    cfg = dict(ck.get("config", {}))
    m = NAME_RE.match(path.name)
    n_name, rep_name = int(m["n"]), int(m["rep"])
    n = int(cfg.get("n", n_name))
    rep = int(cfg.get("rep", rep_name))
    if (n, rep) != (n_name, rep_name):
        print(f"WARNING: {path.name}: config says n={n}, rep={rep}; using the file name", file=sys.stderr)
        n, rep = n_name, rep_name

    theta = ck["theta"].to(torch.float64).numpy()
    loss = ck["check_loss"].to(torch.float64).reshape(-1).numpy()
    U = ck["data"]["U"].to(torch.float64).numpy()
    if U.ndim != 2 or U.shape[1] != 2:
        raise ValueError(f"{path.name}: expected data['U'] with shape (n, 2), got {U.shape}")
    n_epochs = theta.shape[0]

    row = {"source_file": path.relative_to(input_dir).as_posix(), "n": n, "rep": rep}
    for k, v in cfg.items():
        if k in ("n", "rep"):
            continue
        row[k] = scalar(v)

    row["n_epochs_recorded"] = n_epochs
    row["theta1"] = float(theta[-1, 0])
    row["theta2"] = float(theta[-1, 1])
    row["check_loss_final"] = float(loss[-1])
    row["check_loss_epoch1"] = float(loss[0])
    row["check_loss_min"] = float(loss.min())
    row["epoch_check_loss_min"] = int(loss.argmin()) + 1
    k = min(10, n_epochs - 1)
    row["max_abs_dtheta_last10"] = float(np.abs(theta[-1] - theta[-1 - k]).max()) if k > 0 else float("nan")
    row["all_finite"] = bool(np.isfinite(theta).all() and np.isfinite(loss).all())

    # Oracle columns come before the epoch paths so --no-paths keeps them.
    row.update(oracle_metrics(theta[-1], U, n))

    if include_paths:
        w = len(str(n_epochs))
        for j, name in enumerate(("theta1", "theta2")):
            for e in range(n_epochs):
                row[f"{name}_ep{e + 1:0{w}d}"] = float(theta[e, j])
        for e in range(n_epochs):
            row[f"check_loss_ep{e + 1:0{w}d}"] = float(loss[e])
    return row, theta


# --------------------------------------------------------------------------- #
# Summary table
# --------------------------------------------------------------------------- #

def summarize(rows):
    """Return {n: {j: metrics}} for the final estimates."""
    out = {}
    for n in sorted({r["n"] for r in rows}):
        sub = [r for r in rows if r["n"] == n]
        Q = len(sub)
        out[n] = {"Q": Q}
        for j in (1, 2):
            th = np.array([r[f"theta{j}"] for r in sub])
            se_scaled = np.array([r[f"sqrt_n_err{j}"] for r in sub])
            out[n][j] = dict(
                mean_theta=th.mean(),
                bias=th.mean() - THETA0[j - 1],
                sqrt_n_bias=se_scaled.mean(),
                mcse=se_scaled.std(ddof=1) / math.sqrt(Q) if Q > 1 else float("nan"),
                sqrt_n_sd=se_scaled.std(ddof=1) if Q > 1 else float("nan"),
                cover_plugin=np.mean([r[f"cover95_oracle_plugin_{j}"] for r in sub]),
                cover_pop=np.mean([r[f"cover95_oracle_pop_{j}"] for r in sub]),
                mean_se_plugin=np.mean([r[f"se_oracle_plugin_{j}"] for r in sub]),
                se_pop=math.sqrt(SIGMA_POP / n),
            )
    return out


def print_summary(summary):
    print()
    print(f"Oracle inference summary (theta_0 = (1, -1), oracle asymptotic SD = sqrt(2 pi / 3) = {ORACLE_SD:.4f})")
    hdr = (f"{'n':>5} {'Q':>4} {'coef':>5} {'mean_hat':>9} {'bias':>8} {'sqrtn_bias':>11} {'MCSE':>6} "
           f"{'sqrtn_SD':>8} {'cov_A':>6} {'cov_B':>6} {'meanSE_A':>9} {'SE_B':>7}")
    print(hdr)
    print("-" * len(hdr))
    for n, s in summary.items():
        for j in (1, 2):
            m = s[j]
            print(f"{n:>5} {s['Q']:>4} {'theta' + str(j):>6} {m['mean_theta']:>9.4f} {m['bias']:>8.4f} "
                  f"{m['sqrt_n_bias']:>11.3f} {m['mcse']:>6.3f} {m['sqrt_n_sd']:>8.3f} "
                  f"{m['cover_plugin']:>6.3f} {m['cover_pop']:>6.3f} {m['mean_se_plugin']:>9.4f} {m['se_pop']:>7.4f}")
    print("cov_A = 95% coverage, Method A (oracle plug-in, sample Cov(U)); "
          "cov_B = 95% coverage, Method B (population oracle 2 pi / 3).")


# --------------------------------------------------------------------------- #
# Plots
# --------------------------------------------------------------------------- #

def make_plots(rows, paths, plot_path: Path, summary):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ns = sorted({r["n"] for r in rows})
    colors = {n: c for n, c in zip(ns, ["#1f77b4", "#d62728", "#2ca02c", "#9467bd"])}
    by_n = {n: np.stack([p for r, p in zip(rows, paths) if r["n"] == n]) for n in ns}  # [Q, E, 2]
    epochs = np.arange(1, max(p.shape[0] for p in paths) + 1)

    fig, axes = plt.subplots(3, 2, figsize=(13, 13.5), dpi=180, constrained_layout=True)

    # Row 1: trajectories
    for j in (0, 1):
        ax = axes[0, j]
        for n in ns:
            tr = by_n[n][:, : len(epochs), j]
            mean = tr.mean(axis=0)
            lo, hi = np.percentile(tr, [10, 90], axis=0)
            ax.fill_between(epochs, lo, hi, color=colors[n], alpha=0.18, linewidth=0)
            ax.plot(epochs, mean, color=colors[n], lw=1.8, label=f"n = {n} (mean, 10–90% band)")
        ax.axhline(THETA0[j], color="black", ls="--", lw=1.2, label=rf"$\theta_{{{j + 1},0}} = {THETA0[j]:g}$")
        ax.set_xlabel("Epoch")
        ax.set_ylabel(rf"$\hat\theta_{j + 1}$")
        ax.set_title(rf"Convergence of $\hat\theta_{j + 1}$ over training")
        ax.legend(loc="lower right" if j == 0 else "center right", fontsize=9)
        ax.grid(alpha=0.25)

    # Row 2: sqrt(n) errors
    grid = np.linspace(-6, 6, 601)
    oracle_pdf = np.exp(-0.5 * grid**2 / SIGMA_POP) / math.sqrt(2 * math.pi * SIGMA_POP)
    for j in (1, 2):
        ax = axes[1, j - 1]
        lines = []
        all_vals = []
        for n in ns:
            v = np.array([r[f"sqrt_n_err{j}"] for r in rows if r["n"] == n])
            all_vals.append(v)
            ax.hist(v, bins=25, density=True, color=colors[n], alpha=0.40, edgecolor=colors[n],
                    linewidth=0.6, label=f"n = {n}")
            m = summary[n][j]
            ax.axvline(v.mean(), color=colors[n], ls="-", lw=1.4)
            lines.append(f"n = {n}: mean {m['sqrt_n_bias']:+.2f} ± {Z95 * m['mcse']:.2f}, SD {m['sqrt_n_sd']:.2f}")
        ax.plot(grid, oracle_pdf, color="black", lw=1.8, label=rf"oracle $N(0,\ 2\pi/3)$, SD {ORACLE_SD:.3f}")
        ax.axvline(0.0, color="gray", ls=":", lw=1.0)
        vals = np.concatenate(all_vals)
        lo = min(-4.5, vals.min() - 0.3)
        hi = max(4.5, vals.max() + 0.3)
        ax.set_xlim(lo, hi)
        ax.set_ylim(0, max(oracle_pdf.max(), ax.get_ylim()[1]) * 1.75)
        ax.text(0.02, 0.97, "\n".join(lines), transform=ax.transAxes, va="top", ha="left", fontsize=9,
                bbox=dict(boxstyle="round", facecolor="white", edgecolor="0.6", alpha=0.9))
        sign = "-" if j == 1 else "+"
        ax.set_xlabel(rf"$\sqrt{{n}}\,(\hat\theta_{j} {sign} {abs(THETA0[j - 1]):g})$")
        ax.set_ylabel("Density")
        ax.set_title(rf"$\sqrt{{n}}$-scaled error of $\hat\theta_{j}$ (final epoch)")
        # On the side away from the bulk of the histograms, clear of the mean lines.
        ax.legend(loc="upper right" if j == 1 else "center left",
                  bbox_to_anchor=(0.99, 0.80) if j == 1 else (0.01, 0.5), fontsize=9)
        ax.grid(alpha=0.25)

    # Row 3 left: final coverage, grouped bars
    ax = axes[2, 0]
    groups = [(n, j) for n in ns for j in (1, 2)]
    x = np.arange(len(groups))
    width = 0.36
    for k, (key, label, color) in enumerate([
        ("cover_plugin", "Method A: oracle plug-in (sample Cov(U))", "#4c72b0"),
        ("cover_pop", "Method B: population oracle (2π/3)", "#dd8452"),
    ]):
        vals = np.array([summary[n][j][key] for n, j in groups])
        Qs = np.array([summary[n]["Q"] for n, j in groups])
        err = Z95 * np.sqrt(vals * (1 - vals) / Qs)
        xpos = x + (k - 0.5) * width
        ax.bar(xpos, vals, width, color=color, alpha=0.85, label=label)
        ax.errorbar(xpos, vals, yerr=err, fmt="none", ecolor="black", elinewidth=1.0, capsize=3)
        for xp, v, e in zip(xpos, vals, err):
            ax.text(xp, v + e + 0.012, f"{v:.3f}", ha="center", va="bottom", fontsize=8.5)
    ax.axhline(0.95, color="black", ls="--", lw=1.2, label="nominal 0.95")
    ax.set_xticks(x)
    ax.set_xticklabels([rf"n = {n}" + "\n" + rf"$\theta_{j}$" for n, j in groups])
    ax.set_ylim(0, 1.12)
    ax.set_ylabel("95% CI coverage")
    ax.set_title("Final 95% coverage under oracle density")
    ax.legend(loc="upper right", fontsize=8.5, ncol=1, framealpha=0.9)
    ax.grid(axis="y", alpha=0.25)

    # Row 3 right: population-oracle coverage over epochs
    ax = axes[2, 1]
    styles = {1: "-", 2: "--"}
    for n in ns:
        tr = by_n[n]
        Q = tr.shape[0]
        half = Z95 * math.sqrt(SIGMA_POP / n)
        for j in (1, 2):
            cov = (np.abs(tr[:, :, j - 1] - THETA0[j - 1]) <= half).mean(axis=0)
            ax.plot(np.arange(1, tr.shape[1] + 1), cov, color=colors[n], ls=styles[j], lw=1.6,
                    label=rf"n = {n}, $\theta_{j}$")
    ax.axhline(0.95, color="black", ls=":", lw=1.4, label="nominal 0.95")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("95% CI coverage")
    ax.set_ylim(-0.02, 1.02)
    ax.set_title("Coverage vs epoch (population oracle SE)")
    ax.legend(loc="center right", fontsize=9)
    ax.grid(alpha=0.25)

    fig.suptitle("Exact-ReLU joint DPLQR: oracle diagnostics", fontsize=14)
    tmp = plot_path.with_name(plot_path.stem + ".tmp" + plot_path.suffix)
    fig.savefig(tmp, dpi=180)
    plt.close(fig)
    tmp.replace(plot_path)


# --------------------------------------------------------------------------- #

def main(argv=None):
    args = parse_args(argv)
    input_dir = args.input_dir.resolve()
    output = (args.output if args.output is not None else HERE / DEFAULT_OUTPUT_NAME).resolve()
    plot_path = (args.plot if args.plot is not None else HERE / DEFAULT_PLOT_NAME).resolve()
    if not input_dir.is_dir():
        sys.exit(f"Input folder not found: {input_dir}")

    files, skipped = find_checkpoints(input_dir, output)
    if not files:
        sys.exit(f"No checkpoints named n<n>_rep<rep>.pt found under {input_dir}")

    pairs, failed = [], []
    for f in files:
        try:
            pairs.append(row_from_checkpoint(f, input_dir, include_paths=not args.no_paths))
        except Exception as exc:  # unreadable / half-written checkpoint
            failed.append((f, exc))

    pairs.sort(key=lambda p: (p[0]["n"], p[0]["rep"]))
    rows = [p[0] for p in pairs]
    paths = [p[1] for p in pairs]

    # Union of columns, keeping first-seen order, so minor schema differences are fine.
    columns = []
    for r in rows:
        for k in r:
            if k not in columns:
                columns.append(k)

    tmp = output.with_name(output.name + ".tmp")
    with open(tmp, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=columns, restval="")
        w.writeheader()
        for r in rows:
            w.writerow({k: (repr(v) if isinstance(v, float) else v) for k, v in r.items()})
    tmp.replace(output)

    counts = {}
    for r in rows:
        counts[r["n"]] = counts.get(r["n"], 0) + 1
    print(f"Checkpoints read: {len(rows)} of {len(files)}")
    for n in sorted(counts):
        reps = [r["rep"] for r in rows if r["n"] == n]
        print(f"  n={n}: {counts[n]} replications (rep {min(reps)}..{max(reps)})")
    if skipped:
        print(f"Skipped {len(skipped)} non-checkpoint file(s): "
              + ", ".join(sorted({f.name if f.parent == input_dir else f.relative_to(input_dir).as_posix()
                                  for f in skipped})[:10]))
    for f, exc in failed:
        print(f"FAILED to read {f}: {exc}", file=sys.stderr)
    print(f"Rows written: {len(rows)}; columns: {len(columns)}")
    print(f"Output: {output}")

    summary = summarize(rows)
    print_summary(summary)

    if not args.no_plots:
        make_plots(rows, paths, plot_path, summary)
        print(f"Plot: {plot_path}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())

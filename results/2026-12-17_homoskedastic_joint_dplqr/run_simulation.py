"""Homoskedastic joint DPLQR Monte Carlo experiment."""

import argparse
import json
import math
import os
from pathlib import Path
from time import perf_counter

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import matplotlib
import numpy as np
import pandas as pd
import torch
from scipy.stats import norm

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from dplqr_model import fit_restart, getSESingle


# Experiment settings. Both networks use the same training schedule.
SAMPLE_SIZES = [500, 1000, 2000, 4000, 8000]
Q = 200
BATCH_SIZE = 128
EPOCHS = 500
LEARNING_RATE = 0.001
N_RESTARTS = 3
MASTER_SEED = 20261217
THETA0 = 1.0
SIGMA0 = 0.15
TAU = 0.5
Z_CRIT = 1.96
BOUNDS = dict(weight_bound=1.0, theta_bound=2.999999, output_bound=3.0)
TRAINING = dict(
    batch_size=BATCH_SIZE,
    epochs=EPOCHS,
    schedule=[[0.60, LEARNING_RATE], [0.90, 0.0003], [1.00, 0.0001]],
)


def architecture(n):
    width = math.ceil(n ** (1 / 3))
    hidden_layers = 2 + max(0, math.floor(math.log2(n / 500)))
    return dict(width=width, hidden_layers=hidden_layers)


HERE = Path(__file__).resolve().parent
ASYMP_VAR = 27 * np.pi**2 * SIGMA0**2 / 32
FIELDS = [
    "n", "replication", "status", "error", "data_seed", "cov_seed",
    "best_restart", "loss", "theta_hat", "se_oracle", "lower_oracle",
    "upper_oracle", "cover_oracle", "z_oracle", "f_hat", "omega_hat",
    "asymp_var_hat", "se_hat", "lower", "upper", "cover_estimated",
] + [f"restart_{r}_{key}" for r in range(1, N_RESTARTS + 1)
     for key in ("seed", "loss", "theta")]


def generate_data(n, seed):
    rng = np.random.default_rng(seed)
    Z = rng.uniform(0, 1, size=(n, 2))
    p = 0.25 + 0.5 * Z[:, 0] * Z[:, 1]
    X = rng.binomial(1, p, size=n)
    epsilon = rng.standard_t(df=3, size=n)
    m0 = np.maximum(Z[:, 0] + Z[:, 1] - 1, 0)
    Y = X * THETA0 + m0 + SIGMA0 * epsilon
    return X, Z, Y


def fit_replication(row, device):
    n = row["n"]
    seeds = np.random.SeedSequence([MASTER_SEED, n, row["replication"]])
    data_seed, cov_seed, *starts = map(int, seeds.generate_state(2 + N_RESTARTS))
    row.update(data_seed=data_seed, cov_seed=cov_seed)
    X, Z, Y = generate_data(n, data_seed)
    x = torch.as_tensor(X, dtype=torch.float32, device=device).reshape(n, 1)
    z = torch.as_tensor(Z, dtype=torch.float32, device=device)
    y = torch.as_tensor(Y, dtype=torch.float32, device=device).reshape(n, 1)
    arch = architecture(n)
    nodes = (arch["hidden_layers"] - 1, arch["width"])

    best_loss = math.inf
    failures = []
    for r, seed in enumerate(starts, 1):
        row[f"restart_{r}_seed"] = seed
        try:
            net, loss, theta = fit_restart(x, z, y, TAU, nodes, seed, BOUNDS, TRAINING)
            row[f"restart_{r}_loss"] = loss
            row[f"restart_{r}_theta"] = theta
            if not (math.isfinite(loss) and math.isfinite(theta)):
                raise FloatingPointError("Nonfinite final loss or coefficient")
            if loss < best_loss:
                best_net, best_loss, theta_hat = net, loss, theta
                row.update(best_restart=r, loss=loss, theta_hat=theta)
        except Exception as exc:
            failures.append(f"restart {r} {type(exc).__name__}: {exc}")
    if failures:
        raise RuntimeError(" | ".join(failures))

    se_oracle = np.sqrt(ASYMP_VAR / n)
    lower_oracle = theta_hat - Z_CRIT * se_oracle
    upper_oracle = theta_hat + Z_CRIT * se_oracle
    row.update(se_oracle=se_oracle, lower_oracle=lower_oracle, upper_oracle=upper_oracle,
               cover_oracle=int(lower_oracle <= THETA0 <= upper_oracle),
               z_oracle=(theta_hat - THETA0) / se_oracle)

    # X = 0 isolates the selected network's bounded nonlinear output.
    with torch.no_grad():
        m_hat = best_net(torch.zeros_like(x), z).cpu().numpy().reshape(n)
    residuals = Y - X * theta_hat - m_hat
    se_hat, f_hat, omega_hat, asymp_var_hat = getSESingle(
        x, z, residuals, TAU, nodes, cov_seed, TRAINING
    )
    lower = theta_hat - Z_CRIT * se_hat
    upper = theta_hat + Z_CRIT * se_hat
    row.update(f_hat=f_hat, omega_hat=omega_hat, asymp_var_hat=asymp_var_hat,
               se_hat=se_hat, lower=lower, upper=upper,
               cover_estimated=int(lower <= THETA0 <= upper))


def summarize(results):
    rows = []
    for n in SAMPLE_SIZES:
        group = results[results.n == n]
        ok = group[group.status == "ok"]
        m = len(ok)
        errors = ok.theta_hat - THETA0
        scaled_sd = np.sqrt(n) * errors.std(ddof=1)
        stats = dict(
            n=n, successful=m, failed=len(group) - m, mean_theta_hat=ok.theta_hat.mean(),
            bias=errors.mean(), scaled_bias=np.sqrt(n) * errors.mean(),
            scaled_sd=scaled_sd, scaled_rmse=np.sqrt(n * (errors**2).mean()),
            mcse_scaled_bias=scaled_sd / np.sqrt(m) if m else np.nan,
        )
        for method in ("oracle", "estimated"):
            rate = ok[f"cover_{method}"].mean()
            stats[f"coverage_{method}"] = rate
            stats[f"mcse_coverage_{method}"] = np.sqrt(rate * (1 - rate) / m) if m else np.nan
        rows.append(stats)
    return pd.DataFrame(rows)


def plot_results(summary, results):
    fig, axes = plt.subplots(2, 2, figsize=(11, 7), sharex=True, constrained_layout=True)
    reference = dict(color="0.35", linestyle="--", linewidth=1.2)
    limit = np.sqrt(ASYMP_VAR)
    for ax, key, title, target in [
        (axes[0, 0], "scaled_bias", "Scaled bias", 0),
        (axes[0, 1], "scaled_sd", "Scaled SD", limit),
        (axes[1, 0], "scaled_rmse", "Scaled RMSE", limit),
    ]:
        err = summary.mcse_scaled_bias if key == "scaled_bias" else None
        ax.errorbar(summary.n, summary[key], yerr=err, fmt="o-", capsize=3)
        ax.axhline(target, label=f"Theory = {target:.4g}", **reference)
        ax.set_title(title)
    ax = axes[1, 1]
    for method, fmt in [("oracle", "o-"), ("estimated", "s-")]:
        ax.errorbar(summary.n, summary[f"coverage_{method}"], fmt=fmt, capsize=3,
                    yerr=summary[f"mcse_coverage_{method}"], label=method.title())
    ax.axhline(0.95, label="Nominal = 0.95", **reference)
    ax.set_title("95% Wald coverage")
    for ax in axes.flat:
        ax.set_xscale("log", base=2)
        ax.set_xticks(SAMPLE_SIZES, labels=SAMPLE_SIZES)
        ax.grid(alpha=0.2)
        ax.legend(fontsize=9)
    fig.supxlabel("Sample size n")
    fig.savefig(HERE / "root_n_diagnostics.png", dpi=180)
    plt.close(fig)

    ncols = min(3, len(SAMPLE_SIZES))
    nrows = math.ceil(len(SAMPLE_SIZES) / ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(4*ncols, 4*nrows),
                             squeeze=False, constrained_layout=True)
    ok = results[results.status == "ok"]
    for ax, n in zip(axes.flat, SAMPLE_SIZES):
        observed = np.sort(ok.loc[ok.n == n, "z_oracle"].to_numpy(dtype=float))
        m = len(observed)
        if m:
            theoretical = norm.ppf((np.arange(m) + 0.5) / m)
            ax.scatter(theoretical, observed, s=12, alpha=0.75)
        else:
            ax.text(0.5, 0.8, "No successful fits", transform=ax.transAxes, ha="center")
        bound = max(3, np.abs(observed).max(initial=0)) * 1.05
        ax.plot([-bound, bound], [-bound, bound], **reference)
        ax.set_aspect("equal")
        ax.set_title(f"n = {n}   (m = {m})")
        ax.grid(alpha=0.2)
    for ax in list(axes.flat)[len(SAMPLE_SIZES):]:
        ax.remove()
    fig.supxlabel("Standard normal quantile")
    fig.supylabel("Oracle-standardized coefficient error")
    fig.savefig(HERE / "normal_qq.png", dpi=180)
    plt.close(fig)


def save_text(name, content):
    # Preserve the previous complete file if interrupted during a write.
    temporary = HERE / (name + ".tmp")
    temporary.write_bytes(content.encode("utf-8"))
    temporary.replace(HERE / name)


def resume(device):
    config = dict(
        sample_sizes=SAMPLE_SIZES, q=Q, master_seed=MASTER_SEED, n_restarts=N_RESTARTS,
        theta0=THETA0, sigma0=SIGMA0, tau=TAU, z_crit=Z_CRIT, device=device,
        training=TRAINING, bounds=BOUNDS, mask="diagonal + cyclic next input",
        architecture={str(n): architecture(n) for n in SAMPLE_SIZES},
    )
    path = HERE / "config.json"
    csv = HERE / "replications.csv"
    if path.exists():
        if json.loads(path.read_text(encoding="utf-8")) != config:
            raise SystemExit("Existing config.json differs. Use matching settings or a fresh folder.")
    elif csv.exists():
        raise SystemExit("Cannot resume replications.csv without its config.json.")
    else:
        save_text(path.name, json.dumps(config, indent=2) + "\n")
    if not csv.exists():
        return []
    saved = pd.read_csv(csv, float_precision="round_trip")
    if (list(saved.columns) != FIELDS or saved.duplicated(["n", "replication"]).any()
            or not saved.status.isin(["ok", "failed"]).all()):
        raise SystemExit("Invalid replication file. Check its header, keys and statuses.")
    return saved.to_dict("records")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    device = parser.parse_args().device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable. Select --device cpu or use a CUDA-enabled environment.")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    rows = resume(device)
    done = {(r["n"], r["replication"]) for r in rows}
    print(f"Device={device} | {len(done)} replications already saved", flush=True)
    start = perf_counter()
    for n in SAMPLE_SIZES:
        for q in range(1, Q + 1):
            if (n, q) in done:
                continue
            row = dict(n=n, replication=q, status="ok", error="")
            try:
                fit_replication(row, device)
            except Exception as exc:
                row.update(status="failed", error=f"{type(exc).__name__}: {exc}")
            rows.append(row)
            save_text("replications.csv", pd.DataFrame(rows, columns=FIELDS).to_csv(index=False))
            print(f"n={n} rep={q}/{Q} elapsed={perf_counter()-start:.1f}s "
                  f"{row['status']} {row['error']}", flush=True)
    results = pd.DataFrame(rows, columns=FIELDS)
    summary = summarize(results)
    save_text("summary.csv", summary.to_csv(index=False))
    plot_results(summary, results)
    print(summary.round(5).to_string(index=False))


if __name__ == "__main__":
    main()

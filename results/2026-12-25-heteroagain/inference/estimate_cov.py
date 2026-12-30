import argparse
import csv
import json
import os
import subprocess
import sys
from copy import deepcopy
from itertools import product
from pathlib import Path
from tempfile import NamedTemporaryFile

for variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[variable] = "1"

import numpy as np
import torch
from scipy.stats import gaussian_kde
from torch import nn

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2]))
from dqAux import covNet

TAU = 0.5
Q = TAU * (1 - TAU)
COEFFICIENTS = ("theta_1", "theta_2")


def fit(features, target, split, seed, weights=None, binary=False, scale=False):
    torch.manual_seed(seed)
    x = torch.as_tensor(features, dtype=torch.float32)
    y = torch.as_tensor(target, dtype=torch.float32)
    train, valid = (torch.as_tensor(idx, dtype=torch.long) for idx in split)
    w = torch.ones_like(y)
    if weights is not None:
        w = torch.as_tensor(weights / weights.mean(), dtype=torch.float32)
    if scale:
        model = nn.Sequential(nn.Linear(x.shape[1], 32), nn.ReLU(), nn.Linear(32, 1), nn.Softplus())
    else:
        model = covNet(x.shape[1], [5, 128], logic=binary)
    criterion = nn.BCELoss(reduction="none") if binary else nn.MSELoss(reduction="none")
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

    def loss(idx):
        errors = criterion(model(x[idx]).squeeze(1), y[idx])
        return (w[idx] * errors).mean()

    best = float("inf")
    for epoch in range(500):
        model.train()
        for batch in train[torch.randperm(len(train))].split(128):
            optimizer.zero_grad()
            loss(batch).backward()
            optimizer.step()
        model.eval()
        with torch.no_grad():
            score = loss(valid).item()
        if not np.isfinite(score):
            raise ValueError("Nonfinite validation loss")
        if score < best:
            best, best_epoch = score, epoch
            state = deepcopy(model.state_dict())
        elif epoch - best_epoch >= 10:
            break
    model.load_state_dict(state)
    with torch.no_grad():
        return model(x).squeeze(1).numpy().astype(float)


def kde_zero(values, backend, rscript):
    if backend == "scipy":
        density = gaussian_kde(values).evaluate(0.0)[0]
    else:
        result = subprocess.run(
            [rscript, "--vanilla", str(HERE / "kde_at_zero.R")],
            input="\n".join(map(str, values)) + "\n", text=True, stdout=subprocess.PIPE, check=True,
        )
        density = float(result.stdout)
    if not np.isfinite(density) or density <= 0:
        raise ValueError(f"Invalid {backend} density at zero")
    return density


def sandwich(v, density):
    n = len(v)
    s1 = Q * (v.T @ v) / n
    s2 = v.T @ (density[:, None] * v) / n
    inverse = np.linalg.inv(s2)
    return inverse @ s1 @ inverse


def estimate(args, n, rep, spec):
    folder = Path(f"n_{n}") / f"replication_{rep:03d}"
    source = args.input_root / f"outputs_n{n}_rep{rep:03d}" / folder
    run = source / spec
    output = args.output_dir / folder / f"cov_n{n}_rep{rep:03d}_{spec}.csv"
    backends = ("r", "scipy") if args.density_backend == "both" else (args.density_backend,)
    rows = []
    if output.exists():
        with output.open(newline="") as stream:
            rows = list(csv.DictReader(stream))
    completed = {(row["density_backend"], row["method"], row["coefficient"]) for row in rows}
    missing = [b for b in backends if not all(
        (b, method, name) in completed
        for method in ("homoskedastic", "heteroskedastic") for name in COEFFICIENTS
    )]
    need_oracle = not all(
        ("oracle", method, name) in completed
        for method in ("oracle_unweighted", "oracle_weighted") for name in COEFFICIENTS
    )
    if not missing and not need_oracle:
        return
    replace = set(missing)
    if need_oracle:
        replace.add("oracle")
    rows = [row for row in rows if row["density_backend"] not in replace]

    with np.load(source / "shared_data.npz") as data:
        x, z, truth = data["X"], data["Z"], data["theta_true"]
        split = data["train_idx"], data["validation_idx"]
    prep = json.loads((run / "metadata.json").read_text(encoding="utf-8"))["preprocessing"]
    z = (z - prep["z_mean"]) / prep["z_scale"]
    with (run / "estimates.csv").open(newline="") as stream:
        final, = (row for row in csv.DictReader(stream)
                  if row["stage"] == "after_clipping" and row["is_final"].lower() == "true")
    seed = 1000 * n + 10 * rep

    def projection_residuals(weights=None):
        phi = np.column_stack([
            fit(z, x[:, j], split, seed + j, weights, binary=(j == 0)) for j in range(2)
        ])
        return x - phi

    def record(method, backend, cov):
        if not np.isfinite(cov).all() or np.any(np.diag(cov) <= 0):
            raise ValueError(f"Invalid covariance for {method} ({backend})")
        for j, name in enumerate(COEFFICIENTS):
            theta = float(final[name])
            se = np.sqrt(cov[j, j] / n)
            lo, hi = theta - 1.96 * se, theta + 1.96 * se
            rows.append(dict(
                n=n, replication=rep, specification=spec, method=method,
                density_backend=backend, coefficient=name, estimate=theta, truth=truth[j],
                cov_11=cov[0, 0], cov_12=cov[0, 1], cov_22=cov[1, 1],
                se=se, ci_lower=lo, ci_upper=hi, covered=int(lo <= truth[j] <= hi),
            ))

    v = projection_residuals()
    if missing:
        with np.load(run / "predictions.npz") as data:
            residual = data["after_clipping_residual"].reshape(n)
        omega_inv = np.linalg.inv(np.cov(v, rowvar=False, ddof=1))
        scale = fit(np.column_stack((x, z)), np.abs(residual), split, seed + 2, scale=True)
        scale = np.maximum(scale, 1e-6)
        for backend in missing:
            f0 = kde_zero(residual, backend, args.rscript)
            record("homoskedastic", backend, Q * omega_inv / f0**2)
            density = kde_zero(residual / scale, backend, args.rscript) / scale
            record("heteroskedastic", backend, sandwich(projection_residuals(density), density))
    if need_oracle:
        with np.load(run / "data.npz") as data:
            oracle = 2 / (np.pi * np.sqrt(3) * data["sigma"].reshape(n))
        record("oracle_unweighted", "oracle", sandwich(v, oracle))
        record("oracle_weighted", "oracle", sandwich(projection_residuals(oracle), oracle))

    output.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile("w", dir=output.parent, newline="", delete=False) as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    os.replace(stream.name, output)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-root", type=Path, default=HERE.parent)
    parser.add_argument("--output-dir", type=Path, default=HERE / "output")
    parser.add_argument("--sample-sizes", nargs="+", type=int, choices=(1000, 2000), default=(1000, 2000))
    parser.add_argument("--specifications", nargs="+", choices=("original", "strong"), default=("original", "strong"))
    parser.add_argument("--replication-indices", nargs="+", type=int, choices=range(50), default=range(50))
    parser.add_argument("--density-backend", choices=("r", "scipy", "both"), default="both")
    parser.add_argument("--rscript", default="Rscript")
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    failed = False
    for n, rep, spec in product(args.sample_sizes, args.replication_indices, args.specifications):
        label = f"n={n} rep={rep:03d} {spec}"
        print(f"{label} inference", flush=True)
        try:
            estimate(args, n, rep, spec)
        except Exception as exc:
            print(f"{label} failed: {exc}", file=sys.stderr, flush=True)
            failed = True
    if failed:
        sys.exit(1)


if __name__ == "__main__":
    main()

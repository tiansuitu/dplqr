import argparse
import csv
import json
import math
import os
import sys
from copy import deepcopy
from pathlib import Path

sys.dont_write_bytecode = True
for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
             "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[name] = "1"

import numpy as np
import torch
from torch import nn

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OUTPUT = HERE / "output"
sys.path.insert(0, str(ROOT))
from model import build_model, checkLoss, clip_neural_weights, theta, transform_inputs
from storage import write_csv
from train import Split, epoch_metrics


def spline_basis(z):
    knots = np.array([0.] * 4 + [0.5, 1., 1.5] + [2.] * 4)
    x = z[..., None]
    basis = (knots[:-1] <= x) & (x < knots[1:])
    basis[..., 6] |= z == 2.0  # Include the right endpoint in the last nonempty interval.
    for degree in (1, 2, 3):
        widths = knots[degree:] - knots[:-degree]
        # Repeated knots have zero support and contribute zero.
        scaled = basis / np.where(widths > 0, widths, 1.0)
        basis = ((x - knots[:-degree - 1]) * scaled[..., :-1]
                 + (knots[degree + 1:] - x) * scaled[..., 1:])
    return basis[..., 1:].reshape(len(z), -1)


class AugmentedNet(nn.Module):
    def __init__(self, base_net, n_basis):
        super().__init__()
        self.base_net = base_net
        self.spline_linear = nn.Linear(n_basis, 1, bias=False)
        nn.init.zeros_(self.spline_linear.weight)

    @property
    def linLinear(self):
        return self.base_net.linLinear  # Used by train.epoch_metrics.

    def forward(self, x, features):
        k = self.spline_linear.in_features
        return self.base_net(x, features[:, :-k]) + self.spline_linear(features[:, -k:])


def fit(net, split, hp, seeds, adam):
    x, features, y = split.train
    torch.manual_seed(seeds["dropout"])
    generator = torch.Generator(device="cpu").manual_seed(seeds["minibatch"])
    loss_fn = checkLoss(tau=0.5)
    optimizer = torch.optim.Adam(
        [{"params": [p for p in net.base_net.parameters() if p.requires_grad]},
         {"params": net.spline_linear.parameters(), "weight_decay": 0.0}],
        lr=hp["learning_rate"], betas=tuple(adam["betas"]),
        eps=adam["eps"], weight_decay=adam["weight_decay"],
    )
    best_loss = math.inf
    stale = 0
    for epoch in range(1, hp["epochs"] + 1):
        net.train()
        order = torch.randperm(len(y), generator=generator)
        for idx in order.split(hp["batch_size"]):
            optimizer.zero_grad(set_to_none=True)
            loss = loss_fn(net(x[idx], features[idx]), y[idx])
            loss.backward()
            optimizer.step()

        val = epoch_metrics(net, split, epoch)["validation_loss"]
        stale = 0 if val < best_loss else stale + 1
        if val <= best_loss:
            best_loss = val
            best_state = deepcopy(net.state_dict())
        if stale >= hp["patience"]:
            break
    net.load_state_dict(best_state)
    net.eval()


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
        z = data["Z"]
        x, z_std = transform_inputs(data["X"], z, prep, "cpu")
        train, valid = data["train_idx"], data["validation_idx"]
    with np.load(strong / "data.npz") as data:
        y = torch.as_tensor(data["Y"][:, None], dtype=torch.float32)
    basis = torch.as_tensor(spline_basis(z), dtype=torch.float32)
    features = torch.cat((z_std, basis), dim=1)
    split = Split((x[train], features[train], y[train]),
                  (x[valid], features[valid], y[valid]), prep)

    base = build_model(meta["architecture"], meta["seeds"])
    net = AugmentedNet(base, basis.shape[1])
    fit(net, split, meta["hyperparameters"], meta["seeds"], config["adam"])
    before = theta(base)
    clip_neural_weights(base)
    after = theta(base)
    return {
        "n": n, "rep": rep,
        "base_theta_1": baseline["theta_1"], "base_theta_2": baseline["theta_2"],
        "aug_before_theta_1": before[0], "aug_before_theta_2": before[1],
        "aug_after_theta_1": after[0], "aug_after_theta_2": after[1],
    }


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
                    "bias": bias, "scaled_bias": math.sqrt(n) * bias,
                    "mcse": mcse, "scaled_mcse": math.sqrt(n) * mcse,
                })
    if not summary:
        raise SystemExit("No saved replications.")
    path = OUTPUT / "summary.csv"
    write_csv(path, summary)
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
            write_csv(path, [run(n, rep, config)])


if __name__ == "__main__":
    main()

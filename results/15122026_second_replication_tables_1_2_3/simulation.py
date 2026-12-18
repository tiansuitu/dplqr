"""Zhong & Wang, Simulation I, Case 3. Fit DPLQR at the median."""

import hashlib
import itertools
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
from copy import deepcopy
from statistics import NormalDist

import numpy as np
import pandas as pd
from scipy.special import ndtr
import torch
from torch import nn

BASE = Path(__file__).resolve().parent
R_HELPER = BASE / "density.R"
THETA = np.array([1., -1.])
TAU = 0.5
CRITICAL = NormalDist().inv_cdf(.975)


def nuisance(z, case):
    """Case 3 location in (15), also the median nuisance in (16)."""
    if case != 3:
        raise ValueError("This simulation supports only Case 3")
    z1, z2, z3, z4, z5, z6, z7, z8 = z.T
    return .61 * (
        np.exp(z1 * (1 + z2 - np.pi * z3 * z4) / 2) * (z5 + .2)
        + z5 * (z4 - .3) / (abs(2 * z4 - 1) + 1)
        + 2 * np.sin(z5) * abs(z5 * z6 - .6) + np.log(z6 + z7 * z8)
    )


def covariates(rng, size):
    # A shared normal factor gives all ten latent normals correlation 1/2.
    g = (rng.normal(size=(size, 1)) + rng.normal(size=(size, 10))) / np.sqrt(2)
    u = 2 * ndtr(g)
    return np.column_stack((u[:, 8] > 1, u[:, 9])), u[:, :8]


def dataset(key, cfg):
    case, n, _ = key
    sample, split, test = np.random.SeedSequence([cfg["seed"], *key]).spawn(3)
    rng = np.random.default_rng(sample)
    x, z = covariates(rng, n)
    y = x @ THETA + nuisance(z, case) + rng.standard_t(3, n)
    order = np.random.default_rng(split).permutation(n)
    k = round(n * cfg["train_fraction"])
    train, valid = [(x[i], z[i], y[i]) for i in (order[:k], order[k:])]
    # X and Y are unnecessary on the independent test set for (16).
    _, test_z = covariates(np.random.default_rng(test), cfg["test_size"])
    return train, valid, test_z, nuisance(test_z, case)


def check_loss(prediction, y, tau):
    residual = y - prediction
    return torch.maximum(tau * residual, (tau - 1) * residual).mean()


def network(depth, width, *, sparse=False, binary=False):
    """The released constructors use a first hidden layer plus depth more."""
    layers = []
    for j in range(depth + 1):
        layers.extend([nn.Linear(8 if j == 0 else width, width), nn.ReLU()])
    layers.append(nn.Linear(width, 1))
    if binary:
        layers.append(nn.Sigmoid())
    if sparse:
        for layer in layers:
            if isinstance(layer, nn.Linear):
                # Randomly fix exactly half the incoming links per row at zero.
                w = layer.weight
                ranks = torch.rand_like(w).argsort(dim=1)
                mask = ranks < w.shape[1] // 2
                with torch.no_grad():
                    w.mul_(mask)
                w.register_hook(lambda grad, keep=mask: grad * keep)
    return nn.Sequential(*layers)


class JointQuantile(nn.Module):
    def __init__(self, depth, width):
        super().__init__()
        self.linear = nn.Linear(2, 1, bias=False)
        self.m = network(depth, width, sparse=True)

    def forward(self, x, z):
        return self.linear(x) + self.m(z)


def training_path(model, train, valid, loss, batch, lr, stops):
    """Yield the best validation state at each (epoch cap, patience) stop."""
    inputs, y = train
    val_inputs, val_y = valid
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    pending = list(stops)
    best = math.inf
    for epoch in range(1, max(cap for cap, _ in pending) + 1):
        model.train()
        for idx in torch.randperm(len(y)).split(batch):
            optimizer.zero_grad(set_to_none=True)
            pred = model(*(v[idx] for v in inputs)).flatten()
            loss(pred, y[idx]).backward()
            optimizer.step()

        model.eval()
        with torch.no_grad():
            score = loss(model(*val_inputs).flatten(), val_y).item()
        if not math.isfinite(score):
            raise FloatingPointError("Nonfinite validation loss")
        if score < best:
            best, best_epoch = score, epoch
            state = deepcopy(model.state_dict())
        done = [(cap, p) for cap, p in pending if epoch >= cap or epoch - best_epoch >= p]
        if done:
            yield done, state
            pending = [pair for pair in pending if pair not in done]
            if not pending:
                break


def select_model(train, valid, tau, grid, seed, checkpoint):
    """Resume after each (depth, width, batch, lr) path, keeping one winner."""
    paths = itertools.product(grid["depth"], grid["width"], grid["batch"], grid["lr"])
    stops = list(itertools.product(grid["epochs"], grid["patience"]))
    best = {"next": 0, "score": math.inf}
    if checkpoint.exists():
        best = torch.load(checkpoint, map_location="cpu", weights_only=True)

    def loss(pred, y):
        return check_loss(pred, y, tau)

    val_inputs, val_y = valid
    for i, (d, w, batch, lr) in enumerate(paths):
        if i < best["next"]:
            continue
        # Common starts, masks and shuffling across tuning choices of a given shape.
        torch.manual_seed(seed)
        model = JointQuantile(d, w)
        candidate = deepcopy(model)
        for done, state in training_path(model, train, valid, loss, batch, lr, stops):
            # Clipping the saved candidate must not change an ongoing longer path.
            candidate.load_state_dict(state)
            candidate.eval()
            with torch.no_grad():
                for param in candidate.m.parameters():
                    param.clamp_(-1, 1)
                score = loss(candidate(*val_inputs).flatten(), val_y).item()
            if not math.isfinite(score):
                raise FloatingPointError("Nonfinite grid score")
            for cap, patience in done:
                if score < best["score"]:
                    best = dict(score=score, hp=(d, w, batch, lr, cap, patience),
                                state=deepcopy(candidate.state_dict()))
        best["next"] = i + 1
        temp = checkpoint.with_suffix(".tmp")
        torch.save(best, temp)
        temp.replace(checkpoint)

    winner = JointQuantile(*best["hp"][:2])
    winner.load_state_dict(best["state"])
    return winner.eval(), best["hp"]


def projection(train, valid, j, hp, seed):
    """Section 4 estimates each E[X_j | Z] separately by squared error."""
    (x, z), _ = train
    (xv, zv), _ = valid
    d, w, batch, lr, cap, patience = hp
    torch.manual_seed(seed)
    model = network(d, w, binary=(j == 0))
    path = training_path(model, ((z,), x[:, j]), ((zv,), xv[:, j]),
                         nn.MSELoss(), batch, lr, [(cap, patience)])
    _, state = next(path)
    model.load_state_dict(state)
    with torch.no_grad():
        return model.eval()(z).flatten().numpy()


def covariance(x, phi, tau, f0):
    """Equation (14) divided by the estimation size, for theta-hat itself."""
    v = x - phi
    v -= v.mean(axis=0)
    omega = v.T @ v / (len(x) - 1)
    if not np.isfinite(f0) or f0 <= 0 or np.linalg.eigvalsh(omega)[0] <= 0:
        raise ArithmeticError("Invalid residual density or projection covariance")
    return tau * (1 - tau) * np.linalg.solve(omega, np.eye(2)) / (len(x) * f0**2)


def residual_density(exe, folder, residuals):
    """Send only the fitted residuals to R and read the density at zero."""
    env = dict(os.environ, TMPDIR=str(folder), TEMP=str(folder), TMP=str(folder))
    values = "".join(f"{r:.18e}\n" for r in residuals)
    proc = subprocess.run([exe, "--vanilla", str(R_HELPER)], cwd=BASE,
                          env=env, input=values, text=True, capture_output=True)
    if proc.returncode:
        raise RuntimeError(proc.stderr or proc.stdout)
    return float(proc.stdout)


def fit_cell(data, tau, cfg, key, checkpoint, exe):
    if tau != TAU:
        raise ValueError("This simulation supports only the median (tau = 0.5)")
    train, valid, test_z, test_m = data
    x, z, y = train
    # Fit preprocessing on the estimation sample only, for both neural fits.
    center, scale = z.mean(0), z.std(0)

    def tensor(a):
        return torch.as_tensor(a, dtype=torch.float32)

    def tensors(xi, zi, yi):
        return (tensor(xi), tensor((zi - center) / scale)), tensor(yi)

    tr, va = tensors(*train), tensors(*valid)
    entropy = [cfg["seed"], *key, *float(tau).as_integer_ratio()]
    seeds = np.random.SeedSequence(entropy).generate_state(3)
    model, hp = select_model(tr, va, tau, cfg["grid"], int(seeds[0]), checkpoint)
    with torch.no_grad():
        beta = model.linear.weight.detach().flatten().double().numpy()
        residuals = y - x @ beta - model.m(tr[0][1]).flatten().numpy()
        m_deep = model.m(tensor((test_z - center) / scale)).flatten().numpy()
    phi = np.column_stack([projection(tr, va, j, hp, int(seeds[j+1])) for j in range(2)])
    f0 = residual_density(exe, checkpoint.parent, residuals)
    se = np.sqrt(covariance(x, phi, tau, f0)[0, 0])

    # The symmetric t(3) errors have median zero.
    truth = test_m
    lower, upper = beta[0] - CRITICAL * se, beta[0] + CRITICAL * se
    if not lower <= upper or m_deep.shape != truth.shape:
        raise ValueError("Invalid interval or test prediction shape")
    ratio = np.mean((m_deep - truth)**2) / np.mean(truth**2)
    return {"DPLQR": dict(theta1=float(beta[0]), lower=float(lower),
                          upper=float(upper), relative_mse=float(ratio))}


def write_json(path, value):
    temp = path.with_suffix(".tmp.json")
    temp.write_text(json.dumps(value, allow_nan=False, indent=2), encoding="utf-8")
    temp.replace(path)


def prepare(out, cfg, rscript):
    """Check the environment before the first missing fit, including on resume."""
    from importlib.metadata import version

    exe = (rscript or os.getenv("RSCRIPT") or shutil.which("Rscript")
           or "C:/Program Files/R/R-4.6.1/bin/Rscript.exe")
    out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    versions = {p: version(p) for p in ("numpy", "scipy", "torch")}
    versions["R"] = subprocess.check_output(
        [exe, "--version"], stderr=subprocess.STDOUT, text=True
    ).strip()
    sources = {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
               for p in (Path(__file__), R_HELPER)}
    manifest = out / "manifest.json"
    spec = dict(config=cfg, software=versions, sources=sources)
    if manifest.exists():
        if json.loads(manifest.read_text(encoding="utf-8")) != spec:
            raise ValueError("Settings, sources or software changed. Choose a new run name.")
    elif any(out.iterdir()):
        raise ValueError("Missing manifest for nonempty run folder. Choose a new run name.")
    else:
        write_json(manifest, spec)
    return exe


def results(cfg, run_name, run_missing=True, rscript=None):
    """Return complete median DPLQR records for one sample size."""
    if not run_name or Path(run_name).name != run_name or run_name == "..":
        raise ValueError("Use a single folder name for the run")
    cfg = json.loads(json.dumps(cfg))  # Normalize notebook tuples to JSON arrays.
    if cfg["cases"] != [3]:
        raise ValueError("This simulation supports only Case 3")
    if cfg["taus"] != [TAU]:
        raise ValueError("This simulation supports only the median (tau = 0.5)")
    if len(cfg["sizes"]) != 1:
        raise ValueError("Run each sample size in its own notebook and output folder")
    if (cfg["repetitions"] < 2 or cfg["test_size"] < 1 or not 0 < cfg["train_fraction"] < 1
            or any(w % 2 for w in cfg["grid"]["width"])):
        raise ValueError("Check sample counts, split and even widths")
    for values in [cfg["sizes"], *cfg["grid"].values()]:
        if not values or len(set(values)) != len(values) or min(values) <= 0:
            raise ValueError("Each design or grid axis needs distinct positive values")

    out = BASE / "outputs" / run_name
    if run_missing:
        exe = prepare(out, cfg, rscript)
    else:
        manifest = out / "manifest.json"
        if not manifest.exists() or json.loads(manifest.read_text(encoding="utf-8"))["config"] != cfg:
            raise ValueError("Use the settings and run name of an existing run for table-only mode")

    rows = []
    n = cfg["sizes"][0]
    for rep in range(1, cfg["repetitions"] + 1):
        key = (3, n, rep)  # Keep the same draws regardless of kernel or execution order.
        stem = f"case3_n{n}_rep{rep:03}_tau{TAU}"
        path, checkpoint = out / (stem + ".json"), out / (stem + ".pt")
        if not path.exists():
            if not run_missing:
                raise FileNotFoundError(f"Incomplete run. Missing {path.name}")
            cell = fit_cell(dataset(key, cfg), TAU, cfg, key, checkpoint, exe)
            write_json(path, cell)
            checkpoint.unlink(missing_ok=True)
        cell = json.loads(path.read_text(encoding="utf-8"))
        if set(cell) != {"DPLQR"}:
            raise ValueError(f"Expected only DPLQR in {path.name}")
        rows.append(dict(case=3, n=n, rep=rep, tau=TAU, method="DPLQR", **cell["DPLQR"]))

    frame = pd.DataFrame(rows)
    if not np.isfinite(frame[["theta1", "lower", "upper", "relative_mse"]]).all().all():
        raise ValueError("Missing or nonfinite replicate values")
    return frame


def summarize(raw):
    """Compute the three tables from unrounded replication records."""
    target = THETA[0]
    rows = raw.assign(error=raw.theta1 - target,
                      covered=(raw.lower <= target) & (target <= raw.upper))
    return rows.groupby(["case", "n", "tau", "method"]).agg(
        bias=("error", "mean"),
        sd=("theta1", "std"),  # sample SD, denominator Q - 1
        coverage=("covered", "mean"),
        relative_mse=("relative_mse", "mean"),
    )


def combined_summary(cfg, run_prefix):
    """Read both sizes without launching fits. Return None until both runs match and finish."""
    frames = []
    reference = None
    for n in (1000, 2000):
        name = f"{run_prefix}_n{n}"
        manifest = BASE / "outputs" / name / "manifest.json"
        if not manifest.is_file():
            return None
        spec = json.loads(manifest.read_text(encoding="utf-8"))
        expected = json.loads(json.dumps(dict(cfg, sizes=[n])))
        if spec.pop("config") != expected or (reference is not None and reference != spec):
            return None
        reference = spec  # Require identical fitting code, R helper and software.
        try:
            frames.append(results(expected, name, run_missing=False))
        except FileNotFoundError:
            return None
    return summarize(pd.concat(frames, ignore_index=True))


def table_html(summary, cfg, number):
    """Show the Case 3 DPLQR results with the precision used on JBES p. 609."""
    titles = {
        1: "Bias and standard deviation (in parentheses) of θ̂₁",
        2: "Empirical coverage probability of the 95% confidence interval for θ₁",
        3: "Relative mean squared error of m̂",
    }
    sizes, taus = cfg["sizes"], cfg["taus"]
    columns = "".join(f'<th scope="col">τ = {q:.2f}</th>' for q in taus)
    table = [f'<table class="zw"><caption><b>Table {number}.</b> {titles[number]} '
             'for DPLQR in Case 3 with homoscedastic errors.</caption>',
             f'<thead><tr><th scope="col"><i>n</i></th>{columns}</tr></thead><tbody>']
    for n in sizes:
        table.append(f'<tr><th scope="row">{n}</th>')
        for q in taus:
            row = summary.loc[(3, n, q, "DPLQR")]
            if number == 1:
                value = f"{row.bias:.4f}<br>({row.sd:.4f})"
            elif number == 2:
                value = f"{row.coverage:.3f}"
            else:
                value = f"{row.relative_mse:.4f}"
            table.append(f"<td>{value}</td>")
        table.append("</tr>")
    return "".join(table) + "</tbody></table>"


def tables_html(summary, cfg):
    style = """<style>
    table.zw {width:100%; border-collapse:collapse; margin:0 0 2em; font:14px/1.35 system-ui;
              font-variant-numeric:tabular-nums; border-block:1px solid #4969a5}
    .zw caption {caption-side:top; text-align:left; padding:0 0 .6em; color:inherit}
    .zw :is(td,th) {text-align:center; vertical-align:middle; padding:.3em .5em;
                    white-space:nowrap; font-weight:400; border:0}
    .zw thead tr {border-bottom:1px solid #4969a5}
    .zw tbody tr:nth-child(odd), .zw tbody tr:nth-child(even) {background:transparent}
    </style>"""
    return style + "".join(table_html(summary, cfg, i) for i in (1, 2, 3))


def save_tables(summary, cfg, path):
    """Save a standalone copy of exactly the tables displayed in the notebook."""
    tables = tables_html(summary, cfg)
    title = "Simulation I · Case 3 DPLQR · τ = 0.5"
    path.write_text(f'<!doctype html><meta charset="utf-8"><title>{title}</title>' + tables,
                    encoding="utf-8")
    return tables


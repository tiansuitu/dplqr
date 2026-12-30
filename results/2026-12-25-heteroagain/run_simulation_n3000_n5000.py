"""Windows-safe CLI. Each worker owns an entire (n, replication) pair."""

import os
import sys

# Set these before any worker imports NumPy, SciPy or torch.
if __name__ in {"__main__", "__mp_main__"}:
    sys.dont_write_bytecode = True
    for variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                     "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS"):
        os.environ[variable] = "1"
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"

import argparse
import hashlib
import json
import multiprocessing as mp
import platform
import signal
import subprocess
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

# Python 3.9 has no hashlib.file_digest. storage.py and tune.py call it at runtime.
if not hasattr(hashlib, 'file_digest'):
    def _file_digest(stream, digest, /, *, _bufsize=2 ** 18):
        hasher = hashlib.new(digest)
        while True:
            chunk = stream.read(_bufsize)
            if not chunk:
                break
            hasher.update(chunk)
        return hasher
    hashlib.file_digest = _file_digest

import torch
from filelock import FileLock, Timeout

from dgp import generate_responses, seeds_for
from model import ROOT
from storage import (
    completed, digest, export_selection, file_digest, read_checked,
    shared_sample, write_json, write_npz,
)
from train import prepare_split
from tune import configurations, tune

HERE = Path(__file__).resolve().parent
DEFAULTS = json.loads((HERE / "simulation_config_n3000_n5000.json").read_text(encoding="utf-8"))


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--grid", choices=("full", "reduced"), default="full")
    p.add_argument("--master-seed", type=int, default=DEFAULTS["master_seed"])
    p.add_argument("--output-dir", type=Path, help="Relative paths start at this script's directory")
    p.add_argument("--sample-sizes", type=int, nargs="+", choices=DEFAULTS["sample_sizes"],
                   default=DEFAULTS["sample_sizes"])
    p.add_argument("--specifications", nargs="+", choices=DEFAULTS["specifications"],
                   default=DEFAULTS["specifications"])
    group = p.add_mutually_exclusive_group()
    group.add_argument("--replications", type=int, default=DEFAULTS["replications"],
                       help="Run zero-based indices 0 through N-1")
    group.add_argument("--replication-indices", type=int, nargs="+",
                       help="Run only these zero-based indices")
    p.add_argument("--log-every", type=int, default=10, help="Candidate reporting interval")
    args = p.parse_args(argv)
    if min(args.workers, args.replications, args.log_every) < 1 or args.master_seed < 0:
        p.error("Counts must be positive and the master seed must be nonnegative")
    if args.replication_indices and min(args.replication_indices) < 0:
        p.error("Replication indices must be nonnegative")
    if args.device == "cuda":
        if args.workers != 1:
            p.error("Use --workers 1 with CUDA")
        if not torch.cuda.is_available():
            p.error("CUDA is unavailable in the selected PyTorch environment")
    args.sample_sizes = list(dict.fromkeys(args.sample_sizes))
    args.specifications = list(dict.fromkeys(args.specifications))
    args.indices = (list(dict.fromkeys(args.replication_indices))
                    if args.replication_indices else list(range(args.replications)))
    default_dir = "outputs_n3000_n5000" if args.grid == "full" else "outputs_n3000_n5000_reduced"
    args.output_dir = (HERE / (args.output_dir or default_dir)).resolve()
    return args


def effective_config(args):
    # Execution subsets and the total replication count must not affect identities.
    config = {k: v for k, v in DEFAULTS.items()
              if k not in {"replications", "full_grid", "reduced_grid"}}
    config.update(master_seed=args.master_seed, grid_mode=args.grid,
                  grid=DEFAULTS[args.grid + "_grid"], device=args.device)
    if (config["tau"] != 0.5 or config["sample_sizes"] != [3000, 5000]
            or config["specifications"] != ["original", "strong"]
            or config["theta_true"] != [1.0, -1.0] or config["n_test"] != 5000
            or (config["train_fraction"], config["validation_fraction"]) != (0.8, 0.2)
            or config["sparsity_ratio"] != 0.5):
        raise ValueError("The fixed Case 6 design in simulation_config.json has changed")
    candidates = configurations(config["grid"])
    if not candidates or len({digest(hp) for hp in candidates}) != len(candidates):
        raise ValueError("The tuning grid must be nonempty and contain unique candidates")
    if args.grid == "full" and len(candidates) != 384:
        raise ValueError("Table 13 requires 384 candidates")
    return config


def git_sha():
    try:
        return subprocess.check_output(
            ["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def register_experiment(args, config, workers):
    requirements = (HERE / "requirements.txt").read_text(encoding="utf-8").splitlines()
    names = [line.split("==", 1)[0] for line in requirements if "==" in line]
    packages = {name: version(name) for name in names}
    software = {"python": platform.python_version(), "packages": packages,
                "torch_build": str(torch.__version__), "cuda_runtime": torch.version.cuda}
    hardware = {
        "system": platform.platform(), "machine": platform.machine(),
        "processor": platform.processor(), "logical_cpus": os.cpu_count(),
        "device": args.device, "threads_per_worker": 1,
    }
    if args.device == "cuda":
        gpu = torch.cuda.get_device_properties(0)
        hardware.update(gpu=gpu.name, memory_bytes=gpu.total_memory,
                        capability=[gpu.major, gpu.minor], cudnn=torch.backends.cudnn.version())
    sources = [HERE / name for name in (
        "dgp.py", "model.py", "load_model.py", "train.py", "tune.py", "storage.py",
        "run_simulation.py",
    )] + [ROOT / "dqAux.py"]
    identity = {
        "schema": 1, "config": config, "software": software,
        "source_sha256": {path.name: file_digest(path) for path in sources},
        "device_model": hardware.get("gpu", hardware["processor"]),
    }
    experiment_id = digest(identity)
    path = args.output_dir / "experiment_metadata.json"
    if path.is_file():
        metadata = read_checked(path)
        if metadata["experiment_id"] != experiment_id:
            raise ValueError(f"Incompatible experiment at {path}. Use another --output-dir.")
    else:
        ignored = {".run.lock", ".experiment_metadata.json.tmp"}
        if any(p.name not in ignored for p in args.output_dir.iterdir()):
            raise ValueError(f"Missing experiment metadata in nonempty {args.output_dir}")
        metadata = {**identity, "experiment_id": experiment_id, "invocations": []}
    metadata["invocations"].append({
        "utc": datetime.now(timezone.utc).isoformat(), "git_sha": git_sha(),
        "hardware": hardware, "requested_workers": args.workers, "workers": workers,
        "sample_sizes": args.sample_sizes, "specifications": args.specifications,
        "replication_indices": args.indices, "log_every": args.log_every,
        "output_dir": str(args.output_dir), "executable": sys.executable,
    })
    write_json(path, metadata, checked=True)
    return experiment_id


def initialize_worker():
    if mp.current_process().name != "MainProcess":
        signal.signal(signal.SIGINT, signal.SIG_IGN)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.set_float32_matmul_precision("highest")


def run_replication(job):
    root, experiment_id, config, n, rep, specs, log_every = job
    folder = root / f"n_{n}" / f"replication_{rep:03d}"
    folder.mkdir(parents=True, exist_ok=True)
    base = {
        "experiment_id": experiment_id, "n": n, "replication": rep,
        "master_seed": config["master_seed"],
        "data_seeds": seeds_for(config["master_seed"], n, rep),
    }
    shared = shared_sample(folder, base, config)
    # Bind recovery to the actual shared arrays, independent of NPZ file timestamps.
    fingerprint = hashlib.sha256()
    for key in sorted(shared):
        fingerprint.update(shared[key].tobytes())
    for spec in specs:
        context = {**base, "specification": spec, "shared_arrays_sha256": fingerprint.hexdigest()}
        out = folder / spec
        out.mkdir(exist_ok=True)
        if completed(out, context):
            print(f"n={n} spec={spec} rep={rep:03d} verified, skipping", flush=True)
            continue
        (out / "complete.json").unlink(missing_ok=True)
        responses = generate_responses(shared, spec)
        write_npz(out / "data.npz", responses)
        split = prepare_split(
            shared["X"], shared["Z"], responses["Y"],
            shared["train_idx"], shared["validation_idx"], config["device"],
        )
        best_path = tune(out, context, split, config, log_every)
        export_selection(out, context, best_path, shared, responses, config["device"])


def main(argv=None):
    args = parse_args(argv)
    config = effective_config(args)
    workers = min(args.workers, os.cpu_count() or 1, len(args.sample_sizes) * len(args.indices))
    if sys.platform == "win32":
        workers = min(workers, 61)  # Reserve Windows wait handles for the pool.
    args.output_dir.mkdir(parents=True, exist_ok=True)
    lock = FileLock(str(args.output_dir / ".run.lock"), timeout=0)
    try:
        with lock:
            experiment_id = register_experiment(args, config, workers)
            jobs = [(args.output_dir, experiment_id, config, n, rep, args.specifications,
                     args.log_every) for n in args.sample_sizes for rep in args.indices]
            print(f"{len(jobs)} replication jobs, {len(args.specifications)} specifications, "
                  f"{len(configurations(config['grid']))} candidates each, {workers} worker(s) "
                  f"on {args.device}. Output {args.output_dir}", flush=True)
            if workers == 1:
                initialize_worker()
                for job in jobs:
                    run_replication(job)
            else:
                with mp.get_context("spawn").Pool(workers, initializer=initialize_worker) as pool:
                    for _ in pool.imap_unordered(run_replication, jobs, chunksize=1):
                        pass
    except Timeout as exc:
        raise SystemExit(f"Output directory is already in use: {args.output_dir}") from exc


if __name__ == "__main__":
    mp.freeze_support()
    main()

"""Atomic files, consistency checks and selected-model exports."""

import csv
import hashlib
import json
import os
import shutil
from contextlib import contextmanager

import numpy as np
import torch

from dgp import generate_shared
from load_model import load_model, predict_components
from model import clip_neural_weights

BEFORE = "checkpoint_before_clipping.pt"
AFTER = "checkpoint_after_clipping.pt"
REQUIRED = (
    "data.npz", BEFORE, AFTER, "predictions.npz", "estimates.csv",
    "search.json", "tuning_results.csv", "training_history.csv", "metadata.json",
)


def digest(value):
    encoded = json.dumps(value, sort_keys=True, allow_nan=False, separators=(",", ":"))
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def file_digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


@contextmanager
def atomic(path, binary=False):
    """One writer per directory. A crash leaves at most an ignored sibling temp."""
    tmp = path.with_name("." + path.name + ".tmp")
    try:
        options = {} if binary else {"encoding": "utf-8", "newline": ""}
        with tmp.open("wb" if binary else "w", **options) as stream:
            yield stream
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def write_json(path, values, *, checked=False):
    if checked:
        values = {**values, "checksum": digest(values)}
    with atomic(path) as stream:
        json.dump(values, stream, allow_nan=False, indent=None if checked else 2)
        stream.write("\n")


def read_checked(path):
    try:
        obj = json.loads(path.read_text(encoding="utf-8"))
        if obj.pop("checksum") != digest(obj):
            raise ValueError("checksum mismatch")
        return obj
    except (ValueError, KeyError, AttributeError, TypeError) as exc:
        raise ValueError(f"Invalid or corrupted file {path}") from exc


def write_csv(path, rows):
    with atomic(path) as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_npz(path, arrays):
    with atomic(path, binary=True) as stream:
        np.savez_compressed(stream, **arrays)


def write_pt(path, checkpoint):
    with atomic(path, binary=True) as stream:
        torch.save(checkpoint, stream)


def shared_sample(folder, context, config):
    path = folder / "shared_data.npz"
    meta = folder / "metadata.json"
    if path.is_file() and meta.is_file():
        try:
            record = read_checked(meta)
        except ValueError:
            record = {}
        if record and record["context"] != context:
            raise ValueError(f"Incompatible shared data in {folder}")
        if record and file_digest(path) == record["shared_sha256"]:
            with np.load(path, allow_pickle=False) as saved:
                return dict(saved)
    # The exact same independent streams also repair an incomplete pair of files.
    shared = generate_shared(context["n"], context["data_seeds"], config)
    write_npz(path, shared)
    write_json(meta, {"context": context, "shared_sha256": file_digest(path)}, checked=True)
    return shared


def completed(folder, context):
    """A marker alone is insufficient. Validate every listed output before skipping."""
    try:
        marker = read_checked(folder / "complete.json")
        return marker["context"] == context and all(
            file_digest(folder / name) == marker["files"][name] for name in REQUIRED
        )
    except (FileNotFoundError, KeyError, ValueError, TypeError):
        return False


def export_selection(folder, context, best_path, shared, responses, device):
    """The winner has already been selected. This is the first use of test inputs."""
    if best_path != folder / BEFORE:
        with best_path.open("rb") as src, atomic(folder / BEFORE, binary=True) as dst:
            shutil.copyfileobj(src, dst)
    net, checkpoint = load_model(folder / BEFORE, device)
    if checkpoint["context"] != context or checkpoint["stage"] != "before_clipping":
        raise ValueError(f"Wrong selection checkpoint for {folder}")
    prep = checkpoint["preprocessing"]
    arrays, estimates = {}, []
    for stage in ("before_clipping", "after_clipping"):
        if stage == "after_clipping":
            clip_neural_weights(net)
            write_pt(folder / AFTER, {
                **checkpoint, "stage": stage, "is_final": True,
                "state_dict": net.state_dict(),
            })
        estimates.append({
            "stage": stage, "is_final": stage == "after_clipping",
            "candidate": checkpoint["candidate"], "best_epoch": checkpoint["best_epoch"],
            "theta_1": checkpoint["theta_hat"][0], "theta_2": checkpoint["theta_hat"][1],
        })
        for prefix in ("", "test_"):
            preds = predict_components(net, shared[prefix + "X"], shared[prefix + "Z"], prep)
            preds["residual"] = responses[prefix + "Y"] - preds["Y_hat"]
            for name, value in preds.items():
                if not np.isfinite(value).all():
                    raise FloatingPointError(f"Nonfinite {prefix}{stage}_{name}")
                arrays[f"{prefix}{stage}_{name}"] = value

    write_npz(folder / "predictions.npz", arrays)
    write_csv(folder / "estimates.csv", estimates)
    write_csv(folder / "training_history.csv", checkpoint["history"])
    metadata = {k: v for k, v in checkpoint.items()
                if k not in {"state_dict", "optimizer_state_dict", "history", "stage", "is_final"}}
    write_json(folder / "metadata.json", {
        **metadata, "final_checkpoint": AFTER, "selection_checkpoint": BEFORE,
        "shared_data": "../shared_data.npz",
        "clipped_parameters": "nonlinear weights and biases only, [-1, 1]",
    })
    # Publishing this last allows an incomplete export to be rebuilt from the search.
    write_json(folder / "complete.json", {
        "context": context,
        "files": {name: file_digest(folder / name) for name in REQUIRED},
    }, checked=True)

"""Validation-only grid search with a durable commit after each candidate."""

import itertools
import time

from dgp import seeds_for
from storage import BEFORE, file_digest, read_checked, write_csv, write_json, write_pt
from train import fit_candidate

AXES = ("depth", "width", "epochs", "batch_size", "patience", "learning_rate")


def configurations(grid):
    return [dict(zip(AXES, values)) for values in itertools.product(*(grid[k] for k in AXES))]


def winner(rows):
    return min(
        (row for row in rows if row["status"] == "completed"),
        key=lambda row: (row["best_validation_loss"], row["candidate"]),
        default=None,
    )


def candidate_row(index, hp, seeds, history, elapsed, error=None):
    last = history[-1] if history else {}
    # A validation tie writes the later epoch's checkpoint, just as in fit_candidate.
    best = min(history, key=lambda m: (m["validation_loss"], -m["epoch"]), default={})
    return {
        "candidate": index, **hp, "hidden_layers": hp["depth"] + 1,
        **{key + "_seed": value for key, value in seeds.items()},
        "status": "failed" if error is not None else "completed",
        "error": "" if error is None else f"{type(error).__name__}: {error}",
        "theta_1": best.get("theta_1"), "theta_2": best.get("theta_2"),
        "best_validation_loss": best.get("validation_loss"),
        "best_epoch": best.get("epoch"), "epochs_completed": len(history),
        "final_train_loss": last.get("train_loss"),
        "final_validation_loss": last.get("validation_loss"),
        "runtime_seconds": elapsed,
    }


def recover(folder, context, grid):
    path = folder / "search.json"
    if not path.exists():
        if (folder / "tuning_results.csv").exists() or (folder / BEFORE).exists():
            raise ValueError(f"Missing search state in {folder}. Restore search.json from backup.")
        return [], None, None

    state = read_checked(path)
    if state["context"] != context:
        raise ValueError(f"Incompatible search or input data in {folder}")
    rows = state["rows"]
    # Only the last attempt may have failed. Its replacement reuses the same ID.
    if rows and rows[-1]["status"] == "failed":
        rows.pop()
    for i, row in enumerate(rows, 1):
        if (i > len(grid) or row["candidate"] != i or row["status"] != "completed"
                or any(row[k] != v for k, v in grid[i - 1].items())):
            raise ValueError(f"Invalid candidate sequence in {path}")
    best = winner(rows)
    if best is None:
        return rows, None, None

    source = folder / f".best_{best['candidate']:03d}.pt"
    checksum = state["best_sha256"]
    if not source.is_file() or file_digest(source) != checksum:
        # The published pre-clipping checkpoint is byte-identical to the incumbent.
        published = folder / BEFORE
        if not published.is_file() or file_digest(published) != checksum:
            raise ValueError(f"Missing or damaged best checkpoint for {path}")
        source = published
    return rows, source, checksum


def tune(folder, context, split, config, log_every=10):
    grid = configurations(config["grid"])
    rows, best_path, checksum = recover(folder, context, grid)
    best = winner(rows)
    started = time.perf_counter()
    label = f"n={context['n']} spec={context['specification']} rep={context['replication']:03d}"

    def report(index, status):
        count = sum(row["status"] == "completed" for row in rows)
        score = "none" if best is None else f"{best['best_validation_loss']:.8g}"
        print(f"{label} candidate={index}/{len(grid)} {status} completed={count} "
              f"remaining={len(grid) - count} elapsed={time.perf_counter() - started:.1f}s "
              f"best_val={score}", flush=True)

    if rows:
        report(len(rows), "recovered")
        if len(rows) == len(grid):
            write_csv(folder / "tuning_results.csv", rows)
            return best_path

    for index, hp in enumerate(grid[len(rows):], len(rows) + 1):
        seeds = seeds_for(config["master_seed"], context["n"], context["replication"], index)
        history = []
        start = time.perf_counter()
        try:
            checkpoint = fit_candidate(split, hp, config, seeds, history)
        except Exception as exc:
            rows.append(candidate_row(index, hp, seeds, history, time.perf_counter() - start, exc))
            write_json(folder / "search.json", {
                "context": context, "rows": rows, "best_sha256": checksum,
            }, checked=True)
            write_csv(folder / "tuning_results.csv", rows)
            report(index, "failed")
            raise

        row = candidate_row(index, hp, seeds, history, time.perf_counter() - start)
        previous = best_path
        if best is None or row["best_validation_loss"] < best["best_validation_loss"]:
            best = row
            best_path = folder / f".best_{index:03d}.pt"
            checkpoint.update(context=context, candidate=index)
            write_pt(best_path, checkpoint)
            checksum = file_digest(best_path)
        del checkpoint

        # Commit the new pointer and row together, then retire the old incumbent.
        # A crash before the commit leaves the previous pointer usable.
        rows.append(row)
        write_json(folder / "search.json", {
            "context": context, "rows": rows, "best_sha256": checksum,
        }, checked=True)
        if previous is not None and previous != best_path and previous.name != BEFORE:
            previous.unlink(missing_ok=True)
        if index == 1 or index % log_every == 0 or index == len(grid):
            write_csv(folder / "tuning_results.csv", rows)
            report(index, "completed")

    if best_path is None:
        raise ValueError("Empty tuning grid")
    return best_path

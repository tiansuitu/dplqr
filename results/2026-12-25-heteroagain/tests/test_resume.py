import csv
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from dgp import generate_shared, seeds_for
from run_simulation import HERE, effective_config, parse_args, register_experiment, run_replication
from storage import BEFORE, file_digest, read_checked
from train import fit_candidate


class TestResume(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        tmp = tempfile.TemporaryDirectory(dir=HERE)
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.args = parse_args(["--grid", "reduced", "--output-dir", tmp.name])
        self.config = effective_config(self.args)
        self.job = (self.root, "example", self.config, 1000, 0, ["original"], 1)
        self.out = self.root / "n_1000" / "replication_000" / "original"

    def test_interrupted_candidate_failure_retry_and_repair(self):
        calls = []

        def interrupt_second(*args):
            calls.append(args[3])
            if len(calls) == 2:
                raise KeyboardInterrupt
            return fit_candidate(*args)

        with patch("tune.fit_candidate", side_effect=interrupt_second):
            with self.assertRaises(KeyboardInterrupt):
                run_replication(self.job)
        state = read_checked(self.out / "search.json")
        self.assertEqual(len(state["rows"]), 1)
        self.assertEqual(file_digest(self.out / ".best_001.pt"), state["best_sha256"])
        self.assertFalse((self.out / "complete.json").exists())

        with patch("tune.fit_candidate", side_effect=RuntimeError("injected")):
            with self.assertRaisesRegex(RuntimeError, "injected"):
                run_replication(self.job)
        failed = read_checked(self.out / "search.json")
        self.assertEqual(failed["rows"][0], state["rows"][0])
        self.assertEqual(failed["rows"][1]["status"], "failed")
        self.assertEqual(failed["best_sha256"], state["best_sha256"])

        with patch("tune.fit_candidate", wraps=fit_candidate) as fit:
            run_replication(self.job)
            fit.assert_called_once()
            self.assertEqual(fit.call_args.args[3], calls[1])
        finished = read_checked(self.out / "search.json")
        self.assertEqual(finished["rows"][0], state["rows"][0])
        self.assertEqual([row["candidate"] for row in finished["rows"]], [1, 2])
        self.assertEqual(file_digest(self.out / BEFORE), finished["best_sha256"])
        self.assertTrue((self.out / "complete.json").exists())

        with patch("run_simulation.tune", side_effect=AssertionError("completed work repeated")):
            run_replication(self.job)
        # A present marker cannot hide damaged outputs. Repair without fitting again.
        (self.out / "predictions.npz").write_bytes(b"corrupt")
        (self.out / "tuning_results.csv").unlink()
        (self.out / BEFORE).write_bytes(b"corrupt")
        with patch("tune.fit_candidate", side_effect=AssertionError("candidate repeated")):
            run_replication(self.job)
        with (self.out / "tuning_results.csv").open(encoding="utf-8", newline="") as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual([row["candidate"] for row in rows], ["1", "2"])
        self.assertEqual([row["status"] for row in rows], ["completed"] * 2)
        with np.load(self.out / "predictions.npz", allow_pickle=False) as pred:
            self.assertEqual(pred["test_after_clipping_Y_hat"].shape, (5000,))
        self.assertEqual(file_digest(self.out / BEFORE), finished["best_sha256"])

        # Recovery can also use the published checkpoint as its only source.
        best = next(self.out.glob(".best_*.pt"))
        best.unlink()
        (self.out / "training_history.csv").unlink()
        with patch("tune.fit_candidate", side_effect=AssertionError("candidate repeated")):
            run_replication(self.job)
        self.assertTrue((self.out / "training_history.csv").is_file())
        self.assertEqual(file_digest(self.out / BEFORE), finished["best_sha256"])

    def test_corrupt_search_is_rejected(self):
        run_replication(self.job)
        (self.out / "search.json").write_text("{}", encoding="utf-8")
        with patch("tune.fit_candidate", side_effect=AssertionError("candidate repeated")):
            with self.assertRaisesRegex(ValueError, "corrupted"):
                run_replication(self.job)

    def test_add_specification_and_match_random_streams(self):
        run_replication(self.job)
        shared = self.out.parent / "shared_data.npz"
        checksum = file_digest(shared)
        with patch("tune.fit_candidate", wraps=fit_candidate) as fit:
            run_replication((*self.job[:5], ["strong", "original"], 1))
            self.assertEqual(fit.call_count, 2)
        self.assertEqual(file_digest(shared), checksum)
        a = read_checked(self.out / "search.json")
        b = read_checked(self.out.parent / "strong" / "search.json")
        self.assertEqual(a["context"]["data_seeds"], b["context"]["data_seeds"])
        for left, right in zip(a["rows"], b["rows"]):
            for stream in ("initialization", "mask", "minibatch", "dropout"):
                self.assertEqual(left[stream + "_seed"], right[stream + "_seed"])
        with (np.load(shared, allow_pickle=False) as data,
              np.load(self.out / "data.npz", allow_pickle=False) as original,
              np.load(self.out.parent / "strong" / "data.npz", allow_pickle=False) as strong):
            for prefix in ("", "test_"):
                diff = 0.4 * data[prefix + "X"].sum(axis=1) * data[prefix + "T"]
                np.testing.assert_allclose(strong[prefix + "Y"] - original[prefix + "Y"], diff,
                                           atol=1e-12)

    def test_test_sample_cannot_change_training_or_selection(self):
        run_replication(self.job)
        alternate = generate_shared(1000, seeds_for(self.config["master_seed"], 1000, 0), self.config)
        alternate["test_Z"] *= 0.2
        alternate["test_X"][:, 1] += 1.0
        alternate["test_T"] *= -100
        alternate["test_median_true"] += 1000
        other = self.root / "perturbed"
        with patch("run_simulation.shared_sample", return_value=alternate):
            run_replication((other, *self.job[1:]))
        other_out = other / self.out.relative_to(self.root)
        first, second = [read_checked(p / "search.json") for p in (self.out, other_out)]
        for left, right in zip(first["rows"], second["rows"]):
            left.pop("runtime_seconds")
            right.pop("runtime_seconds")
            self.assertEqual(left, right)
        c1, c2 = [torch.load(p / BEFORE, map_location="cpu", weights_only=True)
                  for p in (self.out, other_out)]
        for k in ("candidate", "history", "preprocessing", "theta_hat"):
            self.assertEqual(c1[k], c2[k])
        for k, value in c1["state_dict"].items():
            self.assertTrue(torch.equal(value, c2["state_dict"][k]))

    def test_compatible_extension_and_incompatible_settings(self):
        first = register_experiment(self.args, self.config, 1)
        extended = parse_args(["--grid", "reduced", "--output-dir", str(self.root),
                               "--replications", "55", "--sample-sizes", "1000",
                               "--specifications", "strong", "--workers", "2"])
        self.assertEqual(extended.indices, list(range(55)))
        self.assertEqual(first, register_experiment(extended, effective_config(extended), 2))
        for flags in (["--grid", "full"], ["--grid", "reduced", "--master-seed", "13"]):
            args = parse_args(["--output-dir", str(self.root), *flags])
            with self.assertRaisesRegex(ValueError, "Incompatible"):
                register_experiment(args, effective_config(args), 1)

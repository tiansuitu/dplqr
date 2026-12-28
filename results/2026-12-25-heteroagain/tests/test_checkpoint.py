"""Run writer, NumPy reader and checkpoint reader in separate, sequential processes."""

import csv
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[1]


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def check_arrays(folder):
    # This interpreter imports neither the simulation nor torch.
    with (np.load(folder.parent / "shared_data.npz", allow_pickle=False) as shared,
          np.load(folder / "data.npz", allow_pickle=False) as data,
          np.load(folder / "predictions.npz", allow_pickle=False) as pred):
        for prefix, n in (("", 1000), ("test_", 5000)):
            np.testing.assert_array_equal(shared[prefix + "obs_id"], np.arange(n))
            errors = data[prefix + "sigma"] * shared[prefix + "T"]
            np.testing.assert_allclose(data[prefix + "error"], errors)
            np.testing.assert_allclose(data[prefix + "Y"], shared[prefix + "median_true"] + errors)
            for stage in ("before_clipping", "after_clipping"):
                key = prefix + stage + "_"
                yhat = pred[key + "Y_hat"]
                assert yhat.shape == (n,)
                np.testing.assert_allclose(yhat, pred[key + "m_hat"] + pred[key + "linear_hat"])
                np.testing.assert_allclose(pred[key + "residual"], data[prefix + "Y"] - yhat)
    assert "torch" not in sys.modules and "train" not in sys.modules


def check_models(folder):
    sys.path.insert(0, str(HERE))
    import torch
    from load_model import load_model, predict_components
    from dqAux import gen_mask

    torch.set_num_threads(1)
    metadata = json.loads((folder / "metadata.json").read_text(encoding="utf-8"))
    estimates = read_csv(folder / "estimates.csv")
    history = read_csv(folder / "training_history.csv")
    tuning = read_csv(folder / "tuning_results.csv")
    winner = min(tuning, key=lambda row: (float(row["best_validation_loss"]), int(row["candidate"])))
    assert metadata["candidate"] == int(winner["candidate"])
    assert metadata["final_checkpoint"] == "checkpoint_after_clipping.pt"
    assert len(history) == int(winner["epochs_completed"])
    assert len(estimates) == 2
    with (np.load(folder.parent / "shared_data.npz", allow_pickle=False) as shared,
          np.load(folder / "predictions.npz", allow_pickle=False) as pred):
        train_z = shared["Z"][shared["train_idx"]]
        for stage, row in zip(("before_clipping", "after_clipping"), estimates):
            net, saved = load_model(folder / f"checkpoint_{stage}.pt")
            assert saved["stage"] == row["stage"] == stage
            assert saved["is_final"] == (stage == "after_clipping")
            assert not net.training and saved["optimizer_state_dict"]["state"]
            assert saved["best_epoch"] == int(winner["best_epoch"])
            assert saved["candidate"] == int(winner["candidate"])
            theta = net.linLinear.weight.detach().numpy().ravel()
            np.testing.assert_array_equal(theta, [float(row["theta_1"]), float(row["theta_2"])])
            np.testing.assert_array_equal(theta, [float(winner["theta_1"]), float(winner["theta_2"])])
            prep = saved["preprocessing"]
            assert prep == metadata["preprocessing"]
            np.testing.assert_allclose(prep["z_mean"], train_z.mean(axis=0))
            np.testing.assert_allclose(prep["z_scale"], train_z.std(axis=0))
            np.random.seed(saved["seeds"]["mask"])
            arch = saved["architecture"]
            assert len(net.nonparLinearList) == arch["nominal_depth"] == len(saved["mask_keys"])
            for key, layer in zip(saved["mask_keys"], net.nonparLinearList):
                expected = gen_mask(arch["width"], arch["width"], 0.5).T
                np.testing.assert_array_equal(layer.mask.numpy(), expected)
                assert torch.equal(layer.mask, saved["state_dict"][key])
            if stage == "before_clipping":
                before = saved["state_dict"]
                residuals = pred["before_clipping_residual"][shared["validation_idx"]]
                np.testing.assert_allclose(0.5 * np.abs(residuals).mean(),
                                           float(winner["best_validation_loss"]), rtol=2e-6, atol=2e-6)
            else:
                for k, v in saved["state_dict"].items():
                    expected = before[k]
                    if k.startswith("nonpar") and not k.endswith(".mask"):
                        expected = expected.clamp(-1, 1)
                    assert torch.equal(v, expected)
            for prefix in ("", "test_"):
                x, z = shared[prefix + "X"], shared[prefix + "Z"]
                outputs = predict_components(net, x, z, prep)
                for name, values in outputs.items():
                    np.testing.assert_allclose(values, pred[f"{prefix}{stage}_{name}"],
                                               rtol=1e-6, atol=1e-6)
                # Cross-check the helper against the original two-input forward.
                xt = torch.tensor(x, dtype=torch.float32)
                zt = torch.tensor((z - prep["z_mean"]) / prep["z_scale"], dtype=torch.float32)
                with torch.no_grad():
                    yhat = net(xt, zt).numpy().ravel()
                np.testing.assert_allclose(yhat, outputs["Y_hat"], rtol=1e-6, atol=1e-6)
                np.testing.assert_allclose(yhat - x @ theta, outputs["m_hat"], rtol=2e-6, atol=2e-6)
    assert "train" not in sys.modules and "run_simulation" not in sys.modules


class TestCheckpoint(unittest.TestCase):
    def test_separate_process_round_trip(self):
        with tempfile.TemporaryDirectory(dir=HERE) as out:
            # run() waits for full process termination before the next reader starts.
            subprocess.run([
                sys.executable, "-B", "run_simulation.py", "--grid", "reduced",
                "--sample-sizes", "1000", "--replication-indices", "0",
                "--specifications", "original", "--output-dir", out,
            ], cwd=HERE, check=True)
            folder = Path(out) / "n_1000" / "replication_000" / "original"
            for mode in ("arrays", "models"):
                subprocess.run([sys.executable, "-B", str(Path(__file__).resolve()), mode, str(folder)],
                               cwd=HERE, check=True)


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] in {"arrays", "models"}:
        reader = check_arrays if sys.argv[1] == "arrays" else check_models
        reader(Path(sys.argv[2]))
    else:
        unittest.main()

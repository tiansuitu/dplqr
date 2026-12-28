# Case 6 median DPLQR

This experiment fits only the joint DPLQR estimator. The full run selects **200 models** from **76,800 fresh fits** across two sample sizes, 50 replications per size, two paired scale specifications and 384 candidates per selection. The final estimator is `checkpoint_after_clipping.pt`. The pre-clipping winner is also saved.

**Verification status** — The implementation and tests were reviewed statically. No Python, tests, dependency installation, data generation or model fitting was run during preparation.

## Windows 11 and PowerShell

Run from this directory. Keep the repository's [dqAux.py](../../dqAux.py) in place. The dependency pins reflect the local Windows x64 Python 3.11.9 CPU environment. Tests use the standard library's `unittest`. No R installation is needed.

~~~powershell
Set-Location -LiteralPath 'C:\Users\Tiansui Tu\Documents\GitHub\dplqr\results\2026-12-25-heteroagain'
py -3.11 -m venv .venv
$py = '.\.venv\Scripts\python.exe'
& $py -m pip install -r .\requirements.txt
~~~

In another PowerShell session, repeat `Set-Location` and set `$py` again. To use the repository's existing CPU environment instead, set `$py = '..\..\.venv\Scripts\python.exe'` and skip the installation steps.

### Tests and a short run

~~~powershell
& $py -B -m unittest discover -s .\tests -v
& $py -B .\tests\test_checkpoint.py
& $py -B .\run_simulation.py --grid reduced --sample-sizes 1000 --replications 1 --workers 1 --log-every 1
~~~

The second command is optional. It runs just the independent checkpoint test, already included in discovery. Training finishes in a child process before a NumPy-only reader and a separate model reader start. Tests use temporary directories here. The reduced grid uses nominal depth 1, width 16, four epochs, batch size 128, patience 2 and learning rates 0.005 and 0.01. It retains the full data and test sizes. The command above makes four candidate fits in `outputs_reduced`.

### Run individual settings, then the full experiment

~~~powershell
& $py -B .\run_simulation.py --grid full --sample-sizes 1000 --specifications original --replication-indices 0
& $py -B .\run_simulation.py --grid full --sample-sizes 2000 --specifications strong --replication-indices 0 4 12 --workers 2
& $py -B .\run_simulation.py --grid full --replications 50 --device cpu --workers 2
~~~

**Resume** by repeating the command that was interrupted. The following resumes or completes all 50 replications in `outputs`, including any settings run individually above. The last command extends the run through index 59 if desired.

~~~powershell
& $py -B .\run_simulation.py --grid full --replications 50 --device cpu --workers 2
& $py -B .\run_simulation.py --grid full --replications 60 --device cpu --workers 2
~~~

`--replications N` requests indices 0 through N−1. `--replication-indices` takes a space-separated list and is mutually exclusive with `--replications`. Both sample sizes and both specifications are selected by default. Duplicate indices, sizes and specifications are removed. Relative output paths start here. A new seed needs a separate output directory.

~~~powershell
& $py -B .\run_simulation.py --grid reduced --master-seed 90210 --replication-indices 7 --output-dir .\outputs_seed90210
~~~

### CUDA and parallel execution

The repository's installed torch build is CPU-only. For CUDA, select a Python 3.11 environment with a CUDA-enabled build of the pinned PyTorch version compatible with your driver and the remaining dependencies. Set `$py` to its interpreter. Use a separate output root for each device and grid.

~~~powershell
& $py -B .\run_simulation.py --device cuda --workers 1 --grid reduced --replications 1 --sample-sizes 1000 --output-dir .\cuda_reduced
& $py -B .\run_simulation.py --device cuda --workers 1 --grid full --replications 50 --output-dir .\cuda_full
~~~

CPU parallelism uses Windows `spawn` across (sample size, replication) pairs. Each worker handles the specifications serially, with one PyTorch and BLAS thread. Worker count defaults to one and is capped by job count, logical CPUs and Windows wait handles. CUDA uses one process on the first visible GPU. Deterministic algorithms are enabled. Numerical identity across different PyTorch builds, devices or hardware is not assumed. The log shows the current candidate, completed and remaining counts, elapsed seconds for this invocation of the search and best validation loss. Use `--log-every 1` for every candidate.

## Design and implementation choices

Sources include Zhong and Wang (2024), [Sections 4, 5.1 and 5.2](../../Zhong%20and%20Wang%202024%20JBES.pdf), [supplementary Table 13](../../Zhong%20and%20Wang%202024%20JBES%20supplement.pdf), the [authors' implementation](https://github.com/qxzhong/dplqr), the [local fork](https://github.com/tiansuitu/dplqr) and [demo](../../demo.ipynb). The local `dqAux.py` matched both Git tracking copies at review. The [September 15 notebook](../2026-09-15_heteroskedastic_epoch_drift_case6/heteroskedastic_epoch_drift_case6.ipynb) and [September 18 script](../2026-09-18-heteroskedastic-epochs/heteroskedastic_epochs.py) informed the training and preprocessing choices.

- **Data.** Generate a ten-dimensional equicorrelated Gaussian vector with off-diagonal entries 0.5, then apply `2*Phi` componentwise. The first eight columns form Z. X contains the ninth column's indicator above one and the continuous tenth column. The median is `X @ [1, -1] + m_true` with the Section 5.1 deep function in [dgp.py](dgp.py). Both scales use `(X1 + X2)/d + Phi(mean(Z - 1))`. The corrected `original` uses `d=10` and `strong` uses `d=2`. This corrects the printed repeated X1 and supersedes September 18's `paper_case6`. Add the scale times an independent standard Student t draw with 3 degrees of freedom, without rescaling. Only the median is fitted. The requested 50 replications per size replace the paper's 200.
- **Pairing.** The default master seed is 20261225. SHA-256 of the master seed, n, replication, optional candidate index and stream name supplies independent named seeds. The first eight bytes are interpreted as an unsigned big-endian integer, or four bytes for legacy NumPy masks. Both specifications share original and test covariates, errors, split, initialization, masks, dropout seeds and epoch permutations for each candidate. Different stopping times can shorten one trajectory. Test draws use separate streams.
- **Inputs.** For n = 1000 or 2000, split by a random permutation into 80% optimization and 20% validation. Use the demo's training-only Z standardization with population standard deviations and unit scale for a constant column. Leave X and Y raw. Generate and save in float64, then fit in float32. The model receives only training and validation tensors. The 5000 independent test observations enter prediction after selection.
- **Depth and masks.** Table 13 labels the tuning axis depth. Equation (2) counts affine maps including the output. We pass the table's nominal value d directly to `dqNetSparse`. The code adds one dense hidden layer, d masked hidden layers and a dense scalar output. This gives d+1 hidden layers and d+2 nonlinear affine maps. ReLU and the original dropout probability 0.00001 follow each hidden layer. Section 4 describes 50% zeros per row. The original `gen_mask` draws a binomial zero count across each entire hidden transition and shuffles it. We retain its expected 50% sparsity. `CustomizedLinear` stores each transposed mask as a frozen parameter. `LinearFunction` masks forward weights and backward gradients. Raw masked-out entries may be nonzero.
- **Initialization and Adam.** The concrete-data demo seeds the bias-free linear layer with a separate fitted coefficient. Section 4 specifies default initialization. We pass a required placeholder and immediately reset the linear layer via `reset_parameters()`. The dense layers keep PyTorch defaults. The custom layers retain their uniform initialization with bounds ±1/√fan-in. The constructor's `w_init_` argument is unused. A single `torch.optim.Adam` updates all trainable parameters on shuffled minibatches, including the short last batch. The demo's torchtuples 0.2.2 `AdamW` wrapper uses Adam with betas (0.9, 0.99), epsilon 1e-8 and zero weight decay. We use those values directly. PyTorch's standalone default second beta is 0.999.
- **Early stopping.** Use `checkLoss` for optimization and `check_loss` for epoch-end means of `0.5 * abs(Y - prediction)`. Both full-split losses use evaluation mode and equal observation weights. This avoids the demo wrapper's equal weighting of minibatch means. Match the torchtuples 0.2.2 rule with zero minimum improvement and Table 13 patience 200 or 300 in place of the demo default 10. A strict decrease resets patience. An exact tie saves the latest tied checkpoint without resetting patience. Stop at the epoch cap or after the specified number of consecutive epochs without a strict decrease. Restore both model and optimizer at the saved epoch.
- **Selection and clipping.** Fit every Cartesian product entry in [simulation_config.json](simulation_config.json) from scratch, with learning rate varying fastest. Rank restored candidates by **unclipped** validation loss. An exact cross-candidate tie retains the lower candidate index. The paper does not specify clipping relative to grid ranking and the demo has no clipping step. Here we save the winner first, then clamp its nonlinear weights **and biases** to [−1, 1] once, since equation (2) includes biases in the weight matrices. Leave θ and masks intact. Save the clipped model as final. No reranking, refit or further optimizer step occurs.

## Outputs and recovery

~~~text
outputs/
  experiment_metadata.json
  n_1000/replication_000/
    shared_data.npz
    metadata.json
    original/                       # same layout under strong/
      data.npz
      estimates.csv
      checkpoint_before_clipping.pt
      checkpoint_after_clipping.pt
      predictions.npz
      tuning_results.csv
      training_history.csv
      metadata.json
      search.json
      .best_NNN.pt
      complete.json
~~~

The root records the effective design, grid, seed, device, package versions and source hashes. Each invocation records its Git SHA when available, hardware, requested subsets and worker counts. The replication metadata records shared seeds and a checksum. The specification metadata records architecture, seeds, preprocessing, winning candidate and stopping information.

| File | Contents |
| --- | --- |
| `shared_data.npz` | `theta_true`, `train_idx`, `validation_idx` and original-order `obs_id`, `X`, `Z`, `T`, `m_true`, `linear_true`, `median_true`. The last seven also have `test_` copies for the independent sample. IDs and split indices are zero-based. |
| `data.npz` | `sigma`, `error` (= sigma × T), `Y` and corresponding `test_` arrays. Combine with the parent shared file by row. |
| `predictions.npz` | Keys combine optional `test_`, either `before_clipping_` or `after_clipping_`, and `m_hat`, `linear_hat`, `Y_hat` or `residual`. Residuals use the saved Y minus the corresponding prediction. |
| `tuning_results.csv` | One row per candidate, including seeds, hyperparameters, best-epoch coefficients, best loss and epoch, last completed epoch's losses before restoration, epochs, runtime and status. Candidate and epoch indices start at one. |
| `training_history.csv` and `estimates.csv` | The winner's full epoch trajectory and coefficients at both export stages. |
| `checkpoint_*.pt` | Complete model state including named masks, architecture, preprocessing, seeds, selection history and Adam state at the best pre-clipping epoch. The final file retains those same Adam moments and identifies their stage. |

A file lock permits one driver per output root. Writes use a temporary sibling, flush, filesystem sync and atomic replacement. Each new incumbent is saved before `search.json` commits its checksum and results. The old incumbent is retired afterwards. The current `.best_NNN.pt` remains as a recovery copy. CSV snapshots refresh at progress reports and on completion or failure. The checksummed search record is authoritative between reports.

A rerun skips verified completions, resumes at the first uncommitted candidate and rebuilds damaged exports from the saved winner. An interrupted candidate starts again from its seeds. A fit exception records the failure and halts the run. A retry replaces that failed attempt under the same index. If the search record or all copies of the winner are damaged, restore them from backup. The runner stops to avoid silently repeating completed fits. Changing the seed, grid, code, package versions or device identity requires a separate output directory. Replication count, requested indices, sample-size and specification subsets, log interval and worker count may change.

## Load arrays or reconstruct a model

From the experiment directory, the following example uses only NumPy for the saved results.

~~~python
from pathlib import Path
import numpy as np

folder = Path("outputs_reduced/n_1000/replication_000/original")
with np.load(folder.parent / "shared_data.npz", allow_pickle=False) as shared:
    x, z = shared["test_X"], shared["test_Z"]
with np.load(folder / "data.npz", allow_pickle=False) as data:
    y = data["test_Y"]
with np.load(folder / "predictions.npz", allow_pickle=False) as saved:
    y_hat = saved["test_after_clipping_Y_hat"]
    residual = saved["test_after_clipping_residual"]
~~~

For fresh predictions, `load_model.py` needs `model.py`, the repository's `dqAux.py` and the installed dependencies. It can load either PT file without the training modules, config, CSVs or datasets. Pass raw covariates to the helper.

~~~python
from load_model import load_model, predict_components

net, checkpoint = load_model(folder / "checkpoint_after_clipping.pt", device="cpu")
components = predict_components(net, x, z, checkpoint["preprocessing"])
theta_hat = checkpoint["theta_hat"]
~~~

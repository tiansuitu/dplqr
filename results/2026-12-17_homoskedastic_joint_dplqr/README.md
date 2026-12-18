# Homoskedastic joint DPLQR

This experiment estimates the median coefficient of a binary regressor under
homoskedastic Student-t errors with 3 degrees of freedom. The true coefficient
is 1 and the error scale is 0.15. The defaults run 200 replications at each
of five sample sizes from 500 to 8,000.

## Run and resume

Keep this folder under `results/` so the scripts can import [dqAux.py](../../dqAux.py).
Use a Python environment with the packages in `requirements.txt`. From this folder,
run the following command in PowerShell.

```powershell
python .\run_simulation.py --device auto
```

Use `cpu` or `cuda` to select a device explicitly. The default `auto` uses CUDA
when available and CPU otherwise. All outputs go beside `run_simulation.py`,
even when invoked by path from another directory.

Edit the settings and architecture function at the top of `run_simulation.py`
before starting. The runner saves `config.json` and replaces `replications.csv`
atomically after each replication. Rerun the same command to resume. Saved
rows, including failures, are skipped. An interrupted replication starts over.
Changed settings or a different resolved device require a fresh experiment
folder. Use one process per folder.

The master seed, sample size and replication number determine separate seeds
for the data, each restart and the covariance fit. The CSV records these seeds.
PyTorch uses deterministic algorithms. Results can vary across devices and
software versions.

## Estimation

The scripts adapt [Zhong and Wang's implementation](https://github.com/qxzhong/dplqr)
in `dqAux.py` and `demo.ipynb`. Each restart initializes theta uniformly on
[-1, 1] and uses the authors' random network initialization. One Adam optimizer
jointly updates theta and the nonlinear parameters using `checkLoss` on shuffled
minibatches of all observations. The three learning rates are 0.001 for epochs
1–300, 0.0003 for 301–450 and 0.0001 for 451–500. The fit with the lowest
final full-sample loss among three restarts supplies both intervals. Adam
does not guarantee a global empirical risk minimizer.

The first dense ReLU layer counts toward total depth. Each hidden-to-hidden
`CustomizedLinear` layer in `dqNetSparse` connects neuron i to inputs i and
(i + 1) modulo the width. This fixed pattern restricts the network class and
is shared across restarts and replications. The input and scalar output layers
are dense. Each update restores masked zeros, clips nonlinear weights and
biases to ±1 and clips theta to ±2.999999. The nonlinear output is clipped to
±3 before adding the linear term. Dropout is replaced by `Identity`. There is
no sample splitting, early stopping, weight decay or orthogonalization.

The adapted `getSESingle` fits one separate dense `covNet` with sigmoid output
and MSE on all observations, using the same depth, width and training schedule.
It estimates the density at zero with Gaussian KDE on the selected fit's
residuals and uses the sample variance of X minus its fitted conditional mean
with divisor n − 1. It never updates theta.

## Results

- `replications.csv` records all restart losses and coefficients, the selected
  restart, both intervals, coverage indicators, variance diagnostics and errors.
  A failed restart or inference step marks the replication as failed. Remaining
  restarts are still attempted.
- `summary.csv` reports results by sample size and counts failures. All statistics
  and plots use the same successful replications. For m successes, scaled bias
  has Monte Carlo SE equal to scaled sample SD divided by √m. For coverage p,
  the Monte Carlo SE is √(p(1 − p)/m).
- `root_n_diagnostics.png` shows √n-scaled bias, SD and RMSE, plus both coverages.
  The reference levels are zero for bias, √(27π²σ₀²/32) for SD and RMSE, and
  0.95 for coverage. Error bars show one Monte Carlo SE.
- `normal_qq.png` compares (theta_hat − 1) / se_oracle with standard normal
  quantiles against the identity line.

# Heteroskedastic DPLQR Bias Decomposition (`bspline_bias_check`)

Diagnostic experiments investigating why the baseline deep partially linear quantile regression (DPLQR) estimator exhibits substantial \(\sqrt{N}\)-scaled bias under strong heteroskedasticity, and which algorithmic ingredients remove it.

## DGP & Shared Setup
- **Parent experiment:** `../simulation_config.json` (Zhong & Wang 2024, Simulation II, Case 6 with deep nuisance \(m_0(Z)\) from Case 3).
- **Setting:** Strong heteroskedasticity (`d = 2`), \(\tau = 0.5\), \(\theta_0 = (1, -1)^\top\), `train_fraction = 0.8` (\(N = 800\) for \(n = 1000\); \(N = 1600\) for \(n = 2000\)), 50 replications (`rep = 0..49`), `n_test = 5000` independent test observations per replication.
- **Oracle least favorable direction:** \(\varphi^*(Z) = (\varphi_1^*(Z), \varphi_2^*(Z))^\top = \mathbb{E}[f_0(X,Z) X \mid Z] / \mathbb{E}[f_0(X,Z) \mid Z]\), computed as a 2D feature block `(phi_1*(Z), phi_2*(Z))` via 48-point Gauss-Hermite quadrature in `run_oracle.oracle_features` (no intercept column).
- **Reported metric:** \(\sqrt{N}\)-scaled bias \(\sqrt{N}\,\overline{(\hat\theta - \theta_0)}\) and its Monte Carlo standard error (MCSE) across the 50 replications.

## Estimator Definitions

### 1. Oracle-augmented Stage-1 NN family (`run_oracle_diag.py` → `outputs/oracle_diag_summary.csv`)
Uses a retrained Stage-1 neural network \(\widehat{m}_w(Z)\) trained jointly with `(X, phi_1*(Z), phi_2*(Z))` (no intercept) via Adam (before clipping), plus the true nuisance \(m_0(Z)\):
- **`baseline`**: Original unaugmented DPLQR estimator (after clipping, from `../outputs_n*/.../strong/estimates.csv`).
- **`A`**: Joint Adam with `(X, phi_1*(Z), phi_2*(Z))` (no intercept) (before clipping).
- **`B`**: Frozen \(\widehat{m}_w(Z)\) + exact 4D LP median regression on `(X, phi_1*(Z), phi_2*(Z))` (no intercept), **same** training sample (`N`).
- **`C`**: Frozen \(\widehat{m}_w(Z)\) + exact 4D LP median regression on `(X, phi_1*(Z), phi_2*(Z))` (no intercept), **independent** test sample (first `N` rows).
- **`D`**: True \(m_0(Z)\) + exact 4D LP median regression on `(X, phi_1*(Z), phi_2*(Z))` (no intercept), **independent** test sample (first `N` rows).

### 2. Unaugmented baseline Stage-1 NN family (`run_base_oracle_lp.py` → `outputs/base_oracle_lp_summary.csv`)
Uses the already-saved unaugmented baseline NN \(\widehat{m}_{\text{base}}(Z)\) (`before_clipping_m_hat` / `test_before_clipping_m_hat`, no NN retraining):
- **`E`**: Exact 2D LP on `X` only (no intercept, no \(\varphi^*\)), **same** training sample. (Also computed standalone by `run_E.py` → `outputs/E_summary.csv`.)
- **`E_indep`**: Exact 2D LP on `X` only, **independent** test sample (first `N` rows).
- **`E_indep_int`**: Exact 3D LP on `(X, 1)`, **independent** test sample (first `N` rows).
- **`B_base`**: Exact 4D LP on `(X, phi_1*(Z), phi_2*(Z))` (no intercept), **same** training sample.
- **`C_base`**: Exact 4D LP on `(X, phi_1*(Z), phi_2*(Z))` (no intercept), **independent** test sample (first `N` rows).
  *(Note: `B_base` and `C_base` omit an intercept column, so `E_indep_int` and `C_base` are not strictly nested; an oracle-with-intercept control `(X, 1, phi_1*(Z), phi_2*(Z))` will be added in the next experiment.)*

## Key Findings (\(\sqrt{N}\)-scaled bias, MCSE in parentheses)

| \(n\) | Coef | `baseline` | `E` (2D, same) | `E_indep` (2D, indep.) | `E_indep_int` (3D, indep.) | `B_base` (4D, same) | `C_base` (4D, indep.) | `A` (Adam+\(\varphi^*\)) | `B` (4D, same) | `C` (4D, indep.) | `D` (true \(m_0\)) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1000 | \(\theta_1\) | −0.08 (0.55) | +1.12 (0.58) | +1.98 (0.62) | +1.86 (0.61) | −0.12 (0.59) | **+0.23 (0.66)** | −0.98 (0.61) | −0.13 (0.59) | +0.06 (0.63) | +0.49 (0.56) |
| 1000 | \(\theta_2\) | +4.25 (0.84) | +4.10 (0.78) | +3.71 (0.84) | +2.75 (0.63) | +1.64 (0.55) | **+0.49 (0.57)** | +3.57 (0.74) | +1.23 (0.60) | +0.09 (0.53) | +0.56 (0.47) |
| 2000 | \(\theta_1\) | −2.18 (0.64) | −1.14 (0.67) | +0.68 (0.59) | +0.60 (0.61) | −1.84 (0.62) | **+0.27 (0.58)** | −3.22 (0.74) | −2.29 (0.60) | −0.19 (0.59) | −0.07 (0.61) |
| 2000 | \(\theta_2\) | +4.37 (0.68) | +3.48 (0.73) | +2.36 (0.67) | +1.28 (0.63) | +1.63 (0.64) | **+0.11 (0.55)** | +4.64 (0.81) | +1.72 (0.71) | +0.33 (0.51) | −0.21 (0.48) |

### Main Conclusions
1. **All three ingredients are needed:**
   - **Exact LP** removes Adam's optimization error (`A` fails even with the true oracle \(\varphi^*\)).
   - **Sample splitting / cross-fitting** removes same-sample overfitting (`B_base` → `C_base`, `B` → `C`).
   - **Basis augmentation in \(Z\)** removes the heteroskedasticity-induced first-order nuisance bias (`E_indep` / `E_indep_int` → `C_base`; sample splitting alone still leaves +3.71 / +2.36 bias on \(\theta_2\)).
2. **Stage-1 NN does not need augmentation:** `C_base` (plain unaugmented \(\widehat{m}_{\text{base}}\) + independent-fold 4D exact LP) matches `C` (oracle-augmented \(\widehat{m}_w\)) and `D` (true \(m_0\)), bringing both coefficients within 1 MCSE of zero.
3. **Next practical step:** Replace the oracle \(\varphi^*(Z)\) in the cross-fitted Stage-2 exact LP (`C_base`) with a feasible basis of \(Z\) (e.g., B-splines or estimated conditional scale/density basis).

## Files in This Folder

### Scripts
- `run_bspline.py`, `run_bspline_array.sh`: Earlier CUHK cluster pilot testing joint Adam with a B-spline linear head inside the NN (no CSV saved in `outputs/`; motivated the oracle diagnostic).
- `run_oracle.py`, `run_oracle_array.sh`: Earlier CUHK cluster pilot testing joint Adam with the oracle feature \(\varphi^*(Z)\); also provides `oracle_features(Z)` imported by later scripts.
- `run_oracle_diag.py`, `run_oracle_diag_array.sh`: CUHK cluster SLURM array script computing estimators `A`, `B`, `C`, `D` and Stage-1 nuisance \(L_2\)/\(L_3\) test errors.
- `run_E.py`: Local script computing standalone Estimator `E`.
- `run_base_oracle_lp.py`: Local script computing `E`, `E_indep`, `E_indep_int`, `B_base`, `C_base`, and paired differences using the saved baseline NN predictions.
- `plot_diagnostics.py`: Reproduces both PNG figures in `outputs/` from the summary CSVs.

### `outputs/`
- `oracle_diag_summary.csv`: Summary table for `baseline`, `E`, `A`, `B`, `C`, `D`, and paired steps (`E - baseline`, `A - baseline`, `B - A`, `C - B`, `D - C`).
- `oracle_diag_nuisance_summary.csv`: Out-of-sample \(L_2\) and \(L_3\) nuisance errors for `A` and `B` across the 5,000 test points.
- `base_oracle_lp_summary.csv`, `base_oracle_lp_replications.csv`: Summary and per-replication estimates for `baseline`, `E`, `E_indep`, `E_indep_int`, `B_base`, `C_base`, and their paired differences.
- `E_summary.csv`, `E_replications.csv`: Standalone Estimator `E` summary and per-replication CSVs.
- `oracle_diag_scaled_bias.png`: \(\sqrt{N}\)-scaled bias (±1.96 MCSE) across all estimators (`baseline` through `D`).
- `oracle_diag_paired_steps.png`: Paired \(\sqrt{N}\)-scaled bias changes (±1.96 MCSE) isolating each mechanism (exact LP, basis augmentation, and sample splitting).
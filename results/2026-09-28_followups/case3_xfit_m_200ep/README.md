# Case 3 cross-fitting summary (200 epochs)

Source: `replication_results.csv` from this folder; 2-fold cross-fitting, 200 training epochs, completed 2026-09-28. `Q` is the number of replications in each `(n, variant)` cell (200 for n=500/1000; 100 for n=2000/4000).

The stored `sn_xi_*` values and the summary use the run's old convention `N = N_old = 0.8*n` (400, 800, 1600, 3200), not full n. Thus `sqrtN_bias`, `sqrtN_sd`, and `sqrtN_rmse` are in sqrt(N_old) units; MCSE is SD/sqrt(Q). Orthogonality is reported as the absolute stored `sqrt(n)`-scaled orth score. Paired SEs are paired SEs of the replication-level differences.

The run script reads `THETA_0` from `results/2026-09-11_asymptotic_normality_case3/psi_n_if_helpers.py`; the file on the machine says `np.array([1.0, -1.0])`, not `(1, 1)`. The generated CSV's near-zero xfit_phi_lp biases are also consistent with `(1,-1)`. Summaries therefore use the actual run convention and flag this discrepancy rather than silently changing the target.

`summary_by_n.csv` contains all four variants and coverage under f0/f_eff/fhat. `paired.csv` contains xfit_phi_lp minus adam_half and xfit_phi_lp minus xfit_theta_lp, with both sqrt(N) and raw-theta differences and SEs.

The comparison with the old full-sample 1000-epoch run is based only on exact `(n,rep)` overlaps. Overlap is 200 reps at n=500/1000 and 100 reps at n=2000/4000; the old run has additional reps at n=2000/4000.

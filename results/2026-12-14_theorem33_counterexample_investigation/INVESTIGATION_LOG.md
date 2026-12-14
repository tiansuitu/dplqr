# Investigation log

All five specified legacy result directories inspected. Fetched run_case3_phi_lp.py, summary_by_n.csv, all 2,400 replication records (blob 02dabf363dd6b3717dbd15cc877ffebf142b173d), relevant helper code, dqAux.py and class-check summary. Recomputed legacy group results exactly; checkpoint retraining not rerun.

Total n 500,1000,2000,4000 (N=.8n). First-coordinate scaled signed biases:
Adam: -3.026,-1.394,-.501,-.859.
Theta LP: -2.906,-.317,2.165,6.879.
Phi LP: -2.976,-1.100,-.179,-.459.
At n=4000 coverage with oracle density and sample design Gram: Adam (85.5%,92.0%), theta LP (42%,31.5%), phi LP (82.5%,86.0%). Lower theta-only objective does not establish improvement in inference. Theta LP B is not the joint ERM; C modifies nuisance class. Both legacy A1/A2 violated. The oracle projection formulas Phi(S/sqrt(45)), 2 Phi(S/sqrt(126)) were checked analytically against the latent Gaussian conditional mean S/9 and variance 5/9. Raw input standardization and post-training clipping complicate exact admissibility. Saved nuisance L2 error remains 1.178 at n=4000. Fresh legacy joint reoptimization not run.

New Gaussian constant-network experiment: 7,000 exact fits completed, no missing replications, max n-scaled floating point objective discrepancy 3.553e-12. Two-arm median exact global lower bound. The new simulation uses true population covariance, empirical oracle covariance, and a feasible stratified KDE analogue (not paper's DNN procedure). Results in summary_snapshot.csv; full local CSVs, figures, proof and notebook provided in ZIP separately.

Additional theory: the exact quadratic risk/one-sided contraction argument proves root-n divergence for the full shallow class at balancing-order sparsity, without needing a tangent event. No simulated nonconvex shallow fit or adequately deep balancing-order sieve is claimed.

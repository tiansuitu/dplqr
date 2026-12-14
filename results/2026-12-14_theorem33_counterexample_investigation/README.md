# Theorem 3.3 investigation — 2026-12-14

Two fixed Gaussian designs were run with exact global joint ERM (two arm medians), seven n values and 500 independent replications per design/n (7,000 datasets). A second theoretical construction proves positive root-n divergence under balancing-order sparsity and shallow depth.

The full locally generated research packet contains the executed simulation, notebook, complete replication CSVs, diagnostic CSVs and figures, audit, six-page compiled proof and LaTeX. This GitHub entry records the core findings and reproducer; the raw local artifacts and compiled PDF are supplied separately in the downloadable ZIP. No previous experiment is changed.

Run `python simulation.py --reps 500` from this folder with numpy, pandas, scipy and matplotlib installed. The seed and DGP match the completed simulation. The simulation generates new CSVs in this folder; it does not rerun legacy checkpoints. The tracked summary_snapshot.csv records actual completed results.

Important qualification: the printed width bound includes the scalar output q_L=1 and is vacuous for finite smoothness. Both counterexamples assume the natural hidden-width correction, retain the published upper-order depth and sparsity conditions, and do not refute a strengthened theorem requiring sufficiently deep expressive networks. The second construction uses balancing-order sparsity but fixed L=2.

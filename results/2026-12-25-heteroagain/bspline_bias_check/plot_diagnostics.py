"""Generate diagnostic figures in outputs/ from the summary CSVs."""
import csv
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
OUT = HERE / "outputs"


def load_summary(path):
    rows = {}
    with path.open(newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            key = (int(r["n"]), r["coefficient"], r["method"])
            rows[key] = (float(r["scaled_bias"]), float(r["scaled_mcse"]))
    return rows


def main():
    diag = load_summary(OUT / "oracle_diag_summary.csv")
    base = load_summary(OUT / "base_oracle_lp_summary.csv")
    merged = {**diag, **base}

    # Figure 1: Scaled bias across all estimators
    methods = [
        ("baseline", "Baseline\n(Adam)", "#6e6e6e"),
        ("E", "E\n(2D LP,\nsame)", "#d95f02"),
        ("E_indep", "E_indep\n(2D LP,\nindep.)", "#e6ab02"),
        ("E_indep_int", "E_indep_int\n(3D LP,\nindep.)", "#a6761d"),
        ("B_base", "B_base\n(4D LP,\nsame)", "#7570b3"),
        ("C_base", "C_base\n(4D LP,\nindep.)", "#1b9e77"),
        ("A", "A\n(Adam+φ*)", "#e7298a"),
        ("B", "B\n(m_w 4D,\nsame)", "#386cb0"),
        ("C", "C\n(m_w 4D,\nindep.)", "#2ca25f"),
        ("D", "D\n(true m0,\nindep.)", "#222222"),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(15.0, 8.6), sharex=True, sharey="row")
    ns = [1000, 2000]
    coefs = [("theta_1", r"$\theta_1$ (true = 1)"), ("theta_2", r"$\theta_2$ (true = -1)")]
    x = np.arange(len(methods))

    for r_idx, (coef, c_label) in enumerate(coefs):
        for c_idx, n in enumerate(ns):
            ax = axes[r_idx, c_idx]
            N = int(0.8 * n)
            vals = [merged[(n, coef, m)][0] for m, _, _ in methods]
            errs = [1.96 * merged[(n, coef, m)][1] for m, _, _ in methods]
            colors = [col for _, _, col in methods]
            ax.axhline(0.0, color="black", linewidth=1.0, linestyle="--", alpha=0.7)
            ax.axvline(5.5, color="#bbbbbb", linewidth=1.0, linestyle=":")
            ax.errorbar(x, vals, yerr=errs, fmt="none", ecolor="#333333", elinewidth=1.4, capsize=3.5, zorder=3)
            ax.scatter(x, vals, c=colors, s=55, zorder=4, edgecolors="white", linewidths=0.6)
            for xi, v in zip(x, vals):
                offset = 0.38 if v >= 0 else -0.52
                ax.text(xi, v + offset, f"{v:+.2f}", ha="center", va="center", fontsize=8.0, color="#222222")
            if r_idx == 0:
                ax.set_title(f"n = {n} (N = {N})", fontsize=12, fontweight="bold", pad=10)
            if c_idx == 0:
                ax.set_ylabel(f"{c_label}\n" + r"$\sqrt{N}$-scaled bias ($\pm 1.96$ MCSE)", fontsize=10)
            ax.grid(axis="y", alpha=0.25)
            ax.set_xticks(x)
            ax.set_xticklabels([lbl for _, lbl, _ in methods], fontsize=8.2)
        # Add breathing room at top of row 0 for group labels
        if r_idx == 0:
            lo, hi = axes[0, 0].get_ylim()
            axes[0, 0].set_ylim(lo, hi + 0.9)
            for c_idx in range(2):
                axes[0, c_idx].text(2.5, 0.96, "Unaugmented NN (m_base)", ha="center", va="top",
                                    transform=axes[0, c_idx].get_xaxis_transform(), fontsize=8.8, color="#444444",
                                    bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.8))
                axes[0, c_idx].text(7.5, 0.96, "Oracle-aug. NN (m_w) / m0", ha="center", va="top",
                                    transform=axes[0, c_idx].get_xaxis_transform(), fontsize=8.8, color="#444444",
                                    bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.8))

    fig.suptitle("Heteroskedastic DPLQR (Strong, d = 2): Scaled Bias Decomposition (50 reps)", fontsize=13.5, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(OUT / "oracle_diag_scaled_bias.png", dpi=180)
    plt.close(fig)

    # Figure 2: Paired diagnostic steps
    steps = [
        ("E_minus_baseline", "E − baseline\n(Exact 2D LP)", "#d95f02"),
        ("B_base_minus_E", "B_base − E\n(+φ*, same)", "#7570b3"),
        ("C_base_minus_B_base", "C_base − B_base\n(Split, w/ φ*)", "#1b9e77"),
        ("E_indep_minus_E", "E_indep − E\n(Split only)", "#e6ab02"),
        ("C_base_minus_E_indep", "C_base − E_indep\n(+(1,φ*), indep.)", "#006d2c"),
        ("C_base_minus_E_indep_int", "C_base − E_indep_int\n(+φ* after 1, indep.)", "#238b45"),
        ("B_minus_A", "B − A\n(m_w: LP vs Adam)", "#386cb0"),
        ("C_minus_B", "C − B\n(m_w: Split)", "#2ca25f"),
        ("D_minus_C", "D − C\n(True m0 vs m_w)", "#444444"),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(15.2, 8.8), sharex=True, sharey="row")
    xs = np.arange(len(steps))
    for r_idx, (coef, c_label) in enumerate(coefs):
        for c_idx, n in enumerate(ns):
            ax = axes[r_idx, c_idx]
            N = int(0.8 * n)
            vals = [merged[(n, coef, m)][0] for m, _, _ in steps]
            errs = [1.96 * merged[(n, coef, m)][1] for m, _, _ in steps]
            colors = [col for _, _, col in steps]
            ax.axhline(0.0, color="black", linewidth=1.0, linestyle="--", alpha=0.7)
            ax.axvline(5.5, color="#bbbbbb", linewidth=1.0, linestyle=":")
            ax.bar(xs, vals, color=colors, alpha=0.82, width=0.60, zorder=2)
            ax.errorbar(xs, vals, yerr=errs, fmt="none", ecolor="#222222", elinewidth=1.3, capsize=3.5, zorder=3)
            if r_idx == 0:
                ax.set_title(f"n = {n} (N = {N})", fontsize=12, fontweight="bold", pad=10)
            if c_idx == 0:
                ax.set_ylabel(f"{c_label}\n" + r"Paired $\Delta\sqrt{N}$-bias ($\pm 1.96$ MCSE)", fontsize=10)
            ax.grid(axis="y", alpha=0.25)
            ax.set_xticks(xs)
            ax.set_xticklabels([lbl for _, lbl, _ in steps], fontsize=8.3, rotation=24, ha="right")

    fig.suptitle("Paired Bias Reductions Isolating Exact LP, Basis Augmentation, and Sample Splitting", fontsize=13.5, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(OUT / "oracle_diag_paired_steps.png", dpi=180)
    plt.close(fig)
    print("Regenerated clean PNGs.")


if __name__ == "__main__":
    main()
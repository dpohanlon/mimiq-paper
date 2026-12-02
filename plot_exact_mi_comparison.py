"""Supplementary figure: exact discrete MI of the benchmark distributions against the analytical approximations.

Exact MI of the Gaussian-copula benchmark pairs (Mehler series, discrete_mi.categories_mi) for the
negative-binomial (r = 1, p = 0.1) marginals of Fig. 3, without and with 20% zero inflation, compared with
  - the continuous bivariate-normal MI, -1/2 ln(1 - rho^2),
  - the zero-inflation approximation used previously, -1/2 (1 - alpha)^2 ln(1 - rho^2),
  - the closed form -1/2 ln(1 - kappa_X kappa_Y rho^2) derived in the Supplementary Information.

The bottom row shows the absolute difference of each approximation from the exact MI, in nats, together
with the per-pair error of the bias-corrected MIMIQ estimate on the Fig. 3A benchmark design
(median and interquartile range in bins of |rho|, from benchmark_mimiq_errors.py).

python plot_exact_mi_comparison.py --out figures/exact_mi_comparison/exact_mi_comparison.pdf
"""
import argparse
import os

import numpy as np
import pandas as pd

import paper_plot_style  # noqa: F401  (sets the paper's rcParams)
import matplotlib.pyplot as plt

from discrete_mi import attenuated_mi, categories_mi, latent_variance_fraction, nb_categories

NB_SHAPE, NB_PROB, ZI = 1.0, 0.1, 0.2  # benchmark marginals of Fig. 3
RHO = np.round(np.arange(0.05, 0.951, 0.05), 2)

COLOURS = {"exact": "#2E548A", "continuous": "#7F7F7F", "zero": "#8A9A2E", "kappa": "#FF715B"}
LABELS = {
    "exact": "Exact discrete MI",
    "continuous": r"Continuous, $-\frac{1}{2}\ln(1-\rho^2)$",
    "zero": r"Zero inflation, $-\frac{1}{2}(1-\alpha)^2\ln(1-\rho^2)$",
    "kappa": r"Closed form, $-\frac{1}{2}\ln(1-\kappa_X\kappa_Y\rho^2)$",
}
STYLES = {"exact": ("-", "o"), "continuous": ("--", None), "zero": ("-.", None), "kappa": (":", None)}


def curves(alpha):
    categories = nb_categories(NB_SHAPE, NB_PROB, alpha)
    out = pd.DataFrame({"rho": RHO})
    out["exact"] = [categories_mi(categories, categories, r) for r in RHO]
    out["continuous"] = -0.5 * np.log1p(-RHO**2)
    out["kappa"] = attenuated_mi(categories, categories, RHO)
    if alpha > 0:
        out["zero"] = (1 - alpha) ** 2 * out["continuous"]
    out["alpha"] = alpha
    out["kappa_value"] = latent_variance_fraction(categories)
    return out


def mimiq_error_bands(path, alpha, edges=np.round(np.arange(0.0, 0.91, 0.1), 2), min_pairs=20):
    """Median and interquartile range of |MIMIQ - exact| in bins of |rho| for one zero-inflation level."""
    data = pd.read_csv(path)
    frame = data[np.isclose(data["alpha"], alpha)].copy()
    frame["abs_rho"] = frame["rho"].abs()
    frame["abs_error"] = frame["mimiq_minus_exact"].abs()
    frame["bin"] = pd.cut(frame["abs_rho"], edges, include_lowest=True)
    grouped = frame.groupby("bin", observed=True)["abs_error"]
    bands = pd.DataFrame({
        "centre": [interval.mid for interval in grouped.groups.keys()],
        "count": grouped.size().to_numpy(),
        "median": grouped.median().to_numpy(),
        "q25": grouped.quantile(0.25).to_numpy(),
        "q75": grouped.quantile(0.75).to_numpy(),
    })
    return bands[bands["count"] >= min_pairs]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="figures/exact_mi_comparison/exact_mi_comparison.pdf")
    ap.add_argument("--mimiq-errors", default="figures/exact_mi_comparison/mimiq_pair_errors.csv")
    args = ap.parse_args()
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)

    panels = [curves(0.0), curves(ZI)]
    data = pd.concat(panels, ignore_index=True)
    data.to_csv(os.path.splitext(args.out)[0] + "_data.csv", index=False)

    fig, axes = plt.subplots(2, 2, figsize=(16, 13), sharex=True)
    titles = ["Negative-binomial marginals", f"Zero-inflated negative-binomial marginals ($\\alpha={ZI}$)"]
    for column, frame in enumerate(panels):
        top, bottom = axes[0, column], axes[1, column]
        methods = [m for m in ["exact", "continuous", "zero", "kappa"] if m in frame]
        for method in methods:
            line, marker = STYLES[method]
            top.plot(frame["rho"], frame[method], linestyle=line, marker=marker, markersize=8,
                     linewidth=3, color=COLOURS[method], label=LABELS[method])
            if method != "exact":
                difference = (frame[method] - frame["exact"]).abs()
                bottom.plot(frame["rho"], difference, linestyle=line, linewidth=3,
                            color=COLOURS[method], label=LABELS[method])
        bands = mimiq_error_bands(args.mimiq_errors, frame["alpha"].iloc[0])
        bottom.fill_between(bands["centre"], bands["q25"], bands["q75"], color=COLOURS["exact"],
                            alpha=0.25, linewidth=0, label="MIMIQ error (interquartile range)")
        bottom.plot(bands["centre"], bands["median"], color=COLOURS["exact"], linewidth=3, marker="s",
                    markersize=8, label="MIMIQ error (median)")
        bottom.set_yscale("log")
        top.set_title(titles[column], fontsize=20)
        top.set_ylabel("MI (nats)", fontsize=20)
        bottom.set_ylabel("Absolute difference from exact MI (nats)", fontsize=20)
        bottom.set_xlabel(r"Latent correlation $\rho$", fontsize=20)
        for ax in (top, bottom):
            ax.tick_params(axis="both", which="major", labelsize=18)
        top.text(0.04, 0.94, "AB"[column], transform=top.transAxes, fontsize=24, fontweight="bold", va="top")
        bottom.text(0.04, 0.94, "CD"[column], transform=bottom.transAxes, fontsize=24, fontweight="bold", va="top")
    # One legend with all four curves, in the zero-inflated MI panel where every curve is drawn.
    axes[0, 1].legend(frameon=False, fontsize=15, loc="center left", bbox_to_anchor=(0.03, 0.62))
    handles, labels = axes[1, 0].get_legend_handles_labels()
    keep = [i for i, label in enumerate(labels) if label.startswith("MIMIQ")]
    axes[1, 0].legend([handles[i] for i in keep], [labels[i] for i in keep], frameon=False, fontsize=15,
                      loc="lower right")
    lo = min(ax.get_ylim()[0] for ax in axes[1])
    hi = max(ax.get_ylim()[1] for ax in axes[1])
    for ax in axes[1]:
        ax.set_ylim(lo, hi)
    fig.tight_layout()
    fig.savefig(args.out, bbox_inches="tight")
    fig.savefig(os.path.splitext(args.out)[0] + ".png", dpi=150, bbox_inches="tight")

    for frame in panels:
        a = frame["alpha"].iloc[0]
        print(f"alpha={a}: kappa={frame['kappa_value'].iloc[0]:.3f}")
        for method in [m for m in ["continuous", "zero", "kappa"] if m in frame]:
            rel = 100 * (frame[method] - frame["exact"]) / frame["exact"]
            print(f"  {method:10s} relative difference: {rel.min():+.1f}% to {rel.max():+.1f}% "
                  f"(at rho=0.7: {rel[np.isclose(frame['rho'], 0.7)].iloc[0]:+.1f}%, "
                  f"rho=0.9: {rel[np.isclose(frame['rho'], 0.9)].iloc[0]:+.1f}%)")


if __name__ == "__main__":
    main()

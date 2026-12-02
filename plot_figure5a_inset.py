"""Fig. 5A: MIMIQ minus kNN MI on 700 PBMC gene pairs, binned by kNN MI, with a zoomed inset.

Uses the same binning (8 kNN-MI quantile bins, duplicates dropped, at least 5 pairs per bin) and
axis ranges as mi_violin.plot_marginal_comparison, but draws the low-MI bins as an inset instead
of a separate "_tight" figure.

python plot_figure5a_inset.py --csv fig5a_corrected.csv --out figure5A_marginal_comparison.pdf
"""
import argparse
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from mi_violin import apply_min_bin_count, colors, normalise_comparison_columns

METHODS = [
    ("Fitted ZINB", "mi_mimiq_parametric", "blue"),
    ("Empirical CDF", "mi_mimiq_empirical", "red"),
    ("Hybrid", "mi_mimiq_hybrid", "green"),
]


def long_format(df, n_bins=8, min_bin_count=5):
    out = df.copy()
    out["bin"] = pd.qcut(out["fixed_mi"], q=n_bins, duplicates="drop")
    out = out.loc[out["bin"].notna()].copy()
    out, keep_bins, _ = apply_min_bin_count(out, "bin", min_bin_count)
    categories = [b for b in out["bin"].cat.categories if b in keep_bins]
    means = out.groupby("bin", observed=False)["fixed_mi"].mean()
    label_map = {b: f"{means.loc[b]:.3f}" for b in categories}
    out["label"] = out["bin"].map(label_map)
    order = [label_map[b] for b in categories]
    long = pd.concat(
        [pd.DataFrame({"label": out["label"], "method": name,
                       "difference": out[column] - out["fixed_mi"]})
         for name, column, _ in METHODS],
        ignore_index=True,
    )
    return long, order, out


def draw(ax, long, order, linewidth):
    sns.boxplot(
        data=long, x="label", y="difference", hue="method", order=order,
        hue_order=[m for m, _, _ in METHODS],
        palette={m: colors[c] for m, _, c in METHODS},
        fliersize=0, linewidth=linewidth, ax=ax,
    )
    ax.axhline(0.0, linestyle="--", linewidth=1.0, color="gray")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    df = normalise_comparison_columns(pd.read_csv(args.csv))
    long, order, binned = long_format(df)

    fig, ax = plt.subplots(figsize=(9, 9))
    draw(ax, long, order, linewidth=2)
    ax.set_ylim(-0.025, 0.13)
    ax.set_xlabel("Mutual information (kNN bin mean, nats)", fontsize=22)
    ax.set_ylabel("MI(MIMIQ) − MI(kNN) (nats)", fontsize=22)
    ax.tick_params(axis="both", which="major", labelsize=15)
    handles, labels = ax.get_legend_handles_labels()
    ax.legend(handles, labels, frameon=False, fontsize=15, ncol=3, loc="upper center",
              bbox_to_anchor=(0.5, 1.0), handlelength=1.5, columnspacing=1.2)

    n_zoom = min(4, len(order))
    inset = ax.inset_axes([0.17, 0.33, 0.55, 0.6])
    draw(inset, long[long["label"].isin(order[:n_zoom])], order[:n_zoom], linewidth=1.2)
    inset.set_ylim(-0.005, 0.006)
    inset.set_xlabel("Mutual information (kNN bin mean, nats)", fontsize=11)
    inset.set_ylabel("MI(MIMIQ) − MI(kNN) (nats)", fontsize=11)
    inset.tick_params(axis="both", which="major", labelsize=11)
    inset.get_legend().remove()
    inset.set_facecolor("white")

    fig.tight_layout()
    fig.savefig(args.out, bbox_inches="tight")
    fig.savefig(os.path.splitext(args.out)[0] + ".png", dpi=200, bbox_inches="tight")
    plt.close(fig)

    rows = []
    for name, column, _ in METHODS:
        d = binned[column] - binned["fixed_mi"]
        rows.append({"method": name, "median_signed_difference": np.median(d),
                     "median_absolute_difference": np.median(np.abs(d)), "n_pairs": len(binned)})
    summary = pd.DataFrame(rows)
    summary.to_csv(os.path.splitext(args.out)[0] + "_summary.csv", index=False)
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()

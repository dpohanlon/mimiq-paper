"""Fig. S4: true leave-one-individual-out validation of the fixed top-20 rewiring genes
(held-out donors with at least 100 cells).

Inputs are the outputs of true_loo_fixed_genes.py, plus donor_metadata.csv, in the --data directory.

  python plot_true_loo_fig_s4.py --out revision_final/figs/loo_true_fixed_genes.pdf
"""
import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import ListedColormap
from matplotlib.gridspec import GridSpec
from matplotlib.patches import Patch
import seaborn as sns

COVID_COLOR = "#FF715B"
HEALTHY_COLOR = "#1D3557"
ADULT_COLOR, PAED_COLOR = "#6C6C6C", "#D0D0D0"

MAIN = dict(sizing="all", cohort_def="Healthy+Post", metric="edgewise")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=Path("figures/true_loo_fixed_genes"))
    ap.add_argument("--out", type=Path, default=Path("revision_final/figs/loo_true_fixed_genes.pdf"))
    ap.add_argument("--cutoff", type=int, default=100, help="cutoff shown in the heatmap")
    args = ap.parse_args()

    rec = pd.read_csv(args.data / "loo_records.csv")
    units = pd.read_csv(args.data / "units.csv").set_index("donor")
    meta = pd.read_csv(args.data / "donor_metadata.csv").set_index("donor")
    gene_order = pd.read_csv(args.data / "loo_training_ranks.csv").gene.drop_duplicates().tolist()

    sel = rec[(rec.gene != "__null__") & (rec.cutoff == args.cutoff)
              & (rec.sizing == MAIN["sizing"]) & (rec.cohort_def == MAIN["cohort_def"])
              & (rec.metric == MAIN["metric"])]
    mat = sel.pivot(index="gene", columns="held_out", values="aligned")

    donors = pd.DataFrame(index=mat.columns)
    donors["cohort"] = units.loc[donors.index, "cohort"]
    donors["status"] = units.loc[donors.index, "status"]
    donors["n_cells"] = units.loc[donors.index, "n_cells"]
    donors["group"] = meta.loc[donors.index, "group"]
    donors["frac"] = (mat > 0).mean(0)
    donors["c_order"] = donors.cohort.map({"COVID": 0, "non-COVID": 1})
    donors["g_order"] = donors.group.map({"Paediatric": 0, "Adult": 1})
    donors = donors.sort_values(["c_order", "g_order", "frac"], ascending=[True, True, False])
    mat = mat.loc[gene_order, donors.index]

    fig = plt.figure(figsize=(9, 6.6))
    gs = GridSpec(5, 1, figure=fig, height_ratios=[0.5, 0.5, 20, 4.2, 0.6], hspace=0.04)
    ax_cb = fig.add_subplot(gs[4])
    ax_c = fig.add_subplot(gs[0])
    ax_g = fig.add_subplot(gs[1], sharex=ax_c)
    ax_h = fig.add_subplot(gs[2], sharex=ax_c)

    # Annotation strips: cohort and age group.
    for ax, values, cmap, label in (
        (ax_c, donors.cohort.eq("non-COVID").astype(int), [COVID_COLOR, HEALTHY_COLOR], "Cohort"),
        (ax_g, donors.group.eq("Adult").astype(int), [PAED_COLOR, ADULT_COLOR], "Age group"),
    ):
        ax.imshow(values.to_numpy()[None, :], aspect="auto", cmap=ListedColormap(cmap), vmin=0, vmax=1,
                  extent=(0, len(donors), 0, 1))
        ax.set_yticks([0.5], [label], fontsize=10)
        ax.tick_params(axis="x", bottom=False, labelbottom=False, length=0)
        ax.tick_params(axis="y", length=0)
        for s in ax.spines.values():
            s.set_visible(False)

    lim = 3.0
    sns.heatmap(mat.clip(-lim, lim), cmap="vlag", center=0, vmin=-lim, vmax=lim, linewidths=0.2,
                linecolor="white", ax=ax_h, cbar_ax=ax_cb, cbar_kws=dict(orientation="horizontal",
                                                          label="Held-out aligned edge-wise effect (normalised MI)"))
    pos = ax_cb.get_position()
    ax_cb.set_position([pos.x0 + 0.3 * pos.width, pos.y0, 0.4 * pos.width, pos.height])
    labels = [d + ("†" if donors.loc[d, "status"] == "Post-COVID-19" else "") for d in donors.index]
    ax_h.set_xticks(np.arange(len(donors)) + 0.5, labels, rotation=90, fontsize=9)
    for tick, d in zip(ax_h.get_xticklabels(), donors.index):
        tick.set_color(COVID_COLOR if donors.loc[d, "cohort"] == "COVID" else HEALTHY_COLOR)
    ax_h.set_yticks(np.arange(len(gene_order)) + 0.5, gene_order, rotation=0, fontsize=10, style="italic")
    ax_h.set_xlabel("Held-out donor", fontsize=12)
    ax_h.set_ylabel("")
    for x in np.flatnonzero(np.diff(donors.c_order.to_numpy())) + 1:
        for ax in (ax_h, ax_c, ax_g):
            ax.axvline(x, color="black", lw=1.2)
    for x in np.flatnonzero(np.diff(donors.g_order.to_numpy()) != 0) + 1:
        if x not in np.flatnonzero(np.diff(donors.c_order.to_numpy())) + 1:
            ax_h.axvline(x, color="black", lw=0.6, ls=":")

    ax_g.legend(handles=[Patch(color=COVID_COLOR, label="COVID-19"), Patch(color=HEALTHY_COLOR, label="non-COVID-19"),
                         Patch(color=PAED_COLOR, label="Paediatric"), Patch(color=ADULT_COLOR, label="Adult")],
                ncol=4, fontsize=9, frameon=False, loc="lower right", bbox_to_anchor=(1.0, 1.9))

    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, bbox_inches="tight")
    fig.savefig(args.out.with_suffix(".png"), dpi=200, bbox_inches="tight")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()

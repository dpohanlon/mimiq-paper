#!/usr/bin/env python3
# python mi_violin.py --h5ad meyer_nikolic_covid_pbmc_raw.h5ad --pairs-h5 mi_pairs_binned_by_corr_new.h5 --in-csv df_with_fixed_mi.csv
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import argparse
import multiprocessing as mp
import re

import h5py
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.ticker import FuncFormatter
from scipy import sparse
from sklearn.feature_selection import mutual_info_regression
from tqdm import tqdm

colors = {
    "red": "#FF715B",
    "blue": "#1D3557",
    "green": "#1EA896",
}


def _get_counts_source(adata, prefer_layer="raw"):
    if prefer_layer is not None and prefer_layer in adata.layers:
        print(f"Using counts from adata.layers['{prefer_layer}'].")
        return adata.layers[prefer_layer]
    print("No 'raw' layer found; using counts from adata.X.")
    return adata.X


def symmetric_mi(x: np.ndarray, y: np.ndarray) -> float:
    x = x.reshape(-1, 1)
    y = y.reshape(-1, 1)
    mi_xy = mutual_info_regression(x, y.ravel(), n_jobs=1)[0]
    mi_yx = mutual_info_regression(y, x.ravel(), n_jobs=1)[0]
    return 0.5 * (mi_xy + mi_yx)


def read_h5_to_df(h5_path: str) -> pd.DataFrame:
    with h5py.File(h5_path, "r") as f:
        if "gene1" in f:
            n = int(f["gene1"].shape[0])
        else:
            first_key = next(iter(f.keys()))
            n = int(f[first_key].shape[0])

        data = {}
        for k in f.keys():
            d = f[k]
            if getattr(d, "ndim", 0) != 1:
                continue
            if int(d.shape[0]) != n:
                continue
            data[k] = d[()]

    df = pd.DataFrame(data)

    for col in df.columns:
        if (
            df[col].dtype == object
            and len(df[col]) > 0
            and isinstance(df[col].iloc[0], (bytes, np.bytes_))
        ):
            df[col] = df[col].apply(
                lambda v: v.decode("utf-8") if isinstance(v, (bytes, np.bytes_)) else v
            )

    return df


def mi_worker(args):
    idx, gene1, gene2, vec1, vec2 = args
    mi_val = symmetric_mi(vec1, vec2)
    return idx, float(mi_val)


def apply_min_bin_count(df, bin_col, min_bin_count):
    counts = df.groupby(bin_col, observed=False).size()
    keep = counts[counts >= min_bin_count].index
    out = df[df[bin_col].isin(keep)].copy()
    return out, keep, counts


def plot_distribution(
    df, x, y, order, x_label, y_label, out_path, kind, color, ylim=None
):
    fig, ax = plt.subplots(figsize=(9, 9))
    if kind == "box":
        sns.boxplot(
            data=df,
            y=y,
            x=x,
            order=order,
            fliersize=0,
            linewidth=5,
            color=color,
            ax=ax,
        )
    elif kind == "violin":
        sns.violinplot(
            data=df,
            y=y,
            x=x,
            order=order,
            linewidth=1.0,
            inner="box",
            color=color,
            ax=ax,
        )
    else:
        raise ValueError(f"Unsupported plot kind: {kind}")

    ax.tick_params(axis="y", which="major", labelsize=18)
    ax.tick_params(axis="x", which="major", labelsize=18, labelrotation=45)
    plt.xlabel(x_label, fontsize=24)
    plt.ylabel(y_label, fontsize=24)
    if ylim is not None:
        plt.ylim(*ylim)
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close(fig)


def plot_regular_binned_distribution(
    groups, edges, x_label, y_label, out_path, kind, color, ylim=None, xscale="linear"
):
    fig, ax = plt.subplots(figsize=(9, 9))

    widths = np.diff(edges)
    centers = 0.5 * (edges[:-1] + edges[1:])

    if kind == "box":
        bp = ax.boxplot(
            groups,
            positions=centers,
            widths=0.9 * widths,
            patch_artist=True,
            showfliers=False,
            manage_ticks=False,
            boxprops=dict(linewidth=3.0),
            whiskerprops=dict(linewidth=3.0),
            capprops=dict(linewidth=3.0),
            medianprops=dict(linewidth=3.0),
        )
        for box in bp["boxes"]:
            box.set(facecolor=color, edgecolor="black", linewidth=3)
        for median in bp["medians"]:
            median.set(color="black", linewidth=3)
        for whisker in bp["whiskers"]:
            whisker.set(color="black", linewidth=3.0)
        for cap in bp["caps"]:
            cap.set(color="black", linewidth=3.0)
    elif kind == "violin":
        vp = ax.violinplot(
            groups,
            positions=centers,
            widths=0.9 * widths,
            showmeans=True,
            showmedians=False,
            showextrema=False,
        )
        for body in vp["bodies"]:
            body.set_facecolor(color)
            body.set_edgecolor("black")
            body.set_linewidth(0.6)
            body.set_alpha(1.0)
    else:
        raise ValueError(f"Unsupported plot kind: {kind}")

    ax.set_xlim(edges[0], edges[-1])
    if xscale == "log":
        ax.set_xscale("log")
    ax.set_xticks(edges)
    ax.tick_params(axis="y", which="major", labelsize=18)
    ax.tick_params(axis="x", which="major", labelsize=16, labelrotation=45)
    ax.set_xlabel(x_label, fontsize=24)
    ax.set_ylabel(y_label, fontsize=24)
    if ylim is not None:
        ax.set_ylim(*ylim)

    ticks = ax.get_xticks()
    ticks = [t for t in ticks if t >= 0]
    if 0 not in ticks:
        ticks = [0] + list(ticks)

    ax.set_xlim(left=0)
    ax.set_xticks(ticks)
    ax.set_xlim(edges[0] - 0.01, edges[-1] + 0.01)
    ax.xaxis.set_major_formatter(
        FuncFormatter(lambda x, pos: "0" if abs(x) < 5e-6 else f"{x:.2f}")
    )
    ax.yaxis.set_major_formatter(
        FuncFormatter(lambda x, pos: "0" if abs(x) < 5e-6 else f"{x:.3f}")
    )

    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close(fig)


def build_quantile_mi_bins(df, value_col, n_bins, min_bin_count):
    out = df.copy()
    out["mi_plot_bin"] = pd.qcut(out[value_col], q=n_bins, duplicates="drop")
    out = out.loc[out["mi_plot_bin"].notna()].copy()
    out, keep_bins, _ = apply_min_bin_count(out, "mi_plot_bin", min_bin_count)
    mean_mi = out.groupby("mi_plot_bin", observed=False)[value_col].mean()
    bin_order = [b for b in out["mi_plot_bin"].cat.categories if b in keep_bins]
    out["mi_plot_label"] = out["mi_plot_bin"].map(lambda b: f"{mean_mi.loc[b]:.3f}")
    label_order = [f"{mean_mi.loc[b]:.3f}" for b in bin_order]
    return out, label_order


def build_regular_mi_bins(df, value_col, y_col, n_bins, binning, min_bin_count):
    out = df.copy()
    values = out[value_col].to_numpy(dtype=float)

    if binning == "uniform":
        edges = np.linspace(values.min(), values.max(), n_bins + 1)
        xscale = "linear"
    elif binning == "log":
        positive = values[values > 0]
        if positive.size == 0:
            raise ValueError("Log binning requested, but there are no positive values.")
        edges = np.logspace(
            np.log10(positive.min()), np.log10(positive.max()), n_bins + 1
        )
        out = out.loc[out[value_col] > 0].copy()
        xscale = "log"
    else:
        raise ValueError(f"Unsupported MI binning: {binning}")

    out["mi_plot_bin"] = pd.cut(
        out[value_col],
        bins=edges,
        include_lowest=True,
        duplicates="drop",
        ordered=True,
    )
    out = out.loc[out["mi_plot_bin"].notna()].copy()
    out, keep_bins, _ = apply_min_bin_count(out, "mi_plot_bin", min_bin_count)

    categories = [b for b in out["mi_plot_bin"].cat.categories if b in keep_bins]
    if not categories:
        raise ValueError("No MI bins remain after applying min_bin_count.")

    groups = [
        out.loc[out["mi_plot_bin"] == b, y_col].to_numpy(dtype=float)
        for b in categories
    ]
    edges_plot = np.array(
        [categories[0].left] + [b.right for b in categories], dtype=float
    )
    centers = np.array([0.5 * (b.left + b.right) for b in categories], dtype=float)

    out["mi_plot_label"] = out["mi_plot_bin"].map(
        lambda b: f"{0.5 * (b.left + b.right):.3f}"
    )
    label_order = [f"{c:.3f}" for c in centers]
    return out, label_order, edges_plot, groups, xscale


def prepare_plot_df(df, plot_mode, rel_err_min_mi):
    out = df.copy()
    out["fixed_mi"] = out["fixed_mi"].astype(float)
    out["mi_raw_counts"] = out["mi_raw_counts"].astype(float)
    out["mi_raw_minus_fixed"] = out["mi_raw_counts"] - out["fixed_mi"]

    if plot_mode == "absolute":
        y_col = "mi_raw_minus_fixed"
        y_label = "MI(MIMIQ) − MI(scikit-learn)"
        ylim = (-0.012, 0.010)
        return out, y_col, y_label, ylim

    valid = out["fixed_mi"] >= rel_err_min_mi
    out = out.loc[valid].copy()
    out["mi_relative_error"] = (out["mi_raw_counts"] - out["fixed_mi"]) / out[
        "fixed_mi"
    ]

    y_col = "mi_relative_error"
    y_label = "(MI(MIMIQ) − MI(scikit-learn)) / MI(scikit-learn)"
    ylim = None
    return out, y_col, y_label, ylim


def normalise_comparison_columns(df):
    out = df.copy()

    if "fixed_mi" not in out.columns:
        if "mi_knn_raw_counts" in out.columns:
            out["fixed_mi"] = out["mi_knn_raw_counts"]
        else:
            raise ValueError("No raw-count kNN MI column was found.")

    if "mi_mimiq_parametric" not in out.columns:
        if "mi_raw_counts" in out.columns:
            out["mi_mimiq_parametric"] = out["mi_raw_counts"]
        else:
            raise ValueError("No parametric MIMIQ MI column was found.")

    if "mi_mimiq_empirical" not in out.columns:
        raise ValueError("No empirical-marginal MIMIQ MI column was found.")
    if "mi_mimiq_hybrid" not in out.columns:
        raise ValueError("No hybrid-marginal MIMIQ MI column was found.")

    out["fixed_mi"] = pd.to_numeric(out["fixed_mi"], errors="coerce")
    out["mi_mimiq_parametric"] = pd.to_numeric(
        out["mi_mimiq_parametric"], errors="coerce"
    )
    out["mi_mimiq_empirical"] = pd.to_numeric(
        out["mi_mimiq_empirical"], errors="coerce"
    )
    out["mi_mimiq_hybrid"] = pd.to_numeric(out["mi_mimiq_hybrid"], errors="coerce")
    out = out.loc[
        np.isfinite(out["fixed_mi"])
        & np.isfinite(out["mi_mimiq_parametric"])
        & np.isfinite(out["mi_mimiq_empirical"])
        & np.isfinite(out["mi_mimiq_hybrid"])
    ].copy()
    out["mi_raw_counts"] = out["mi_mimiq_parametric"]
    out["mi_raw_minus_fixed"] = out["mi_raw_counts"] - out["fixed_mi"]
    return out


def plot_marginal_comparison(df, n_bins, min_bin_count, out_path):
    out = df.copy()
    out["mi_comparison_bin"] = pd.qcut(
        out["fixed_mi"], q=int(n_bins), duplicates="drop"
    )
    out = out.loc[out["mi_comparison_bin"].notna()].copy()
    out, keep_bins, _ = apply_min_bin_count(
        out, "mi_comparison_bin", int(min_bin_count)
    )
    categories = [b for b in out["mi_comparison_bin"].cat.categories if b in keep_bins]
    means = out.groupby("mi_comparison_bin", observed=False)["fixed_mi"].mean()
    label_map = {b: f"{means.loc[b]:.3f}" for b in categories}
    out["mi_comparison_label"] = out["mi_comparison_bin"].map(label_map)
    order = [label_map[b] for b in categories]

    long = pd.concat(
        [
            pd.DataFrame(
                {
                    "mi_comparison_label": out["mi_comparison_label"],
                    "method": "Fitted ZINB",
                    "difference": out["mi_mimiq_parametric"] - out["fixed_mi"],
                }
            ),
            pd.DataFrame(
                {
                    "mi_comparison_label": out["mi_comparison_label"],
                    "method": "Empirical CDF",
                    "difference": out["mi_mimiq_empirical"] - out["fixed_mi"],
                }
            ),
            pd.DataFrame(
                {
                    "mi_comparison_label": out["mi_comparison_label"],
                    "method": "Hybrid",
                    "difference": out["mi_mimiq_hybrid"] - out["fixed_mi"],
                }
            ),
        ],
        ignore_index=True,
    )

    fig, ax = plt.subplots(figsize=(9, 9))
    sns.boxplot(
        data=long,
        x="mi_comparison_label",
        y="difference",
        hue="method",
        order=order,
        hue_order=["Fitted ZINB", "Empirical CDF", "Hybrid"],
        palette={
            "Fitted ZINB": colors["blue"],
            "Empirical CDF": colors["red"],
            "Hybrid": colors["green"],
        },
        fliersize=0,
        linewidth=2,
        ax=ax,
    )
    ax.axhline(0.0, linestyle="--", linewidth=1.5, color="gray")
    ax.set_xlabel("Mutual information (kNN bin mean, nats)", fontsize=18)
    ax.set_ylabel("MI(MIMIQ) − MI(kNN) (nats)", fontsize=18)
    ax.tick_params(axis="both", which="major", labelsize=13)
    ax.tick_params(axis="x", labelrotation=45)
    ax.legend(frameon=False, fontsize=13, title=None)
    ax.set_ylim(-0.02, 0.13)
    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    base = os.path.splitext(out_path)[0]
    fig.savefig(base + ".png", dpi=300, bbox_inches="tight")

    ax.set_ylim(-0.005, 0.006)
    n_tight_groups = min(4, len(order))
    ax.set_xlim(-0.5, n_tight_groups - 0.5)

    fig.tight_layout()
    fig.savefig(re.sub(".pdf", "_tight.pdf", out_path), dpi=300, bbox_inches="tight")
    base = os.path.splitext(out_path)[0]
    fig.savefig(base + "_tight.png", dpi=300, bbox_inches="tight")

    plt.close(fig)

    methods = [
        ("Fitted ZINB", "mi_mimiq_parametric"),
        ("Empirical CDF", "mi_mimiq_empirical"),
        ("Hybrid", "mi_mimiq_hybrid"),
    ]
    summary = pd.DataFrame(
        {
            "method": [method for method, _ in methods],
            "median_signed_difference": [
                np.median(out[column] - out["fixed_mi"]) for _, column in methods
            ],
            "median_absolute_difference": [
                np.median(np.abs(out[column] - out["fixed_mi"]))
                for _, column in methods
            ],
            "n_pairs": [len(out)] * len(methods),
        }
    )
    summary.to_csv(base + "_summary.csv", index=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--h5ad", default=None)
    ap.add_argument("--pairs-h5", default=None)
    ap.add_argument("--raw-layer", default="raw")
    ap.add_argument("--n-workers", type=int, default=8)
    ap.add_argument("--out", default="boxplot.pdf")
    ap.add_argument("--out-csv", default="df_with_fixed_mi.csv")
    ap.add_argument(
        "--in-csv",
        default=None,
        help="If provided, skip MI computation and plot from this CSV",
    )
    ap.add_argument("--n-mi-bins", type=int, default=8)
    ap.add_argument(
        "--regular-mi-binning", choices=["uniform", "log"], default="uniform"
    )
    ap.add_argument("--min-bin-count", type=int, default=5)
    ap.add_argument(
        "--plot-mode",
        choices=["absolute", "relative_error"],
        default="absolute",
        help="Plot absolute MI difference or relative error against scikit-learn MI.",
    )
    ap.add_argument(
        "--relative-error-min-mi",
        type=float,
        default=1e-6,
        help="Only used with --plot-mode relative_error. Pairs with fixed_mi below this threshold are excluded.",
    )
    args = ap.parse_args()

    if args.in_csv is not None:
        df = pd.read_csv(args.in_csv)
    else:
        if args.pairs_h5 is None:
            raise SystemExit("--pairs-h5 is required unless --in-csv is supplied.")
        df = read_h5_to_df(args.pairs_h5)

        required = {
            "gene1",
            "gene2",
            "corr_bin",
            "corr_transformed",
            "mi_mimiq_parametric",
            "mi_mimiq_empirical",
            "mi_mimiq_hybrid",
        }
        missing = required - set(df.columns)
        if missing:
            raise SystemExit(
                f"Missing required columns in pairs HDF5: {sorted(missing)}"
            )

        if "mi_knn_raw_counts" not in df.columns:
            if args.h5ad is None:
                raise SystemExit(
                    "The pairs file has no mi_knn_raw_counts column; --h5ad is required to calculate it."
                )

            print("Loading AnnData once in main process...")
            import scanpy as sc

            adata = sc.read_h5ad(args.h5ad)
            genes_needed = pd.unique(
                np.concatenate([df["gene1"].values, df["gene2"].values])
            )
            counts_src = _get_counts_source(adata, prefer_layer=args.raw_layer)
            X = counts_src[:, adata.var_names.get_indexer(genes_needed)]
            X = X.toarray() if sparse.issparse(X) else np.asarray(X)
            X = X.astype(np.float32, copy=False)
            gene_to_idx = {g: i for i, g in enumerate(genes_needed)}
            tasks = [
                (i, g1, g2, X[:, gene_to_idx[g1]], X[:, gene_to_idx[g2]])
                for i, (g1, g2) in enumerate(
                    zip(df["gene1"].values, df["gene2"].values)
                )
            ]

            fixed_mi = np.empty(len(tasks), dtype=float)
            ctx = mp.get_context("spawn")
            with ctx.Pool(processes=args.n_workers) as pool:
                for idx, mi_val in tqdm(
                    pool.imap_unordered(
                        mi_worker,
                        tasks,
                        chunksize=max(1, len(tasks) // (args.n_workers * 20)),
                    ),
                    total=len(tasks),
                    desc="Mutual information (gene pairs)",
                    smoothing=0.1,
                ):
                    fixed_mi[idx] = mi_val
            df["mi_knn_raw_counts"] = fixed_mi

    base_out = os.path.splitext(args.out)[0]
    df = normalise_comparison_columns(df)
    df.to_csv(args.out_csv, index=False)
    plot_marginal_comparison(
        df,
        n_bins=int(args.n_mi_bins),
        min_bin_count=int(args.min_bin_count),
        out_path=args.out,
    )

    df, y_col, y_label, ylim = prepare_plot_df(
        df, plot_mode=args.plot_mode, rel_err_min_mi=args.relative_error_min_mi
    )

    if len(df) == 0:
        raise SystemExit(
            "No rows remain after applying the selected plotting mode and thresholds."
        )

    color = "#FF715B"

    df_corr = df.copy()
    df_corr, keep_corr_bins, _ = apply_min_bin_count(
        df_corr, "corr_bin", args.min_bin_count
    )
    mean_corr = df_corr.groupby("corr_bin", observed=False)["corr_transformed"].mean()
    corr_order = [b for b in sorted(mean_corr.index) if b in keep_corr_bins]
    df_corr["corr_bin_label"] = df_corr["corr_bin"].map(
        lambda b: f"{mean_corr.loc[b]:.2f}"
    )
    corr_label_order = [f"{mean_corr.loc[b]:.2f}" for b in corr_order]

    plot_distribution(
        df=df_corr,
        x="corr_bin_label",
        y=y_col,
        order=corr_label_order,
        x_label="Correlation (bin mean)",
        y_label=y_label,
        out_path=base_out + "_correlation_bins.pdf",
        kind="box",
        color=color,
        ylim=ylim,
    )

    plot_distribution(
        df=df_corr,
        x="corr_bin_label",
        y=y_col,
        order=corr_label_order,
        x_label="Correlation (bin mean)",
        y_label=y_label,
        out_path=base_out + "_violin.pdf",
        kind="violin",
        color=color,
        ylim=ylim,
    )

    df_quantile, quantile_label_order = build_quantile_mi_bins(
        df,
        value_col="fixed_mi",
        n_bins=args.n_mi_bins,
        min_bin_count=args.min_bin_count,
    )

    plot_distribution(
        df=df_quantile,
        x="mi_plot_label",
        y=y_col,
        order=quantile_label_order,
        x_label="Mutual information (bin mean)",
        y_label=y_label,
        out_path=base_out + "_fastmi_bins.pdf",
        kind="box",
        color=color,
        ylim=ylim,
    )

    plot_distribution(
        df=df_quantile,
        x="mi_plot_label",
        y=y_col,
        order=quantile_label_order,
        x_label="Mutual information (bin mean)",
        y_label=y_label,
        out_path=base_out + "_fastmi_bins_violin.pdf",
        kind="violin",
        color=color,
        ylim=ylim,
    )

    df_regular, regular_label_order, regular_edges, regular_groups, regular_xscale = (
        build_regular_mi_bins(
            df,
            value_col="fixed_mi",
            y_col=y_col,
            n_bins=args.n_mi_bins,
            binning=args.regular_mi_binning,
            min_bin_count=args.min_bin_count,
        )
    )

    regular_xlabel = "Mutual information"

    if args.regular_mi_binning == "uniform":
        plot_regular_binned_distribution(
            groups=regular_groups,
            edges=regular_edges,
            x_label=regular_xlabel,
            y_label=y_label,
            out_path=base_out + f"_fastmi_{args.regular_mi_binning}_bins.pdf",
            kind="box",
            color=color,
            ylim=ylim,
            xscale=regular_xscale,
        )

        plot_regular_binned_distribution(
            groups=regular_groups,
            edges=regular_edges,
            x_label=regular_xlabel,
            y_label=y_label,
            out_path=base_out + f"_fastmi_{args.regular_mi_binning}_bins_violin.pdf",
            kind="violin",
            color=color,
            ylim=ylim,
            xscale=regular_xscale,
        )
    else:
        plot_distribution(
            df=df_regular,
            x="mi_plot_label",
            y=y_col,
            order=regular_label_order,
            x_label=f"Mutual information ({args.regular_mi_binning} bin centre)",
            y_label=y_label,
            out_path=base_out + f"_fastmi_{args.regular_mi_binning}_bins.pdf",
            kind="box",
            color=color,
            ylim=ylim,
        )

        plot_distribution(
            df=df_regular,
            x="mi_plot_label",
            y=y_col,
            order=regular_label_order,
            x_label=f"Mutual information ({args.regular_mi_binning} bin centre)",
            y_label=y_label,
            out_path=base_out + f"_fastmi_{args.regular_mi_binning}_bins_violin.pdf",
            kind="violin",
            color=color,
            ylim=ylim,
        )


if __name__ == "__main__":
    main()

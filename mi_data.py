import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import argparse
import multiprocessing as mp

import h5py
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scanpy as sc
import seaborn as sns
from matplotlib.ticker import FuncFormatter, MultipleLocator
from scipy import sparse
from sklearn.feature_selection import mutual_info_regression
from tqdm import tqdm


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
            # cut=0,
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


def build_regular_mi_bins(df, value_col, n_bins, binning, min_bin_count):
    out = df.copy()
    values = out[value_col].to_numpy(dtype=float)

    if binning == "uniform":
        edges = np.linspace(values.min(), values.max(), n_bins + 1)
        xscale = "linear"
    elif binning == "log":
        positive = values[values > 0]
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
    groups = [
        out.loc[out["mi_plot_bin"] == b, "mi_raw_minus_fixed"].to_numpy(dtype=float)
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--h5ad", required=True)
    ap.add_argument("--pairs-h5", required=True)
    ap.add_argument("--raw-layer", default="raw")
    ap.add_argument("--n-workers", type=int, default=8)
    ap.add_argument("--out", default="boxplot.pdf")
    ap.add_argument("--out-csv", default="df_with_fixed_mi.csv")
    ap.add_argument(
        "--in-csv",
        default=None,
        help="If provided, skip MI computation and plot from this CSV",
    )
    ap.add_argument("--n-mi-bins", type=int, default=10)
    ap.add_argument(
        "--regular-mi-binning", choices=["uniform", "log"], default="uniform"
    )
    ap.add_argument("--min-bin-count", type=int, default=5)
    args = ap.parse_args()

    if args.in_csv is not None:
        df = pd.read_csv(args.in_csv)

        required = {"corr_bin", "mi_raw_minus_fixed"}
        missing = required - set(df.columns)
        if missing:
            raise SystemExit(
                f"--in-csv provided but missing required columns: {sorted(missing)}"
            )
    else:
        df = read_h5_to_df(args.pairs_h5)

        required = {"gene1", "gene2", "mi_raw_counts", "corr_bin", "corr_transformed"}
        missing = required - set(df.columns)
        if missing:
            raise SystemExit(
                f"Missing required columns in pairs HDF5: {sorted(missing)}"
            )

        print("Loading AnnData once in main process...")
        adata = sc.read_h5ad(args.h5ad)

        print("Extracting only required gene vectors (one-shot slice)...")
        genes_needed = pd.unique(
            np.concatenate([df["gene1"].values, df["gene2"].values])
        )

        counts_src = _get_counts_source(adata, prefer_layer=args.raw_layer)
        X = counts_src[:, adata.var_names.get_indexer(genes_needed)]

        if sparse.issparse(X):
            X = X.toarray()
        else:
            X = np.asarray(X)

        X = X.astype(np.float32, copy=False)

        gene_to_idx = {g: i for i, g in enumerate(genes_needed)}

        tasks = [
            (i, g1, g2, X[:, gene_to_idx[g1]], X[:, gene_to_idx[g2]])
            for i, (g1, g2) in enumerate(zip(df["gene1"].values, df["gene2"].values))
        ]

        print(f"Computing MI in parallel over {args.n_workers} processes...")
        ctx = mp.get_context("spawn")

        fixed_mi = np.empty(len(tasks), dtype=float)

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

        df["fixed_mi"] = fixed_mi
        df["mi_raw_minus_fixed"] = df["mi_raw_counts"].astype(float) - df["fixed_mi"]

        df.to_csv(args.out_csv, index=False)

    base_out = os.path.splitext(args.out)[0]
    color = "#FF715B"
    ylim = (-0.012, 0.010)
    y_label = "MI(MIMIQ) − MI(scikit-learn)"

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
        y="mi_raw_minus_fixed",
        order=corr_label_order,
        x_label="Correlation (bin mean)",
        y_label=y_label,
        out_path=args.out,
        kind="box",
        color=color,
        ylim=ylim,
    )

    plot_distribution(
        df=df_corr,
        x="corr_bin_label",
        y="mi_raw_minus_fixed",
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
        value_col="mi_raw_counts",
        n_bins=args.n_mi_bins,
        min_bin_count=args.min_bin_count,
    )

    plot_distribution(
        df=df_quantile,
        x="mi_plot_label",
        y="mi_raw_minus_fixed",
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
        y="mi_raw_minus_fixed",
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
            value_col="mi_raw_counts",
            n_bins=args.n_mi_bins,
            binning=args.regular_mi_binning,
            min_bin_count=args.min_bin_count,
        )
    )

    regular_xlabel = f"Mutual information"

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
            y="mi_raw_minus_fixed",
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
            y="mi_raw_minus_fixed",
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

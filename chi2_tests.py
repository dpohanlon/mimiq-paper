import os

os.environ["OMP_NUM_THREADS"] = "8"

import argparse

import h5py
import matplotlib as mpl
import numpy as np
import pandas as pd

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import rcParams

rcParams["axes.facecolor"] = "FFFFFF"
rcParams["savefig.facecolor"] = "FFFFFF"
rcParams["xtick.direction"] = "in"
rcParams["ytick.direction"] = "in"
rcParams.update({"figure.autolayout": True})
rcParams["figure.figsize"] = (9, 9)

from mimiq import mi_negative_binomial_crossfit
from scipy.stats import chi2, nbinom, norm
from tqdm import tqdm

np.random.seed(42)


def save_dataset_hdf5(filename, **datasets):
    with h5py.File(filename, "w") as f:
        for key, data in datasets.items():
            f.create_dataset(key, data=data)


def save_array_csv(path, arr, header=None):
    arr = np.asarray(arr)
    if header is None:
        np.savetxt(path, arr, delimiter=",")
    else:
        np.savetxt(path, arr, delimiter=",", header=header, comments="")


def load_array_csv(path):
    return np.loadtxt(path, delimiter=",", skiprows=1)


def save_metrics_csv(
    out_prefix,
    sample_sizes,
    type1,
    null_chi2_mean,
    null_mean_df,
    null_mean_chi2_over_df,
):
    sample_sizes = np.asarray(sample_sizes, dtype=np.int64)
    type1_mean = np.nanmean(type1, axis=1)
    type1_std = np.nanstd(type1, axis=1)

    ncm_mean = np.nanmean(null_chi2_mean, axis=1)
    ncm_std = np.nanstd(null_chi2_mean, axis=1)

    ndf_mean = np.nanmean(null_mean_df, axis=1)
    ndf_std = np.nanstd(null_mean_df, axis=1)

    nratio_mean = np.nanmean(null_mean_chi2_over_df, axis=1)
    nratio_std = np.nanstd(null_mean_chi2_over_df, axis=1)

    M = np.column_stack(
        [
            sample_sizes,
            type1_mean,
            type1_std,
            ncm_mean,
            ncm_std,
            ndf_mean,
            ndf_std,
            nratio_mean,
            nratio_std,
        ]
    )
    header = "N,type1_mean,type1_std,null_chi2_mean,null_chi2_std,null_df_mean,null_df_std,null_mean_chi2_over_df,null_mean_chi2_over_df_std"
    save_array_csv(f"{out_prefix}_metrics.csv", M, header=header)


def save_block_metrics_csv(
    out_prefix, sample_sizes, block_rhos, power_dict, type2_dict
):
    sample_sizes = np.asarray(sample_sizes, dtype=np.int64)

    for b in sorted(power_dict.keys()):
        pow_b = np.asarray(power_dict[b], dtype=np.float64)
        t2_b = np.asarray(type2_dict[b], dtype=np.float64)

        pow_mean = np.nanmean(pow_b, axis=1)
        pow_std = np.nanstd(pow_b, axis=1)
        t2_mean = np.nanmean(t2_b, axis=1)
        t2_std = np.nanstd(t2_b, axis=1)

        M = np.column_stack([sample_sizes, pow_mean, pow_std, t2_mean, t2_std])
        header = f"N,power_mean,power_std,type2_mean,type2_std  # block={b}, rho={float(block_rhos[b]):.6g}"
        save_array_csv(f"{out_prefix}_block{b}_power_type2.csv", M, header=header)


def load_metrics_csv(path):
    M = np.loadtxt(path, delimiter=",", skiprows=1)
    return {
        "N": M[:, 0].astype(np.int64),
        "type1_mean": M[:, 1],
        "type1_std": M[:, 2],
        "null_chi2_mean": M[:, 3],
        "null_chi2_std": M[:, 4],
        "null_df_mean": M[:, 5],
        "null_df_std": M[:, 6],
        "null_mean_chi2_over_df": M[:, 7],
        "null_mean_chi2_over_df_std": M[:, 8],
    }


def load_block_metrics_csv(path):
    M = np.loadtxt(path, delimiter=",", skiprows=1)
    return {
        "N": M[:, 0].astype(np.int64),
        "power_mean": M[:, 1],
        "power_std": M[:, 2],
        "type2_mean": M[:, 3],
        "type2_std": M[:, 4],
    }


def build_block_structure(block_sizes, block_rhos):
    block_sizes = list(block_sizes)
    block_rhos = list(block_rhos)
    assert len(block_sizes) == len(block_rhos)
    n_genes = int(np.sum(block_sizes))

    block_id = np.empty(n_genes, dtype=np.int32)
    block_start = 0
    for b, m in enumerate(block_sizes):
        block_id[block_start : block_start + m] = b
        block_start += m

    null_mask = np.zeros((n_genes, n_genes), dtype=bool)
    signal_masks = {
        b: np.zeros((n_genes, n_genes), dtype=bool) for b in range(len(block_sizes))
    }

    for i in range(n_genes):
        for j in range(i + 1, n_genes):
            if block_id[i] != block_id[j]:
                null_mask[i, j] = True
                null_mask[j, i] = True
            else:
                b = int(block_id[i])
                signal_masks[b][i, j] = True
                signal_masks[b][j, i] = True

    upper = np.triu(np.ones((n_genes, n_genes), dtype=bool), 1)
    null_mask &= upper
    for b in signal_masks:
        signal_masks[b] &= upper

    true_mi = np.zeros((n_genes, n_genes), dtype=np.float64)
    block_start = 0
    for b, m in enumerate(block_sizes):
        rho = float(block_rhos[b])
        mi_val = -0.5 * np.log(1.0 - rho * rho) if abs(rho) > 0 else 0.0
        idx = np.arange(block_start, block_start + m)
        for ii in idx:
            for jj in idx:
                if ii != jj:
                    true_mi[ii, jj] = mi_val
        block_start += m

    return n_genes, null_mask, signal_masks, true_mi


def nb_mean(r, p):
    return r * (1.0 - p) / p


def sample_equicorrelated_nb_copula(
    n_samples,
    block_sizes,
    block_rhos,
    r_list,
    p_list,
    alpha=0.0,
):
    n_genes = len(r_list)
    u_all = np.empty((n_samples, n_genes), dtype=np.float64)

    col0 = 0
    for m, rho in zip(block_sizes, block_rhos):
        rho = float(rho)
        z0 = np.random.randn(n_samples, 1)
        zi = np.random.randn(n_samples, m)
        z = np.sqrt(max(rho, 0.0)) * z0 + np.sqrt(max(1.0 - rho, 0.0)) * zi
        u = norm.cdf(z)
        u_all[:, col0 : col0 + m] = u
        col0 += m

    x = np.zeros_like(u_all)
    if alpha > 0.0:
        for j in range(n_genes):
            uj = u_all[:, j]
            x[:, j] = np.where(
                uj < alpha,
                0,
                nbinom.ppf((uj - alpha) / (1.0 - alpha), r_list[j], p_list[j]),
            )
    else:
        for j in range(n_genes):
            x[:, j] = nbinom.ppf(u_all[:, j], r_list[j], p_list[j])

    return x.astype(np.int32)


def run_simulation_crossfit_nb(
    sample_sizes,
    n_reps,
    block_sizes,
    block_rhos,
    alpha_test=0.05,
    min_pop=25,
    min_expected=5.0,
    nb_alpha=0.0,
    r_min=20.0,
    r_max=20.0,
    p_min=0.3,
    p_max=0.7,
    seed=42,
):
    n_genes, null_mask, signal_masks, true_mi = build_block_structure(
        block_sizes, block_rhos
    )

    type1 = np.zeros((len(sample_sizes), n_reps), dtype=np.float64)
    type2 = {
        b: np.zeros((len(sample_sizes), n_reps), dtype=np.float64) for b in signal_masks
    }
    power = {
        b: np.zeros((len(sample_sizes), n_reps), dtype=np.float64) for b in signal_masks
    }

    null_chi2_mean = np.zeros((len(sample_sizes), n_reps), dtype=np.float64)
    null_mean_df = np.zeros((len(sample_sizes), n_reps), dtype=np.float64)
    null_mean_chi2_over_df = np.zeros((len(sample_sizes), n_reps), dtype=np.float64)

    rng0 = np.random.default_rng(int(seed))

    for si, n in enumerate(tqdm(sample_sizes, desc="sample_sizes")):
        rngN = np.random.default_rng(rng0.integers(0, 2**63 - 1))
        r_list = rngN.uniform(r_min, r_max, size=n_genes).astype(np.float64)
        p_list = rngN.uniform(p_min, p_max, size=n_genes).astype(np.float64)

        means = nb_mean(r_list, p_list).astype(np.float64)
        concs = r_list.astype(np.float64)

        for rep in range(n_reps):
            rng = np.random.default_rng(rng0.integers(0, 2**63 - 1))

            X = sample_equicorrelated_nb_copula(
                int(n),
                block_sizes,
                block_rhos,
                r_list=r_list,
                p_list=p_list,
                alpha=nb_alpha,
            )

            mi_mat, chi2_cv, dof_cv = mi_negative_binomial_crossfit(
                X,
                means,
                concs,
                min_pop=int(min_pop),
                seed=int(rng.integers(0, 2**63 - 1)),
                min_expected=float(min_expected),
                use_empirical_marginals=False,
            )

            for i in range(n_genes):
                for j in range(i):
                    mi_mat[i, j] = mi_mat[j, i]
                    chi2_cv[i, j] = chi2_cv[j, i]
                    dof_cv[i, j] = dof_cv[j, i]
            for i in range(n_genes):
                mi_mat[i, i] = 0.0
                chi2_cv[i, i] = 0.0
                dof_cv[i, i] = 0.0

            chi2_null = chi2_cv[null_mask].astype(np.float64)
            df_null = dof_cv[null_mask].astype(np.float64)

            mnull = (
                np.isfinite(chi2_null)
                & np.isfinite(df_null)
                & (df_null > 0)
                & (chi2_null >= 0)
            )
            if np.any(mnull):
                chi2_null = chi2_null[mnull]
                df_null = df_null[mnull]
                null_chi2_mean[si, rep] = float(np.mean(chi2_null))
                null_mean_df[si, rep] = float(np.mean(df_null))
                null_mean_chi2_over_df[si, rep] = float(np.mean(chi2_null / df_null))
            else:
                null_chi2_mean[si, rep] = np.nan
                null_mean_df[si, rep] = np.nan
                null_mean_chi2_over_df[si, rep] = np.nan

            T = np.asarray(chi2_cv, dtype=np.float64)
            DF = np.asarray(dof_cv, dtype=np.float64)
            P = np.full_like(T, np.nan, dtype=np.float64)

            valid = np.isfinite(T) & np.isfinite(DF) & (DF > 0) & (T >= 0)
            P[valid] = chi2.sf(T[valid], DF[valid])

            type1[si, rep] = float(np.mean(P[null_mask] < alpha_test))

            for b in signal_masks:
                m = signal_masks[b]
                if np.any(m):
                    pow_b = float(np.mean(P[m] < alpha_test))
                    power[b][si, rep] = pow_b
                    type2[b][si, rep] = 1.0 - pow_b
                else:
                    power[b][si, rep] = np.nan
                    type2[b][si, rep] = np.nan

    return {
        "family": "nb_crossfit",
        "n_genes": n_genes,
        "sample_sizes": np.array(sample_sizes, dtype=np.int64),
        "type1": type1,
        "type2": type2,
        "power": power,
        "null_chi2_mean": null_chi2_mean,
        "null_mean_df": null_mean_df,
        "null_mean_chi2_over_df": null_mean_chi2_over_df,
        "true_mi": true_mi,
        "null_mask": null_mask.astype(np.uint8),
        "signal_masks": {b: signal_masks[b].astype(np.uint8) for b in signal_masks},
        "block_sizes": np.array(block_sizes, dtype=np.int64),
        "block_rhos": np.array(block_rhos, dtype=np.float64),
        "alpha_test": float(alpha_test),
        "min_pop": int(min_pop),
        "min_expected": float(min_expected),
        "nb_alpha": float(nb_alpha),
        "seed": int(seed),
        "r_min": float(r_min),
        "r_max": float(r_max),
        "p_min": float(p_min),
        "p_max": float(p_max),
    }


def plot_type1_from_summary(N, mean, std, alpha_test, out_prefix):
    fig, ax = plt.subplots()
    ax.errorbar(
        N,
        mean,
        yerr=std,
        fmt="-o",
        linewidth=3,
        markersize=9,
        capsize=8,
        elinewidth=3,
        markeredgewidth=2,
        markerfacecolor="#2E548A",
        markeredgecolor="#2E548A",
        color="#2E548A",
    )
    ax.set_xscale("log")
    ax.tick_params(axis="both", which="major", labelsize=18)
    ax.axhline(alpha_test, linestyle="--", color="gray", linewidth=3)
    plt.xlabel("Number of observations", fontsize=20)
    plt.ylabel("Empirical Type I error", fontsize=20)
    plt.ylim(0.02, 0.085)
    plt.savefig(f"{out_prefix}_type1.png", dpi=300, bbox_inches="tight")
    plt.savefig(f"{out_prefix}_type1.pdf", dpi=300, bbox_inches="tight")
    plt.clf()


def plot_null_curve(N, mean, std, ylabel, out_path_prefix, hline=None):
    fig, ax = plt.subplots()
    ax.errorbar(
        N,
        mean,
        yerr=std,
        fmt="-o",
        linewidth=3,
        markersize=9,
        capsize=8,
        elinewidth=3,
        markeredgewidth=2,
        markeredgecolor="black",
    )
    ax.set_xscale("log")
    ax.tick_params(axis="both", which="major", labelsize=18)
    if hline is not None:
        ax.axhline(float(hline), linestyle="--", color="gray", linewidth=3)
    plt.xlabel("Number of observations", fontsize=20)
    plt.ylabel(ylabel, fontsize=20)
    plt.savefig(f"{out_path_prefix}.png", dpi=300, bbox_inches="tight")
    plt.savefig(f"{out_path_prefix}.pdf", dpi=300, bbox_inches="tight")
    plt.clf()


def plot_block_curve(N, mean, std, ylabel, out_path_prefix, y01=True):
    fig, ax = plt.subplots()
    ax.errorbar(
        N,
        mean,
        yerr=std,
        fmt="-o",
        linewidth=3,
        markersize=9,
        capsize=8,
        elinewidth=3,
        markeredgewidth=2,
        markeredgecolor="black",
    )
    ax.set_xscale("log")
    ax.tick_params(axis="both", which="major", labelsize=18)
    if y01:
        ax.set_ylim(0.0, 1.02)
    plt.xlabel("Number of observations", fontsize=20)
    plt.ylabel(ylabel, fontsize=20)
    plt.savefig(f"{out_path_prefix}.png", dpi=300, bbox_inches="tight")
    plt.savefig(f"{out_path_prefix}.pdf", dpi=300, bbox_inches="tight")
    plt.clf()


def load_metrics_csv(path):
    M = np.loadtxt(path, delimiter=",", skiprows=1)
    return {
        "N": M[:, 0].astype(np.int64),
        "type1_mean": M[:, 1],
        "type1_std": M[:, 2],
        "null_chi2_mean": M[:, 3],
        "null_chi2_std": M[:, 4],
        "null_df_mean": M[:, 5],
        "null_df_std": M[:, 6],
        "null_mean_chi2_over_df": M[:, 7],
        "null_mean_chi2_over_df_std": M[:, 8],
    }


def load_block_metrics_csv(path):
    M = np.loadtxt(path, delimiter=",", skiprows=1)
    return {
        "N": M[:, 0].astype(np.int64),
        "power_mean": M[:, 1],
        "power_std": M[:, 2],
        "type2_mean": M[:, 3],
        "type2_std": M[:, 4],
    }


def plot_power(sample_sizes, power_dict, block_rhos, alpha_test, out_prefix):
    x = np.asarray(sample_sizes, dtype=np.float64)

    def hex_to_rgb01(h):
        h = h.lstrip("#")
        return (
            int(h[0:2], 16) / 255.0,
            int(h[2:4], 16) / 255.0,
            int(h[4:6], 16) / 255.0,
        )

    def rgb01_to_hex(rgb):
        r, g, b = rgb
        return "#{:02X}{:02X}{:02X}".format(
            int(np.clip(r, 0, 1) * 255),
            int(np.clip(g, 0, 1) * 255),
            int(np.clip(b, 0, 1) * 255),
        )

    base = np.array(hex_to_rgb01("#FF3D1F"), dtype=np.float64)
    white = np.array([1.0, 1.0, 1.0], dtype=np.float64)

    blocks = sorted(power_dict.keys())
    rhos = np.array([float(block_rhos[b]) for b in blocks], dtype=np.float64)

    # Map: highest rho -> base color; lowest rho -> lightest
    order = np.argsort(-rhos)  # descending rho
    nB = len(blocks)
    t_vals = np.linspace(0.0, 0.75, nB)  # 0=base, 0.75=quite light
    color_for_block = {}
    for rank, idx in enumerate(order):
        b = blocks[idx]
        t = float(t_vals[rank])
        rgb = (1.0 - t) * base + t * white
        color_for_block[b] = rgb01_to_hex(rgb)

    fig, ax = plt.subplots()

    for b in blocks:
        p = np.asarray(power_dict[b], dtype=np.float64)
        y = np.nanmean(p, axis=1)
        yerr = np.nanstd(p, axis=1)

        c = color_for_block[b]
        ax.errorbar(
            x,
            y,
            yerr=yerr,
            fmt="-o",
            linewidth=3,
            markersize=9,
            capsize=8,
            elinewidth=3,
            markeredgewidth=2,
            markeredgecolor=c,
            color=c,
            ecolor=c,
            markerfacecolor=c,
            label=f"{float(block_rhos[b]):.3f}",
        )

    ax.set_xscale("log")
    ax.tick_params(axis="both", which="major", labelsize=18)
    ax.set_ylim(0.0, 1.02)

    plt.xlabel("Number of observations", fontsize=20)
    plt.ylabel(f"Power (p < {alpha_test})", fontsize=20)
    plt.legend(
        fontsize=18, loc="best", frameon=False, title="Correlation", title_fontsize=21
    )

    plt.savefig(f"{out_prefix}_power.png", dpi=300, bbox_inches="tight")
    plt.savefig(f"{out_prefix}_power.pdf", dpi=300, bbox_inches="tight")
    plt.clf()


def parse_csv_floats(s):
    parts = [p.strip() for p in s.split(",") if p.strip() != ""]
    return [float(p) for p in parts]


def parse_csv_ints(s):
    parts = [p.strip() for p in s.split(",") if p.strip() != ""]
    return [int(p) for p in parts]


def _read_first_line(path):
    with open(path, "r") as f:
        return f.readline().strip()


def _extract_block_rho_from_power_type2_csv(path):
    # Header is written by save_block_metrics_csv, e.g.
    # "N,power_mean,...  # block=0, rho=0.05"
    line = _read_first_line(path)
    # Try to find "rho=" token
    import re

    m = re.search(r"rho=([+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?)", line)
    if m is None:
        return np.nan
    try:
        return float(m.group(1))
    except Exception:
        return np.nan


def _discover_blocks(out_prefix):
    blocks = []
    b = 0
    while True:
        raw_path = f"{out_prefix}_block{b}_power_raw.csv"
        if os.path.exists(raw_path):
            blocks.append(b)
            b += 1
        else:
            break
    return blocks


def plot_after_loading(out_prefix, alpha_test=0.05):
    # --- load sample sizes ---
    sample_sizes_path = f"{out_prefix}_sample_sizes.csv"
    if not os.path.exists(sample_sizes_path):
        raise FileNotFoundError(f"Missing {sample_sizes_path}")

    sample_sizes = load_array_csv(sample_sizes_path).astype(np.float64).reshape(-1)
    sample_sizes = sample_sizes.astype(np.int64)

    # --- load type1 raw ---
    type1_path = f"{out_prefix}_type1_raw.csv"
    if not os.path.exists(type1_path):
        raise FileNotFoundError(f"Missing {type1_path}")
    type1 = load_array_csv(type1_path)
    if type1.ndim == 1:
        type1 = type1.reshape(-1, 1)

    type1_mean = np.nanmean(type1, axis=1)
    type1_std = np.nanstd(type1, axis=1)

    # --- plot type1 ---
    plot_type1_from_summary(
        sample_sizes,
        type1_mean,
        type1_std,
        float(alpha_test),
        out_prefix,
    )

    # --- load and plot power curves (all blocks on same plot) ---
    blocks = _discover_blocks(out_prefix)
    if len(blocks) == 0:
        raise FileNotFoundError(f"No block power CSVs found for prefix={out_prefix}")

    power_dict = {}
    block_rhos = {}

    for b in blocks:
        p_raw_path = f"{out_prefix}_block{b}_power_raw.csv"
        power_b = load_array_csv(p_raw_path)
        if power_b.ndim == 1:
            power_b = power_b.reshape(-1, 1)
        power_dict[b] = power_b

        # Pull rho from the corresponding summary file header (which you already have)
        p_t2_path = f"{out_prefix}_block{b}_power_type2.csv"
        if os.path.exists(p_t2_path):
            block_rhos[b] = _extract_block_rho_from_power_type2_csv(p_t2_path)
        else:
            block_rhos[b] = np.nan

    # Build a dense list for plotting labels (plot_power expects indexable array-like)
    max_b = max(blocks)
    rhos_arr = np.full(max_b + 1, np.nan, dtype=np.float64)
    for b in blocks:
        rhos_arr[b] = block_rhos[b]

    plot_power(sample_sizes, power_dict, rhos_arr, float(alpha_test), out_prefix)

    # (Optional) if you also want to re-plot the null diagnostics from the raw files you listed:
    # - null_chi2_mean_raw.csv
    # - null_mean_df_raw.csv
    # - null_mean_chi2_over_df_raw.csv
    null_chi2_path = f"{out_prefix}_null_chi2_mean_raw.csv"
    null_df_path = f"{out_prefix}_null_mean_df_raw.csv"
    null_ratio_path = f"{out_prefix}_null_mean_chi2_over_df_raw.csv"

    if os.path.exists(null_chi2_path):
        null_chi2 = load_array_csv(null_chi2_path)
        if null_chi2.ndim == 1:
            null_chi2 = null_chi2.reshape(-1, 1)
        plot_null_curve(
            sample_sizes,
            np.nanmean(null_chi2, axis=1),
            np.nanstd(null_chi2, axis=1),
            ylabel="Mean χ² on null pairs",
            out_path_prefix=f"{out_prefix}_null_chi2_mean",
            hline=None,
        )

    if os.path.exists(null_df_path):
        null_df = load_array_csv(null_df_path)
        if null_df.ndim == 1:
            null_df = null_df.reshape(-1, 1)
        plot_null_curve(
            sample_sizes,
            np.nanmean(null_df, axis=1),
            np.nanstd(null_df, axis=1),
            ylabel="Mean df on null pairs",
            out_path_prefix=f"{out_prefix}_null_mean_df",
            hline=None,
        )

    if os.path.exists(null_ratio_path):
        null_ratio = load_array_csv(null_ratio_path)
        if null_ratio.ndim == 1:
            null_ratio = null_ratio.reshape(-1, 1)
        plot_null_curve(
            sample_sizes,
            np.nanmean(null_ratio, axis=1),
            np.nanstd(null_ratio, axis=1),
            ylabel="Mean(χ²/df) on null pairs",
            out_path_prefix=f"{out_prefix}_null_mean_chi2_over_df",
            hline=1.0,
        )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=str, default="chi2_validation_nb_crossfit")
    ap.add_argument("--mode", type=str, choices=["run", "plot"], default="run")

    ap.add_argument("--Nmin", type=int, default=100)
    ap.add_argument("--Nmax", type=int, default=100000)
    ap.add_argument("--Npoints", type=int, default=18)

    ap.add_argument("--reps", type=int, default=50)
    ap.add_argument("--alpha", type=float, default=0.05)

    ap.add_argument("--min_pop", type=int, default=25)
    ap.add_argument("--min_expected", type=float, default=5.0)

    ap.add_argument("--nb_alpha", type=float, default=0.0)
    ap.add_argument("--r_min", type=float, default=1.0)
    ap.add_argument("--r_max", type=float, default=20.0)
    ap.add_argument("--p_min", type=float, default=0.05)
    ap.add_argument("--p_max", type=float, default=0.7)

    ap.add_argument("--block_sizes", type=str, default="50,50,50,50,50")
    ap.add_argument("--block_rhos", type=str, default="0.00,0.05,0.10,0.20,0.5")

    ap.add_argument("--seed", type=int, default=42)

    ap.add_argument("--no_h5", action="store_true")
    ap.add_argument("--no_raw_csv", action="store_true")
    ap.add_argument("--no_summary_csv", action="store_true")

    args = ap.parse_args()

    out_prefix = args.out

    # Plot-only mode: load exactly the CSVs you listed and generate plots.
    if args.mode == "plot":
        plot_after_loading(out_prefix, alpha_test=float(args.alpha))
        return

    block_sizes = parse_csv_ints(args.block_sizes)
    block_rhos = parse_csv_floats(args.block_rhos)
    if len(block_sizes) != len(block_rhos):
        raise ValueError("block_sizes and block_rhos must have same length")

    sample_sizes = np.unique(
        np.round(
            np.logspace(np.log10(args.Nmin), np.log10(args.Nmax), num=args.Npoints)
        ).astype(int)
    )

    results = run_simulation_crossfit_nb(
        sample_sizes=sample_sizes,
        n_reps=int(args.reps),
        block_sizes=block_sizes,
        block_rhos=block_rhos,
        alpha_test=float(args.alpha),
        min_pop=int(args.min_pop),
        min_expected=float(args.min_expected),
        nb_alpha=float(args.nb_alpha),
        r_min=float(args.r_min),
        r_max=float(args.r_max),
        p_min=float(args.p_min),
        p_max=float(args.p_max),
        seed=int(args.seed),
    )

    # --- save outputs (CSV/H5) exactly as your current script does ---
    if not args.no_raw_csv:
        save_array_csv(
            f"{out_prefix}_sample_sizes.csv", results["sample_sizes"], header="N"
        )
        save_array_csv(
            f"{out_prefix}_type1_raw.csv",
            results["type1"],
            header="rows: N index, cols: rep",
        )
        save_array_csv(
            f"{out_prefix}_null_chi2_mean_raw.csv",
            results["null_chi2_mean"],
            header="rows: N index, cols: rep",
        )
        save_array_csv(
            f"{out_prefix}_null_mean_df_raw.csv",
            results["null_mean_df"],
            header="rows: N index, cols: rep",
        )
        save_array_csv(
            f"{out_prefix}_null_mean_chi2_over_df_raw.csv",
            results["null_mean_chi2_over_df"],
            header="rows: N index, cols: rep",
        )
        for b in sorted(results["power"].keys()):
            save_array_csv(
                f"{out_prefix}_block{b}_power_raw.csv",
                results["power"][b],
                header="rows: N index, cols: rep",
            )
            save_array_csv(
                f"{out_prefix}_block{b}_type2_raw.csv",
                results["type2"][b],
                header="rows: N index, cols: rep",
            )

    if not args.no_summary_csv:
        save_metrics_csv(
            out_prefix,
            results["sample_sizes"],
            results["type1"],
            results["null_chi2_mean"],
            results["null_mean_df"],
            results["null_mean_chi2_over_df"],
        )
        save_block_metrics_csv(
            out_prefix,
            results["sample_sizes"],
            results["block_rhos"],
            results["power"],
            results["type2"],
        )

    if not args.no_h5:
        save_dataset_hdf5(
            f"{out_prefix}.h5",
            sample_sizes=results["sample_sizes"],
            type1=results["type1"],
            null_chi2_mean=results["null_chi2_mean"],
            null_mean_df=results["null_mean_df"],
            null_mean_chi2_over_df=results["null_mean_chi2_over_df"],
            block_sizes=results["block_sizes"],
            block_rhos=results["block_rhos"],
            true_mi=results["true_mi"],
            null_mask=results["null_mask"],
            alpha_test=np.array([results["alpha_test"]], dtype=np.float64),
            min_pop=np.array([results["min_pop"]], dtype=np.int64),
            min_expected=np.array([results["min_expected"]], dtype=np.float64),
            nb_alpha=np.array([results["nb_alpha"]], dtype=np.float64),
            r_min=np.array([results["r_min"]], dtype=np.float64),
            r_max=np.array([results["r_max"]], dtype=np.float64),
            p_min=np.array([results["p_min"]], dtype=np.float64),
            p_max=np.array([results["p_max"]], dtype=np.float64),
            seed=np.array([results["seed"]], dtype=np.int64),
        )

        with h5py.File(f"{out_prefix}.h5", "a") as f:
            grp = f.create_group("signal_masks")
            for b, m in results["signal_masks"].items():
                grp.create_dataset(str(b), data=m.astype(np.uint8))

            grp_pow = f.create_group("power")
            for b, p in results["power"].items():
                grp_pow.create_dataset(str(b), data=p.astype(np.float64))

            grp_t2 = f.create_group("type2")
            for b, t2 in results["type2"].items():
                grp_t2.create_dataset(str(b), data=t2.astype(np.float64))

    # --- plot from saved CSVs (same code path as --mode plot) ---
    plot_after_loading(out_prefix, alpha_test=float(args.alpha))


if __name__ == "__main__":
    main()

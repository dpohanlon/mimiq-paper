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
    bottom = float(min(0.02, np.nanmin(np.asarray(mean) - np.asarray(std))))
    top = float(max(0.085, np.nanmax(np.asarray(mean) + np.asarray(std))))
    plt.ylim(max(0.0, bottom - 0.005) if bottom < 0.02 else bottom,
             min(1.0, top + 0.005) if top > 0.085 else top)
    plt.savefig(f"{out_prefix}_type1.png", dpi=300, bbox_inches="tight")
    plt.savefig(f"{out_prefix}_type1.pdf", dpi=300, bbox_inches="tight")
    plt.clf()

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


def plot_leaf_sensitivity(csv_path, out_prefix, alpha_test=0.05):
    df = pd.read_csv(csv_path)
    required = {
        "min_pop",
        "mi_median_absolute_error",
        "type1_error",
        "valid_null_fraction",
    }
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing leaf-sensitivity columns: {sorted(missing)}")

    summary = (
        df.groupby("min_pop", as_index=False)
        .agg(
            mi_mean=("mi_median_absolute_error", "mean"),
            mi_std=("mi_median_absolute_error", "std"),
            type1_mean=("type1_error", "mean"),
            type1_std=("type1_error", "std"),
            valid_null_mean=("valid_null_fraction", "mean"),
        )
        .sort_values("min_pop")
    )

    x = summary["min_pop"].to_numpy(dtype=float)
    # Keep the min_pop=50 result and marker, but suppress its tick label so
    # the closely spaced 20, 50, and 100 labels do not collide.
    x_ticks = x[x != 50.0]

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    axes[0].errorbar(
        x,
        summary["mi_mean"],
        yerr=summary["mi_std"],
        fmt="-o",
        linewidth=3,
        markersize=8,
        capsize=6,
        color="#FF715B",
    )
    axes[0].set_xlabel(r"Maximum leaf occupancy $N_{\mathrm{leaf}}$", fontsize=16)
    axes[0].set_ylabel("Median absolute MI error (nats)", fontsize=16)
    axes[0].set_xticks(x_ticks)
    axes[0].tick_params(axis="both", which="major", labelsize=13)
    axes[0].text(0.02, 0.98, "A", transform=axes[0].transAxes, va="top", fontsize=18)

    axes[1].errorbar(
        x,
        summary["type1_mean"],
        yerr=summary["type1_std"],
        fmt="-o",
        linewidth=3,
        markersize=8,
        capsize=6,
        color="#2E548A",
    )
    axes[1].axhline(float(alpha_test), linestyle="--", color="gray", linewidth=2)
    axes[1].set_xlabel(r"Maximum leaf occupancy $N_{\mathrm{leaf}}$", fontsize=16)
    axes[1].set_ylabel(f"Empirical Type I error (p < {alpha_test:g})", fontsize=16)
    axes[1].set_xticks(x_ticks)
    axes[1].tick_params(axis="both", which="major", labelsize=13)
    axes[1].text(0.02, 0.98, "B", transform=axes[1].transAxes, va="top", fontsize=18)

    fig.savefig(f"{out_prefix}_leaf_sensitivity.png", dpi=300, bbox_inches="tight")
    fig.savefig(f"{out_prefix}_leaf_sensitivity.pdf", dpi=300, bbox_inches="tight")
    plt.close(fig)
    summary.to_csv(f"{out_prefix}_leaf_sensitivity_summary.csv", index=False)



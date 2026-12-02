"""Type I error and power of the Fisher (fitted NB/ZINB) and empirical-trace Pearson tests.

Uses the Fig. 2 simulation design: 50 negative-binomial features in five blocks of ten with
within-block latent Gaussian correlations 0, 0.05, 0.1, 0.2 and 0.5. The "zinb" regime adds
independent structural zeros to every feature (probability drawn per feature from U(0.1, 0.5)),
which matches the ZINB model but not the NB model.

Methods (all use the mean-matched chi2 reference, df - correction):
  empirical   unsmoothed empirical marginals with the trace correction (the paper's test)
  fisher_nb   ML-fitted NB marginals with the Fisher correction tr(I_raw^-1 I_bin)
  fisher_zinb ML-fitted ZINB marginals with the Fisher correction

Run:  python fisher_vs_empirical.py --out figures/fisher_vs_empirical
      python fisher_vs_empirical.py --out figures/fisher_vs_empirical --plot-only
"""
import argparse
import os
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "8")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import nbinom, norm

import paper_plot_style  # noqa: F401  (sets the paper's rcParams)
from empirical_paper import empirical_pair_statistics, pair_pvalues
from parametric_paper import parametric_pair_statistics

RHOS = (0.0, 0.05, 0.10, 0.20, 0.50)
BLOCK = 10
ALPHA = 0.05
METHODS = {
    "empirical": ("Empirical marginals, trace correction", "#2E548A", "o", "-"),
    "fisher_nb": ("Fitted NB, Fisher correction", "#FF715B", "s", "--"),
    "fisher_zinb": ("Fitted ZINB, Fisher correction", "#8A9A2E", "^", ":"),
}
REGIMES = {"nb": "Negative-binomial data", "zinb": "Zero-inflated negative-binomial data"}


def panel(seed):
    rng = np.random.default_rng(np.random.SeedSequence([seed, 0]))
    shape = rng.uniform(1, 20, BLOCK * len(RHOS))
    prob = rng.uniform(0.05, 0.7, len(shape))
    zero = rng.uniform(0.1, 0.5, len(shape))
    return shape, prob, zero


def simulate(n, regime, rep, seed, shape, prob, zero):
    rng = np.random.default_rng(np.random.SeedSequence([seed, 1, n, rep]))
    latent = rng.standard_normal((n, len(shape)))
    factors = rng.standard_normal((n, len(RHOS)))
    for block, rho in enumerate(RHOS):
        columns = slice(block * BLOCK, (block + 1) * BLOCK)
        latent[:, columns] *= np.sqrt(1 - rho)
        latent[:, columns] += np.sqrt(rho) * factors[:, block, None]
    u = np.clip(norm.cdf(latent), np.finfo(float).eps, 1 - np.finfo(float).eps)
    x = nbinom.ppf(u, shape, prob)
    if regime == "zinb":
        x = np.where(rng.random(x.shape) < zero, 0, x)
    x = x.astype(np.int32)
    keep = x.sum(0) > 0          # a fitted marginal needs at least one nonzero count
    return x, keep, int(rng.integers(0, 2**63 - 1))


def pvalues(x, method, seed):
    if method == "empirical":
        _, _, q, df, tau, tau2 = empirical_pair_statistics(
            x, min_pop=50, min_expected=5.0, seed=seed, pseudocount=0.5, inference_pseudocount=0.0)
    else:
        _, _, q, df, tau, tau2 = parametric_pair_statistics(
            x, model=method.removeprefix("fisher_"), min_pop=50, min_expected=5.0, seed=seed)
    return pair_pvalues(q, df, tau, tau2, "trace")[0], tau


def run(args):
    shape, prob, zero = panel(args.seed)
    rho_of_gene = np.repeat(RHOS, BLOCK)
    sizes = np.unique(np.rint(np.geomspace(args.nmin, args.nmax, args.npoints)).astype(int))
    rows = []
    path = args.out / "fisher_vs_empirical_replicates.csv"
    for regime in REGIMES:
        for n in sizes:
            for rep in range(args.reps):
                x, keep, seed = simulate(n, regime, rep, args.seed, shape, prob, zero)
                genes = np.flatnonzero(keep)
                left, right = np.triu_indices(len(genes), 1)
                same = genes[left] // BLOCK == genes[right] // BLOCK
                pair_rho = np.where(same, rho_of_gene[genes[left]], 0.0)
                for method in METHODS:
                    p, tau = pvalues(np.ascontiguousarray(x[:, genes]), method, seed)
                    for rho in RHOS:
                        group = pair_rho == rho
                        if group.any():
                            rows.append({"regime": regime, "N": n, "replicate": rep, "method": method, "rho": rho,
                                         "pairs": int(group.sum()), "rejection": float(np.mean(p[group] <= ALPHA)),
                                         "median_correction": float(np.median(tau[group]))})
            pd.DataFrame(rows).to_csv(path, index=False)
            print(f"{regime} N={n} done", flush=True)
    return pd.DataFrame(rows)


def draw(ax, data, rho, ylabel, ylim=None, skip=()):
    offsets = {"empirical": 0.94, "fisher_nb": 1.0, "fisher_zinb": 1.06}
    clipped = []
    for method, (label, color, marker, style) in METHODS.items():
        if method in skip:
            continue
        s = data[(data.method == method) & (data.rho == rho)].groupby("N").rejection.agg(["mean", "std"])
        if ylim and (s["mean"] > ylim[1]).all():
            clipped.append((label, s["mean"].min(), s["mean"].max()))
            continue
        ax.errorbar(s.index * offsets[method], s["mean"], yerr=s["std"], label=label, color=color, ecolor=color,
                    marker=marker, linestyle=style, linewidth=3, markersize=9, capsize=6, elinewidth=2,
                    markerfacecolor=color, markeredgecolor=color)
    ax.set_xscale("log")
    if rho == 0.0:
        ax.axhline(ALPHA, linestyle="--", color="gray", linewidth=2)
    if ylim:
        ax.set_ylim(*ylim)
    ax.set_xlabel("Number of observations", fontsize=20)
    ax.set_ylabel(ylabel, fontsize=20)
    ax.tick_params(labelsize=16)
    return clipped


def plot(data, out):
    fig, axes = plt.subplots(2, 2, figsize=(18, 16))
    for column, (regime, title) in enumerate(REGIMES.items()):
        d = data[data.regime == regime]
        clipped = draw(axes[0, column], d, 0.0, "Empirical Type I error", (0.0, 0.1))
        axes[0, column].set_title(title, fontsize=21)
        for label, low, high in clipped:
            axes[0, column].text(0.03, 0.96, f"{label}:\n{low:.0%}–{high:.0%} (off scale)", fontsize=16,
                                 transform=axes[0, column].transAxes, va="top", color=METHODS["fisher_nb"][1])
        # A method that rejects most null pairs has no meaningful power, so it is left out below.
        invalid = [m for m, spec in METHODS.items() if any(spec[0] == c[0] for c in clipped)]
        draw(axes[1, column], d, 0.10, f"Power (p < {ALPHA}), latent correlation 0.1", (0.0, 1.02), skip=invalid)
        for method in invalid:
            axes[1, column].text(0.03, 0.96, f"{METHODS[method][0]}: not shown,\nType I error off scale in {'AB'[column]}",
                                 fontsize=16, transform=axes[1, column].transAxes, va="top", color=METHODS[method][1])
    handles, labels = axes[1, 0].get_legend_handles_labels()
    axes[1, 0].legend(handles, labels, fontsize=16, frameon=False, loc="lower right")
    for ax, letter in zip(axes.flat, "ABCD"):
        ax.text(-0.12, 1.02, letter, transform=ax.transAxes, fontsize=24, fontweight="bold", va="bottom")
    fig.savefig(out / "fisher_vs_empirical.pdf", dpi=300, bbox_inches="tight")
    fig.savefig(out / "fisher_vs_empirical.png", dpi=150, bbox_inches="tight")
    summary = data.groupby(["regime", "method", "rho", "N"], as_index=False).agg(
        rejection=("rejection", "mean"), sd=("rejection", "std"), correction=("median_correction", "median"))
    summary.to_csv(out / "fisher_vs_empirical_summary.csv", index=False)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--reps", type=int, default=16)
    parser.add_argument("--nmin", type=int, default=100)
    parser.add_argument("--nmax", type=int, default=100000)
    parser.add_argument("--npoints", type=int, default=18)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--plot-only", action="store_true")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    data = pd.read_csv(args.out / "fisher_vs_empirical_replicates.csv") if args.plot_only else run(args)
    plot(data, args.out)


if __name__ == "__main__":
    main()

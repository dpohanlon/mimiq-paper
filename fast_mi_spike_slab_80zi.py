#!/usr/bin/env python3
"""
Figure 3A-style MI estimator comparison for an 80% zero-inflated
spike-and-slab count distribution.

The slab is negative binomial with a configurable mean and standard deviation.
By default it has mean 30 and standard deviation 10, which corresponds to

    r = mu^2 / (variance - mu)
    p = r / (r + mu)

Structural-zero indicators are generated independently for every observation
and feature. Dependence in the nonzero slab is induced by a Gaussian copula.

The reference MI is calculated numerically from the exact discrete bivariate
Gaussian-copula rectangle probabilities, followed by the independent
structural-zero mixture. It is therefore the MI of the observed count pairs,
not the latent Gaussian MI and not the approximation (1 - alpha)^2 I_latent.
"""

import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "8")
os.environ.setdefault("OMP_DYNAMIC", "FALSE")
os.environ.setdefault("OMP_PROC_BIND", "TRUE")
os.environ.setdefault("OMP_PLACES", "cores")

import h5py
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import multivariate_normal, nbinom, norm
from sklearn.feature_selection import mutual_info_regression
from tqdm import tqdm

def import_mimiq():
    from mimiq import mi_zero_inflated_negative_binomial_crossfit

    def run(samples, means, concentrations, zero_probabilities,
            min_pop, min_expected, seed):
        result = mi_zero_inflated_negative_binomial_crossfit(
            np.asarray(samples, dtype=np.int32),
            np.asarray(means, dtype=np.float64),
            np.asarray(concentrations, dtype=np.float64),
            np.asarray(zero_probabilities, dtype=np.float64),
            min_pop=int(min_pop), min_expected=float(min_expected), seed=int(seed),
        )
        return symmetrise_mi(result[0])

    return run, "mimiq.mi_zero_inflated_negative_binomial_crossfit"


def symmetrise_mi(matrix):
    matrix = np.asarray(matrix, dtype=np.float64).copy()

    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
        raise ValueError("The MI result must be a square matrix.")

    upper = np.triu(matrix, 1)
    lower = np.tril(matrix, -1)

    if np.count_nonzero(upper) >= np.count_nonzero(lower):
        matrix = upper + upper.T
    else:
        matrix = lower + lower.T

    np.fill_diagonal(matrix, 0.0)
    return matrix


def nb_parameters_from_mean_sd(mean, sd):
    mean = float(mean)
    variance = float(sd) ** 2

    if mean <= 0.0:
        raise ValueError("The slab mean must be positive.")

    if variance <= mean:
        raise ValueError(
            "The requested NB slab requires slab_sd**2 > slab_mean. "
            "Increase --slab_sd or decrease --slab_mean."
        )

    concentration = mean**2 / (variance - mean)
    probability = concentration / (concentration + mean)

    return concentration, probability


def make_factor_correlation(n_genes, n_factors, noise_variance, rng):
    loadings = rng.normal(size=(int(n_genes), int(n_factors)))
    covariance = loadings @ loadings.T
    covariance += float(noise_variance) * np.eye(int(n_genes))

    scale = np.sqrt(np.diag(covariance))
    correlation = covariance / np.outer(scale, scale)
    correlation = np.clip(correlation, -1.0, 1.0)
    np.fill_diagonal(correlation, 1.0)

    return correlation


def generate_spike_slab_counts(
    n_samples,
    correlation,
    slab_r,
    slab_p,
    zero_probability,
    rng,
):
    """
    Generate a Gaussian-copula NB slab followed by independent structural zeros.
    """
    n_genes = correlation.shape[0]

    latent = rng.multivariate_normal(
        mean=np.zeros(n_genes),
        cov=correlation,
        size=int(n_samples),
    )

    uniforms = norm.cdf(latent)
    uniforms = np.clip(
        uniforms,
        np.finfo(np.float64).eps,
        1.0 - np.finfo(np.float64).eps,
    )

    slab = nbinom.ppf(uniforms, float(slab_r), float(slab_p))
    slab = np.asarray(slab, dtype=np.int32)

    active = rng.random(size=slab.shape) >= float(zero_probability)
    observed = np.where(active, slab, 0).astype(np.int32, copy=False)

    return observed


def slab_support(slab_r, slab_p, tail_probability):
    tail_probability = float(tail_probability)

    if not 0.0 < tail_probability < 1.0:
        raise ValueError("--truth_tail_probability must be in (0, 1).")

    max_count = int(
        nbinom.ppf(
            1.0 - tail_probability,
            float(slab_r),
            float(slab_p),
        )
    )

    return max(max_count, 1)


def gaussian_copula_slab_joint(
    rho,
    slab_r,
    slab_p,
    max_count,
    cdf_maxpts,
    cdf_abseps,
    cdf_releps,
):
    """
    Numerically integrate the exact discrete NB Gaussian-copula joint PMF.

    Categories are 0, 1, ..., max_count, and one final tail category
    representing counts greater than max_count.
    """
    counts = np.arange(int(max_count) + 1, dtype=np.int64)
    marginal_cdf = nbinom.cdf(counts, float(slab_r), float(slab_p))

    finite_upper = norm.ppf(
        np.clip(
            marginal_cdf,
            np.finfo(np.float64).eps,
            1.0 - np.finfo(np.float64).eps,
        )
    )

    n_finite = finite_upper.size
    n_categories = n_finite + 1

    z1, z2 = np.meshgrid(finite_upper, finite_upper, indexing="ij")
    points = np.column_stack([z1.ravel(), z2.ravel()])

    covariance = np.array(
        [[1.0, float(rho)], [float(rho), 1.0]],
        dtype=np.float64,
    )

    finite_cdf = multivariate_normal.cdf(
        points,
        mean=np.zeros(2),
        cov=covariance,
        maxpts=int(cdf_maxpts),
        abseps=float(cdf_abseps),
        releps=float(cdf_releps),
    ).reshape(n_finite, n_finite)

    upper_cdf = np.zeros(
        (n_categories, n_categories),
        dtype=np.float64,
    )

    upper_cdf[:n_finite, :n_finite] = finite_cdf

    one_dimensional_cdf = norm.cdf(finite_upper)
    upper_cdf[-1, :n_finite] = one_dimensional_cdf
    upper_cdf[:n_finite, -1] = one_dimensional_cdf
    upper_cdf[-1, -1] = 1.0

    padded = np.zeros(
        (n_categories + 1, n_categories + 1),
        dtype=np.float64,
    )
    padded[1:, 1:] = upper_cdf

    joint = (
        padded[1:, 1:]
        - padded[:-1, 1:]
        - padded[1:, :-1]
        + padded[:-1, :-1]
    )

    joint = np.clip(joint, 0.0, None)
    total = joint.sum()

    if not np.isfinite(total) or total <= 0.0:
        raise RuntimeError(f"Failed to calculate the joint PMF for rho={rho}.")

    joint /= total
    return joint


def add_independent_structural_zeros(slab_joint, zero_probability):
    """
    Add independent structural-zero indicators to a slab joint PMF.

    The first category is the observed count zero. The final category is the
    negligible upper-tail aggregation created by gaussian_copula_slab_joint().
    """
    slab_joint = np.asarray(slab_joint, dtype=np.float64)
    q = 1.0 - float(zero_probability)

    slab_x = slab_joint.sum(axis=1)
    slab_y = slab_joint.sum(axis=0)

    observed = q * q * slab_joint

    observed[0, :] += (1.0 - q) * q * slab_y
    observed[:, 0] += q * (1.0 - q) * slab_x
    observed[0, 0] += (1.0 - q) ** 2

    observed = np.clip(observed, 0.0, None)
    observed /= observed.sum()

    return observed


def mutual_information_from_joint(joint):
    joint = np.asarray(joint, dtype=np.float64)
    marginal_x = joint.sum(axis=1)
    marginal_y = joint.sum(axis=0)
    independent = marginal_x[:, None] * marginal_y[None, :]

    valid = (joint > 0.0) & (independent > 0.0)

    return float(
        np.sum(
            joint[valid]
            * np.log(joint[valid] / independent[valid])
        )
    )


def exact_reference_mi_matrix(
    correlation,
    slab_r,
    slab_p,
    zero_probability,
    tail_probability,
    cdf_maxpts,
    cdf_abseps,
    cdf_releps,
    rho_round_digits,
):
    n_genes = correlation.shape[0]
    reference = np.zeros((n_genes, n_genes), dtype=np.float64)

    max_count = slab_support(
        slab_r,
        slab_p,
        tail_probability,
    )

    cache = {}
    pairs = [
        (i, j)
        for i in range(n_genes)
        for j in range(i + 1, n_genes)
    ]

    for i, j in tqdm(pairs, desc="Exact reference MI"):
        rho = float(correlation[i, j])
        cache_key = round(rho, int(rho_round_digits))

        if cache_key not in cache:
            slab_joint = gaussian_copula_slab_joint(
                rho=cache_key,
                slab_r=slab_r,
                slab_p=slab_p,
                max_count=max_count,
                cdf_maxpts=cdf_maxpts,
                cdf_abseps=cdf_abseps,
                cdf_releps=cdf_releps,
            )

            observed_joint = add_independent_structural_zeros(
                slab_joint,
                zero_probability,
            )

            cache[cache_key] = mutual_information_from_joint(
                observed_joint
            )

        reference[i, j] = cache[cache_key]
        reference[j, i] = cache[cache_key]

    return reference, max_count


def symmetric_knn_mi(samples, random_state):
    samples = np.asarray(samples, dtype=np.int32)
    n_genes = samples.shape[1]
    matrix = np.zeros((n_genes, n_genes), dtype=np.float64)

    for i in tqdm(range(n_genes), desc="scikit-learn kNN"):
        for j in range(i + 1, n_genes):
            mi_ij = mutual_info_regression(
                samples[:, i].reshape(-1, 1),
                samples[:, j],
                discrete_features=False,
                random_state=int(random_state) + 2 * (i * n_genes + j),
                n_jobs=1,
            )[0]

            mi_ji = mutual_info_regression(
                samples[:, j].reshape(-1, 1),
                samples[:, i],
                discrete_features=False,
                random_state=int(random_state) + 2 * (i * n_genes + j) + 1,
                n_jobs=1,
            )[0]

            value = 0.5 * (mi_ij + mi_ji)
            matrix[i, j] = value
            matrix[j, i] = value

    return matrix


def estimator_summary(estimate, reference, upper_mask):
    errors = (estimate - reference)[upper_mask]

    return {
        "median_signed_error": float(np.median(errors)),
        "median_absolute_error": float(np.median(np.abs(errors))),
        "mean_signed_error": float(np.mean(errors)),
        "rmse": float(np.sqrt(np.mean(errors**2))),
    }


def save_distribution_diagnostic(
    samples,
    slab_r,
    slab_p,
    zero_probability,
    out_prefix,
):
    values = np.asarray(samples[:, 0], dtype=np.int32)
    max_plot = int(np.quantile(values, 0.999))
    max_plot = max(max_plot, 5)

    clipped = np.minimum(values, max_plot)
    observed = np.bincount(
        clipped,
        minlength=max_plot + 1,
    ).astype(np.float64)
    observed /= observed.sum()

    counts = np.arange(max_plot + 1)
    expected = (
        (1.0 - float(zero_probability))
        * nbinom.pmf(
            counts,
            float(slab_r),
            float(slab_p),
        )
    )
    expected[0] += float(zero_probability)

    tail = (
        (1.0 - float(zero_probability))
        * nbinom.sf(
            max_plot - 1,
            float(slab_r),
            float(slab_p),
        )
    )
    expected[-1] = tail
    expected /= expected.sum()

    fig, ax = plt.subplots(figsize=(9, 6))
    ax.bar(
        counts,
        observed,
        width=0.85,
        alpha=0.65,
        label="Observed",
    )
    ax.step(
        counts,
        expected,
        where="mid",
        linewidth=2.5,
        label="Generating ZINB marginal",
    )
    ax.set_yscale("log")
    ax.set_ylim(bottom=max(0.5 / len(values), 1e-6))
    ax.set_xlabel(f"Count; final bin is ≥{max_plot}", fontsize=16)
    ax.set_ylabel("Probability", fontsize=16)
    ax.tick_params(axis="both", labelsize=13)
    ax.legend(frameon=False, fontsize=13)
    fig.tight_layout()
    fig.savefig(
        f"{out_prefix}_marginal.pdf",
        dpi=300,
        bbox_inches="tight",
    )
    fig.savefig(
        f"{out_prefix}_marginal.png",
        dpi=300,
        bbox_inches="tight",
    )
    plt.close(fig)


def plot_method_bars(summary, out_prefix):
    method_order = [
        "MIMIQ",
        "scikit-learn (kNN)",
        "FastGeneMI",
    ]

    colors = {
        "MIMIQ": "#FF715B",
        "scikit-learn (kNN)": "#1D3557",
        "FastGeneMI": "#1EA896",
    }

    grouped = summary.groupby("method", observed=True)

    medians = np.array(
        [
            grouped.get_group(method)["median_signed_error"].mean()
            for method in method_order
        ],
        dtype=np.float64,
    )

    errors = np.array(
        [
            grouped.get_group(method)["median_signed_error"].std(ddof=1)
            if len(grouped.get_group(method)) > 1
            else 0.0
            for method in method_order
        ],
        dtype=np.float64,
    )

    x = np.arange(len(method_order))

    fig, ax = plt.subplots(figsize=(9, 8))

    ax.bar(
        x,
        medians,
        yerr=errors,
        width=0.68,
        color=[colors[method] for method in method_order],
        edgecolor="black",
        linewidth=1.5,
        capsize=7,
        error_kw={
            "ecolor": "black",
            "elinewidth": 2,
            "capthick": 2,
        },
    )

    ax.axhline(
        0.0,
        color="gray",
        linestyle="--",
        linewidth=2,
    )

    ax.set_xticks(x)
    ax.set_xticklabels(method_order, fontsize=17)
    ax.set_xlabel("MI estimation method", fontsize=20)
    ax.set_ylabel(
        "Median (estimated − reference) MI (nats)",
        fontsize=20,
    )
    ax.tick_params(axis="y", labelsize=16)

    fig.tight_layout()
    fig.savefig(
        f"{out_prefix}.pdf",
        dpi=300,
        bbox_inches="tight",
    )
    fig.savefig(
        f"{out_prefix}.png",
        dpi=300,
        bbox_inches="tight",
    )
    plt.close(fig)


def build_parser():
    parser = argparse.ArgumentParser()

    parser.add_argument("--n_samples", type=int, default=10_000)
    parser.add_argument("--n_genes", type=int, default=25)
    parser.add_argument("--n_factors", type=int, default=10)
    parser.add_argument("--factor_noise_variance", type=float, default=0.25)

    parser.add_argument("--zero_probability", type=float, default=0.80)
    parser.add_argument("--slab_mean", type=float, default=30.0)
    parser.add_argument("--slab_sd", type=float, default=10.0)

    parser.add_argument("--min_pop", type=int, default=50)
    parser.add_argument("--min_expected", type=float, default=5.0)

    parser.add_argument("--n_repeats", type=int, default=5)
    parser.add_argument("--n_cores", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)

    parser.add_argument(
        "--truth_tail_probability",
        type=float,
        default=1e-8,
    )
    parser.add_argument(
        "--truth_cdf_maxpts",
        type=int,
        default=200_000,
    )
    parser.add_argument(
        "--truth_cdf_abseps",
        type=float,
        default=1e-8,
    )
    parser.add_argument(
        "--truth_cdf_releps",
        type=float,
        default=1e-8,
    )
    parser.add_argument(
        "--truth_rho_round_digits",
        type=int,
        default=6,
    )

    parser.add_argument(
        "--out_prefix",
        default="figure3a_spike_slab_80zi",
    )

    return parser


def main():
    args = build_parser().parse_args()

    from fastGeneMI import mim_MM_cpp

    if not 0.0 <= float(args.zero_probability) < 1.0:
        raise ValueError("--zero_probability must be in [0, 1).")

    if int(args.n_genes) < 2:
        raise ValueError("--n_genes must be at least 2.")

    if int(args.n_samples) < 10:
        raise ValueError("--n_samples must be at least 10.")

    if int(args.n_repeats) < 1:
        raise ValueError("--n_repeats must be at least 1.")

    os.environ["OMP_NUM_THREADS"] = str(int(args.n_cores))

    slab_r, slab_p = nb_parameters_from_mean_sd(
        args.slab_mean,
        args.slab_sd,
    )

    print(
        "Slab NB parameters:",
        f"mean={args.slab_mean:g},",
        f"sd={args.slab_sd:g},",
        f"r={slab_r:.8g},",
        f"p={slab_p:.8g}",
    )
    print("Structural-zero probability:", args.zero_probability)

    design_rng = np.random.default_rng(int(args.seed))

    correlation = make_factor_correlation(
        n_genes=args.n_genes,
        n_factors=args.n_factors,
        noise_variance=args.factor_noise_variance,
        rng=design_rng,
    )

    reference_mi, truth_max_count = exact_reference_mi_matrix(
        correlation=correlation,
        slab_r=slab_r,
        slab_p=slab_p,
        zero_probability=args.zero_probability,
        tail_probability=args.truth_tail_probability,
        cdf_maxpts=args.truth_cdf_maxpts,
        cdf_abseps=args.truth_cdf_abseps,
        cdf_releps=args.truth_cdf_releps,
        rho_round_digits=args.truth_rho_round_digits,
    )

    upper_mask = np.triu(
        np.ones(
            (int(args.n_genes), int(args.n_genes)),
            dtype=bool,
        ),
        1,
    )

    signal_mask = upper_mask & (reference_mi > 1e-12)

    if not np.any(signal_mask):
        raise RuntimeError("The reference MI matrix contains no nonzero pairs.")

    run_mimiq, mimiq_api = import_mimiq()
    print("MIMIQ API:", mimiq_api)

    means = np.full(
        int(args.n_genes),
        float(args.slab_mean),
        dtype=np.float64,
    )
    concentrations = np.full(
        int(args.n_genes),
        float(slab_r),
        dtype=np.float64,
    )
    zero_probabilities = np.full(
        int(args.n_genes),
        float(args.zero_probability),
        dtype=np.float64,
    )

    summaries = []
    pair_rows = []
    first_samples = None

    for repeat in range(int(args.n_repeats)):
        print(f"Repeat {repeat + 1}/{args.n_repeats}")

        rng = np.random.default_rng(
            int(args.seed) + 10_000 + repeat
        )

        samples = generate_spike_slab_counts(
            n_samples=args.n_samples,
            correlation=correlation,
            slab_r=slab_r,
            slab_p=slab_p,
            zero_probability=args.zero_probability,
            rng=rng,
        )

        if first_samples is None:
            first_samples = samples.copy()

        print("  MIMIQ")
        mi_mimiq = run_mimiq(
            samples=samples,
            means=means,
            concentrations=concentrations,
            zero_probabilities=zero_probabilities,
            min_pop=args.min_pop,
            min_expected=args.min_expected,
            seed=int(args.seed) + repeat,
        )

        print("  FastGeneMI")
        mi_fastgene = mim_MM_cpp(
            samples.astype(np.int32, copy=False),
            n_cores=int(args.n_cores),
        )
        mi_fastgene = symmetrise_mi(mi_fastgene)

        print("  scikit-learn")
        mi_knn = symmetric_knn_mi(
            samples,
            random_state=int(args.seed) + 1000 * repeat,
        )

        estimates = {
            "MIMIQ": mi_mimiq,
            "scikit-learn (kNN)": mi_knn,
            "FastGeneMI": mi_fastgene,
        }

        for method, estimate in estimates.items():
            metrics = estimator_summary(
                estimate,
                reference_mi,
                signal_mask,
            )
            metrics["repeat"] = repeat
            metrics["method"] = method
            summaries.append(metrics)

            pair_i, pair_j = np.where(signal_mask)

            for i, j in zip(pair_i, pair_j):
                pair_rows.append(
                    {
                        "repeat": repeat,
                        "method": method,
                        "gene_i": int(i),
                        "gene_j": int(j),
                        "rho": float(correlation[i, j]),
                        "reference_mi": float(reference_mi[i, j]),
                        "estimated_mi": float(estimate[i, j]),
                        "signed_error": float(
                            estimate[i, j] - reference_mi[i, j]
                        ),
                        "absolute_error": float(
                            abs(estimate[i, j] - reference_mi[i, j])
                        ),
                    }
                )

    summary = pd.DataFrame(summaries)
    pairs = pd.DataFrame(pair_rows)

    summary.to_csv(
        f"{args.out_prefix}_summary.csv",
        index=False,
    )
    pairs.to_csv(
        f"{args.out_prefix}_pairs.csv.gz",
        index=False,
        compression="gzip",
    )

    plot_method_bars(
        summary,
        args.out_prefix,
    )

    save_distribution_diagnostic(
        first_samples,
        slab_r=slab_r,
        slab_p=slab_p,
        zero_probability=args.zero_probability,
        out_prefix=args.out_prefix,
    )

    metadata = {
        "n_samples": int(args.n_samples),
        "n_genes": int(args.n_genes),
        "n_factors": int(args.n_factors),
        "factor_noise_variance": float(args.factor_noise_variance),
        "zero_probability": float(args.zero_probability),
        "slab_mean": float(args.slab_mean),
        "slab_sd": float(args.slab_sd),
        "slab_r": float(slab_r),
        "slab_p": float(slab_p),
        "min_pop": int(args.min_pop),
        "min_expected": float(args.min_expected),
        "n_repeats": int(args.n_repeats),
        "seed": int(args.seed),
        "truth_tail_probability": float(args.truth_tail_probability),
        "truth_max_count": int(truth_max_count),
        "mimiq_api": mimiq_api,
        "zero_structure": (
            "Independent Bernoulli structural-zero masks applied after "
            "Gaussian-copula NB slab generation."
        ),
        "reference_definition": (
            "Exact numerical MI of the observed discrete pair distribution, "
            "calculated from bivariate Gaussian-copula rectangle probabilities "
            "and the independent structural-zero mixture."
        ),
    }

    with open(
        f"{args.out_prefix}_metadata.json",
        "w",
        encoding="utf-8",
    ) as handle:
        json.dump(metadata, handle, indent=2)

    with h5py.File(
        f"{args.out_prefix}_data.h5",
        "w",
    ) as output:
        output.create_dataset("correlation", data=correlation)
        output.create_dataset("reference_mi", data=reference_mi)
        output.create_dataset("first_samples", data=first_samples)

        for key, value in metadata.items():
            if isinstance(value, (str, int, float)):
                output.attrs[key] = value

    print(summary)
    print(f"Wrote {args.out_prefix}.pdf")
    print(f"Wrote {args.out_prefix}.png")
    print(f"Wrote {args.out_prefix}_summary.csv")
    print(f"Wrote {args.out_prefix}_pairs.csv.gz")
    print(f"Wrote {args.out_prefix}_marginal.pdf")
    print(f"Wrote {args.out_prefix}_metadata.json")
    print(f"Wrote {args.out_prefix}_data.h5")


if __name__ == "__main__":
    main()

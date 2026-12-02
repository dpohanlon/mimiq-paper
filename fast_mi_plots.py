import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import rcParams

rcParams["axes.facecolor"] = "FFFFFF"
rcParams["savefig.facecolor"] = "FFFFFF"
rcParams["xtick.direction"] = "in"
rcParams["ytick.direction"] = "in"

rcParams.update({"figure.autolayout": True})

rcParams["figure.figsize"] = (9, 9)

import os

os.environ["OMP_NUM_THREADS"] = "8"
os.environ["OMP_DYNAMIC"] = "FALSE"
os.environ["OMP_PROC_BIND"] = "TRUE"
os.environ["OMP_PLACES"] = "cores"

import colorsys

import h5py
import matplotlib.colors as mcolors
import numpy as np
import seaborn as sns
from mimiq import (
    mi_negative_binomial,
    mi_negative_binomial_sparse,
    mi_negative_binomial_zi,
    mi_normal,
    mi_normal_sparse,
)
from matplotlib.patches import Patch
from scipy import sparse
from scipy.stats import nbinom, norm
from sklearn.feature_selection import mutual_info_regression
from tqdm import tqdm

from discrete_mi import discrete_mi_matrix, nb_categories, truncated_normal_categories

np.random.seed(42)

# Benchmark designs. The reference MI is the exact MI of the discretised data each estimator
# receives, computed from the generating Gaussian copula (discrete_mi.py), not the continuous
# formula -0.5 (1 - alpha)^2 log(1 - rho^2).
NB_SHAPE, NB_PROB = 1.0, 0.1
NORMAL_MEAN, NORMAL_SD = 200.0, 10.0


def _fastgenemi(name):
    """FastGeneMI is only needed for the method comparison; import it on demand."""
    import fastGeneMI

    return getattr(fastGeneMI, name)


def continuous_gaussian_mi(corr):
    mi = -0.5 * np.log(1 - corr**2)
    np.fill_diagonal(mi, 0.0)
    return mi


def save_dataset_hdf5(filename, **datasets):
    with h5py.File(filename, "w") as f:
        for key, data in datasets.items():
            f.create_dataset(key, data=data)


def nb_mean(true_r, true_p):
    return true_r * (1 - true_p) / true_p


def nb_var(true_r, true_p):
    return nb_mean(true_r, true_p) / true_p


def plot_joint_and_marginals(samples, r1, p1, r2, p2):
    """
    Plots the joint distribution and marginal distributions of two variables.

    Parameters:
    - samples: (n_samples, 2) numpy array of samples.
    - r1, p1: parameters for the first Negative Binomial distribution.
    - r2, p2: parameters for the second Negative Binomial distribution.
    """
    x_samples = samples[:, 0]
    y_samples = samples[:, 1]

    plt.figure(figsize=(14, 10))

    plt.subplot(2, 2, 1)
    plt.hist2d(x_samples, y_samples, bins=50, cmap="Blues")
    plt.xlabel("Negative Binomial Variable X")
    plt.ylabel("Negative Binomial Variable Y")
    plt.title("Joint Distribution via Gaussian Copula")
    plt.colorbar(label="Count")

    plt.subplot(2, 2, 2)
    max_x = x_samples.max()
    bins_x = np.arange(0, max_x + 1.5) - 0.5
    plt.hist(
        x_samples,
        bins=bins_x,
        density=True,
        alpha=0.6,
        color="skyblue",
        label="Sampled X",
    )

    k_x = np.arange(0, max_x + 1)
    pmf_x = nbinom.pmf(k_x, r1, p1)
    plt.plot(k_x, pmf_x, "o-", color="red", label="Theoretical X PMF")

    plt.xlabel("Variable X")
    plt.ylabel("Probability")
    plt.title("Marginal Distribution of X")
    plt.legend()

    plt.subplot(2, 2, 3)
    max_y = y_samples.max()
    bins_y = np.arange(0, max_y + 1.5) - 0.5
    plt.hist(
        y_samples,
        bins=bins_y,
        density=True,
        alpha=0.6,
        color="lightgreen",
        label="Sampled Y",
    )

    k_y = np.arange(0, max_y + 1)
    pmf_y = nbinom.pmf(k_y, r2, p2)
    plt.plot(k_y, pmf_y, "o-", color="darkorange", label="Theoretical Y PMF")

    plt.xlabel("Variable Y")
    plt.ylabel("Probability")
    plt.title("Marginal Distribution of Y")
    plt.legend()

    plt.tight_layout()
    plt.savefig("nb_joint_marginals.png")
    plt.clf()


def gaussian_copula_negative_binomials(
    n_samples, r_list, p_list, corr_matrix=None, random_state=None, alpha=0.0
):
    """
    Generates samples from a joint distribution of N negative binomial variables using a Gaussian copula.
    Optionally generates zero inflated negative binomials if alpha > 0.

    Parameters:
    - n_samples: Number of samples to generate.
    - r_list: List or array of r parameters for each negative binomial distribution.
    - p_list: List or array of p parameters for each negative binomial distribution.
    - corr_matrix: (Optional) N x N correlation matrix. If None, a random correlation matrix is generated.
    - random_state: Seed for reproducibility.
    - alpha: (Optional) Fraction of zeros for zero inflation (in [0,1]). Default is 0.0 (no zero inflation).

    Returns:
    - samples: An (n_samples, N) array of samples.
    - corr_matrix: The correlation matrix used to generate the samples.
    """

    n_factors = 10

    n_vars = len(r_list)
    if corr_matrix is None:
        A = np.random.randn(n_vars, n_factors)
        cov = np.dot(A, A.T)
        d = np.sqrt(np.diag(cov))
        corr_matrix = cov / np.outer(d, d)
        np.fill_diagonal(corr_matrix, 1.0)

    mean = np.zeros(n_vars)
    z = np.random.multivariate_normal(mean, corr_matrix, size=n_samples)

    u = norm.cdf(z)

    samples = np.zeros_like(u)
    for i in range(n_vars):
        if alpha > 0:
            samples[:, i] = np.where(
                u[:, i] < alpha,
                0,
                nbinom.ppf((u[:, i] - alpha) / (1 - alpha), r_list[i], p_list[i]),
            )
        else:
            samples[:, i] = nbinom.ppf(u[:, i], r_list[i], p_list[i])


    plot_joint_and_marginals(samples, r_list[0], p_list[0], r_list[1], p_list[1])

    return samples, corr_matrix


def generate_nb(n_genes=250, n_samples=10000, alpha=0.0):

    r_list = np.ones(n_genes) * 1.0
    p_list = np.ones(n_genes) * 0.1

    return (
        gaussian_copula_negative_binomials(n_samples, r_list, p_list, alpha=alpha),
        r_list,
        p_list,
    )


def estimate_mi_nb(samples, means, r_list, alphas, min_bin_content=20):
    s_c = samples[:]
    samples = samples.astype(np.int32)

    samples_s = sparse.csc_matrix(s_c.astype(np.int32))
    samples_s.eliminate_zeros()

    mi_nb_s, _ = mi_negative_binomial_sparse(
        samples_s.astype(np.int32),
        means.astype(np.float64),
        np.array(r_list).astype(np.float64),
        min_bin_content,
    )

    mi_nb, _ = mi_negative_binomial(
        samples.astype(np.int32),
        means.astype(np.float64),
        np.array(r_list).astype(np.float64),
        min_bin_content,
    )

    print("Sparse difference", np.nanmean(mi_nb - mi_nb_s))

    if np.any(alphas > 1e-8):
        print("ZI")
        mi_nb, _ = mi_negative_binomial_zi(
            samples.astype(np.int32),
            means.astype(np.float64),
            np.array(r_list).astype(np.float64),
            np.array(alphas).astype(np.float64),
            min_bin_content,
        )
    else:
        mi_nb, _ = mi_negative_binomial(
            samples.astype(np.int32),
            means.astype(np.float64),
            np.array(r_list).astype(np.float64),
            min_bin_content,
        )

    for i in range(len(mi_nb)):
        for j in range(i):
            mi_nb[i, j] = mi_nb[j, i]

    for i in range(len(mi_nb)):
        mi_nb[i, i] = 0

    return mi_nb


def get_mi_estimate_nb(n_genes=250, n_samples=10000, min_bin_content=20, alpha=0.0):

    r_list = np.ones(n_genes) * NB_SHAPE
    p_list = np.ones(n_genes) * NB_PROB

    alphas = np.full(r_list.shape, alpha)

    samples, corr_matrix = gaussian_copula_negative_binomials(
        n_samples, r_list, p_list, alpha=alpha
    )

    means = nb_mean(r_list, p_list)
    variances = nb_var(r_list, p_list)

    mi_nb = estimate_mi_nb(
        samples, means, r_list, alphas, min_bin_content=min_bin_content
    )
    # Every gene shares the same marginal, so one category set serves all pairs.
    mi_exact = discrete_mi_matrix(corr_matrix, nb_categories(r_list[0], p_list[0], alpha))

    return mi_nb, mi_exact, corr_matrix, samples


def get_mi_estimate_normal(
    n_genes=250, n_samples=10000, std_dev=10, min_bin_content=20
):
    n_factors = 10
    B = np.random.randn(n_genes, n_factors)

    cov = np.dot(B, B.T)

    d = np.sqrt(np.diag(cov))
    corr_matrix = cov / np.outer(d, d)
    np.fill_diagonal(corr_matrix, 1.0)


    mean = np.zeros(n_genes)
    sigmas = np.ones(n_genes) * NORMAL_SD
    cov = corr_matrix * np.outer(sigmas, sigmas)
    samples_n = np.random.multivariate_normal(mean, cov, size=n_samples)

    samples_n += NORMAL_MEAN

    # Fit the marginals to the integer-truncated values MIMIQ receives. MIMIQ's normal CDF is
    # Phi((k + 0.5 - mean) / sd), so the mean of floor(X) (about mean - 0.5) reproduces the CDF
    # of the truncated variable; the continuous mean would misplace every cut point by half a unit.
    means = np.mean(samples_n.astype(np.int32), axis=0)
    variances = np.var(samples_n.astype(np.int32), axis=0)

    sns.histplot(samples_n[:, 0])
    plt.savefig("normal.pdf")
    plt.clf()

    samples_n_s = sparse.csr_matrix(samples_n)

    # mi, _ = mi_normal_sparse(samples_n_s, means, np.sqrt(variances), min_pop = min_bin_content)

    mi, _ = mi_normal(
        samples_n.astype(np.int32), means, np.sqrt(variances), min_pop=min_bin_content
    )

    for i in range(n_genes):
        for j in range(i):
            mi[i, j] = mi[j, i]

    for i in range(n_genes):
        mi[i, i] = 0

    # Exact MI of int(X), the data MIMIQ and FastGeneMI receive. The continuous formula
    # remains exact for estimators given the untruncated samples (scikit-learn).
    mi_exact = discrete_mi_matrix(corr_matrix, truncated_normal_categories(NORMAL_MEAN, NORMAL_SD))

    return mi, mi_exact, corr_matrix, samples_n


def compute_mi_regression(matrix):
    """
    Computes a pairwise mutual information (MI) matrix for a given nCells x nGenes matrix
    using scikit-learn's mutual_info_regression.

    The function calculates MI in both directions for each gene pair and takes the average
    to provide a symmetric estimate.

    Parameters:
      - matrix: np.ndarray of shape (nCells, nGenes) with continuous data.

    Returns:
      - mi_matrix: np.ndarray of shape (nGenes, nGenes) containing the pairwise MI estimates.
    """
    n_cells, n_genes = matrix.shape
    mi_matrix = np.zeros((n_genes, n_genes))

    for i in tqdm(range(n_genes)):
        for j in range(i + 1, n_genes):
            # Compute MI treating gene i as predictor and gene j as target.
            mi_ij = mutual_info_regression(
                matrix[:, i].reshape(-1, 1), matrix[:, j], n_jobs=1
            )[0]
            # Compute MI treating gene j as predictor and gene i as target.
            mi_ji = mutual_info_regression(
                matrix[:, j].reshape(-1, 1), matrix[:, i], n_jobs=1
            )[0]
            # Average the two to get a symmetric measure.
            mi_val = 0.5 * (mi_ij + mi_ji)
            mi_matrix[i, j] = mi_val
            mi_matrix[j, i] = mi_val

    return mi_matrix


def _median_est_minus_analytical(mi_est, mi_ana, upper_template):
    mask = upper_template & (mi_ana > 0)
    return np.median((mi_est - mi_ana)[mask])


def _median_err_est_minus_analytical(mi_est, mi_ana, upper_template):
    mask = upper_template & (mi_ana > 0)
    x = (mi_est - mi_ana)[mask]
    n = x.size
    return 1.2533 * np.std(x, ddof=1) / np.sqrt(n)  # MAGICK


def _hex_to_rgb01(h):
    return np.array([int(h[i : i + 2], 16) for i in (1, 3, 5)], dtype=float) / 255.0


def _adjust_lightness(rgb01, delta_l):
    r, g, b = rgb01
    h, l, s = colorsys.rgb_to_hls(r, g, b)
    l = float(np.clip(l + delta_l, 0.0, 1.0))
    return np.array(colorsys.hls_to_rgb(h, l, s))


def _to_grayscale(rgb01):
    r, g, b = rgb01
    y = 0.2126 * r + 0.7152 * g + 0.0722 * b
    return np.array([y, y, y])


def plot_versus_size(zi=0.2, diagnostics=False):

    min_bin_content = 25
    n_samples = 10000
    n_genes = 50

    print("getting NB estimate")
    mi_nb, mi_analytical, nb_corr, samples_nb = get_mi_estimate_nb(
        min_bin_content=min_bin_content, n_genes=n_genes, n_samples=n_samples, alpha=zi
    )

    save_dataset_hdf5(
        "test_dataset_nb.h5",
        mi_nb=mi_nb,
        mi_analytical=mi_analytical,
        nb_corr=nb_corr,
        samples_nb=samples_nb,
    )

    sns.scatterplot(x=mi_nb.flatten(), y=mi_analytical.flatten(), alpha=0.5)
    plt.savefig("mi_nb_vs_mi_analytical.png")
    plt.clf()

    print("getting normal estimate")
    mi, mi_analytical_normal, normal_corr, samples = get_mi_estimate_normal(
        min_bin_content=min_bin_content, n_genes=n_genes, n_samples=n_samples
    )

    save_dataset_hdf5(
        "test_dataset_normal.h5",
        mi=mi,
        mi_analytical_normal=mi_analytical_normal,
        normal_corr=normal_corr,
        samples_normal=samples,
    )

    sns.scatterplot(x=mi.flatten(), y=mi_analytical_normal.flatten(), alpha=0.5)
    plt.savefig("mi_normal_vs_mi_normal_analytical.png")
    plt.clf()

    fig, ax = plt.subplots()

    sns.kdeplot(
        x=mi.flatten(),
        y=mi_analytical_normal.flatten(),
        fill=False,
        levels=3,
        color="#19647E",
        label="Normal marginals",
        linewidths=2,
    )
    sns.kdeplot(
        x=mi_nb.flatten(),
        y=mi_analytical.flatten(),
        fill=False,
        levels=3,
        color="#EE964B",
        label="NB marginals",
        linewidths=3,
    )

    plt.plot([mi.min(), mi.max()], [mi.min(), mi.max()], color="grey", linestyle="--")

    plt.xlim(0, 0.5)
    plt.ylim(0, 0.5)

    ax.tick_params(axis="both", which="major", labelsize=21)

    plt.xlabel("Estimated MI", fontsize=24)
    plt.ylabel("Exact MI", fontsize=24)

    plt.plot([-1, -1], [-1, -1], color="#19647E", label="Normal")
    plt.plot([-1, -1], [-1, -1], color="#EE964B", label="NB")
    plt.plot([-1, -1], [-1, -1], color="black", linestyle="--", label="NB scikit-learn")

    plt.legend(fontsize=21, loc="lower right")

    plt.savefig("mi_kde_comparison.png", dpi=300, bbox_inches="tight")
    plt.savefig("mi_kde_comparison.pdf", dpi=300, bbox_inches="tight")
    plt.clf()

    cell_counts = np.unique(
        np.round(np.logspace(np.log10(100), np.log10(200000), num=10)).astype(int)
    )

    ratio_normal_median = []
    ratio_normal_std = []
    ratio_nb_median = []
    ratio_nb_std = []
    size_rows = []

    upper_template = np.triu(np.ones((n_genes, n_genes), dtype=bool), 1)

    for n_cells in tqdm(cell_counts):
        min_bin_content = min(int(np.sqrt(n_cells)), 20)

        print(f"estimating MI for n_cells = {n_cells}")
        mi_nb_c, mi_analytical_nb_c, _, _ = get_mi_estimate_nb(
            min_bin_content=min_bin_content,
            n_genes=n_genes,
            n_samples=n_cells,
            alpha=zi,
        )
        mi_norm_c, mi_analytical_norm_c, _, _ = get_mi_estimate_normal(
            min_bin_content=min_bin_content,
            n_genes=n_genes,
            n_samples=n_cells,
        )

        upper = upper_template

        mask_nb = (mi_analytical_nb_c > 0) & upper
        ratios_nb = (
            mi_nb_c[mask_nb] - mi_analytical_nb_c[mask_nb]
        )

        mask_norm = (mi_analytical_norm_c > 0) & upper
        ratios_norm = (
            mi_norm_c[mask_norm] - mi_analytical_norm_c[mask_norm]
        )

        print(np.std(ratios_nb))

        ratio_nb_median.append(np.median(ratios_nb))
        ratio_nb_std.append(np.std(ratios_nb))
        ratio_normal_median.append(np.median(ratios_norm))
        ratio_normal_std.append(np.std(ratios_norm))
        size_rows.append((n_cells, ratio_normal_median[-1], ratio_normal_std[-1],
                          ratio_nb_median[-1], ratio_nb_std[-1]))

    fig, ax = plt.subplots()

    ax.errorbar(
        cell_counts,
        ratio_normal_median,
        yerr=ratio_normal_std,
        fmt="-o",
        label="Normal marginals",
        linewidth=3,
        markersize=10,
        color="#1EA896",
        capsize=10,
        elinewidth=3,
        markeredgewidth=3,
        markeredgecolor="black",
    )
    ax.errorbar(
        cell_counts + 0.20 * cell_counts,
        ratio_nb_median,
        yerr=ratio_nb_std,
        fmt="-o",
        label=f"NB marginals (+ {zi:.0%} ZI)" if zi > 0 else "NB marginals",
        linewidth=3,
        markersize=10,
        color="#FF715B",
        capsize=10,
        elinewidth=3,
        markeredgewidth=3,
        markeredgecolor="black",
    )

    ax.set_xscale("log")
    ax.tick_params(axis="both", which="major", labelsize=21)

    plt.xlabel("Number of observations", fontsize=24)
    plt.ylabel("Median (estimated - exact) MI", fontsize=24)
    # plt.ylim(-0.05, 0.075)
    plt.axhline(0.0, linestyle="--", color="gray", linewidth=3)
    plt.legend(fontsize=21, loc="best", frameon=False)

    plt.savefig("mi_normal_difference.png", dpi=300, bbox_inches="tight")
    plt.savefig("mi_normal_difference.pdf", dpi=300, bbox_inches="tight")
    plt.clf()
    np.savetxt("mi_normal_difference.csv", np.array(size_rows), delimiter=",", comments="",
               header="n_cells,normal_median,normal_sd,nb_median,nb_sd")

    if not diagnostics:
        return
    mim_ML_cpp = _fastgenemi("mim_ML_cpp")

    samples_int = np.round(samples.copy(), 0).astype(np.int64)
    print(samples_int.shape)

    mi_ml_f = mim_ML_cpp(samples.copy(), n_cores=8)

    plt.plot(
        mi_analytical_normal.flatten(),
        mi_analytical_normal.flatten() - mi_ml_f.flatten(),
        ".",
    )
    plt.savefig("ml_difference.png", dpi=300, bbox_inches="tight")
    plt.clf()

    plt.plot(mi_analytical_normal.flatten(), mi_ml_f.flatten(), ".")
    plt.savefig("mi_f.png", dpi=300, bbox_inches="tight")
    plt.clf()

    mi_ml_nb = mim_ML_cpp(samples_nb, n_cores=8)

    plt.plot(mi_analytical.flatten(), mi_analytical.flatten() - mi_ml_nb.flatten(), ".")
    plt.savefig("ml_nb_difference.png", dpi=300, bbox_inches="tight")
    plt.clf()

    plt.plot(mi_analytical.flatten(), mi_ml_nb.flatten(), ".")
    plt.savefig("mi_nb.png", dpi=300, bbox_inches="tight")
    plt.clf()

    mi_sklearn = compute_mi_regression(samples.copy())

    fig, ax = plt.subplots()
    sns.scatterplot(x=mi_sklearn.flatten(), y=mi_analytical_normal.flatten(), alpha=0.5)

    ax.tick_params(axis="both", which="major", labelsize=21)

    plt.xlabel("Estimated MI", fontsize=24)
    plt.ylabel("Exact MI", fontsize=24)
    plt.savefig("mi_normal_sklearn_vs_mi_normal_analytical.png")
    plt.clf()

    mi_sklearn_nb = compute_mi_regression(samples_nb.copy())

    fig, ax = plt.subplots()
    sns.scatterplot(x=mi_sklearn_nb.flatten(), y=mi_analytical.flatten(), alpha=0.5)

    ax.tick_params(axis="both", which="major", labelsize=21)

    plt.xlabel("Estimated MI", fontsize=24)
    plt.ylabel("Exact MI", fontsize=24)
    plt.savefig("mi_nb_sklearn_vs_mi_nb_analytical.png")
    plt.clf()


def plot_bars(allow_missing_fastgenemi=False):

    n_samples = 10000
    min_bin_content = 50
    n_genes = 25
    zi = 0.2
    n_cores = int(os.environ["OMP_NUM_THREADS"])

    upper_template = np.triu(np.ones((n_genes, n_genes), dtype=bool), 1)

    print("FAST MI")

    mi_fast_normal, mi_ana_normal, corr_normal, samples_normal = get_mi_estimate_normal(
        min_bin_content=min_bin_content, n_genes=n_genes, n_samples=n_samples
    )

    mi_fast_nb, mi_ana_nb, _, samples_nb = get_mi_estimate_nb(
        min_bin_content=min_bin_content, n_genes=n_genes, n_samples=n_samples, alpha=0.0
    )

    mi_fast_nbzi, mi_ana_nbzi, _, samples_nbzi = get_mi_estimate_nb(
        min_bin_content=min_bin_content, n_genes=n_genes, n_samples=n_samples, alpha=zi
    )
    # scikit-learn receives the untruncated Normal samples, whose exact MI is continuous.
    mi_ana_normal_continuous = continuous_gaussian_mi(corr_normal)

    try:
        mim_MM_cpp = _fastgenemi("mim_MM_cpp")
    except ImportError:
        if not allow_missing_fastgenemi:
            raise
        print("FastGeneMI unavailable: its bars are left empty (check run only).")
        mim_MM_cpp = lambda samples, n_cores: np.full((samples.shape[1],) * 2, np.nan)

    mi_fgm_normal = mim_MM_cpp(samples_normal.astype(int), n_cores=n_cores)
    mi_fgm_nb = mim_MM_cpp(samples_nb.astype(int), n_cores=n_cores)
    mi_fgm_nbzi = mim_MM_cpp(samples_nbzi.astype(int), n_cores=n_cores)

    print("SKL")

    mi_sklearn_normal = compute_mi_regression(samples_normal)
    mi_sklearn_nb = compute_mi_regression(samples_nb)
    mi_sklearn_nbzi = compute_mi_regression(samples_nbzi)

    median_differences = np.array(
        [
            [
                _median_est_minus_analytical(
                    mi_fast_normal, mi_ana_normal, upper_template
                ),
                _median_est_minus_analytical(mi_fast_nb, mi_ana_nb, upper_template),
                _median_est_minus_analytical(mi_fast_nbzi, mi_ana_nbzi, upper_template),
            ],
            [
                _median_est_minus_analytical(
                    mi_sklearn_normal, mi_ana_normal_continuous, upper_template
                ),
                _median_est_minus_analytical(mi_sklearn_nb, mi_ana_nb, upper_template),
                _median_est_minus_analytical(
                    mi_sklearn_nbzi, mi_ana_nbzi, upper_template
                ),
            ],
            [
                _median_est_minus_analytical(
                    mi_fgm_normal, mi_ana_normal, upper_template
                ),
                _median_est_minus_analytical(mi_fgm_nb, mi_ana_nb, upper_template),
                _median_est_minus_analytical(mi_fgm_nbzi, mi_ana_nbzi, upper_template),
            ],
        ],
        dtype=float,
    )

    median_errors = np.array(
        [
            [
                _median_err_est_minus_analytical(
                    mi_fast_normal, mi_ana_normal, upper_template
                ),
                _median_err_est_minus_analytical(mi_fast_nb, mi_ana_nb, upper_template),
                _median_err_est_minus_analytical(
                    mi_fast_nbzi, mi_ana_nbzi, upper_template
                ),
            ],
            [
                _median_err_est_minus_analytical(
                    mi_sklearn_normal, mi_ana_normal_continuous, upper_template
                ),
                _median_err_est_minus_analytical(
                    mi_sklearn_nb, mi_ana_nb, upper_template
                ),
                _median_err_est_minus_analytical(
                    mi_sklearn_nbzi, mi_ana_nbzi, upper_template
                ),
            ],
            [
                _median_err_est_minus_analytical(
                    mi_fgm_normal, mi_ana_normal, upper_template
                ),
                _median_err_est_minus_analytical(mi_fgm_nb, mi_ana_nb, upper_template),
                _median_err_est_minus_analytical(
                    mi_fgm_nbzi, mi_ana_nbzi, upper_template
                ),
            ],
        ],
        dtype=float,
    )

    methods = ["MIMIQ", "scikit-learn (kNN)", "FastGeneMI"]
    distributions = ["Normal marginals", "NB marginals", "NB marginals (+ 20% ZI)"]
    with open("mi_method_comparison.csv", "w") as handle:
        handle.write("method,marginals,median_difference,median_error\n")
        for j, method in enumerate(methods):
            for i, distribution in enumerate(distributions):
                handle.write(f"{method},{distribution},{median_differences[j, i]},{median_errors[j, i]}\n")

    base_colors_hex = [
        "#FF715B",
        "#1D3557",
        "#1EA896",
    ]
    base_colors = np.vstack([_hex_to_rgb01(h) for h in base_colors_hex])

    lightness_deltas = np.array(
        [+0.12, 0.00, -0.12]
    )

    gray_levels = np.clip(
        0.6 + 2.0 * lightness_deltas, 0.2, 0.9
    )

    fig, ax = plt.subplots(figsize=(9, 9))

    bar_width = 0.25
    cluster_gap = 0.45
    x = np.arange(len(methods)) * (3 * bar_width + cluster_gap)

    for j in range(len(methods)):
        for i in range(len(distributions)):
            c = _adjust_lightness(base_colors[j], lightness_deltas[i])

            gray_levels_rev = gray_levels[::-1]

            err_color = (gray_levels_rev[i], gray_levels_rev[i], gray_levels_rev[i])

            ax.bar(
                x[j] + (i - 1) * bar_width,
                median_differences[j, i],
                width=bar_width,
                color=c,
                edgecolor="black",
                linewidth=1.5,
                yerr=median_errors[j, i],
                capsize=5,
                error_kw={
                    "ecolor": err_color,
                    "elinewidth": 2,
                    "capthick": 2,
                },
            )

    handles = [
        Patch(
            facecolor=(gray_levels[i], gray_levels[i], gray_levels[i]),
            edgecolor="black",
            label=distributions[i],
        )
        for i in range(len(distributions))
    ]

    ax.set_xticks(x)
    ax.set_xticklabels(methods, fontsize=21)
    ax.tick_params(axis="y", labelsize=21)
    ax.set_ylabel("Median (estimated - exact) MI", fontsize=24)
    ax.set_xlabel("MI Estimation Method", fontsize=24)
    ax.legend(loc="upper left", handles=handles, fontsize=21, frameon=False)
    ax.axhline(0.0, color="gray", linestyle="--", linewidth=2)

    # Published limits, widened only if a bar would otherwise be clipped.
    lower = min(-0.01, np.nanmin(median_differences - median_errors) - 0.005)
    plt.ylim(lower, max(0.09, np.nanmax(median_differences + median_errors) + 0.005))

    plt.tight_layout()
    plt.savefig("mi_method_comparison.png", dpi=300, bbox_inches="tight")
    plt.savefig("mi_method_comparison.pdf", dpi=300, bbox_inches="tight")
    plt.clf()

    base_colors_hex = [
        "#FF715B",
        "#1D3557",
        "#1EA896",
    ]
    base_colors = np.vstack([_hex_to_rgb01(h) for h in base_colors_hex])

    lightness_deltas = np.array(
        [+0.12, 0.00, -0.12]
    )

    fig, ax = plt.subplots(figsize=(9, 9))

    bar_width = 0.25
    cluster_gap = 0.45
    x = np.arange(len(methods)) * (3 * bar_width + cluster_gap)

    for j in range(len(methods)):
        for i in range(len(distributions)):
            c = _adjust_lightness(base_colors[j], lightness_deltas[i])
            ax.bar(
                x[j] + (i - 1) * bar_width,
                median_differences[j, i],
                width=bar_width,
                color=c,
                edgecolor="black",
                linewidth=1.5,
            )

    gray_levels = np.clip(
        0.6 + 2.0 * lightness_deltas, 0.2, 0.9
    )
    handles = [
        Patch(
            facecolor=(gray_levels[i], gray_levels[i], gray_levels[i]),
            edgecolor="black",
            label=distributions[i],
        )
        for i in range(len(distributions))
    ]

    ax.set_xticks(x)
    ax.set_xticklabels(methods, fontsize=21)
    ax.tick_params(axis="y", labelsize=21)
    ax.set_ylabel("Median (estimated - exact) MI", fontsize=24)
    ax.set_xlabel("MI Estimation Method", fontsize=24)
    ax.legend(loc="center left", handles=handles, fontsize=21, frameon=False)
    ax.axhline(0.0, color="gray", linestyle="--", linewidth=2)

    plt.tight_layout()
    plt.savefig("mi_method_comparison_no_errors.png", dpi=300, bbox_inches="tight")
    plt.savefig("mi_method_comparison_no_errors.pdf", dpi=300, bbox_inches="tight")
    plt.clf()


def plot_reference_comparison():
    """Supplementary figure: exact discrete MI against the continuous approximation.

    Written as two square panels in the Fig. 3 style; panel letters are added in LaTeX.
    """
    from matplotlib.lines import Line2D

    rhos = np.linspace(0.02, 0.95, 48)
    cases = [
        ("Normal marginals", truncated_normal_categories(NORMAL_MEAN, NORMAL_SD), 0.0, "#1EA896"),
        ("NB marginals", nb_categories(NB_SHAPE, NB_PROB), 0.0, "#1D3557"),
        ("NB marginals (+ 20% ZI)", nb_categories(NB_SHAPE, NB_PROB, 0.2), 0.2, "#FF715B"),
    ]
    rows, curves = [], []
    for label, categories, zi, color in cases:
        exact = np.array([discrete_mi_matrix(np.array([[1.0, r], [r, 1.0]]), categories)[0, 1] for r in rhos])
        approx = -0.5 * (1.0 - zi) ** 2 * np.log(1.0 - rhos**2)
        rows += [(label, r, e, a) for r, e, a in zip(rhos, exact, approx)]
        curves.append((label, color, exact, approx))

    fig, ax = plt.subplots()
    for label, color, exact, approx in curves:
        ax.plot(rhos, exact, color=color, linewidth=3)
        ax.plot(rhos, approx, color=color, linewidth=3, linestyle=":")
    handles = [Line2D([], [], color=color, linewidth=3, label=label) for label, color, _, _ in curves]
    handles += [Line2D([], [], color="black", linewidth=3, label="Exact discrete MI"),
                Line2D([], [], color="black", linewidth=3, linestyle=":", label="Continuous approximation")]
    ax.legend(handles=handles, fontsize=18, frameon=False, loc="upper left")
    ax.tick_params(axis="both", which="major", labelsize=21)
    plt.xlabel(r"Latent correlation $\rho$", fontsize=24)
    plt.ylabel("MI (nats)", fontsize=24)
    plt.savefig("mi_exact_vs_continuous.png", dpi=300, bbox_inches="tight")
    plt.savefig("mi_exact_vs_continuous.pdf", dpi=300, bbox_inches="tight")
    plt.clf()

    fig, ax = plt.subplots()
    for label, color, exact, approx in curves:
        ax.plot(rhos, approx - exact, color=color, linewidth=3, label=label)
    ax.axhline(0.0, linestyle="--", color="gray", linewidth=3)
    ax.tick_params(axis="both", which="major", labelsize=21)
    ax.legend(fontsize=21, frameon=False, loc="lower left")
    plt.xlabel(r"Latent correlation $\rho$", fontsize=24)
    plt.ylabel("Approximate - exact MI (nats)", fontsize=24)
    plt.savefig("mi_exact_vs_continuous_difference.png", dpi=300, bbox_inches="tight")
    plt.savefig("mi_exact_vs_continuous_difference.pdf", dpi=300, bbox_inches="tight")
    plt.clf()

    with open("mi_exact_vs_continuous.csv", "w") as handle:
        handle.write("marginals,rho,exact_mi,continuous_formula_mi\n")
        handle.writelines(f"{label},{r},{e},{a}\n" for label, r, e, a in rows)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Figure 3 MI benchmarks against the exact discrete MI.")
    parser.add_argument("--panels", nargs="+", choices=("size", "bars", "reference"),
                        default=["size", "bars", "reference"])
    parser.add_argument("--size-zi", type=float, default=0.2,
                        help="zero inflation for the NB series in Fig. 3B (the legend says 20%%)")
    parser.add_argument("--allow-missing-fastgenemi", action="store_true",
                        help="check run only: leave the FastGeneMI bars empty if it is not installed")
    parser.add_argument("--diagnostics", action="store_true",
                        help="also write the FastGeneMI/scikit-learn scatter diagnostics after Fig. 3B")
    args = parser.parse_args()
    if "size" in args.panels:
        plot_versus_size(zi=args.size_zi, diagnostics=args.diagnostics)
    if "bars" in args.panels:
        plot_bars(allow_missing_fastgenemi=args.allow_missing_fastgenemi)
    if "reference" in args.panels:
        plot_reference_comparison()

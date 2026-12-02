import numpy as np
from scipy.linalg.blas import dgemm
from scipy.special import ndtr, ndtri, rel_entr
from scipy.stats import nbinom


def _nb_categories(shape, prob, zero_probability, tail_probability):
    top = int(nbinom.isf(tail_probability, shape, prob))
    counts = np.arange(top + 1)
    nb_weight = 1.0 - zero_probability
    upper = nb_weight * nbinom.sf(counts, shape, prob)
    lower = zero_probability + nb_weight * nbinom.cdf(counts, shape, prob)
    boundaries = np.where(lower < 0.5, ndtri(lower), -ndtri(upper))
    masses = np.append(nb_weight * nbinom.pmf(counts, shape, prob), upper[-1])
    masses[0] += zero_probability
    return masses, boundaries


def _integrated_hermite(boundaries, terms):
    coefficients = np.empty((boundaries.size + 1, terms))
    previous = np.zeros_like(boundaries)
    current = np.exp(-0.5 * boundaries**2) / np.sqrt(2.0 * np.pi)
    for degree in range(1, terms + 1):
        # The interval integral of the normal density times H_n / sqrt(n!)
        # is minus the boundary difference of the degree-(n-1) term / sqrt(n).
        coefficients[:, degree - 1] = -np.diff(current, prepend=0.0, append=0.0) / np.sqrt(degree)
        previous, current = current, (
            boundaries * current - np.sqrt(degree - 1) * previous
        ) / np.sqrt(degree)
    return coefficients


def nb_categories(shape, prob, zero_probability=0.0, tail_probability=1e-12):
    """Category masses and latent-normal cut points for a (ZI)NB margin of a Gaussian copula.

    Zero inflation follows the generator used in the benchmarks: latent u < zero_probability
    maps to 0, otherwise the NB quantile of (u - zero_probability) / (1 - zero_probability).
    """
    return _nb_categories(shape, prob, zero_probability, tail_probability)


def truncated_normal_categories(mean, sd, tail_sd=10.0):
    """Categories of int(X) for X ~ N(mean, sd^2) with X > 0, i.e. floor(X).

    Cut points are the standardized integer boundaries; the outer categories absorb the tails.
    """
    low = int(np.floor(mean - tail_sd * sd))
    high = int(np.ceil(mean + tail_sd * sd))
    if low < 0:
        raise ValueError("int() truncation equals floor only for positive values")
    boundaries = (np.arange(low + 1, high + 1) - mean) / sd
    # Lower-tail CDF below the median and upper-tail survival above it, so no mass rounds to 0.
    lower = np.r_[0.0, ndtr(boundaries)]
    upper = np.r_[ndtr(-boundaries), 0.0]
    masses = np.where(np.r_[boundaries, np.inf] <= 0.0, np.diff(np.r_[lower, 1.0]), -np.diff(np.r_[1.0, upper]))
    return masses, boundaries


def categories_mi(categories_x, categories_y, rho):
    """Exact MI of a bivariate-normal copula observed through the given category cut points."""
    masses_x, boundaries_x = categories_x
    masses_y, boundaries_y = categories_y
    if rho == 0.0 or masses_x.size < 2 or masses_y.size < 2:
        return 0.0
    return _categories_mi(masses_x, boundaries_x, masses_y, boundaries_y, rho)


def latent_variance_fraction(categories):
    """kappa = Var(E[Z | X]) for X observed through the cut points of a latent standard normal Z.

    E[Z | X = i] = (phi(a_{i-1}) - phi(a_i)) / P(X = i), so kappa = sum_i (phi(a_{i-1}) - phi(a_i))^2 / P(X = i).
    kappa = 1 for a continuous variable and decreases as discretisation discards latent information.
    """
    masses, boundaries = categories
    density = np.r_[0.0, np.exp(-0.5 * boundaries**2) / np.sqrt(2.0 * np.pi), 0.0]
    return float(np.sum(np.diff(density) ** 2 / masses))


def attenuated_mi(categories_x, categories_y, rho):
    """Closed-form approximation -1/2 log(1 - kappa_x kappa_y rho^2), exact to leading order in rho."""
    kappa = latent_variance_fraction(categories_x) * latent_variance_fraction(categories_y)
    return -0.5 * np.log1p(-kappa * np.asarray(rho) ** 2)


def discrete_mi_matrix(corr, categories):
    """Exact pairwise MI for a latent correlation matrix and per-variable categories.

    `categories` is one (masses, boundaries) pair shared by every variable, or a list of them.
    """
    n = corr.shape[0]
    per_variable = categories if isinstance(categories, list) else [categories] * n
    mi = np.zeros((n, n))
    for i in range(n):
        for j in range(i + 1, n):
            mi[i, j] = mi[j, i] = categories_mi(per_variable[i], per_variable[j], corr[i, j])
    return mi


def discrete_gaussian_copula_mi(
    shape_x, prob_x, shape_y, prob_y, rho, *, zero_probability=0.0,
    tail_probability=1e-12,
):
    if rho == 0.0 or prob_x == 1.0 or prob_y == 1.0 or zero_probability == 1.0:
        return 0.0

    masses_x, boundaries_x = _nb_categories(shape_x, prob_x, zero_probability, tail_probability)
    masses_y, boundaries_y = _nb_categories(shape_y, prob_y, zero_probability, tail_probability)
    return _categories_mi(masses_x, boundaries_x, masses_y, boundaries_y, rho)


def _categories_mi(masses_x, boundaries_x, masses_y, boundaries_y, rho):
    independent = np.outer(masses_x, masses_y)
    abs_rho = abs(rho)

    if abs_rho == 1.0:
        x = np.r_[0.0, np.cumsum(masses_x)[:-1], 1.0]
        y = np.r_[0.0, np.cumsum(masses_y)[:-1], 1.0]
        if rho < 0.0:
            y = 1.0 - y
        lower_y = np.minimum(y[:-1], y[1:])
        upper_y = np.maximum(y[:-1], y[1:])
        joint = np.minimum(x[1:, None], upper_y) - np.maximum(x[:-1, None], lower_y)
    else:
        # Mehler's expansion tail has L2 norm |rho|^(terms+1) / sqrt(1-rho^2)
        # under the independent latent normal measure.
        terms = max(1, int(np.ceil(np.log(1e-13 * np.sqrt(1.0 - rho**2)) / np.log(abs_rho))) - 1)
        degrees = np.arange(1, terms + 1)
        left = _integrated_hermite(boundaries_x, terms) * np.sqrt(abs_rho**degrees)
        right = _integrated_hermite(boundaries_y, terms) * (np.sign(rho)**degrees * np.sqrt(abs_rho**degrees))
        joint = independent + dgemm(1.0, left, right, trans_b=True)

    return max(0.0, float(np.sum(rel_entr(np.maximum(joint, 0.0), independent))))

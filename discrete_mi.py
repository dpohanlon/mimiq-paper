import numpy as np
from scipy.linalg.blas import dgemm
from scipy.special import ndtri, rel_entr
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


def discrete_gaussian_copula_mi(
    shape_x, prob_x, shape_y, prob_y, rho, *, zero_probability=0.0,
    tail_probability=1e-12,
):
    if rho == 0.0 or prob_x == 1.0 or prob_y == 1.0 or zero_probability == 1.0:
        return 0.0

    masses_x, boundaries_x = _nb_categories(shape_x, prob_x, zero_probability, tail_probability)
    masses_y, boundaries_y = _nb_categories(shape_y, prob_y, zero_probability, tail_probability)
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

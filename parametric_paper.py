"""Cross-fit Pearson test with fitted NB or ZINB marginals (Fisher-information correction).

Each gene's marginal is fitted by maximum likelihood on all N cells. For a gene pair the
native routine `mimiq.mi_crossfit_grouped_fisher` returns the cross-fit Pearson statistic,
its baseline degrees of freedom and G = sum_f w_f I_bin,f, the evaluation-weighted binned
Fisher information over both genes' parameters. With I_raw = blockdiag(J_x, J_y), the
ungrouped Fisher information per observation, the limiting null is

    Q -> chi2_{k - 2P} + sum_i (1 - mu_i) chi2_1,   mu_i = eig(I_raw^{-1} G) in [0, 1],

so tau = tr(I_raw^{-1} G) is the mean correction delta of the Fisher notes and
tau2 = tr((I_raw^{-1} G)^2) is the second moment. Both feed `pair_pvalues`.
"""
import numpy as np
from scipy import optimize, special, stats

import mimiq

from empirical_paper import pair_pvalues

MODELS = {"nb": 2, "zinb": 3}
R_MAX = 1e4          # dispersion cap for genes at the Poisson limit
TAIL = 1e-12         # support truncation for I_raw


def _histogram(x):
    values, weights = np.unique(np.asarray(x, dtype=np.int64), return_counts=True)
    return values, weights.astype(float)


def _nb_logpmf(k, mu, r):
    return (special.gammaln(k + r) - special.gammaln(r) - special.gammaln(k + 1)
            + r * np.log(r / (r + mu)) + k * np.log(mu / (r + mu)))


def _nb_scores(k, mu, r):
    s_mu = r * (k - mu) / (mu * (r + mu))
    s_r = special.digamma(k + r) - special.digamma(r) + np.log(r / (r + mu)) + 1.0 - (r + k) / (r + mu)
    return s_mu, s_r


def _pmf_and_scores(k, theta, model):
    """P(k) and the score columns d log P(k) / d theta, shape (len(k), P)."""
    k = np.asarray(k, dtype=float)
    mu, r = theta[0], theta[1]
    log_nb = _nb_logpmf(k, mu, r)
    s_mu, s_r = _nb_scores(k, mu, r)
    if model == "nb":
        return np.exp(log_nb), np.column_stack([s_mu, s_r])
    pi = theta[2]
    nb = np.exp(log_nb)
    pmf = (1.0 - pi) * nb
    zero = k == 0
    pmf[zero] += pi
    # d P / d theta divided by P; for k > 0 the NB scores carry over unchanged.
    share = np.where(zero, (1.0 - pi) * nb / pmf, 1.0)
    s_pi = np.where(zero, (1.0 - nb) / pmf, -1.0 / (1.0 - pi))
    return pmf, np.column_stack([share * s_mu, share * s_r, s_pi])


def fit_marginal(x, model):
    """Maximum-likelihood (mu, r[, pi]) for one gene. r is capped at R_MAX."""
    values, weights = _histogram(x)
    n = weights.sum()
    mean = (values * weights).sum() / n
    if mean <= 0:
        raise ValueError("cannot fit a marginal to an all-zero gene")

    def nb_r(mu, vals, wts):
        score = lambda log_r: (wts * _nb_scores(vals, mu, np.exp(log_r))[1]).sum()
        high = np.log(R_MAX)
        if score(high) > 0:          # likelihood still increasing at the cap: Poisson limit
            return R_MAX
        low = np.log(1e-4)
        while score(low) < 0 and low > -30:
            low -= 5
        return float(np.exp(optimize.brentq(score, low, high, xtol=1e-12)))

    r = nb_r(mean, values, weights)      # mu-hat = mean is exact for the NB
    if model == "nb":
        return np.array([mean, r])

    def negloglik(z):
        theta = np.array([np.exp(z[0]), np.exp(z[1]), special.expit(z[2])])
        pmf, scores = _pmf_and_scores(values, theta, "zinb")
        jac = np.array([theta[0], theta[1], theta[2] * (1 - theta[2])])
        return -(weights * np.log(pmf)).sum() / n, -(weights[:, None] * scores).sum(0) * jac / n

    zero_frac = weights[values == 0].sum() / n if values[0] == 0 else 0.0

    def start(mu, r_start):
        nb_zero = np.exp(_nb_logpmf(0, mu, r_start))
        pi0 = np.clip((zero_frac - nb_zero) / max(1 - nb_zero, 1e-12), 1e-3, 0.9)
        return np.array([np.log(mu), np.log(np.clip(r_start, 1e-3, R_MAX)), special.logit(pi0)])

    # Two starts: the plain NB fit, and moments of the nonzero counts, which avoids the
    # small-r optimum the NB start falls into when the excess zeros are well separated.
    starts = [start(mean, r)]
    positive = values > 0
    if positive.sum() >= 2:
        w = weights[positive]; v = values[positive]
        m_pos = (w * v).sum() / w.sum()
        v_pos = (w * (v - m_pos) ** 2).sum() / w.sum()
        starts.append(start(m_pos, m_pos**2 / max(v_pos - m_pos, 1e-3 * m_pos)))
    bounds = [(None, None), (np.log(1e-4), np.log(R_MAX)), (-20, 20)]
    results = [optimize.minimize(negloglik, s, jac=True, method="L-BFGS-B", bounds=bounds,
                                 options={"maxiter": 1000, "gtol": 1e-10, "ftol": 1e-15}) for s in starts]
    z = min(results, key=lambda result: result.fun).x
    return np.array([np.exp(z[0]), np.exp(z[1]), special.expit(z[2])])


def raw_information(theta, model):
    """Per-observation Fisher information J = E[s s^T] over the full support, truncated at P(X > K) < TAIL."""
    mu, r = theta[0], theta[1]
    end = int(stats.nbinom.isf(TAIL, r, r / (r + mu))) + 1
    k = np.arange(max(end, 1) + 1)
    pmf, scores = _pmf_and_scores(k, theta, model)
    return (scores * pmf[:, None]).T @ scores


def cdf_table(theta, model, max_count):
    """Rows [F(k), dF(k)/dtheta_1..P] for k = 0..max_count, as fisher_holdout expects."""
    k = np.arange(max_count + 1)
    pmf, scores = _pmf_and_scores(k, theta, model)
    table = np.cumsum(np.column_stack([pmf, pmf[:, None] * scores]), axis=0)
    table[:, 0] = np.clip(np.maximum.accumulate(table[:, 0]), 0.0, 1.0)
    return table


def fit_genes(matrix, model):
    """Fitted parameters, CDF tables and whitening factors L^{-1} with J = L L^T, per gene."""
    if model not in MODELS:
        raise ValueError(f"model must be one of {tuple(MODELS)}")
    max_count = int(matrix.max())
    thetas = [fit_marginal(matrix[:, g], model) for g in range(matrix.shape[1])]
    cdf = np.stack([cdf_table(theta, model, max_count) for theta in thetas])
    whiten = np.stack([np.linalg.inv(np.linalg.cholesky(raw_information(theta, model))) for theta in thetas])
    return np.array(thetas), cdf, whiten


def grouped_moments(grouped, whiten, upper, chunk=200_000):
    """tau = tr(I_raw^{-1} G) and tau2 = tr((I_raw^{-1} G)^2) for every pair.

    I_raw^{-1} G is similar to W G W^T with W = blockdiag(L_i^{-1}, L_j^{-1}), which is symmetric,
    so tau is its trace and tau2 its squared Frobenius norm.
    """
    pairs, dim, _ = grouped.shape
    p = dim // 2
    tau = np.empty(pairs)
    tau2 = np.empty(pairs)
    left, right = upper
    for start in range(0, pairs, chunk):
        stop = min(start + chunk, pairs)
        w = np.zeros((stop - start, dim, dim))
        w[:, :p, :p] = whiten[left[start:stop]]
        w[:, p:, p:] = whiten[right[start:stop]]
        a = w @ grouped[start:stop] @ np.swapaxes(w, 1, 2)
        tau[start:stop] = np.trace(a, axis1=1, axis2=2)
        tau2[start:stop] = (a * a).sum(axis=(1, 2))
    return tau, tau2


def parametric_pair_statistics(matrix, *, model="nb", min_pop, min_expected, seed, inference_min_pop=None):
    """Upper-triangle MI, Pearson statistic, df, tau and tau2 with fitted parametric marginals."""
    matrix = np.ascontiguousarray(matrix, dtype=np.int32)
    _, cdf, whiten = fit_genes(matrix, model)
    mi, q, df, grouped = mimiq.mi_crossfit_grouped_fisher(
        matrix, cdf, min_pop=min_pop, seed=seed, min_expected=min_expected, inference_min_pop=inference_min_pop,
    )
    upper = np.triu_indices(matrix.shape[1], 1)
    tau, tau2 = grouped_moments(np.asarray(grouped), whiten, upper)
    return upper, mi[upper], q[upper], df[upper], tau, tau2


def parametric_pair_results(matrix, *, model="nb", min_pop, min_expected, seed, inference_min_pop=None,
                            reference="trace"):
    upper, mi, q, df, tau, tau2 = parametric_pair_statistics(
        matrix, model=model, min_pop=min_pop, min_expected=min_expected, seed=seed,
        inference_min_pop=inference_min_pop,
    )
    pval, nominal, log_pval = pair_pvalues(q, df, tau, tau2, reference)
    return upper, mi, q, df, tau, pval, nominal, log_pval

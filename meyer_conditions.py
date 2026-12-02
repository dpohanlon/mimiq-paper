#!/usr/bin/env python3
# time python meyer_conditions.py --h5ad meyer_pbmcs/meyer_nikolic_covid_pbmc_raw.h5ad --out_dir OUT_TCELL_REWIRING_5N_BOTH_SUBTYPES --pval_threshold 0.05 --remove_mt_genes --ego_top_k_neighbors 5 --tcell_types "T CD4 naive" --zi_max_iterations 1
# time python meyer_conditions.py --h5ad meyer_pbmcs/meyer_nikolic_covid_pbmc_raw.h5ad --out_dir OUT_TCELL_REWIRING_5N_BOTH_SUBTYPES --pval_threshold 0.05 --remove_mt_genes --ego_top_k_neighbors 5 --tcell_types "T CD4 naive" --zi_max_iterations 1 --plot_only
import os

os.environ.setdefault("OMP_NUM_THREADS", "12")
os.environ.setdefault("MKL_NUM_THREADS", "12")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "12")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "12")

import argparse
import json
import re

import matplotlib
import networkx as nx
import numpy as np
import pandas as pd
import scanpy as sc
from scipy import sparse
from scipy.special import gammaln
from scipy.stats import chi2, spearmanr

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import scanpy.external as sce

# import soupx


def _condition_bar_color(cond):
    cond = str(cond)
    if cond == "COVID":
        return "#FF715B"
    if cond == "Not-COVID":
        return "#1D3557"
    return None


def _nb_logpmf(k, mu, r):
    k = np.asarray(k, dtype=np.float64)
    mu = float(mu)
    r = float(r)
    p = r / (r + mu)
    return (
        gammaln(k + r)
        - gammaln(r)
        - gammaln(k + 1.0)
        + r * np.log(p)
        + k * np.log(1.0 - p)
    )


def _nb_expected_counts_censored(n, mu, r, max_counts):
    max_counts = int(max_counts)
    if max_counts <= 0:
        return np.array([float(n)], dtype=np.float64)

    ks = np.arange(0, max_counts, dtype=np.int32)
    p = np.exp(_nb_logpmf(ks, mu, r))
    sum_p = float(p.sum())
    tail = 1.0 - sum_p
    if tail < 0.0:
        tail = 0.0

    exp = np.empty(max_counts + 1, dtype=np.float64)
    exp[:max_counts] = float(n) * p
    exp[max_counts] = float(n) * tail
    return exp


def _zinb_expected_counts_censored_alpha_is_nb_weight(n, mu, r, alpha, max_counts):
    max_counts = int(max_counts)
    mu = float(mu)
    r = float(r)
    alpha = float(alpha)

    if max_counts <= 0:
        return np.array([float(n)], dtype=np.float64)

    ks = np.arange(0, max_counts, dtype=np.int32)
    p = np.exp(_nb_logpmf(ks, mu, r))
    sum_p = float(p.sum())
    tail = 1.0 - sum_p
    if tail < 0.0:
        tail = 0.0

    exp = np.empty(max_counts + 1, dtype=np.float64)
    exp[:max_counts] = float(n) * alpha * p
    exp[max_counts] = float(n) * alpha * tail
    exp[0] += float(n) * (1.0 - alpha)
    return exp


def _binomial_thin_row(x, target_total, rng):
    x = np.asarray(x, dtype=np.int32)
    total = int(x.sum())
    if total <= 0:
        return x.copy()
    if total <= int(target_total):
        return x.copy()

    p = float(target_total) / float(total)
    p = min(max(p, 0.0), 1.0)
    return rng.binomial(x.astype(np.int64), p).astype(np.int32)


def plot_top_de_genes(de_df, title, out_png, top_n=30, cond0=None, cond1=None):
    if de_df.shape[0] == 0:
        return

    d = de_df.copy()

    if "pvals_adj" in d.columns:
        d["_sort_p"] = pd.to_numeric(d["pvals_adj"], errors="coerce")
    elif "pvals" in d.columns:
        d["_sort_p"] = pd.to_numeric(d["pvals"], errors="coerce")
    else:
        d["_sort_p"] = np.nan

    if "scores" in d.columns:
        d["_sort_score"] = pd.to_numeric(d["scores"], errors="coerce")
    else:
        d["_sort_score"] = np.nan

    if "logfoldchanges" not in d.columns or "gene" not in d.columns:
        return

    d["logfoldchanges"] = pd.to_numeric(d["logfoldchanges"], errors="coerce")
    d["gene"] = d["gene"].astype(str)

    d = d[np.isfinite(d["logfoldchanges"])].copy()
    if d.shape[0] == 0:
        return

    d = d.sort_values(
        by=["_sort_p", "_sort_score"],
        ascending=[True, False],
        na_position="last",
    ).head(int(top_n))

    pos_color = _condition_bar_color(cond0) if cond0 is not None else None
    neg_color = _condition_bar_color(cond1) if cond1 is not None else None

    colors = []
    for v in d["logfoldchanges"].to_numpy(dtype=float):
        if v >= 0:
            colors.append(pos_color if pos_color is not None else None)
        else:
            colors.append(neg_color if neg_color is not None else None)

    fig, ax = plt.subplots(figsize=(6, 4))
    plt.bar(
        np.arange(d.shape[0]),
        d["logfoldchanges"].to_numpy(dtype=float),
        color=colors,
    )
    plt.xticks(
        np.arange(d.shape[0]),
        d["gene"].tolist(),
        rotation=70,
        ha="right",
        fontsize=10,
        rotation_mode="anchor",
    )
    ax.tick_params(axis="both", which="major", labelsize=8)
    plt.ylabel("Log fold change (COVID - not COVID)", fontsize=12)
    # plt.title(title)
    _savefig(out_png)


def binomial_thin_adata_by_library_size(
    adata,
    target_mode="median",
    sigma_threshold=3.0,
    seed=0,
):
    ad = adata.copy()
    X = ad.X
    X_dense = (
        X.toarray().astype(np.int32, copy=False)
        if sparse.issparse(X)
        else np.asarray(X, dtype=np.int32)
    )

    totals = X_dense.sum(axis=1).astype(np.int64)
    finite_totals = totals[np.isfinite(totals)]
    if finite_totals.size == 0:
        ad.obs["thinning_applied"] = False
        ad.obs["thinning_total_counts_before"] = totals
        ad.obs["thinning_total_counts_after"] = totals
        return ad

    if target_mode != "median":
        raise ValueError("target_mode must be 'median'.")

    target_total = int(np.median(finite_totals))
    sd_total = float(np.std(finite_totals, ddof=1)) if finite_totals.size > 1 else 0.0
    upper_bound = float(target_total) + float(sigma_threshold) * float(sd_total)

    rng = np.random.default_rng(int(seed))
    X_thin = X_dense.copy()
    thinning_applied = np.zeros(X_dense.shape[0], dtype=bool)

    for i in range(X_dense.shape[0]):
        total_i = int(totals[i])
        if total_i > upper_bound and total_i > target_total:
            X_thin[i, :] = _binomial_thin_row(
                X_dense[i, :], target_total=target_total, rng=rng
            )
            thinning_applied[i] = True

    ad.X = sparse.csr_matrix(X_thin) if sparse.issparse(adata.X) else X_thin
    ad.obs["thinning_applied"] = thinning_applied
    ad.obs["thinning_total_counts_before"] = totals
    ad.obs["thinning_total_counts_after"] = X_thin.sum(axis=1).astype(np.int64)
    ad.uns["binomial_thinning"] = {
        "target_mode": str(target_mode),
        "target_total": int(target_total),
        "sigma_threshold": float(sigma_threshold),
        "upper_bound": float(upper_bound),
        "n_cells_thinned": int(thinning_applied.sum()),
    }
    return ad


def _plot_nb_fit(x_clip, gene_name, mu, r, out_path, max_counts, logy=True):
    x_clip = np.asarray(x_clip, dtype=np.int32)
    n = int(x_clip.shape[0])
    max_counts = int(max_counts)

    obs = np.bincount(x_clip, minlength=max_counts + 1).astype(np.float64)
    exp = _nb_expected_counts_censored(n, mu, r, max_counts)

    s = float(exp.sum())
    if np.isfinite(s) and s > 0 and abs(s - n) > max(1.0, 1e-6 * n):
        exp = exp * (float(n) / s)

    fig = plt.figure(figsize=(8, 4.5))
    ax = fig.add_subplot(1, 1, 1)
    k = np.arange(0, max_counts + 1, dtype=np.int32)

    ax.bar(k, obs, width=1.0, align="center", zorder=1)

    exp_plot = exp.copy()
    exp_plot[exp_plot <= 0] = np.nan
    ax.step(k, exp_plot, where="mid", linewidth=2.0, color="orange", zorder=3)
    ax.scatter(k, exp_plot, color="orange", s=18, zorder=4)

    ax.set_title(f"{gene_name}  (mu={mu:.3g}, r={r:.3g}, max_counts={max_counts})")
    ax.set_xlabel("count (clipped at max_counts)")
    ax.set_ylabel("cells")
    if logy:
        ax.set_yscale("log")
        ax.set_ylim(bottom=0.8)

    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def _plot_zinb_fit_alpha_is_nb_weight(
    x_clip, gene_name, mu, r, alpha, out_path, max_counts, logy=True
):
    x_clip = np.asarray(x_clip, dtype=np.int32)
    n = int(x_clip.shape[0])
    max_counts = int(max_counts)

    obs = np.bincount(x_clip, minlength=max_counts + 1).astype(np.float64)
    exp = _zinb_expected_counts_censored_alpha_is_nb_weight(n, mu, r, alpha, max_counts)

    s = float(exp.sum())
    if np.isfinite(s) and s > 0 and abs(s - n) > max(1.0, 1e-6 * n):
        exp = exp * (float(n) / s)

    fig = plt.figure(figsize=(8, 4.5))
    ax = fig.add_subplot(1, 1, 1)
    k = np.arange(0, max_counts + 1, dtype=np.int32)

    ax.bar(k, obs, width=1.0, align="center", zorder=1)

    exp_plot = exp.copy()
    exp_plot[exp_plot <= 0] = np.nan
    ax.step(k, exp_plot, where="mid", linewidth=2.0, color="orange", zorder=3)
    ax.scatter(k, exp_plot, color="orange", s=18, zorder=4)

    ax.set_title(
        f"{gene_name}  (mu={mu:.3g}, r={r:.3g}, alpha_nb_weight={alpha:.3g}, max_counts={max_counts})"
    )
    ax.set_xlabel("count (clipped at max_counts)")
    ax.set_ylabel("cells")
    if logy:
        ax.set_yscale("log")
        ax.set_ylim(bottom=0.8)

    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def plot_marginal_fits_for_gene_set(
    adata,
    condition_key,
    cond,
    genes,
    marginals_df,
    out_dir,
    max_cells=20000,
    seed=0,
    clip_quantile=0.995,
    min_clip=10,
):
    os.makedirs(out_dir, exist_ok=True)

    m = adata.obs[condition_key].astype(str).eq(str(cond)).to_numpy(copy=False)
    if int(m.sum()) == 0:
        return False

    ad_c = adata[m].copy()
    if ad_c.n_obs > int(max_cells):
        rng = np.random.default_rng(int(seed))
        idx = rng.choice(ad_c.n_obs, size=int(max_cells), replace=False)
        ad_c = ad_c[idx].copy()

    gene_to_idx = {str(g): i for i, g in enumerate(ad_c.var_names.astype(str))}
    marg = marginals_df.copy()
    marg["gene"] = marg["gene"].astype(str)
    marg = marg.set_index("gene", drop=False)

    for gene in genes:
        gene = str(gene)
        if gene not in gene_to_idx:
            continue
        if gene not in marg.index:
            continue

        x = ad_c[:, gene].X
        x = x.toarray().ravel() if sparse.issparse(x) else np.asarray(x).ravel()
        x = np.asarray(x, dtype=np.int32)

        if x.size == 0:
            continue

        clip_val = int(np.quantile(x, float(clip_quantile)))
        clip_val = max(int(min_clip), clip_val)
        x_clip = np.minimum(x, clip_val).astype(np.int32, copy=False)

        mu = float(marg.loc[gene, "mu"])
        r = float(marg.loc[gene, "r"])

        if "alpha" in marg.columns:
            alpha = float(marg.loc[gene, "alpha"])
            _plot_zinb_fit_alpha_is_nb_weight(
                x_clip=x_clip,
                gene_name=gene,
                mu=mu,
                r=r,
                alpha=alpha,
                out_path=os.path.join(out_dir, f"{_slug(gene)}_zinb_fit.pdf"),
                max_counts=clip_val,
                logy=True,
            )
        else:
            _plot_nb_fit(
                x_clip=x_clip,
                gene_name=gene,
                mu=mu,
                r=r,
                out_path=os.path.join(out_dir, f"{_slug(gene)}_nb_fit.pdf"),
                max_counts=clip_val,
                logy=True,
            )

    return True


def _mad(x):
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    if x.size == 0:
        return np.nan
    med = np.median(x)
    return np.median(np.abs(x - med))


def _mad_bounds(x, nmads=4.0, side="both", log1p=False):
    x = np.asarray(x, dtype=float)
    y = np.log1p(x) if log1p else x
    med = np.median(y[np.isfinite(y)])
    mad = _mad(y)
    if not np.isfinite(mad) or mad == 0:
        if side == "lower":
            return -np.inf, np.inf
        if side == "upper":
            return -np.inf, np.inf
        return -np.inf, np.inf

    lo = med - float(nmads) * 1.4826 * mad
    hi = med + float(nmads) * 1.4826 * mad

    if side == "lower":
        lo_use, hi_use = lo, np.inf
    elif side == "upper":
        lo_use, hi_use = -np.inf, hi
    else:
        lo_use, hi_use = lo, hi

    if log1p:
        if np.isfinite(lo_use):
            lo_use = np.expm1(lo_use)
        if np.isfinite(hi_use):
            hi_use = np.expm1(hi_use)

    return lo_use, hi_use


def _present_genes(var_names, genes):
    present = set(var_names.astype(str))
    return [g for g in genes if g in present]


def _add_standard_qc_metrics(adata):
    var_names = adata.var_names.astype(str)

    adata.var["mt"] = var_names.str.upper().str.startswith("MT-")
    adata.var["ribo"] = var_names.str.upper().str.startswith(("RPS", "RPL"))

    hb_prefixes = ("HBA", "HBB", "HBD", "HBE", "HBG", "HBM", "HBQ", "HBZ")
    hb_exclude = {"HBP1"}
    hb_mask = np.array(
        [
            any(g.upper().startswith(p) for p in hb_prefixes)
            and g.upper() not in hb_exclude
            for g in var_names
        ],
        dtype=bool,
    )
    adata.var["hb"] = hb_mask

    sc.pp.calculate_qc_metrics(
        adata,
        qc_vars=["mt", "ribo", "hb"],
        inplace=True,
        percent_top=None,
        log1p=False,
    )
    return adata


def _score_lineages(adata):
    tcell_markers = _present_genes(
        adata.var_names,
        ["CD3D", "CD3E", "TRAC", "LTB", "IL7R", "MALAT1"],
    )
    bcell_markers = _present_genes(
        adata.var_names,
        ["MS4A1", "CD79A", "CD79B", "CD74", "HLA-DRA"],
    )
    myeloid_markers = _present_genes(
        adata.var_names,
        ["LYZ", "S100A8", "S100A9", "FCN1", "CTSS", "TYMP", "LST1"],
    )
    nk_markers = _present_genes(
        adata.var_names,
        ["NKG7", "GNLY", "KLRD1", "PRF1", "FCER1G"],
    )
    hb_markers = _present_genes(
        adata.var_names,
        ["HBA1", "HBA2", "HBB", "HBD", "HBG1", "HBG2", "HBM", "HBQ1", "HBZ"],
    )

    if len(tcell_markers) > 0:
        sc.tl.score_genes(adata, tcell_markers, score_name="score_tcell")
    else:
        adata.obs["score_tcell"] = 0.0

    if len(bcell_markers) > 0:
        sc.tl.score_genes(adata, bcell_markers, score_name="score_bcell")
    else:
        adata.obs["score_bcell"] = 0.0

    if len(myeloid_markers) > 0:
        sc.tl.score_genes(adata, myeloid_markers, score_name="score_myeloid")
    else:
        adata.obs["score_myeloid"] = 0.0

    if len(nk_markers) > 0:
        sc.tl.score_genes(adata, nk_markers, score_name="score_nk")
    else:
        adata.obs["score_nk"] = 0.0

    if len(hb_markers) > 0:
        sc.tl.score_genes(adata, hb_markers, score_name="score_hb")
    else:
        adata.obs["score_hb"] = 0.0

    adata.obs["score_non_t"] = np.maximum.reduce(
        [
            np.asarray(adata.obs["score_bcell"], dtype=float),
            np.asarray(adata.obs["score_myeloid"], dtype=float),
            np.asarray(adata.obs["score_nk"], dtype=float),
            np.asarray(adata.obs["score_hb"], dtype=float),
        ]
    )
    return adata


def run_soupx_python(
    adata,
    adata_raw=None,
    sample_key=None,
    layer=None,
    cluster_key=None,
    method="subtraction",
    round_to_int=False,
    auto_est_kwargs=None,
):
    auto_est_kwargs = {} if auto_est_kwargs is None else dict(auto_est_kwargs)

    def _get_matrix(ad):
        X = ad.layers[layer] if layer is not None else ad.X
        return X.tocsr(copy=False) if sparse.issparse(X) else sparse.csr_matrix(X)

    def _run_one(ad_filt, ad_raw_one=None):
        X_filt = _get_matrix(ad_filt)

        if ad_raw_one is None:
            X_raw = X_filt
        else:
            X_raw = _get_matrix(ad_raw_one)

        meta = pd.DataFrame(index=ad_filt.obs_names)

        sc_chan = soupx.SoupChannel(
            tod=X_raw.T.tocsr(),
            toc=X_filt.T.tocsr(),
            metaData=meta,
        )

        if cluster_key is not None and cluster_key in ad_filt.obs:
            sc_chan.setClusters(ad_filt.obs[cluster_key].astype(str).to_numpy())

        sc_chan = soupx.autoEstCont(sc_chan, **auto_est_kwargs)
        corrected = soupx.adjustCounts(
            sc_chan,
            method=method,
            roundToInt=round_to_int,
        )

        ad_out = ad_filt.copy()
        ad_out.X = corrected.T.tocsr() if sparse.issparse(corrected) else corrected.T
        return ad_out

    ad_filt = adata.copy()

    if sample_key is not None and sample_key in ad_filt.obs:
        corrected = []
        for sample in pd.unique(ad_filt.obs[sample_key].astype(str)):
            m = ad_filt.obs[sample_key].astype(str).eq(sample).to_numpy(copy=False)
            ad_s = ad_filt[m].copy()

            if adata_raw is not None:
                if sample_key not in adata_raw.obs:
                    raise KeyError(f"{sample_key!r} not found in adata_raw.obs")
                m_raw = (
                    adata_raw.obs[sample_key]
                    .astype(str)
                    .eq(sample)
                    .to_numpy(copy=False)
                )
                ad_raw_s = adata_raw[m_raw].copy()
            else:
                ad_raw_s = None

            corrected.append(_run_one(ad_s, ad_raw_s))

        ad_out = sc.concat(corrected, join="outer", merge="same")
        ad_out = ad_out[adata.obs_names].copy()
        return ad_out

    return _run_one(ad_filt, adata_raw)


def qc_filter_tcells(
    adata,
    sample_key=None,
    min_genes=200,
    min_counts=500,
    mt_pct_hard=20.0,
    hb_pct_hard=2.0,
    qc_nmads=4.0,
    scrublet_expected_doublet_rate=0.06,
    scrublet_threshold=None,
    tcell_margin=0.05,
    require_cd3=True,
    out_dir=None,
    seed=0,
    run_soupx=False,
    soupx_layer=None,
):
    ad = adata.copy()
    if sparse.issparse(ad.X):
        ad.X = ad.X.tocsr(copy=False)

    if run_soupx:
        ad_raw = None

        ad = run_soupx_python(
            adata=ad,
            adata_raw=ad_raw,
            sample_key=sample_key,
            layer=soupx_layer,
            cluster_key="annotation_detailed",
        )
        if sparse.issparse(ad.X):
            ad.X = ad.X.tocsr(copy=False)

    _add_standard_qc_metrics(ad)

    keep = np.ones(ad.n_obs, dtype=bool)
    keep &= np.asarray(ad.obs["n_genes_by_counts"], dtype=float) >= float(min_genes)
    keep &= np.asarray(ad.obs["total_counts"], dtype=float) >= float(min_counts)
    keep &= np.asarray(ad.obs["pct_counts_mt"], dtype=float) <= float(mt_pct_hard)
    keep &= np.asarray(ad.obs["pct_counts_hb"], dtype=float) <= float(hb_pct_hard)
    ad.obs["qc_keep_basic"] = keep

    if sample_key is not None and sample_key in ad.obs:
        batch_vec = ad.obs[sample_key].astype(str).to_numpy()
    else:
        batch_vec = np.repeat("all", ad.n_obs)

    qc_keep_mad = np.ones(ad.n_obs, dtype=bool)

    for batch in pd.unique(batch_vec):
        idx = np.where(batch_vec == batch)[0]
        if idx.size < 50:
            continue

        sub = ad.obs.iloc[idx]

        lo_genes, hi_genes = _mad_bounds(
            sub["n_genes_by_counts"].to_numpy(), nmads=qc_nmads, side="both", log1p=True
        )
        lo_counts, hi_counts = _mad_bounds(
            sub["total_counts"].to_numpy(), nmads=qc_nmads, side="both", log1p=True
        )
        _, hi_mt = _mad_bounds(
            sub["pct_counts_mt"].to_numpy(), nmads=qc_nmads, side="upper", log1p=False
        )
        _, hi_hb = _mad_bounds(
            sub["pct_counts_hb"].to_numpy(), nmads=qc_nmads, side="upper", log1p=False
        )

        cur = np.ones(idx.size, dtype=bool)
        cur &= np.asarray(sub["n_genes_by_counts"], dtype=float) >= max(
            float(min_genes), float(lo_genes)
        )
        cur &= np.asarray(sub["n_genes_by_counts"], dtype=float) <= float(hi_genes)
        cur &= np.asarray(sub["total_counts"], dtype=float) >= max(
            float(min_counts), float(lo_counts)
        )
        cur &= np.asarray(sub["total_counts"], dtype=float) <= float(hi_counts)
        cur &= np.asarray(sub["pct_counts_mt"], dtype=float) <= min(
            float(mt_pct_hard),
            float(hi_mt) if np.isfinite(hi_mt) else float(mt_pct_hard),
        )
        cur &= np.asarray(sub["pct_counts_hb"], dtype=float) <= min(
            float(hb_pct_hard),
            float(hi_hb) if np.isfinite(hi_hb) else float(hb_pct_hard),
        )

        qc_keep_mad[idx] = cur

    ad.obs["qc_keep_mad"] = qc_keep_mad
    ad = ad[
        ad.obs["qc_keep_basic"].to_numpy() & ad.obs["qc_keep_mad"].to_numpy()
    ].copy()

    if ad.n_obs == 0:
        return ad

    scrub = ad.copy()
    sce.pp.scrublet(
        scrub,
        batch_key=sample_key
        if (sample_key is not None and sample_key in scrub.obs)
        else None,
        expected_doublet_rate=float(scrublet_expected_doublet_rate),
        threshold=scrublet_threshold,
        random_state=int(seed),
    )
    ad.obs["doublet_score"] = np.asarray(scrub.obs["doublet_score"], dtype=float)
    ad.obs["predicted_doublet"] = np.asarray(scrub.obs["predicted_doublet"], dtype=bool)
    ad = ad[~ad.obs["predicted_doublet"].to_numpy()].copy()

    b_leak_genes = [
        g for g in ["CD79A", "MS4A1", "CD74", "HLA-DRA"] if g in ad.var_names
    ]

    if len(b_leak_genes) > 0:
        Xb = ad[:, b_leak_genes].X
        Xb = Xb.toarray() if sparse.issparse(Xb) else np.asarray(Xb)
        b_leak = (Xb > 0).any(axis=1)
        ad = ad[~np.asarray(b_leak, dtype=bool)].copy()

    ig_mask = ad.var_names.astype(str).str.match(r"^(IGH|IGK|IGL)")
    if ig_mask.any():
        Xig = ad[:, ig_mask].X
        Xig = Xig.toarray() if sparse.issparse(Xig) else np.asarray(Xig)
        ig_positive = (Xig > 0).any(axis=1)
        ad = ad[~np.asarray(ig_positive, dtype=bool)].copy()

    if ad.n_obs == 0:
        return ad

    norm = ad.copy()
    sc.pp.normalize_total(norm, target_sum=1e4)
    sc.pp.log1p(norm)
    _score_lineages(norm)

    for col in [
        "score_tcell",
        "score_bcell",
        "score_myeloid",
        "score_nk",
        "score_hb",
        "score_non_t",
    ]:
        ad.obs[col] = np.asarray(norm.obs[col], dtype=float)

    keep_t = np.asarray(ad.obs["score_tcell"], dtype=float) > (
        np.asarray(ad.obs["score_non_t"], dtype=float) + float(tcell_margin)
    )

    if require_cd3:
        cd3_mask = np.zeros(ad.n_obs, dtype=bool)
        for g in ["CD3D", "CD3E", "TRAC"]:
            if g in ad.var_names:
                x = ad[:, g].X
                x = x.toarray().ravel() if sparse.issparse(x) else np.asarray(x).ravel()
                cd3_mask |= x > 0
        keep_t &= cd3_mask

    ad.obs["qc_keep_tcell_lineage"] = keep_t
    ad = ad[ad.obs["qc_keep_tcell_lineage"].to_numpy()].copy()

    if out_dir is not None:
        _safe_mkdir(out_dir)
        ad.obs.to_csv(
            os.path.join(out_dir, "qc_obs_metrics.csv.gz"), compression="gzip"
        )

    return ad


def parse_list(s):
    return [x.strip() for x in str(s).split(",") if x.strip()]


CD4_SPECIALISED_TYPES = [
    "T CD4 naive",
    "T CD4 helper",
    "T reg",
    "T CD4 naive IFN stim",
    "T CD4 CTL",
]

CD8_SPECIALISED_TYPES = [
    "T CD8 CTL",
    "T CD8 naive",
    "T CD8 CM",
    "T CD8 EMRA",
    "T CD8 EM",
    "T CD8 CTL IFN stim",
]

SPECIAL_TCELL_EXPANSIONS = {
    "T CD4+": CD4_SPECIALISED_TYPES,
    "T CD8+": CD8_SPECIALISED_TYPES,
}


def expand_tcell_types(requested_tcell_types, available_cell_types):
    available_set = set(str(x) for x in available_cell_types)
    out = []

    for t in requested_tcell_types:
        t = str(t).strip()

        if t in available_set:
            out.append(t)
            continue

        if t == "T CD4+":
            cd4_like = [
                "T CD4 naive",
                "T CD4 memory",
                "T helper",
                "T follicular helper",
                "T reg",
            ]
            out.extend([x for x in cd4_like if x in available_set])
            continue

        if t == "T CD8+":
            cd8_like = [
                "T CD8 naive",
                "T CD8 memory",
                "T CD8 CTL",
            ]
            out.extend([x for x in cd8_like if x in available_set])
            continue

        if t in available_set:
            out.append(t)

    out = list(dict.fromkeys(out))
    return out


def _slug(s):
    s = str(s)
    s = re.sub(r"[^A-Za-z0-9._-]+", "_", s)
    s = s.strip("_")
    return s if s else "NA"


def _safe_mkdir(p):
    os.makedirs(p, exist_ok=True)
    return p


def _savefig(path, close=True):
    plt.tight_layout()
    plt.savefig(path, dpi=160)
    if close:
        plt.close()


def _to_dense_int32(X):
    if sparse.issparse(X):
        return X.toarray().astype(np.int32, copy=False)
    return np.asarray(X, dtype=np.int32)


def all_pairs(n):
    ii, jj = np.triu_indices(n, k=1)
    return ii.astype(np.int32), jj.astype(np.int32)


def edge_keys(genes, pairs_i, pairs_j):
    g1 = np.asarray(genes[pairs_i], dtype=object)
    g2 = np.asarray(genes[pairs_j], dtype=object)
    swap = g1 > g2
    a = np.where(swap, g2, g1)
    b = np.where(swap, g1, g2)
    return a, b


def _hvg_gene_list(ad, n_top):
    n_top = int(n_top)
    try:
        sc.pp.highly_variable_genes(ad, n_top_genes=n_top, flavor="seurat_v3")
        hv = ad.var["highly_variable"].to_numpy(copy=False)
        hv_genes = ad.var_names[hv].to_numpy()
        if hv_genes.size == 0:
            raise ValueError("seurat_v3 returned zero HVGs")
        if "highly_variable_rank" in ad.var:
            ranks = ad.var.loc[hv_genes, "highly_variable_rank"].to_numpy()
            hv_genes = hv_genes[np.argsort(ranks)]
        elif "dispersions_norm" in ad.var:
            disp = ad.var.loc[hv_genes, "dispersions_norm"].to_numpy()
            hv_genes = hv_genes[np.argsort(-disp)]
        return hv_genes
    except Exception:
        try:
            sc.pp.highly_variable_genes(ad, n_top_genes=n_top, flavor="cell_ranger")
            hv = ad.var["highly_variable"].to_numpy(copy=False)
            hv_genes = ad.var_names[hv].to_numpy()
            if hv_genes.size == 0:
                raise ValueError("cell_ranger returned zero HVGs")
            if "dispersions_norm" in ad.var:
                disp = ad.var.loc[hv_genes, "dispersions_norm"].to_numpy()
                hv_genes = hv_genes[np.argsort(-disp)]
            return hv_genes
        except Exception:
            X = ad.X
            if sparse.issparse(X):
                mu = np.asarray(X.mean(axis=0)).ravel()
            else:
                mu = np.asarray(X, dtype=np.float64).mean(axis=0)
            order = np.argsort(-mu)
            return ad.var_names.to_numpy()[order[:n_top]]


def _select_genes(ad, hvg_n_top, network_n_genes):
    hv = _hvg_gene_list(ad, n_top=int(hvg_n_top))
    return np.asarray(hv[: int(network_n_genes)], dtype=str)


def _init_nb_moments(counts_dense, eps=1e-12, r_max=1e6):
    X = np.asarray(counts_dense, dtype=np.float64)
    mu = X.mean(axis=0)
    var = X.var(axis=0, ddof=1) if X.shape[0] > 1 else np.zeros_like(mu)
    mu = np.maximum(mu, eps)
    denom = var - mu

    r = np.empty_like(mu)
    poisson_like = denom <= 0
    r[poisson_like] = float(r_max)
    r[~poisson_like] = (mu[~poisson_like] * mu[~poisson_like]) / denom[~poisson_like]
    r = np.clip(r, 1e-8, float(r_max))
    return mu, r


def _nb_p0_from_mu_r(mu, r, eps=1e-12):
    mu = np.asarray(mu, dtype=np.float64)
    r = np.asarray(r, dtype=np.float64)
    p = r / (r + mu + eps)
    return p**r


def _init_alpha_from_zeros_nb_weight(counts_dense, mu0, r0, eps=1e-12):
    X = np.asarray(counts_dense, dtype=np.int32)
    n_cells = X.shape[0]
    z = (X == 0).sum(axis=0).astype(np.float64) / float(n_cells)

    mu0 = np.asarray(mu0, dtype=np.float64)
    r0 = np.asarray(r0, dtype=np.float64)

    p0 = _nb_p0_from_mu_r(mu0, r0, eps=eps)
    denom = 1.0 - p0
    denom = np.maximum(denom, eps)

    alpha = (1.0 - z) / denom
    alpha = np.clip(alpha, 1e-8, 1.0 - 1e-8)
    return alpha


def fit_zinb_marginals(
    counts_dense,
    r_init=10.0,
    zi_lr=1e-2,
    zi_max_iter=1000,
    zi_alpha_init=0.05,
    zi_alpha_init_mode="moments",
):
    from fast_negative_binomial import optimise_all_genes_zi

    n_genes = counts_dense.shape[1]

    if zi_alpha_init_mode == "moments":
        mu0, r0 = _init_nb_moments(counts_dense)
        r0 = np.where(np.isfinite(r0), r0, float(r_init))
        alpha0 = _init_alpha_from_zeros_nb_weight(counts_dense, mu0, r0)
    elif zi_alpha_init_mode == "zeros":
        mu0 = counts_dense.mean(axis=0, dtype=np.float64)
        mu0[mu0 <= 0] = 1e-12
        r0 = np.full(n_genes, float(r_init), dtype=np.float64)
        if zi_alpha_init is None:
            alpha0 = _init_alpha_from_zeros_nb_weight(counts_dense, mu0, r0)
        else:
            alpha0 = np.full(n_genes, float(zi_alpha_init), dtype=np.float64)
    else:
        raise ValueError("zi_alpha_init_mode must be 'moments' or 'zeros'.")

    m0_all, r_all, alpha_all = optimise_all_genes_zi(
        counts_dense.T.astype(np.int32, copy=False),
        list(np.asarray(mu0, dtype=np.float64)),
        list(np.asarray(r0, dtype=np.float64)),
        list(np.asarray(alpha0, dtype=np.float64)),
        float(zi_lr),
        int(zi_max_iter),
    )

    return (
        np.asarray(m0_all, dtype=np.float64),
        np.asarray(r_all, dtype=np.float64),
        np.clip(np.asarray(alpha_all, dtype=np.float64), 1e-8, 1.0 - 1e-8),
    )


def compute_mi_edges_zinb_crossfit(
    counts_dense,
    mu,
    r,
    alpha,
    pairs_i,
    pairs_j,
    min_pop=25,
    seed=0,
    min_expected=5.0,
):
    from fast_mutual_information import mi_negative_binomial_crossfit

    n_cells = counts_dense.shape[0]
    n_edges = pairs_i.shape[0]

    mi_out = np.empty(n_edges, dtype=np.float64)
    chi2_out = np.empty(n_edges, dtype=np.float64)
    dof_out = np.empty(n_edges, dtype=np.float64)
    pval_out = np.empty(n_edges, dtype=np.float64)

    samples = np.empty((n_cells, 2), dtype=np.int32)
    means = np.empty((2, 1), dtype=np.float64)
    rs = np.empty((2, 1), dtype=np.float64)
    alphas = np.empty((2, 1), dtype=np.float64)

    for k in range(n_edges):
        i = int(pairs_i[k])
        j = int(pairs_j[k])

        samples[:, 0] = counts_dense[:, i]
        samples[:, 1] = counts_dense[:, j]

        means[0, 0] = float(mu[i])
        means[1, 0] = float(mu[j])

        rs[0, 0] = float(r[i])
        rs[1, 0] = float(r[j])

        alphas[0, 0] = float(alpha[i])
        alphas[1, 0] = float(alpha[j])

        mi_mat, chi2_cv_mat, dof_cv_mat = mi_negative_binomial_crossfit(
            samples,
            means,
            rs,
            # alphas,
            int(min_pop),
            int(seed),
            float(min_expected),
            # use_empirical_marginals=False,
            use_empirical_marginals=True,
        )

        mi_val = float(mi_mat[0, 1])
        chi2_val = float(chi2_cv_mat[0, 1])
        dof_val = float(dof_cv_mat[0, 1])

        mi_out[k] = mi_val
        chi2_out[k] = chi2_val
        dof_out[k] = dof_val

        if np.isfinite(chi2_val) and np.isfinite(dof_val) and dof_val > 0:
            pval_out[k] = chi2.sf(chi2_val, dof_val)
        else:
            pval_out[k] = np.nan

    return mi_out, chi2_out, dof_out, pval_out


def differential_network(df0, df1):
    m = df0.merge(df1, on=["gene1", "gene2"], suffixes=("_0", "_1"), how="inner")
    m["delta_mi"] = m["mi_sig_1"] - m["mi_sig_0"]
    m["abs_delta_mi"] = np.abs(m["delta_mi"])
    m["delta_mi_raw"] = m["mi_raw_1"] - m["mi_raw_0"]
    m["abs_delta_mi_raw"] = np.abs(m["delta_mi_raw"])
    m["sig_either"] = m["significant_0"].astype(bool) | m["significant_1"].astype(bool)
    m["sig_both"] = m["significant_0"].astype(bool) & m["significant_1"].astype(bool)
    return m


def per_gene_rewiring(dmin_df, use_sig_only=True):
    d = dmin_df.copy()
    if use_sig_only:
        # d = d[d["sig_either"].astype(bool)].copy()
        d = d[d["sig_both"].astype(bool)].copy()
    g = pd.concat(
        [
            d[["gene1", "abs_delta_mi"]].rename(columns={"gene1": "gene"}),
            d[["gene2", "abs_delta_mi"]].rename(columns={"gene2": "gene"}),
        ],
        axis=0,
        ignore_index=True,
    )
    if g.shape[0] == 0:
        return pd.DataFrame({"gene": [], "rewiring_score": []})
    return (
        g.groupby("gene", as_index=False)["abs_delta_mi"]
        .sum()
        .rename(columns={"abs_delta_mi": "rewiring_score"})
    )


def plot_gene_rewiring_histogram(gene_rw_df, title, out_png, bins=60):
    if gene_rw_df.shape[0] == 0:
        return
    x = gene_rw_df["rewiring_score"].to_numpy(dtype=np.float64)
    x = x[np.isfinite(x)]
    if x.size == 0:
        return
    plt.figure(figsize=(8.2, 5.0))
    plt.hist(x, bins=int(bins))
    plt.xlabel("Rewiring score per gene (sum |ΔMI|)")
    plt.ylabel("genes")
    plt.title(title)
    _savefig(out_png)


def plot_top_gene_rewiring(gene_rw_df, title, out_png, top_n=30):
    d = gene_rw_df.sort_values("rewiring_score", ascending=False).head(int(top_n))
    if d.shape[0] == 0:
        return
    fig, ax = plt.subplots(figsize=(6, 4))
    plt.bar(
        np.arange(d.shape[0]),
        d["rewiring_score"].to_numpy(dtype=np.float64),
        color="#1D3557",
    )
    plt.xticks(
        np.arange(d.shape[0]),
        d["gene"].astype(str).tolist(),
        rotation=70,
        ha="right",
        fontsize=10,
        rotation_mode="anchor",
    )
    ax.tick_params(axis="both", which="major", labelsize=8)
    plt.ylabel("Rewiring score (sum |ΔMI|)", fontsize=12)
    # plt.title(title)
    _savefig(out_png)


def _gene_labels_from_adata(adata):
    if "name" in adata.var.columns:
        labels = adata.var["name"].astype(str).to_numpy()
    else:
        labels = np.asarray(adata.var_names, dtype=str)
    labels = np.where(pd.isna(labels), np.asarray(adata.var_names, dtype=str), labels)
    labels = np.where(labels == "", np.asarray(adata.var_names, dtype=str), labels)
    return np.asarray(labels, dtype=str)


def _mean_expr_by_group(adata, group_key, groups):
    gene_labels = _gene_labels_from_adata(adata)

    rows = []
    for g in groups:
        m = adata.obs[group_key].astype(str).eq(str(g)).to_numpy(copy=False)
        if int(m.sum()) == 0:
            continue
        X = adata[m].X
        if sparse.issparse(X):
            mean_expr = np.asarray(X.mean(axis=0)).ravel().astype(float)
        else:
            mean_expr = np.asarray(X, dtype=float).mean(axis=0)
        rows.append(
            pd.DataFrame(
                {
                    "gene": gene_labels,
                    "group": str(g),
                    "mean_expr": mean_expr,
                    "n_cells": int(m.sum()),
                }
            )
        )
    if len(rows) == 0:
        return pd.DataFrame(columns=["gene", "group", "mean_expr", "n_cells"])
    return pd.concat(rows, axis=0, ignore_index=True)


def run_scanpy_de_and_save(
    adata,
    out_dir,
    title,
    condition_key,
    cond0,
    cond1,
    max_cells=20000,
    seed=0,
    method="wilcoxon",
):
    os.makedirs(out_dir, exist_ok=True)

    m = (
        adata.obs[condition_key]
        .astype(str)
        .isin([str(cond0), str(cond1)])
        .to_numpy(copy=False)
    )
    if int(m.sum()) == 0:
        return False

    ad = adata[m].copy()

    m0 = ad.obs[condition_key].astype(str).eq(str(cond0)).to_numpy(copy=False)
    m1 = ad.obs[condition_key].astype(str).eq(str(cond1)).to_numpy(copy=False)
    if int(m0.sum()) == 0 or int(m1.sum()) == 0:
        return False

    if ad.n_obs > int(max_cells):
        rng = np.random.default_rng(int(seed))
        idx = rng.choice(ad.n_obs, size=int(max_cells), replace=False)
        ad = ad[idx].copy()

    ad_norm = ad.copy()
    sc.pp.normalize_total(ad_norm, target_sum=1e4)
    sc.pp.log1p(ad_norm)

    sc.tl.rank_genes_groups(
        ad_norm,
        groupby=condition_key,
        groups=[str(cond0)],
        reference=str(cond1),
        method=str(method),
        pts=True,
        tie_correct=True,
    )

    de_df = sc.get.rank_genes_groups_df(
        ad_norm,
        group=str(cond0),
        gene_symbols="name" if "name" in ad_norm.var.columns else None,
    )
    if de_df.shape[0] == 0:
        return False

    de_df = de_df.copy()

    if "name" in de_df.columns:
        de_df["gene"] = de_df["name"].astype(str)
    elif "gene_symbols" in de_df.columns:
        de_df["gene"] = de_df["gene_symbols"].astype(str)
    elif "gene" in de_df.columns:
        de_df["gene"] = de_df["gene"].astype(str)
    elif "names" in de_df.columns:
        raw_ids = de_df["names"].astype(str).to_numpy()
        if "name" in ad_norm.var.columns:
            id_to_name = pd.Series(
                ad_norm.var["name"].astype(str).to_numpy(),
                index=np.asarray(ad_norm.var_names, dtype=str),
            ).to_dict()
            de_df["gene"] = [id_to_name.get(x, x) for x in raw_ids]
        else:
            de_df["gene"] = raw_ids
    else:
        raise KeyError(
            f"rank_genes_groups_df returned columns {list(de_df.columns)}, "
            "but none of 'name', 'gene_symbols', 'gene', or 'names' is present."
        )

    mean_df = _mean_expr_by_group(ad_norm, condition_key, [str(cond0), str(cond1)])
    mean_df["gene"] = mean_df["gene"].astype(str)

    mean_wide = (
        mean_df.pivot(index="gene", columns="group", values="mean_expr")
        .reset_index()
        .rename_axis(None, axis=1)
    )

    n_cells_df = (
        mean_df[["group", "n_cells"]]
        .drop_duplicates()
        .rename(columns={"group": "condition"})
        .sort_values("condition")
        .reset_index(drop=True)
    )

    de_out = de_df.merge(mean_wide, on="gene", how="left")

    de_out.to_csv(
        os.path.join(
            out_dir, f"de_{condition_key}_{_slug(cond0)}_vs_{_slug(cond1)}.csv.gz"
        ),
        index=False,
        compression="gzip",
    )
    n_cells_df.to_csv(
        os.path.join(
            out_dir,
            f"de_ncells_{condition_key}_{_slug(cond0)}_vs_{_slug(cond1)}.csv.gz",
        ),
        index=False,
        compression="gzip",
    )

    plot_de_histograms(
        de_out,
        title=f"{title} — DE histograms ({cond0} vs {cond1})",
        out_prefix=os.path.join(
            out_dir, f"de_hist_{condition_key}_{_slug(cond0)}_vs_{_slug(cond1)}"
        ),
    )

    plots_dir = _safe_mkdir(os.path.join(out_dir, "plots"))
    plot_top_de_genes(
        de_out,
        title=f"{title} — top DE genes ({cond0} vs {cond1})",
        out_png=os.path.join(
            plots_dir,
            f"de_top_{condition_key}_{_slug(cond0)}_vs_{_slug(cond1)}.pdf",
        ),
        top_n=30,
        cond0=str(cond0),
        cond1=str(cond1),
    )

    return True


def plot_de_histograms(de_df, title, out_prefix, bins=60):
    if de_df.shape[0] == 0:
        return

    if "logfoldchanges" in de_df.columns:
        x = pd.to_numeric(de_df["logfoldchanges"], errors="coerce").to_numpy(
            dtype=float
        )
        x = x[np.isfinite(x)]
        if x.size > 0:
            plt.figure(figsize=(6, 4))
            plt.hist(x, bins=int(bins))
            plt.xlabel("Log fold change")
            plt.ylabel("genes")
            plt.title(title + " — log fold changes")
            _savefig(out_prefix + "_logfc.pdf")

    pcol = (
        "pvals_adj"
        if "pvals_adj" in de_df.columns
        else ("pvals" if "pvals" in de_df.columns else None)
    )
    if pcol is not None:
        p = pd.to_numeric(de_df[pcol], errors="coerce").to_numpy(dtype=float)
        p = p[np.isfinite(p) & (p > 0)]
        if p.size > 0:
            plt.figure(figsize=(6, 4))
            plt.hist(-np.log10(p), bins=int(bins))
            plt.xlabel(
                "-log10 adjusted p-value" if pcol == "pvals_adj" else "-log10 p-value"
            )
            plt.ylabel("genes")
            plt.title(title + " — significance")
            _savefig(out_prefix + "_pvals.pdf")


def _ego_neighbor_table(df_edges, focal_gene, top_k, significant_only=True):
    d = df_edges[
        (df_edges["gene1"].astype(str) == str(focal_gene))
        | (df_edges["gene2"].astype(str) == str(focal_gene))
    ].copy()
    if d.shape[0] == 0:
        return d, []

    if significant_only:
        d = d[d["significant"].astype(bool)].copy()

    d["neighbor"] = np.where(
        d["gene1"].astype(str) == str(focal_gene),
        d["gene2"].astype(str),
        d["gene1"].astype(str),
    )
    d = d[np.isfinite(d["mi_sig"].to_numpy(dtype=float))].copy()
    d = d.sort_values("mi_sig", ascending=False).head(int(top_k))
    neighbors = d["neighbor"].astype(str).tolist()
    return d, neighbors


def _build_ego_graph(df_edges, focal_gene, nodes_keep, significant_only=True):
    nodes_keep = set([str(x) for x in nodes_keep])
    fg = str(focal_gene)
    g = nx.Graph()
    for n in [fg] + sorted(nodes_keep):
        g.add_node(str(n))

    sub = df_edges[
        df_edges["gene1"].astype(str).isin(nodes_keep | {fg})
        & df_edges["gene2"].astype(str).isin(nodes_keep | {fg})
    ].copy()

    if significant_only:
        sub = sub[sub["significant"].astype(bool)].copy()

    for r in sub.itertuples(index=False):
        g1 = str(r.gene1)
        g2 = str(r.gene2)
        w = float(r.mi_sig) if np.isfinite(float(r.mi_sig)) else 0.0
        if g1 == fg or g2 == fg or (g1 in nodes_keep and g2 in nodes_keep):
            g.add_edge(
                g1,
                g2,
                weight=w,
                mi_sig=float(r.mi_sig),
                mi_raw=float(r.mi_raw),
                pval=float(r.pval) if np.isfinite(float(r.pval)) else np.nan,
            )
    return g


def _plot_graph_fixed_pos(G, pos, out_png, condition, title, focal_gene):
    if G.number_of_nodes() == 0 or G.number_of_edges() == 0:
        return

    node_color = "#FF715B"
    if "not" in condition.lower():
        node_color = "#1D3557"

    # Same aspect ratio as the slot the panel is placed in for Fig. 6 (375 x 285 pt in
    # render_pbmc_paper.REWIRING_RECTS), so the nodes are not stretched into ellipses.
    plt.figure(figsize=(6, 6 * 285 / 375))

    edges = list(G.edges())
    w = np.array([G[u][v].get("weight", 0.0) for u, v in edges], dtype=float)
    if w.size:
        w = 0.4 + 3.6 * (w / (w.max() if w.max() > 0 else 1.0))

    nodes = list(G.nodes())
    fg = str(focal_gene)
    node_sizes = np.array([260 if n == fg else 90 for n in nodes], dtype=float)

    node_sizes = 10.0 * np.ones_like(node_sizes)

    nx.draw_networkx_edges(G, pos, edgelist=edges, width=w * 2.0, alpha=1.0)
    nx.draw_networkx_nodes(
        G,
        pos,
        nodelist=nodes,
        node_size=node_sizes * 100.0,
        alpha=1.0,
        node_color=node_color,
    )

    label_pos = {k: np.array(v, dtype=float).copy() for k, v in pos.items()}

    label_offsets = {
        "ZFP36": (0.15, -0.25),
        "NFKBIA": (0.00, 0.20),
        "DUSP1": (0.00, 0.20),
        "RGCC": (0.00, 0.20),
        "SOCS3": (0.25, -0.05),
        "NR4A2": (0.00, -0.25),
    }

    for node, (dx, dy) in label_offsets.items():
        if node in label_pos:
            label_pos[node][0] += dx
            label_pos[node][1] += dy

    nx.draw_networkx_labels(G, label_pos, font_size=16, clip_on=False)
    # plt.title(title)
    plt.axis("off")

    # Axis limits must contain the nodes as well as the (offset) labels, plus the marker radius;
    # limits from the label positions alone clipped nodes whose label is shifted inwards.
    xy = np.array(
        [np.asarray(pos[n], dtype=float) for n in nodes] + list(label_pos.values()), dtype=float
    )
    if xy.size > 0:
        ax = plt.gca()
        x_min, y_min = xy.min(axis=0)
        x_max, y_max = xy.max(axis=0)
        span_x = max(x_max - x_min, 1.0)
        span_y = max(y_max - y_min, 1.0)
        ax.set_xlim(x_min - 0.05 * span_x, x_max + 0.05 * span_x)
        ax.set_ylim(y_min - 0.05 * span_y, y_max + 0.05 * span_y)
        # Marker radius in data units for the current axes size, with 30% headroom.
        radius_px = 0.5 * np.sqrt(float(node_sizes.max()) * 100.0) * plt.gcf().dpi / 72.0
        box = ax.get_window_extent()
        pad_x = 1.3 * radius_px * (ax.get_xlim()[1] - ax.get_xlim()[0]) / box.width
        pad_y = 1.3 * radius_px * (ax.get_ylim()[1] - ax.get_ylim()[0]) / box.height
        ax.set_xlim(x_min - 0.05 * span_x - pad_x, x_max + 0.05 * span_x + pad_x)
        ax.set_ylim(y_min - 0.05 * span_y - pad_y, y_max + 0.05 * span_y + pad_y)

    _savefig(out_png)


def write_and_plot_ego_across_conditions(
    df_edges_by_cond,
    focal_gene,
    out_prefix,
    title_prefix,
    top_k_neighbors=25,
    seed=0,
    significant_only=True,
    require_sig_both_neighbors=True,
):
    conds = list(df_edges_by_cond.keys())
    if len(conds) != 2:
        return False

    c0, c1 = conds[0], conds[1]
    df0, df1 = df_edges_by_cond[c0], df_edges_by_cond[c1]

    d0, n0 = _ego_neighbor_table(
        df0,
        focal_gene=focal_gene,
        top_k=10**9,
        significant_only=significant_only,
    )
    d1, n1 = _ego_neighbor_table(
        df1,
        focal_gene=focal_gene,
        top_k=10**9,
        significant_only=significant_only,
    )

    if require_sig_both_neighbors:
        neighbors_keep = sorted(set(n0) & set(n1))
    else:
        neighbors_keep = sorted(set(n0) | set(n1))

    if len(neighbors_keep) == 0:
        return False

    rows = []
    for nb in neighbors_keep:
        nb = str(nb)
        e0 = d0[d0["neighbor"].astype(str).eq(nb)]
        e1 = d1[d1["neighbor"].astype(str).eq(nb)]

        mi0 = float(e0["mi_sig"].iloc[0]) if e0.shape[0] else np.nan
        mi1 = float(e1["mi_sig"].iloc[0]) if e1.shape[0] else np.nan
        p0 = float(e0["pval"].iloc[0]) if e0.shape[0] else np.nan
        p1 = float(e1["pval"].iloc[0]) if e1.shape[0] else np.nan

        rows.append(
            {
                "focal_gene": str(focal_gene),
                "neighbor": nb,
                f"mi_sig_{c0}": mi0,
                f"mi_sig_{c1}": mi1,
                f"pval_{c0}": p0,
                f"pval_{c1}": p1,
                "delta_mi": (mi1 - mi0)
                if (np.isfinite(mi0) and np.isfinite(mi1))
                else np.nan,
                "abs_delta_mi": abs(mi1 - mi0)
                if (np.isfinite(mi0) and np.isfinite(mi1))
                else np.nan,
            }
        )

    ego_df = pd.DataFrame(rows)
    ego_df = (
        ego_df.sort_values("abs_delta_mi", ascending=False)
        .head(int(top_k_neighbors))
        .reset_index(drop=True)
    )

    neighbors_keep = ego_df["neighbor"].astype(str).tolist()
    nodes_keep = [str(focal_gene)] + neighbors_keep

    G0 = _build_ego_graph(
        df0,
        focal_gene=focal_gene,
        nodes_keep=nodes_keep,
        significant_only=significant_only,
    )
    G1 = _build_ego_graph(
        df1,
        focal_gene=focal_gene,
        nodes_keep=nodes_keep,
        significant_only=significant_only,
    )

    Gun = nx.Graph()
    for u in nodes_keep:
        Gun.add_node(str(u))
    for u, v, dd in G0.edges(data=True):
        Gun.add_edge(str(u), str(v), weight=float(dd.get("weight", 0.0)))
    for u, v, dd in G1.edges(data=True):
        if Gun.has_edge(str(u), str(v)):
            Gun[str(u)][str(v)]["weight"] = max(
                float(Gun[str(u)][str(v)]["weight"]), float(dd.get("weight", 0.0))
            )
        else:
            Gun.add_edge(str(u), str(v), weight=float(dd.get("weight", 0.0)))

    if Gun.number_of_edges() == 0:
        return False

    pos = nx.spring_layout(Gun, seed=int(seed), weight="weight")

    nx.write_graphml(G0, out_prefix + f"_ego_{_slug(c0)}.graphml")
    nx.write_graphml(G1, out_prefix + f"_ego_{_slug(c1)}.graphml")

    _plot_graph_fixed_pos(
        G0,
        pos,
        out_png=out_prefix + f"_ego_{_slug(c0)}.pdf",
        condition=c0,
        title=f"{title_prefix} — ego({focal_gene}) — {c0}",
        focal_gene=focal_gene,
    )
    _plot_graph_fixed_pos(
        G1,
        pos,
        out_png=out_prefix + f"_ego_{_slug(c1)}.pdf",
        condition=c1,
        title=f"{title_prefix} — ego({focal_gene}) — {c1}",
        focal_gene=focal_gene,
    )

    ego_df.to_csv(out_prefix + "_ego_neighbors.csv.gz", index=False, compression="gzip")
    return True


def plot_ego_neighbor_bars(ego_neighbors_df, cond0, cond1, title, out_png, top_n=20):
    if ego_neighbors_df.shape[0] == 0:
        return
    d = ego_neighbors_df.copy()
    d = d.sort_values("abs_delta_mi", ascending=False).head(int(top_n))
    labels = d["neighbor"].astype(str).tolist()
    x = np.arange(d.shape[0])
    y0 = d[f"mi_sig_{cond0}"].to_numpy(dtype=float)
    y1 = d[f"mi_sig_{cond1}"].to_numpy(dtype=float)
    width = 0.42

    c0 = _condition_bar_color(cond0)
    c1 = _condition_bar_color(cond1)

    plt.figure(figsize=(6, 4))
    plt.bar(
        x - width / 2.0,
        y0,
        width=width,
        label=str(cond0),
        color=c0 if c0 is not None else None,
    )
    plt.bar(
        x + width / 2.0,
        y1,
        width=width,
        label=str(cond1),
        color=c1 if c1 is not None else None,
    )
    plt.xticks(x, labels, rotation=70, ha="right", fontsize=12, rotation_mode="anchor")
    plt.ylabel("Significant MI with ZFP36", fontsize=12)
    # plt.title(title)
    plt.legend(fontsize=12)
    _savefig(out_png)


def compute_condition_network(
    ad,
    condition_key,
    cond,
    hvg_n_top,
    network_n_genes,
    max_cells,
    seed,
    min_pop,
    r_init,
    pval_threshold,
    genes_use=None,
    zi_learning_rate=1e-2,
    zi_max_iterations=1000,
    zi_alpha_init=0.05,
    crossfit_min_expected=5.0,
):
    rng = np.random.default_rng(int(seed))
    m = ad.obs[condition_key].astype(str).eq(str(cond)).to_numpy(copy=False)
    if int(m.sum()) == 0:
        return None

    ad_c = ad[m].copy()
    if ad_c.n_obs > int(max_cells):
        idx = rng.choice(ad_c.n_obs, size=int(max_cells), replace=False)
        ad_c = ad_c[idx].copy()

    if genes_use is None:
        genes_use = _select_genes(
            ad_c, hvg_n_top=hvg_n_top, network_n_genes=network_n_genes
        )

    ad_c = ad_c[:, genes_use].copy()
    if sparse.issparse(ad_c.X):
        ad_c.X = ad_c.X.tocsr(copy=False)

    counts_dense = _to_dense_int32(ad_c.X)
    genes = ad_c.var_names.to_numpy(dtype=str)
    pairs_i, pairs_j = all_pairs(len(genes))
    g1, g2 = edge_keys(genes, pairs_i, pairs_j)

    mu, r, alpha = fit_zinb_marginals(
        counts_dense,
        r_init=float(r_init),
        zi_lr=float(zi_learning_rate),
        zi_max_iter=int(zi_max_iterations),
        zi_alpha_init=float(zi_alpha_init) if zi_alpha_init is not None else None,
        zi_alpha_init_mode="moments",
    )

    mi_raw, chi2_cv, dof_cv, pval = compute_mi_edges_zinb_crossfit(
        counts_dense,
        mu,
        r,
        alpha,
        pairs_i,
        pairs_j,
        min_pop=int(min_pop),
        seed=int(seed),
        min_expected=float(crossfit_min_expected),
    )

    mi_thresh = float(np.nanpercentile(mi_raw, 90))

    significant = (
        np.isfinite(mi_raw)
        & np.isfinite(pval)
        & (pval <= float(pval_threshold))
        & (mi_raw >= mi_thresh)
    )

    mi_sig = np.where(
        significant,
        mi_raw,
        0.0,
    )

    df_edges = pd.DataFrame(
        {
            "gene1": g1,
            "gene2": g2,
            "mi_raw": mi_raw.astype(np.float64),
            "chi2_cv": chi2_cv.astype(np.float64),
            "dof_cv": dof_cv.astype(np.float64),
            "pval": pval.astype(np.float64),
            "significant": significant.astype(bool),
            "mi_sig": mi_sig.astype(np.float64),
        }
    )

    return {
        "genes": genes,
        "counts_dense": counts_dense,
        "mu": mu,
        "r": r,
        "alpha": alpha,
        "edges": df_edges,
        "pairs_i": pairs_i,
        "pairs_j": pairs_j,
    }


def save_condition_cache(cache_dir, cond_tag, result):
    _safe_mkdir(cache_dir)

    pd.DataFrame(
        {
            "gene": result["genes"],
            "mu": result["mu"],
            "r": result["r"],
            "alpha": result["alpha"],
        }
    ).to_csv(
        os.path.join(cache_dir, f"nb_marginals_{cond_tag}.csv.gz"),
        index=False,
        compression="gzip",
    )
    result["edges"].to_csv(
        os.path.join(cache_dir, f"edges_{cond_tag}.csv.gz"),
        index=False,
        compression="gzip",
    )


def load_condition_cache(cache_dir, cond_tag):
    p_edges = os.path.join(cache_dir, f"edges_{cond_tag}.csv.gz")
    p_marg = os.path.join(cache_dir, f"nb_marginals_{cond_tag}.csv.gz")
    if not (os.path.exists(p_edges) and os.path.exists(p_marg)):
        return None

    edges = pd.read_csv(p_edges)
    marg = pd.read_csv(p_marg)

    required = {"gene", "mu", "r", "alpha"}
    if not required.issubset(set(marg.columns)):
        return None

    return {
        "genes": marg["gene"].astype(str).to_numpy(),
        "mu": marg["mu"].to_numpy(dtype=float),
        "r": marg["r"].to_numpy(dtype=float),
        "alpha": marg["alpha"].to_numpy(dtype=float),
        "edges": edges,
    }


def save_analysis_tables(
    out_dir, condition_key, cond0, cond1, df0, df1, dmin, gene_rw, summary
):
    df0.to_csv(
        os.path.join(out_dir, f"edges_{condition_key}_{_slug(cond0)}.csv.gz"),
        index=False,
        compression="gzip",
    )
    df1.to_csv(
        os.path.join(out_dir, f"edges_{condition_key}_{_slug(cond1)}.csv.gz"),
        index=False,
        compression="gzip",
    )
    dmin.to_csv(
        os.path.join(
            out_dir, f"dmin_{condition_key}_{_slug(cond0)}_vs_{_slug(cond1)}.csv.gz"
        ),
        index=False,
        compression="gzip",
    )
    gene_rw.to_csv(
        os.path.join(
            out_dir,
            f"gene_rewiring_{condition_key}_{_slug(cond0)}_vs_{_slug(cond1)}.csv.gz",
        ),
        index=False,
        compression="gzip",
    )
    with open(os.path.join(out_dir, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)


def load_analysis_tables(out_dir, condition_key, cond0, cond1):
    p0 = os.path.join(out_dir, f"edges_{condition_key}_{_slug(cond0)}.csv.gz")
    p1 = os.path.join(out_dir, f"edges_{condition_key}_{_slug(cond1)}.csv.gz")
    pdm = os.path.join(
        out_dir, f"dmin_{condition_key}_{_slug(cond0)}_vs_{_slug(cond1)}.csv.gz"
    )
    pgr = os.path.join(
        out_dir,
        f"gene_rewiring_{condition_key}_{_slug(cond0)}_vs_{_slug(cond1)}.csv.gz",
    )
    ps = os.path.join(out_dir, "summary.json")

    if not (
        os.path.exists(p0)
        and os.path.exists(p1)
        and os.path.exists(pdm)
        and os.path.exists(pgr)
        and os.path.exists(ps)
    ):
        return None

    with open(ps, "r") as f:
        summary = json.load(f)

    return {
        "df0": pd.read_csv(p0),
        "df1": pd.read_csv(p1),
        "dmin": pd.read_csv(pdm),
        "gene_rw": pd.read_csv(pgr),
        "summary": summary,
    }


def make_marginal_fit_plots_for_analysis(
    adata,
    out_dir,
    title,
    condition_key,
    cond0,
    cond1,
    max_cells,
    seed=0,
    n_neighbor_fits=8,
):
    loaded = load_analysis_tables(out_dir, condition_key, cond0, cond1)
    if loaded is None:
        return False

    plots_dir = _safe_mkdir(os.path.join(out_dir, "plots"))
    ego_neighbors_path = os.path.join(
        plots_dir,
        f"ego_{condition_key}_{_slug(cond0)}_vs_{_slug(cond1)}_ego_neighbors.csv.gz",
    )
    if not os.path.exists(ego_neighbors_path):
        return False

    ego_df = pd.read_csv(ego_neighbors_path)
    if ego_df.shape[0] == 0:
        return False

    summary = loaded["summary"]
    top_gene = summary.get("top_gene", None)
    if top_gene is None:
        return False

    neighbors = (
        ego_df.sort_values("abs_delta_mi", ascending=False)["neighbor"]
        .astype(str)
        .head(int(n_neighbor_fits))
        .tolist()
    )
    genes_to_plot = [str(top_gene)] + [str(x) for x in neighbors]
    genes_to_plot = list(dict.fromkeys(genes_to_plot))

    marg0_path = os.path.join(
        out_dir, f"nb_marginals_{condition_key}_{_slug(cond0)}.csv.gz"
    )
    marg1_path = os.path.join(
        out_dir, f"nb_marginals_{condition_key}_{_slug(cond1)}.csv.gz"
    )
    if not (os.path.exists(marg0_path) and os.path.exists(marg1_path)):
        return False

    marg0 = pd.read_csv(marg0_path)
    marg1 = pd.read_csv(marg1_path)

    plot_marginal_fits_for_gene_set(
        adata=adata,
        condition_key=condition_key,
        cond=cond0,
        genes=genes_to_plot,
        marginals_df=marg0,
        out_dir=os.path.join(plots_dir, f"marginal_fits_{_slug(cond0)}"),
        max_cells=int(max_cells),
        seed=int(seed),
    )
    plot_marginal_fits_for_gene_set(
        adata=adata,
        condition_key=condition_key,
        cond=cond1,
        genes=genes_to_plot,
        marginals_df=marg1,
        out_dir=os.path.join(plots_dir, f"marginal_fits_{_slug(cond1)}"),
        max_cells=int(max_cells),
        seed=int(seed) + 1,
    )
    return True


def make_plots_for_analysis(
    out_dir,
    title,
    condition_key,
    cond0,
    cond1,
    ego_top_k_neighbors=25,
    seed=0,
    significant_only=True,
    exclude_tcr_hubs=True,
    exclude_ribosomal_hubs=False,
    require_sig_both_neighbors=True,
):
    import re

    loaded = load_analysis_tables(out_dir, condition_key, cond0, cond1)
    if loaded is None:
        return False

    df0 = loaded["df0"]
    df1 = loaded["df1"]
    gene_rw = loaded["gene_rw"].copy()

    plots_dir = _safe_mkdir(os.path.join(out_dir, "plots"))

    tcr_pattern = re.compile(r"^(TRAV|TRAJ|TRAC|TRBV|TRBJ|TRBC|TRDV|TRDJ|TRDC)")
    ribosomal_pattern = re.compile(r"^(RPS|RPL)")

    def _is_allowed_hub(gene):
        gene = str(gene)
        if exclude_tcr_hubs and tcr_pattern.match(gene):
            return False
        if exclude_ribosomal_hubs and ribosomal_pattern.match(gene):
            return False
        return True

    gene_rw_for_hubs = gene_rw[gene_rw["gene"].map(_is_allowed_hub)].copy()

    plot_gene_rewiring_histogram(
        gene_rw,
        f"{title} — rewired genes histogram ({cond0} vs {cond1})",
        os.path.join(
            plots_dir,
            f"gene_rewiring_hist_{condition_key}_{_slug(cond0)}_vs_{_slug(cond1)}.pdf",
        ),
    )

    plot_top_gene_rewiring(
        gene_rw_for_hubs if gene_rw_for_hubs.shape[0] > 0 else gene_rw,
        f"{title} — top rewired genes ({cond0} vs {cond1})",
        os.path.join(
            plots_dir,
            f"gene_rewiring_top_{condition_key}_{_slug(cond0)}_vs_{_slug(cond1)}.pdf",
        ),
        top_n=30,
    )

    if gene_rw_for_hubs.shape[0] > 0:
        top_gene = str(gene_rw_for_hubs.iloc[0]["gene"])
    elif gene_rw.shape[0] > 0:
        top_gene = str(gene_rw.iloc[0]["gene"])
    else:
        return True

    ok = write_and_plot_ego_across_conditions(
        df_edges_by_cond={str(cond0): df0, str(cond1): df1},
        focal_gene=top_gene,
        out_prefix=os.path.join(
            plots_dir, f"ego_{condition_key}_{_slug(cond0)}_vs_{_slug(cond1)}"
        ),
        title_prefix=f"{title} — most rewired gene",
        top_k_neighbors=int(ego_top_k_neighbors),
        seed=int(seed),
        significant_only=significant_only,
        require_sig_both_neighbors=require_sig_both_neighbors,
    )
    if ok:
        ego_neighbors_path = os.path.join(
            plots_dir,
            f"ego_{condition_key}_{_slug(cond0)}_vs_{_slug(cond1)}_ego_neighbors.csv.gz",
        )
        if os.path.exists(ego_neighbors_path):
            ego_df = pd.read_csv(ego_neighbors_path)
            plot_ego_neighbor_bars(
                ego_df,
                cond0=str(cond0),
                cond1=str(cond1),
                title=f"{title} — top changing neighbors of {top_gene}",
                out_png=os.path.join(
                    plots_dir,
                    f"ego_{condition_key}_{_slug(cond0)}_vs_{_slug(cond1)}_neighbor_bars.pdf",
                ),
                top_n=min(int(ego_top_k_neighbors), 20),
            )
    return True


def _safe_neglog10_pval(x, floor=1e-300):
    x = np.asarray(x, dtype=np.float64)
    out = np.full(x.shape, np.nan, dtype=np.float64)
    m = np.isfinite(x) & (x > 0)
    out[m] = -np.log10(np.maximum(x[m], float(floor)))
    return out


def _infer_mi_threshold(df_edges, mi_quantile=0.90):
    d = df_edges.copy()
    if "mi_raw" not in d.columns:
        return np.nan

    d["mi_raw"] = pd.to_numeric(d["mi_raw"], errors="coerce")
    d = d[np.isfinite(d["mi_raw"])].copy()
    if d.shape[0] == 0:
        return np.nan

    if "significant" in d.columns:
        sig = d["significant"].astype(bool).to_numpy(copy=False)
        if sig.any():
            x = d.loc[sig, "mi_raw"].to_numpy(dtype=np.float64)
            x = x[np.isfinite(x)]
            if x.size > 0:
                return float(np.min(x))

    return float(
        np.nanquantile(d["mi_raw"].to_numpy(dtype=np.float64), float(mi_quantile))
    )


def plot_mi_pvalue_relationship(
    df_edges,
    condition,
    title,
    out_png,
    out_csv=None,
    pval_threshold=0.05,
    mi_quantile=0.90,
    label_top_n=12,
):
    if df_edges.shape[0] == 0:
        return False

    d = df_edges.copy()

    required = {"gene1", "gene2", "mi_raw", "pval"}
    if not required.issubset(set(d.columns)):
        return False

    d["gene1"] = d["gene1"].astype(str)
    d["gene2"] = d["gene2"].astype(str)
    d["edge"] = d["gene1"] + "–" + d["gene2"]
    d["mi_raw"] = pd.to_numeric(d["mi_raw"], errors="coerce")
    d["pval"] = pd.to_numeric(d["pval"], errors="coerce")
    d["neglog10_pval"] = _safe_neglog10_pval(d["pval"].to_numpy(dtype=np.float64))

    d = d[
        np.isfinite(d["mi_raw"].to_numpy(dtype=np.float64))
        & np.isfinite(d["neglog10_pval"].to_numpy(dtype=np.float64))
    ].copy()
    if d.shape[0] == 0:
        return False

    mi_threshold = _infer_mi_threshold(d, mi_quantile=mi_quantile)
    p_line = -np.log10(max(float(pval_threshold), 1e-300))

    d["passes_p"] = d["pval"].to_numpy(dtype=np.float64) <= float(pval_threshold)
    d["passes_mi"] = d["mi_raw"].to_numpy(dtype=np.float64) >= float(mi_threshold)

    d["category"] = "neither"
    d.loc[d["passes_p"] & ~d["passes_mi"], "category"] = "p_only"
    d.loc[~d["passes_p"] & d["passes_mi"], "category"] = "mi_only"
    d.loc[d["passes_p"] & d["passes_mi"], "category"] = "both"

    rho = np.nan
    if d.shape[0] >= 3:
        rho = float(
            spearmanr(
                d["mi_raw"].to_numpy(dtype=np.float64),
                d["neglog10_pval"].to_numpy(dtype=np.float64),
                nan_policy="omit",
            ).statistic
        )

    fig, ax = plt.subplots(figsize=(8, 8))

    order = ["neither", "p_only", "mi_only", "both"]
    colors = {
        "neither": "#DDDDDD",
        "p_only": "#1EA896",
        "mi_only": "#1D3557",
        "both": "#FF715B",
    }
    labels = {
        "neither": "Fails both",
        "p_only": "Passes p-value",
        "mi_only": "Passes MI",
        "both": "Passes both",
    }

    print(out_png)

    for cat in order:
        dd = d[d["category"].astype(str).eq(cat)]
        if dd.shape[0] == 0:
            continue

        print(labels[cat], dd.shape[0])

        ax.scatter(
            dd["mi_raw"].to_numpy(dtype=np.float64),
            dd["neglog10_pval"].to_numpy(dtype=np.float64),
            s=22 if cat == "neither" else 22,
            alpha=0.35 if cat == "neither" else 0.90,
            c=colors[cat],
            linewidths=0,
            # label=f"{labels[cat]} (n={dd.shape[0]})",
            # label=f"{labels[cat]}",
            rasterized=True,
        )

    ax.axhline(p_line, linestyle="--", linewidth=1.2, color="black")
    ax.axvline(float(mi_threshold), linestyle="--", linewidth=1.2, color="black")

    ann_rows = []
    d_p_only = d[d["category"].astype(str).eq("p_only")].copy()
    d_mi_only = d[d["category"].astype(str).eq("mi_only")].copy()
    d_both = d[d["category"].astype(str).eq("both")].copy()

    if d_p_only.shape[0] > 0:
        ann_rows.append(d_p_only.nsmallest(max(1, label_top_n // 3), "pval"))
    if d_mi_only.shape[0] > 0:
        ann_rows.append(d_mi_only.nlargest(max(1, label_top_n // 3), "mi_raw"))
    if d_both.shape[0] > 0:
        ann_rows.append(
            d_both.assign(rank_key=d_both["neglog10_pval"] * d_both["mi_raw"]).nlargest(
                max(1, label_top_n // 3), "rank_key"
            )
        )

    # if len(ann_rows) > 0:
    #     ann = pd.concat(ann_rows, axis=0, ignore_index=True)
    #     ann = ann.drop_duplicates(subset=["edge"]).head(int(label_top_n))
    #     for _, r in ann.iterrows():
    #         ax.text(
    #             float(r["mi_raw"]),
    #             float(r["neglog10_pval"]),
    #             str(r["edge"]),
    #             fontsize=7,
    #             alpha=0.9,
    #         )

    ax.tick_params(axis="both", which="major", labelsize=16)

    ax.set_xlabel("Mutual information", fontsize=22)
    ax.set_ylabel("-log10 p-value", fontsize=22)
    # ax.set_title(f"{title} — {condition}")

    _savefig(out_png, close=False)

    for cat in order:
        dd = d[d["category"].astype(str).eq(cat)]
        if dd.shape[0] == 0:
            continue
        ax.scatter(
            -1,
            -1,
            s=22 if cat == "neither" else 22,
            alpha=0.9 if cat == "neither" else 0.90,
            c=colors[cat],
            edgecolors="black",
            linewidths=0.8,
            # label=f"{labels[cat]} (n={dd.shape[0]})",
            label=f"{labels[cat]}",
            rasterized=True,
        )

    ax.legend(loc="upper left", fontsize=18, frameon=True, framealpha=1.0)

    ax.set_xlim(0, 0.015)
    ax.set_ylim(0, 10)

    _savefig(out_png[:-4] + "_zoom.pdf")

    if out_csv is not None:
        summary = (
            d.groupby("category", as_index=False)
            .agg(
                n_edges=("category", "size"),
                median_mi=("mi_raw", "median"),
                median_neglog10_p=("neglog10_pval", "median"),
            )
            .sort_values("n_edges", ascending=False)
            .reset_index(drop=True)
        )
        summary["condition"] = str(condition)
        summary["pval_threshold"] = float(pval_threshold)
        summary["mi_threshold"] = float(mi_threshold)
        summary["spearman_rho_mi_vs_neglog10_p"] = (
            float(rho) if np.isfinite(rho) else np.nan
        )
        summary.to_csv(out_csv, index=False)

    return True


def _load_edges_from_analysis_or_cache(out_dir, condition_key, cond0, cond1):
    loaded = load_analysis_tables(out_dir, condition_key, cond0, cond1)
    if loaded is not None:
        return loaded["df0"].copy(), loaded["df1"].copy()

    cache_dir = os.path.join(out_dir, "cache")
    cond0_tag = f"{condition_key}_{_slug(cond0)}"
    cond1_tag = f"{condition_key}_{_slug(cond1)}"

    res0 = load_condition_cache(cache_dir, cond0_tag)
    res1 = load_condition_cache(cache_dir, cond1_tag)
    if res0 is None or res1 is None:
        return None, None

    return res0["edges"].copy(), res1["edges"].copy()


def make_mi_pvalue_plots_for_analysis(
    out_dir,
    title,
    condition_key,
    cond0,
    cond1,
    pval_threshold=0.05,
    mi_quantile=0.90,
):
    df0, df1 = _load_edges_from_analysis_or_cache(out_dir, condition_key, cond0, cond1)
    if df0 is None or df1 is None:
        return False

    plots_dir = _safe_mkdir(os.path.join(out_dir, "plots"))

    ok0 = plot_mi_pvalue_relationship(
        df_edges=df0,
        condition=str(cond0),
        title=f"{title} — MI versus significance",
        out_png=os.path.join(
            plots_dir,
            f"mi_pval_{condition_key}_{_slug(cond0)}.pdf",
        ),
        out_csv=os.path.join(
            out_dir,
            f"mi_pval_summary_{condition_key}_{_slug(cond0)}.csv",
        ),
        pval_threshold=float(pval_threshold),
        mi_quantile=float(mi_quantile),
    )

    ok1 = plot_mi_pvalue_relationship(
        df_edges=df1,
        condition=str(cond1),
        title=f"{title} — MI versus significance",
        out_png=os.path.join(
            plots_dir,
            f"mi_pval_{condition_key}_{_slug(cond1)}.pdf",
        ),
        out_csv=os.path.join(
            out_dir,
            f"mi_pval_summary_{condition_key}_{_slug(cond1)}.csv",
        ),
        pval_threshold=float(pval_threshold),
        mi_quantile=float(mi_quantile),
    )

    return bool(ok0 or ok1)


def run_two_condition_rewiring(
    adata,
    out_dir,
    title,
    condition_key,
    cond0,
    cond1,
    hvg_n_top=2000,
    network_n_genes=300,
    max_cells=20000,
    seed=0,
    min_pop=25,
    r_init=10.0,
    pval_threshold=0.05,
    ego_top_k_neighbors=25,
    cache_dir=None,
    use_cache=False,
    zi_learning_rate=1e-2,
    zi_max_iterations=1000,
    zi_alpha_init=0.05,
    crossfit_min_expected=5.0,
    mi_quantile=0.90,
):
    os.makedirs(out_dir, exist_ok=True)
    if cache_dir is None:
        cache_dir = os.path.join(out_dir, "cache")
    _safe_mkdir(cache_dir)

    cond0_tag = f"{condition_key}_{_slug(cond0)}"
    cond1_tag = f"{condition_key}_{_slug(cond1)}"

    genes_use = _select_genes(
        adata, hvg_n_top=hvg_n_top, network_n_genes=network_n_genes
    )

    res0 = load_condition_cache(cache_dir, cond0_tag) if use_cache else None
    if res0 is None:
        res0 = compute_condition_network(
            adata,
            condition_key=condition_key,
            cond=cond0,
            hvg_n_top=hvg_n_top,
            network_n_genes=network_n_genes,
            max_cells=max_cells,
            seed=seed,
            min_pop=min_pop,
            r_init=r_init,
            pval_threshold=pval_threshold,
            genes_use=genes_use,
            zi_learning_rate=zi_learning_rate,
            zi_max_iterations=zi_max_iterations,
            zi_alpha_init=zi_alpha_init,
            crossfit_min_expected=crossfit_min_expected,
        )
        if res0 is None:
            return False
        save_condition_cache(cache_dir, cond0_tag, res0)

    res1 = load_condition_cache(cache_dir, cond1_tag) if use_cache else None
    if res1 is None:
        res1 = compute_condition_network(
            adata,
            condition_key=condition_key,
            cond=cond1,
            hvg_n_top=hvg_n_top,
            network_n_genes=network_n_genes,
            max_cells=max_cells,
            seed=seed + 1,
            min_pop=min_pop,
            r_init=r_init,
            pval_threshold=pval_threshold,
            genes_use=genes_use,
            zi_learning_rate=zi_learning_rate,
            zi_max_iterations=zi_max_iterations,
            zi_alpha_init=zi_alpha_init,
            crossfit_min_expected=crossfit_min_expected,
        )
        if res1 is None:
            return False
        save_condition_cache(cache_dir, cond1_tag, res1)

    df0 = res0["edges"].copy()
    df1 = res1["edges"].copy()

    pd.DataFrame(
        {
            "gene": res0["genes"],
            "mu": res0["mu"],
            "r": res0["r"],
            "alpha": res0["alpha"],
        }
    ).to_csv(
        os.path.join(out_dir, f"nb_marginals_{condition_key}_{_slug(cond0)}.csv.gz"),
        index=False,
        compression="gzip",
    )
    pd.DataFrame(
        {
            "gene": res1["genes"],
            "mu": res1["mu"],
            "r": res1["r"],
            "alpha": res1["alpha"],
        }
    ).to_csv(
        os.path.join(out_dir, f"nb_marginals_{condition_key}_{_slug(cond1)}.csv.gz"),
        index=False,
        compression="gzip",
    )

    dmin = differential_network(df0, df1).sort_values("abs_delta_mi", ascending=False)
    gene_rw = per_gene_rewiring(dmin, use_sig_only=True).sort_values(
        "rewiring_score", ascending=False
    )

    summary = {
        "title": title,
        "condition_key": str(condition_key),
        "cond0": str(cond0),
        "cond1": str(cond1),
        "n_genes": int(len(res0["genes"])),
        "top_gene": (str(gene_rw.iloc[0]["gene"]) if gene_rw.shape[0] else None),
        "top_gene_rewiring_score": (
            float(gene_rw.iloc[0]["rewiring_score"]) if gene_rw.shape[0] else None
        ),
        "pval_threshold": float(pval_threshold),
        "min_pop": int(min_pop),
        "crossfit_min_expected": float(crossfit_min_expected),
        "zi_learning_rate": float(zi_learning_rate),
        "zi_max_iterations": int(zi_max_iterations),
        "zi_alpha_init": float(zi_alpha_init),
    }

    save_analysis_tables(
        out_dir, condition_key, cond0, cond1, df0, df1, dmin, gene_rw, summary
    )

    make_mi_pvalue_plots_for_analysis(
        out_dir=out_dir,
        title=title,
        condition_key=condition_key,
        cond0=cond0,
        cond1=cond1,
        pval_threshold=pval_threshold,
        mi_quantile=0.90,
    )

    run_scanpy_de_and_save(
        adata=adata,
        out_dir=out_dir,
        title=title,
        condition_key=condition_key,
        cond0=cond0,
        cond1=cond1,
        max_cells=max_cells,
        seed=seed,
        method="wilcoxon",
    )

    make_plots_for_analysis(
        out_dir=out_dir,
        title=title,
        condition_key=condition_key,
        cond0=cond0,
        cond1=cond1,
        ego_top_k_neighbors=ego_top_k_neighbors,
        seed=seed,
        significant_only=True,
    )

    make_marginal_fit_plots_for_analysis(
        adata=adata,
        out_dir=out_dir,
        title=title,
        condition_key=condition_key,
        cond0=cond0,
        cond1=cond1,
        max_cells=max_cells,
        seed=seed,
        n_neighbor_fits=min(int(ego_top_k_neighbors), 8),
    )

    return True


def _subset(adata, mask):
    idx = np.flatnonzero(np.asarray(mask, dtype=bool)).astype(np.int64, copy=False)
    if idx.size == 0:
        return None
    return adata[idx].copy()


def rerender_saved_de_plots(
    out_dir,
    title,
    condition_key,
    cond0,
    cond1,
):
    de_path = os.path.join(
        out_dir,
        f"de_{condition_key}_{_slug(cond0)}_vs_{_slug(cond1)}.csv.gz",
    )
    if not os.path.exists(de_path):
        return False

    de_df = pd.read_csv(de_path)
    if de_df.shape[0] == 0:
        return False

    plots_dir = _safe_mkdir(os.path.join(out_dir, "plots"))

    plot_de_histograms(
        de_df,
        title=f"{title} — DE histograms ({cond0} vs {cond1})",
        out_prefix=os.path.join(
            out_dir, f"de_hist_{condition_key}_{_slug(cond0)}_vs_{_slug(cond1)}"
        ),
    )

    plots_dir = _safe_mkdir(os.path.join(out_dir, "plots"))
    plot_top_de_genes(
        de_df,
        title=f"{title} — top DE genes ({cond0} vs {cond1})",
        out_png=os.path.join(
            plots_dir,
            f"de_top_{condition_key}_{_slug(cond0)}_vs_{_slug(cond1)}.pdf",
        ),
        top_n=30,
        cond0=str(cond0),
        cond1=str(cond1),
    )

    return True


def rerender_plots_from_metadata(out_dir, adata, status_key="COVID_status"):
    meta_path = os.path.join(out_dir, "run_metadata.json")
    if not os.path.exists(meta_path):
        raise ValueError(f"Missing metadata file: {meta_path}")

    with open(meta_path, "r") as f:
        meta = json.load(f)

    if "covid_binary" not in adata.obs.columns:
        if status_key not in adata.obs.columns:
            raise ValueError(
                f"Cannot reconstruct covid_binary because {status_key} is not in adata.obs"
            )
        status_vals = adata.obs[status_key].astype(str).to_numpy()
        covid_binary = np.where(status_vals == "COVID-19", "COVID", "Not-COVID")
        adata.obs["covid_binary"] = pd.Categorical(
            covid_binary, categories=["COVID", "Not-COVID"]
        )

    analyses = meta.get("analyses", [])
    for a in analyses:
        analysis_out_dir = os.path.join(out_dir, a["dir"])

        make_mi_pvalue_plots_for_analysis(
            out_dir=analysis_out_dir,
            title=a["title"],
            condition_key=a["condition_key"],
            cond0=a["cond0"],
            cond1=a["cond1"],
            pval_threshold=float(meta.get("pval_threshold", 0.05)),
            mi_quantile=float(meta.get("mi_quantile", 0.90)),
        )

        make_plots_for_analysis(
            out_dir=analysis_out_dir,
            title=a["title"],
            condition_key=a["condition_key"],
            cond0=a["cond0"],
            cond1=a["cond1"],
            ego_top_k_neighbors=int(meta.get("ego_top_k_neighbors", 25)),
            seed=int(meta.get("seed", 0)),
            significant_only=True,
        )

        rerender_saved_de_plots(
            out_dir=analysis_out_dir,
            title=a["title"],
            condition_key=a["condition_key"],
            cond0=a["cond0"],
            cond1=a["cond1"],
        )

        make_marginal_fit_plots_for_analysis(
            adata=adata,
            out_dir=analysis_out_dir,
            title=a["title"],
            condition_key=a["condition_key"],
            cond0=a["cond0"],
            cond1=a["cond1"],
            max_cells=int(meta.get("max_cells_per_condition", 20000)),
            seed=int(meta.get("seed", 0)),
            n_neighbor_fits=min(int(meta.get("ego_top_k_neighbors", 25)), 8),
        )


def _write_run_metadata(
    out_dir,
    args,
    requested_tcell_types,
    tcell_types,
    analyses,
):
    with open(os.path.join(out_dir, "run_metadata.json"), "w") as f:
        json.dump(
            {
                "h5ad": args.h5ad,
                "broad_key": args.broad_key,
                "status_key": args.status_key,
                "group_key": args.group_key,
                "tcell_types_requested": requested_tcell_types,
                "tcell_types_selected": tcell_types,
                "hvg_n_top": int(args.hvg_n_top),
                "network_n_genes": int(args.network_n_genes),
                "max_cells_per_condition": int(args.max_cells_per_condition),
                "seed": int(args.seed),
                "min_pop": int(args.min_pop),
                "r_init": float(args.r_init),
                "ego_top_k_neighbors": int(args.ego_top_k_neighbors),
                "pval_threshold": float(args.pval_threshold),
                "crossfit_min_expected": float(args.crossfit_min_expected),
                "zi_learning_rate": float(args.zi_learning_rate),
                "zi_max_iterations": int(args.zi_max_iterations),
                "zi_alpha_init": float(args.zi_alpha_init),
                "not_covid_def": str(args.not_covid_def),
                "analyses": analyses,
                "binomial_thin": bool(args.binomial_thin),
                "binomial_thin_sigma": float(args.binomial_thin_sigma),
                "mi_quantile": float(args.mi_quantile),
            },
            f,
            indent=2,
        )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--h5ad", required=True)
    ap.add_argument("--out_dir", required=True)

    ap.add_argument("--broad_key", default="annotation_detailed")
    ap.add_argument("--status_key", default="COVID_status")
    ap.add_argument("--group_key", default="Group")

    ap.add_argument(
        "--tcell_types",
        default="T CD4 naive,Monocyte CD14,NK,B naive,T CD4 helper,T CD8 CTL,T CD8 naive,T CD8 CM",
        help="Comma-separated list of cell subtypes to analyse.",
    )
    ap.add_argument("--hvg_n_top", type=int, default=2000)
    ap.add_argument("--network_n_genes", type=int, default=300)
    ap.add_argument("--max_cells_per_condition", type=int, default=20000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--min_pop", type=int, default=25)
    ap.add_argument("--r_init", type=float, default=10.0)
    ap.add_argument("--ego_top_k_neighbors", type=int, default=25)
    ap.add_argument("--pval_threshold", type=float, default=0.05)

    ap.add_argument("--crossfit_min_expected", type=float, default=5.0)
    ap.add_argument("--zi_learning_rate", type=float, default=1e-2)
    ap.add_argument("--zi_max_iterations", type=int, default=100)
    ap.add_argument("--zi_alpha_init", type=float, default=0.05)

    ap.add_argument("--sample_key", default=None)
    ap.add_argument("--min_genes_qc", type=int, default=300)
    ap.add_argument("--min_counts_qc", type=int, default=1000)
    ap.add_argument("--mt_pct_hard", type=float, default=10.0)
    ap.add_argument("--hb_pct_hard", type=float, default=2.0)
    ap.add_argument("--qc_nmads", type=float, default=4.0)
    ap.add_argument("--scrublet_expected_doublet_rate", type=float, default=0.06)
    ap.add_argument("--scrublet_threshold", type=float, default=0.2)
    ap.add_argument("--tcell_margin", type=float, default=0.05)
    ap.add_argument("--skip_qc", action="store_true")

    ap.add_argument("--min_cells_per_arm", type=int, default=1000)

    ap.add_argument("--remove_mt_genes", action="store_true")
    ap.add_argument("--binomial_thin", action="store_true")
    ap.add_argument("--binomial_thin_sigma", type=float, default=3.0)

    ap.add_argument(
        "--not_covid_def",
        choices=["Healthy", "Healthy+Post"],
        default="Healthy+Post",
    )

    ap.add_argument("--use_cache", action="store_true")
    ap.add_argument("--plot_only", action="store_true")

    ap.add_argument("--mi_quantile", type=float, default=0.90)
    ap.add_argument("--mi_pvalue_plot_only", action="store_true")

    args = ap.parse_args()

    out_dir = str(args.out_dir)
    os.makedirs(out_dir, exist_ok=True)

    if args.mi_pvalue_plot_only:
        adata = sc.read_h5ad(args.h5ad)
        if sparse.issparse(adata.X):
            adata.X = adata.X.tocsr(copy=False)

        meta_path = os.path.join(out_dir, "run_metadata.json")
        if not os.path.exists(meta_path):
            raise ValueError(f"Missing metadata file: {meta_path}")

        with open(meta_path, "r") as f:
            meta = json.load(f)

        analyses = meta.get("analyses", [])
        for a in analyses:
            analysis_out_dir = os.path.join(out_dir, a["dir"])
            make_mi_pvalue_plots_for_analysis(
                out_dir=analysis_out_dir,
                title=a["title"],
                condition_key=a["condition_key"],
                cond0=a["cond0"],
                cond1=a["cond1"],
                pval_threshold=float(meta.get("pval_threshold", args.pval_threshold)),
                mi_quantile=float(meta.get("mi_quantile", args.mi_quantile)),
            )

        print("MI–p-value plots re-rendered from saved tables/cache.")
        print(f"Wrote outputs to: {out_dir}")
        return

    if args.plot_only:
        adata = sc.read_h5ad(args.h5ad)
        if sparse.issparse(adata.X):
            adata.X = adata.X.tocsr(copy=False)
        rerender_plots_from_metadata(out_dir, adata, status_key=args.status_key)
        print("Plots re-rendered from saved tables.")
        print(f"Wrote outputs to: {out_dir}")
        return

    adata = sc.read_h5ad(args.h5ad)
    if sparse.issparse(adata.X):
        adata.X = adata.X.tocsr(copy=False)

    print("Loaded AnnData")
    print("Initial shape:", adata.shape)

    var_names_upper = adata.var_names.astype(str).str.upper()

    ribo_mask = var_names_upper.str.startswith(("RPS", "RPL"))
    mt_mask = (
        var_names_upper.str.startswith("MT-")
        if args.remove_mt_genes
        else np.zeros(adata.n_vars, dtype=bool)
    )

    hb_prefixes = ("HBA", "HBB", "HBD", "HBE", "HBG", "HBM", "HBQ", "HBZ")
    hb_mask = np.array(
        [
            any(g.startswith(p) for p in hb_prefixes) and g != "HBP1"
            for g in var_names_upper
        ],
        dtype=bool,
    )

    nuisance_genes = {
        "GAPDH",
        "ACTB",
        "ACTG1",
        "MALAT1",
        "B2M",
        "EEF1A1",
        "TMSB10",
        "TMSB4X",
    }

    var_names_upper = adata.var_names.astype(str).str.upper()
    nuisance_mask = var_names_upper.isin(nuisance_genes)

    drop_mask = ribo_mask | mt_mask | hb_mask | nuisance_mask

    print("Dropping genes:")
    print("  ribosomal:", int(np.sum(ribo_mask)))
    print("  mitochondrial:", int(np.sum(mt_mask)))
    print("  haemoglobin:", int(np.sum(hb_mask)))
    print("  total dropped:", int(np.sum(drop_mask)))

    adata = adata[:, ~drop_mask].copy()
    if sparse.issparse(adata.X):
        adata.X = adata.X.tocsr(copy=False)

    print("Shape after gene filtering:", adata.shape)

    for k in [args.broad_key, args.status_key, args.group_key]:
        if k not in adata.obs:
            raise ValueError(f"{k} not in adata.obs")

    print("annotation_broad counts before QC:")
    print(adata.obs[args.broad_key].astype(str).value_counts())

    print("COVID_status counts before QC:")
    print(adata.obs[args.status_key].astype(str).value_counts())

    print("Group counts before QC:")
    print(adata.obs[args.group_key].astype(str).value_counts())

    if not args.skip_qc:
        qc_dir = os.path.join(out_dir, "qc")
        adata = qc_filter_tcells(
            adata,
            sample_key=args.sample_key,
            min_genes=int(args.min_genes_qc),
            min_counts=int(args.min_counts_qc),
            mt_pct_hard=float(args.mt_pct_hard),
            hb_pct_hard=float(args.hb_pct_hard),
            qc_nmads=float(args.qc_nmads),
            scrublet_expected_doublet_rate=float(args.scrublet_expected_doublet_rate),
            scrublet_threshold=args.scrublet_threshold,
            tcell_margin=float(args.tcell_margin),
            require_cd3=True,
            out_dir=qc_dir,
            seed=int(args.seed),
        )

        qc_summary = {
            "n_cells_after_qc": int(adata.n_obs),
            "n_genes_after_qc": int(adata.n_vars),
        }
        with open(os.path.join(out_dir, "qc", "qc_summary.json"), "w") as f:
            json.dump(qc_summary, f, indent=2)

        print("Shape after QC:", adata.shape)
        print("annotation_broad counts after QC:")
        print(adata.obs[args.broad_key].astype(str).value_counts())
        print("COVID_status counts after QC:")
        print(adata.obs[args.status_key].astype(str).value_counts())
        print("Group counts after QC:")
        print(adata.obs[args.group_key].astype(str).value_counts())
    else:
        print("Skipping QC.")

    analyses = []

    requested_tcell_types = parse_list(args.tcell_types)
    available_cell_types = adata.obs[args.broad_key].astype(str).unique().tolist()
    available_set = set(available_cell_types)

    tcell_types = [x for x in requested_tcell_types if x in available_set]

    missing_tcell_types = [x for x in requested_tcell_types if x not in available_set]

    print("Requested tcell_types:", requested_tcell_types)
    print("Available cell types:", sorted(available_set))
    print("Selected tcell_types:", tcell_types)
    print("Missing requested cell types:", missing_tcell_types)

    if len(tcell_types) == 0:
        raise ValueError(
            f"No requested T-cell types were found in adata.obs[{args.broad_key!r}]. "
            f"Requested: {requested_tcell_types}"
        )

    for tcell in tcell_types:
        print()
        print("==================================================")
        print("RUNNING CELL TYPE:", tcell)

        base_mask = (
            adata.obs[args.broad_key].astype(str).eq(str(tcell)).to_numpy(copy=False)
        )
        print("  Cells with this broad label:", int(base_mask.sum()))

        if args.not_covid_def == "Healthy":
            status_mask = (
                adata.obs[args.status_key]
                .astype(str)
                .isin(["COVID-19", "Healthy"])
                .to_numpy(copy=False)
            )
        else:
            status_mask = (
                adata.obs[args.status_key]
                .astype(str)
                .isin(["COVID-19", "Healthy", "Post-COVID-19"])
                .to_numpy(copy=False)
            )

        combined_status_mask = base_mask & status_mask
        print("  Eligible for COVID vs Not-COVID:", int(combined_status_mask.sum()))

        ad_sub_status = _subset(adata, combined_status_mask)
        if ad_sub_status is None:
            print("  No cells for COVID vs Not-COVID subset; skipping.")
        else:
            print("  COVID vs Not-COVID subset shape:", ad_sub_status.shape)
            print("  Status counts within subset:")
            print(ad_sub_status.obs[args.status_key].astype(str).value_counts())

            if args.binomial_thin:
                print(
                    "  Applying binomial thinning within subtype subset (COVID vs Not-COVID)"
                )
                ad_sub_status = binomial_thin_adata_by_library_size(
                    ad_sub_status,
                    target_mode="median",
                    sigma_threshold=float(args.binomial_thin_sigma),
                    seed=int(args.seed),
                )
                print(
                    "  Thinning summary:",
                    ad_sub_status.uns.get("binomial_thinning", {}),
                )

            status_vals = ad_sub_status.obs[args.status_key].astype(str).to_numpy()
            covid_binary = np.where(status_vals == "COVID-19", "COVID", "Not-COVID")
            ad_sub_status.obs["covid_binary"] = pd.Categorical(
                covid_binary, categories=["COVID", "Not-COVID"]
            )

            print("  covid_binary counts:")
            print(ad_sub_status.obs["covid_binary"].astype(str).value_counts())

            if args.binomial_thin and "binomial_thinning" in ad_sub_status.uns:
                thin_dir = os.path.join(
                    out_dir,
                    f"{_slug(tcell)}_covid_vs_notcovid_{_slug(args.not_covid_def)}",
                )
                os.makedirs(thin_dir, exist_ok=True)
                with open(
                    os.path.join(thin_dir, "binomial_thinning_summary.json"), "w"
                ) as f:
                    json.dump(ad_sub_status.uns["binomial_thinning"], f, indent=2)

            status_counts = ad_sub_status.obs["covid_binary"].astype(str).value_counts()
            n_covid = int(status_counts.get("COVID", 0))
            n_notcovid = int(status_counts.get("Not-COVID", 0))

            print(f"  Arm sizes: COVID={n_covid}, Not-COVID={n_notcovid}")

            if n_covid < int(args.min_cells_per_arm) or n_notcovid < int(
                args.min_cells_per_arm
            ):
                print(
                    f"  Skipping COVID vs Not-COVID for {tcell}: "
                    f"requires at least {int(args.min_cells_per_arm)} cells per arm."
                )
            else:
                tag_dir = (
                    f"{_slug(tcell)}_covid_vs_notcovid_{_slug(args.not_covid_def)}"
                )
                ok = run_two_condition_rewiring(
                    ad_sub_status,
                    out_dir=os.path.join(out_dir, tag_dir),
                    title=f"{tcell}: COVID vs Not-COVID",
                    condition_key="covid_binary",
                    cond0="COVID",
                    cond1="Not-COVID",
                    hvg_n_top=int(args.hvg_n_top),
                    network_n_genes=int(args.network_n_genes),
                    max_cells=int(args.max_cells_per_condition),
                    seed=int(args.seed),
                    min_pop=int(args.min_pop),
                    r_init=float(args.r_init),
                    pval_threshold=float(args.pval_threshold),
                    ego_top_k_neighbors=int(args.ego_top_k_neighbors),
                    cache_dir=os.path.join(out_dir, tag_dir, "cache"),
                    use_cache=bool(args.use_cache),
                    zi_learning_rate=float(args.zi_learning_rate),
                    zi_max_iterations=int(args.zi_max_iterations),
                    zi_alpha_init=float(args.zi_alpha_init),
                    crossfit_min_expected=float(args.crossfit_min_expected),
                    mi_quantile=float(args.mi_quantile),
                )
                print("  COVID vs Not-COVID analysis ok:", ok)

                if ok:
                    analyses.append(
                        {
                            "analysis": "COVID_vs_Not-COVID",
                            "cell_type": str(tcell),
                            "dir": tag_dir,
                            "title": f"{tcell}: COVID vs Not-COVID",
                            "condition_key": "covid_binary",
                            "cond0": "COVID",
                            "cond1": "Not-COVID",
                        }
                    )

                    _write_run_metadata(
                        out_dir=out_dir,
                        args=args,
                        requested_tcell_types=requested_tcell_types,
                        tcell_types=tcell_types,
                        analyses=analyses,
                    )

        age_mask = (
            base_mask
            & adata.obs[args.status_key].astype(str).eq("COVID-19").to_numpy(copy=False)
            & adata.obs[args.group_key]
            .astype(str)
            .isin(["Adult", "Paediatric"])
            .to_numpy(copy=False)
        )
        print("  Eligible for Adult vs Paediatric within COVID:", int(age_mask.sum()))

        ad_sub_age = _subset(adata, age_mask)
        if ad_sub_age is None:
            print("  No cells for Adult vs Paediatric subset; skipping.")
        else:
            print("  Adult vs Paediatric subset shape:", ad_sub_age.shape)
            print("  Group counts within subset:")
            print(ad_sub_age.obs[args.group_key].astype(str).value_counts())

            if args.binomial_thin:
                print(
                    "  Applying binomial thinning within subtype subset (Adult vs Paediatric)"
                )
                ad_sub_age = binomial_thin_adata_by_library_size(
                    ad_sub_age,
                    target_mode="median",
                    sigma_threshold=float(args.binomial_thin_sigma),
                    seed=int(args.seed) + 100,
                )
                print(
                    "  Thinning summary:", ad_sub_age.uns.get("binomial_thinning", {})
                )

            group_counts = ad_sub_age.obs[args.group_key].astype(str).value_counts()
            n_adult = int(group_counts.get("Adult", 0))
            n_paediatric = int(group_counts.get("Paediatric", 0))

            if args.binomial_thin and "binomial_thinning" in ad_sub_age.uns:
                thin_dir = os.path.join(
                    out_dir, f"{_slug(tcell)}_Adult_vs_Paediatric_within_COVID"
                )
                os.makedirs(thin_dir, exist_ok=True)
                with open(
                    os.path.join(thin_dir, "binomial_thinning_summary.json"), "w"
                ) as f:
                    json.dump(ad_sub_age.uns["binomial_thinning"], f, indent=2)

            print(f"  Arm sizes: Adult={n_adult}, Paediatric={n_paediatric}")

            if n_adult < int(args.min_cells_per_arm) or n_paediatric < int(
                args.min_cells_per_arm
            ):
                print(
                    f"  Skipping Adult vs Paediatric for {tcell}: "
                    f"requires at least {int(args.min_cells_per_arm)} cells per arm."
                )
            else:
                tag_dir = f"{_slug(tcell)}_Adult_vs_Paediatric_within_COVID"
                ok = run_two_condition_rewiring(
                    ad_sub_age,
                    out_dir=os.path.join(out_dir, tag_dir),
                    title=f"{tcell}: Adult vs Paediatric (within COVID-19)",
                    condition_key=str(args.group_key),
                    cond0="Adult",
                    cond1="Paediatric",
                    hvg_n_top=int(args.hvg_n_top),
                    network_n_genes=int(args.network_n_genes),
                    max_cells=int(args.max_cells_per_condition),
                    seed=int(args.seed) + 100,
                    min_pop=int(args.min_pop),
                    r_init=float(args.r_init),
                    pval_threshold=float(args.pval_threshold),
                    ego_top_k_neighbors=int(args.ego_top_k_neighbors),
                    cache_dir=os.path.join(out_dir, tag_dir, "cache"),
                    use_cache=bool(args.use_cache),
                    zi_learning_rate=float(args.zi_learning_rate),
                    zi_max_iterations=int(args.zi_max_iterations),
                    zi_alpha_init=float(args.zi_alpha_init),
                    crossfit_min_expected=float(args.crossfit_min_expected),
                    mi_quantile=float(args.mi_quantile),
                )
                print("  Adult vs Paediatric analysis ok:", ok)

                if ok:
                    analyses.append(
                        {
                            "analysis": "Adult_vs_Paediatric_within_COVID",
                            "cell_type": str(tcell),
                            "dir": tag_dir,
                            "title": f"{tcell}: Adult vs Paediatric (within COVID-19)",
                            "condition_key": str(args.group_key),
                            "cond0": "Adult",
                            "cond1": "Paediatric",
                        }
                    )

                    _write_run_metadata(
                        out_dir=out_dir,
                        args=args,
                        requested_tcell_types=requested_tcell_types,
                        tcell_types=tcell_types,
                        analyses=analyses,
                    )

    _write_run_metadata(
        out_dir=out_dir,
        args=args,
        requested_tcell_types=requested_tcell_types,
        tcell_types=tcell_types,
        analyses=analyses,
    )

    print("Done.")
    print(f"Wrote outputs to: {out_dir}")
    print(f"Analyses completed: {len(analyses)}")


if __name__ == "__main__":
    main()

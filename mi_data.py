#!/usr/bin/env python3

import argparse
import json
import os
import re

os.environ.setdefault("OMP_NUM_THREADS", "12")
os.environ.setdefault("MKL_NUM_THREADS", "12")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "12")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "12")

import h5py
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scanpy as sc
import scanpy.external as sce
from mimiq import (
    mi_negative_binomial_crossfit,
    mi_zero_inflated_negative_binomial_crossfit,
)
from scipy import sparse
from scipy.optimize import minimize
from scipy.special import digamma, expit, gammaln, logit
from scipy.stats import nbinom
from sklearn.feature_selection import mutual_info_regression
from tqdm import tqdm


def parse_list(value):
    return [item.strip() for item in str(value).split(",") if item.strip()]


def slugify(value):
    value = re.sub(r"[^A-Za-z0-9._-]+", "_", str(value)).strip("_")
    return value or "value"


def output_prefix(path):
    return os.path.splitext(path)[0]


def set_counts_as_x(adata, counts_layer):
    if counts_layer is not None and counts_layer in adata.layers:
        adata.X = adata.layers[counts_layer].copy()
        source = counts_layer
    else:
        source = "X"

    if sparse.issparse(adata.X):
        adata.X = adata.X.tocsr(copy=False)

    return adata, source


def validate_integer_counts(matrix):
    if sparse.issparse(matrix):
        values = matrix.data
    else:
        values = np.asarray(matrix)

    if np.any(values < 0) or not np.allclose(values, np.rint(values), atol=1e-6):
        raise ValueError(
            "The selected count matrix must contain non-negative integer counts."
        )


def dense_int_counts(matrix):
    validate_integer_counts(matrix)

    if sparse.issparse(matrix):
        return matrix.toarray().astype(np.int32, copy=False)

    return np.asarray(matrix).astype(np.int32, copy=False)


def row_totals(matrix):
    if sparse.issparse(matrix):
        return np.asarray(matrix.sum(axis=1)).ravel().astype(np.int64)

    return np.asarray(matrix).sum(axis=1).astype(np.int64)


def detection_counts(matrix):
    if sparse.issparse(matrix):
        return np.asarray((matrix > 0).sum(axis=0)).ravel().astype(np.int64)

    return np.count_nonzero(np.asarray(matrix) > 0, axis=0).astype(np.int64)


def mad(values):
    values = np.asarray(values, dtype=np.float64)
    values = values[np.isfinite(values)]

    if values.size == 0:
        return np.nan

    median = np.median(values)
    return np.median(np.abs(values - median))


def mad_bounds(values, nmads=4.0, side="both", log1p=False):
    values = np.asarray(values, dtype=np.float64)
    transformed = np.log1p(values) if log1p else values
    finite = transformed[np.isfinite(transformed)]

    if finite.size == 0:
        return -np.inf, np.inf

    median = np.median(finite)
    spread = mad(transformed)

    if not np.isfinite(spread) or spread == 0:
        return -np.inf, np.inf

    lower = median - float(nmads) * 1.4826 * spread
    upper = median + float(nmads) * 1.4826 * spread

    if side == "lower":
        upper = np.inf
    elif side == "upper":
        lower = -np.inf

    if log1p:
        lower = np.expm1(lower) if np.isfinite(lower) else lower
        upper = np.expm1(upper) if np.isfinite(upper) else upper

    return lower, upper


def add_standard_qc_metrics(adata):
    names = adata.var_names.astype(str)
    upper = names.str.upper()

    adata.var["mt"] = upper.str.startswith("MT-")
    adata.var["ribo"] = upper.str.startswith(("RPS", "RPL"))

    hb_prefixes = (
        "HBA",
        "HBB",
        "HBD",
        "HBE",
        "HBG",
        "HBM",
        "HBQ",
        "HBZ",
    )

    adata.var["hb"] = np.array(
        [
            any(gene.startswith(prefix) for prefix in hb_prefixes) and gene != "HBP1"
            for gene in upper
        ],
        dtype=bool,
    )

    sc.pp.calculate_qc_metrics(
        adata,
        qc_vars=["mt", "ribo", "hb"],
        inplace=True,
        percent_top=None,
        log1p=False,
    )

    return adata


def resolve_sample_key(adata, requested_key):
    if requested_key not in (None, "", "auto"):
        if requested_key not in adata.obs:
            raise KeyError(f"{requested_key!r} is not present in adata.obs.")
        return requested_key

    candidates = [
        "sample",
        "Sample",
        "sample_id",
        "Sample_ID",
        "donor",
        "Donor",
        "donor_id",
        "patient",
        "patient_id",
        "library",
        "library_id",
        "batch",
        "orig.ident",
    ]

    for candidate in candidates:
        if candidate not in adata.obs:
            continue

        values = adata.obs[candidate].astype(str)
        n_unique = values.nunique(dropna=True)

        if 1 < n_unique < adata.n_obs:
            return candidate

    return None


def run_scrublet_robust(
    adata,
    sample_key,
    expected_doublet_rate,
    threshold,
    seed,
):
    scrublet_adata = adata.copy()
    scrublet_batch_key = (
        sample_key
        if sample_key is not None and sample_key in scrublet_adata.obs
        else None
    )

    if scrublet_batch_key is not None:
        batch_sizes = (
            scrublet_adata.obs[scrublet_batch_key]
            .astype(str)
            .value_counts()
            .sort_values()
        )

        print("Smallest Scrublet batches:")
        print(batch_sizes.head(10))

        if int(batch_sizes.min()) <= 30:
            print(
                "At least one Scrublet batch has 30 or fewer cells. "
                "Running Scrublet on the pooled QC-filtered population."
            )
            scrublet_batch_key = None

    if scrublet_batch_key is None:
        effective_n_cells = scrublet_adata.n_obs
    else:
        effective_n_cells = int(
            scrublet_adata.obs[scrublet_batch_key].astype(str).value_counts().min()
        )

    n_prin_comps = min(30, effective_n_cells - 1, scrublet_adata.n_vars - 1)

    if n_prin_comps < 2:
        raise ValueError("Too few cells or genes remain to run Scrublet.")

    print(
        f"Running Scrublet with batch_key={scrublet_batch_key!r}, "
        f"n_prin_comps={n_prin_comps}."
    )

    sce.pp.scrublet(
        scrublet_adata,
        batch_key=scrublet_batch_key,
        expected_doublet_rate=float(expected_doublet_rate),
        threshold=threshold,
        n_prin_comps=int(n_prin_comps),
        random_state=int(seed),
    )

    adata.obs["doublet_score"] = np.asarray(
        scrublet_adata.obs["doublet_score"],
        dtype=np.float64,
    )

    adata.obs["predicted_doublet"] = np.asarray(
        scrublet_adata.obs["predicted_doublet"],
        dtype=bool,
    )

    print(
        "Predicted doublets:",
        int(adata.obs["predicted_doublet"].sum()),
        "of",
        adata.n_obs,
    )

    return adata[~adata.obs["predicted_doublet"].to_numpy()].copy()


def qc_full_pbmc(
    adata,
    sample_key,
    min_genes,
    min_counts,
    mt_pct_hard,
    hb_pct_hard,
    qc_nmads,
    run_scrublet,
    scrublet_expected_doublet_rate,
    scrublet_threshold,
    seed,
):
    adata = add_standard_qc_metrics(adata.copy())

    keep_hard = (
        (
            np.asarray(adata.obs["n_genes_by_counts"], dtype=np.float64)
            >= float(min_genes)
        )
        & (np.asarray(adata.obs["total_counts"], dtype=np.float64) >= float(min_counts))
        & (
            np.asarray(adata.obs["pct_counts_mt"], dtype=np.float64)
            <= float(mt_pct_hard)
        )
        & (
            np.asarray(adata.obs["pct_counts_hb"], dtype=np.float64)
            <= float(hb_pct_hard)
        )
    )

    adata = adata[keep_hard].copy()

    if adata.n_obs == 0:
        raise ValueError("No cells remain after hard QC filtering.")

    if sample_key is not None and sample_key in adata.obs:
        batches = adata.obs[sample_key].astype(str).to_numpy()
    else:
        batches = np.repeat("all", adata.n_obs)

    keep_mad = np.ones(adata.n_obs, dtype=bool)

    for batch in pd.unique(batches):
        indices = np.where(batches == batch)[0]

        if indices.size < 50:
            continue

        obs = adata.obs.iloc[indices]

        lower_genes, upper_genes = mad_bounds(
            obs["n_genes_by_counts"].to_numpy(),
            nmads=qc_nmads,
            log1p=True,
        )

        lower_counts, upper_counts = mad_bounds(
            obs["total_counts"].to_numpy(),
            nmads=qc_nmads,
            log1p=True,
        )

        _, upper_mt = mad_bounds(
            obs["pct_counts_mt"].to_numpy(),
            nmads=qc_nmads,
            side="upper",
        )

        _, upper_hb = mad_bounds(
            obs["pct_counts_hb"].to_numpy(),
            nmads=qc_nmads,
            side="upper",
        )

        current = np.ones(indices.size, dtype=bool)
        current &= np.asarray(obs["n_genes_by_counts"], dtype=np.float64) >= max(
            float(min_genes), float(lower_genes)
        )
        current &= np.asarray(obs["n_genes_by_counts"], dtype=np.float64) <= float(
            upper_genes
        )
        current &= np.asarray(obs["total_counts"], dtype=np.float64) >= max(
            float(min_counts), float(lower_counts)
        )
        current &= np.asarray(obs["total_counts"], dtype=np.float64) <= float(
            upper_counts
        )
        current &= np.asarray(obs["pct_counts_mt"], dtype=np.float64) <= min(
            float(mt_pct_hard),
            float(upper_mt) if np.isfinite(upper_mt) else float(mt_pct_hard),
        )
        current &= np.asarray(obs["pct_counts_hb"], dtype=np.float64) <= min(
            float(hb_pct_hard),
            float(upper_hb) if np.isfinite(upper_hb) else float(hb_pct_hard),
        )

        keep_mad[indices] = current

    adata = adata[keep_mad].copy()

    if adata.n_obs == 0:
        raise ValueError("No cells remain after sample-wise MAD filtering.")

    if run_scrublet:
        adata = run_scrublet_robust(
            adata,
            sample_key=sample_key,
            expected_doublet_rate=scrublet_expected_doublet_rate,
            threshold=scrublet_threshold,
            seed=seed,
        )
    else:
        adata.obs["doublet_score"] = np.nan
        adata.obs["predicted_doublet"] = False

    if adata.n_obs == 0:
        raise ValueError("No cells remain after Scrublet doublet rejection.")

    return adata


def qc_historical_pbmc(
    adata,
    sample_key,
    min_genes,
    min_counts,
    mt_pct_hard,
    hb_pct_hard,
    remove_top_gene_count_fraction,
    run_scrublet,
    scrublet_expected_doublet_rate,
    scrublet_threshold,
    seed,
):
    adata = add_standard_qc_metrics(adata.copy())

    keep = (
        (
            np.asarray(adata.obs["n_genes_by_counts"], dtype=np.float64)
            >= float(min_genes)
        )
        & (np.asarray(adata.obs["total_counts"], dtype=np.float64) >= float(min_counts))
        & (
            np.asarray(adata.obs["pct_counts_mt"], dtype=np.float64)
            <= float(mt_pct_hard)
        )
        & (
            np.asarray(adata.obs["pct_counts_hb"], dtype=np.float64)
            <= float(hb_pct_hard)
        )
    )

    adata = adata[keep].copy()

    if adata.n_obs == 0:
        raise ValueError("No cells remain after historical hard QC filtering.")

    fraction = float(remove_top_gene_count_fraction)
    if not 0.0 <= fraction < 1.0:
        raise ValueError("--remove_top_gene_count_fraction must be in [0, 1).")

    if fraction > 0.0:
        cutoff = float(
            np.quantile(
                np.asarray(adata.obs["n_genes_by_counts"], dtype=np.float64),
                1.0 - fraction,
            )
        )
        before = adata.n_obs
        adata = adata[
            np.asarray(adata.obs["n_genes_by_counts"], dtype=np.float64) <= cutoff
        ].copy()
        print(
            f"Removed {before - adata.n_obs} cells above the "
            f"{100.0 * (1.0 - fraction):.2f}th percentile of detected genes "
            f"(cutoff={cutoff:.1f})."
        )

    if run_scrublet:
        adata = run_scrublet_robust(
            adata,
            sample_key=sample_key,
            expected_doublet_rate=scrublet_expected_doublet_rate,
            threshold=scrublet_threshold,
            seed=seed,
        )
    else:
        adata.obs["doublet_score"] = np.nan
        adata.obs["predicted_doublet"] = False

    if adata.n_obs == 0:
        raise ValueError("No cells remain after historical PBMC QC.")

    return adata


def cap_cells_stratified(adata, max_cells, strata_keys, seed):
    if max_cells is None or int(max_cells) <= 0 or adata.n_obs <= int(max_cells):
        return adata

    available_keys = [key for key in strata_keys if key in adata.obs]
    rng = np.random.default_rng(int(seed))

    if not available_keys:
        indices = np.sort(rng.choice(adata.n_obs, size=int(max_cells), replace=False))
        return adata[indices].copy()

    groups = adata.obs[available_keys].astype(str).agg("|".join, axis=1).to_numpy()

    unique_groups, group_counts = np.unique(groups, return_counts=True)
    target_total = int(max_cells)
    proportions = group_counts / group_counts.sum()
    allocations = np.floor(proportions * target_total).astype(int)
    allocations = np.minimum(allocations, group_counts)

    remaining = target_total - int(allocations.sum())
    fractional = proportions * target_total - allocations

    for group_index in np.argsort(fractional)[::-1]:
        if remaining <= 0:
            break
        capacity = group_counts[group_index] - allocations[group_index]
        if capacity <= 0:
            continue
        add = min(capacity, remaining)
        allocations[group_index] += add
        remaining -= add

    selected = []
    for group, allocation in zip(unique_groups, allocations):
        if allocation <= 0:
            continue
        indices = np.flatnonzero(groups == group)
        if allocation < indices.size:
            indices = rng.choice(indices, size=int(allocation), replace=False)
        selected.append(np.asarray(indices, dtype=np.int64))

    selected = np.sort(np.concatenate(selected))
    print(
        f"Stratified cell cap retained {selected.size} of {adata.n_obs} cells "
        f"using strata {available_keys}."
    )
    return adata[selected].copy()


def thin_sparse_rows(matrix, selected_rows, target_total, rng):
    matrix = matrix.tocsr(copy=True)

    for row_index in tqdm(selected_rows, desc="Library-size thinning"):
        start = matrix.indptr[row_index]
        end = matrix.indptr[row_index + 1]

        if start == end:
            continue

        row_values = matrix.data[start:end].astype(np.int64, copy=False)
        total = int(row_values.sum())

        if total <= target_total:
            continue

        probability = float(target_total) / float(total)
        matrix.data[start:end] = rng.binomial(row_values, probability)

    matrix.eliminate_zeros()
    return matrix


def thin_dense_rows(matrix, selected_rows, target_total, rng):
    matrix = np.asarray(matrix).copy()

    for row_index in tqdm(selected_rows, desc="Library-size thinning"):
        row = matrix[row_index].astype(np.int64, copy=False)
        total = int(row.sum())

        if total <= target_total:
            continue

        probability = float(target_total) / float(total)
        matrix[row_index] = rng.binomial(row, probability)

    return matrix


def apply_library_size_correction(
    adata,
    mode,
    target_quantile,
    sigma_threshold,
    drop_below_target,
    seed,
):
    corrected = adata.copy()
    totals_before = row_totals(corrected.X)
    n_cells_before = corrected.n_obs

    if mode == "none":
        corrected.obs["library_total_before"] = totals_before
        corrected.obs["library_total_after"] = totals_before
        corrected.obs["library_thinned"] = False

        summary = {
            "mode": "none",
            "target_total": None,
            "n_cells_before": int(n_cells_before),
            "n_cells_after": int(corrected.n_obs),
            "n_cells_dropped_below_target": 0,
            "n_cells_thinned": 0,
        }

        return corrected, totals_before, totals_before, summary

    if mode == "meyer_outlier_thin":
        target_total = int(np.median(totals_before))
        standard_deviation = (
            float(np.std(totals_before, ddof=1)) if totals_before.size > 1 else 0.0
        )
        upper_bound = target_total + float(sigma_threshold) * standard_deviation
        selected_rows = np.flatnonzero(totals_before > upper_bound)
        n_dropped = 0
    elif mode == "quantile_thin":
        if not 0.0 < float(target_quantile) < 1.0:
            raise ValueError("--library_size_target_quantile must be in (0, 1).")

        target_total = int(np.floor(np.quantile(totals_before, target_quantile)))
        target_total = max(target_total, 1)
        upper_bound = None

        if drop_below_target:
            keep = totals_before >= target_total
            n_dropped = int((~keep).sum())
            corrected = corrected[keep].copy()
            totals_before = totals_before[keep]
        else:
            n_dropped = 0

        selected_rows = np.flatnonzero(totals_before > target_total)
    else:
        raise ValueError(f"Unsupported library-size mode: {mode}")

    rng = np.random.default_rng(int(seed))

    if sparse.issparse(corrected.X):
        corrected.X = thin_sparse_rows(
            corrected.X,
            selected_rows,
            target_total,
            rng,
        )
    else:
        corrected.X = thin_dense_rows(
            corrected.X,
            selected_rows,
            target_total,
            rng,
        )

    totals_after = row_totals(corrected.X)
    corrected.obs["library_total_before"] = totals_before
    corrected.obs["library_total_after"] = totals_after
    corrected.obs["library_thinned"] = totals_before > target_total

    summary = {
        "mode": mode,
        "target_total": int(target_total),
        "target_quantile": (
            float(target_quantile) if mode == "quantile_thin" else None
        ),
        "sigma_threshold": (
            float(sigma_threshold) if mode == "meyer_outlier_thin" else None
        ),
        "upper_bound": float(upper_bound) if upper_bound is not None else None,
        "n_cells_before": int(n_cells_before),
        "n_cells_after": int(corrected.n_obs),
        "n_cells_dropped_below_target": int(n_dropped),
        "n_cells_thinned": int(selected_rows.size),
        "median_total_before": float(np.median(totals_before)),
        "median_total_after": float(np.median(totals_after)),
    }

    return corrected, totals_before, totals_after, summary


def save_library_size_plot(totals_before, totals_after, out_path):
    figure, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    axes[0].hist(totals_before, bins=80)
    axes[0].set_title("Before library-size correction")
    axes[0].set_xlabel("Total UMI counts")
    axes[0].set_ylabel("Cells")

    axes[1].hist(totals_after, bins=80)
    axes[1].set_title("After library-size correction")
    axes[1].set_xlabel("Total UMI counts")
    axes[1].set_ylabel("Cells")

    figure.tight_layout()
    figure.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(figure)


def filter_genes_by_detection(
    adata,
    min_detection_fraction,
    min_cells_per_gene,
):
    if not 0.0 <= float(min_detection_fraction) <= 1.0:
        raise ValueError("--min_detection_fraction must be in [0, 1].")

    if int(min_cells_per_gene) < 1:
        raise ValueError("--min_cells_per_gene must be at least 1.")

    detected = detection_counts(adata.X)
    fraction_cells = int(np.ceil(float(min_detection_fraction) * adata.n_obs))
    min_cells = max(int(min_cells_per_gene), fraction_cells)
    keep = detected >= min_cells

    filtered = adata[:, keep].copy()
    filtered.var["n_cells_detected"] = detected[keep]
    filtered.var["detection_fraction"] = detected[keep] / float(adata.n_obs)

    print(
        f"Detection filter retained {filtered.n_vars} of {adata.n_vars} genes "
        f"at a minimum of {min_cells} cells "
        f"(fraction threshold={min_detection_fraction:.3f})."
    )

    return filtered, min_cells


def drop_nuisance_genes(
    adata,
    exclude_nuisance_genes,
    exclude_receptor_genes,
):
    names = adata.var_names.astype(str)
    upper = names.str.upper()

    ribosomal = upper.str.startswith(("RPS", "RPL"))
    mitochondrial = upper.str.startswith("MT-")

    hb_prefixes = (
        "HBA",
        "HBB",
        "HBD",
        "HBE",
        "HBG",
        "HBM",
        "HBQ",
        "HBZ",
    )

    haemoglobin = np.array(
        [
            any(gene.startswith(prefix) for prefix in hb_prefixes) and gene != "HBP1"
            for gene in upper
        ],
        dtype=bool,
    )

    nuisance = upper.isin(
        {
            "GAPDH",
            "ACTB",
            "ACTG1",
            "MALAT1",
            "B2M",
            "EEF1A1",
            "TMSB10",
            "TMSB4X",
        }
    )

    receptor = np.zeros(adata.n_vars, dtype=bool)

    if exclude_receptor_genes:
        receptor = np.asarray(
            upper.str.match(
                r"^(TRAV|TRAJ|TRAC|TRBV|TRBJ|TRBC|TRGV|TRGJ|TRGC|"
                r"TRDV|TRDJ|TRDC|IGH|IGK|IGL)"
            ),
            dtype=bool,
        )

    if exclude_nuisance_genes:
        nuisance_mask = ribosomal | mitochondrial | haemoglobin | nuisance
    else:
        nuisance_mask = np.zeros(adata.n_vars, dtype=bool)

    keep = ~(nuisance_mask | receptor)
    return adata[:, keep].copy()


def symmetric_mi(x, y, random_state):
    x = np.asarray(x).reshape(-1, 1)
    y = np.asarray(y).reshape(-1, 1)

    mi_xy = mutual_info_regression(
        x,
        y.ravel(),
        random_state=int(random_state),
        n_jobs=1,
    )[0]

    mi_yx = mutual_info_regression(
        y,
        x.ravel(),
        random_state=int(random_state) + 1,
        n_jobs=1,
    )[0]

    return 0.5 * (mi_xy + mi_yx)


def nb2_logpmf_and_scores(x, mean, concentration):
    x = np.asarray(x, dtype=np.float64)
    mean = float(mean)
    concentration = float(concentration)

    log_total = np.log(mean + concentration)

    logpmf = (
        gammaln(x + concentration)
        - gammaln(concentration)
        - gammaln(x + 1.0)
        + concentration * (np.log(concentration) - log_total)
        + x * (np.log(mean) - log_total)
    )

    score_mean = x / mean - (x + concentration) / (mean + concentration)

    score_concentration = (
        digamma(x + concentration)
        - digamma(concentration)
        + np.log(concentration / (concentration + mean))
        + 1.0
        - (x + concentration) / (mean + concentration)
    )

    return logpmf, score_mean, score_concentration


def nb_moment_concentration(x, mean, minimum=1e-4, maximum=1e6):
    variance = float(np.var(x, ddof=1)) if x.size > 1 else float(mean)

    if variance <= mean:
        return float(maximum)

    value = mean * mean / max(variance - mean, 1e-12)
    return float(np.clip(value, minimum, maximum))


def fit_nb_gene(x, max_iterations, tolerance):
    x = np.asarray(x, dtype=np.int32)
    mean = max(float(np.mean(x)), 1e-10)
    concentration_initial = nb_moment_concentration(x, mean)

    def objective(theta):
        concentration = float(np.exp(theta[0]))
        logpmf, _, score_concentration = nb2_logpmf_and_scores(
            x,
            mean,
            concentration,
        )

        value = -float(np.mean(logpmf))
        gradient = np.array(
            [-float(np.mean(score_concentration)) * concentration],
            dtype=np.float64,
        )

        return value, gradient

    starts = [concentration_initial, 0.1, 1.0, 10.0, 100.0]
    best = None

    for start in starts:
        result = minimize(
            objective,
            x0=np.array([np.log(np.clip(start, 1e-6, 1e8))]),
            method="L-BFGS-B",
            jac=True,
            bounds=[(np.log(1e-6), np.log(1e8))],
            options={
                "maxiter": int(max_iterations),
                "ftol": float(tolerance),
                "gtol": float(tolerance),
            },
        )

        if best is None or result.fun < best.fun:
            best = result

    concentration = float(np.exp(best.x[0]))

    return {
        "mean": mean,
        "concentration": concentration,
        "alpha_zi_probability": 0.0,
        "negative_log_likelihood": float(best.fun),
        "converged": bool(best.success),
        "iterations": int(best.nit),
        "message": str(best.message),
        "moment_concentration": concentration_initial,
    }


def fit_zinb_gene(x, max_iterations, tolerance):
    x = np.asarray(x, dtype=np.int32)
    overall_mean = max(float(np.mean(x)), 1e-10)
    nb_concentration_initial = nb_moment_concentration(x, overall_mean)
    nb_zero = (
        nb_concentration_initial / (nb_concentration_initial + overall_mean)
    ) ** nb_concentration_initial
    observed_zero = float(np.mean(x == 0))

    alpha_initial = np.clip(
        (observed_zero - nb_zero) / max(1.0 - nb_zero, 1e-12),
        1e-5,
        0.95,
    )

    component_mean_initial = overall_mean / max(1.0 - alpha_initial, 1e-6)

    zero_mask = x == 0
    nonzero_mask = ~zero_mask

    def objective(theta):
        mean = float(np.exp(theta[0]))
        concentration = float(np.exp(theta[1]))
        alpha = float(expit(theta[2]))
        alpha = float(np.clip(alpha, 1e-10, 1.0 - 1e-10))

        logpmf, score_mean, score_concentration = nb2_logpmf_and_scores(
            x,
            mean,
            concentration,
        )

        log_likelihood = np.empty(x.size, dtype=np.float64)
        score_alpha = np.empty(x.size, dtype=np.float64)
        zinb_score_mean = score_mean.copy()
        zinb_score_concentration = score_concentration.copy()

        if np.any(nonzero_mask):
            log_likelihood[nonzero_mask] = np.log1p(-alpha) + logpmf[nonzero_mask]
            score_alpha[nonzero_mask] = -1.0 / (1.0 - alpha)

        if np.any(zero_mask):
            log_nb_zero = logpmf[zero_mask]
            log_denom = np.logaddexp(
                np.log(alpha),
                np.log1p(-alpha) + log_nb_zero,
            )

            log_likelihood[zero_mask] = log_denom
            nb_zero_probability = np.exp(log_nb_zero)
            posterior_nb_weight = (
                (1.0 - alpha) * nb_zero_probability / np.exp(log_denom)
            )

            zinb_score_mean[zero_mask] *= posterior_nb_weight
            zinb_score_concentration[zero_mask] *= posterior_nb_weight
            score_alpha[zero_mask] = (1.0 - nb_zero_probability) / np.exp(log_denom)

        value = -float(np.mean(log_likelihood))

        gradient = -np.array(
            [
                float(np.mean(zinb_score_mean)) * mean,
                float(np.mean(zinb_score_concentration)) * concentration,
                float(np.mean(score_alpha)) * alpha * (1.0 - alpha),
            ],
            dtype=np.float64,
        )

        return value, gradient

    start_alphas = [alpha_initial, 0.01, 0.1, 0.3, 0.6]
    best = None

    for start_alpha in start_alphas:
        start_alpha = float(np.clip(start_alpha, 1e-6, 1.0 - 1e-6))
        start_mean = overall_mean / max(1.0 - start_alpha, 1e-6)

        result = minimize(
            objective,
            x0=np.array(
                [
                    np.log(max(start_mean, 1e-10)),
                    np.log(np.clip(nb_concentration_initial, 1e-6, 1e8)),
                    logit(start_alpha),
                ],
                dtype=np.float64,
            ),
            method="L-BFGS-B",
            jac=True,
            bounds=[
                (np.log(1e-10), np.log(1e8)),
                (np.log(1e-6), np.log(1e8)),
                (logit(1e-8), logit(1.0 - 1e-8)),
            ],
            options={
                "maxiter": int(max_iterations),
                "ftol": float(tolerance),
                "gtol": float(tolerance),
            },
        )

        if best is None or result.fun < best.fun:
            best = result

    mean = float(np.exp(best.x[0]))
    concentration = float(np.exp(best.x[1]))
    alpha = float(expit(best.x[2]))

    return {
        "mean": mean,
        "concentration": concentration,
        "alpha_zi_probability": alpha,
        "negative_log_likelihood": float(best.fun),
        "converged": bool(best.success),
        "iterations": int(best.nit),
        "message": str(best.message),
        "moment_concentration": nb_concentration_initial,
    }


def fit_marginals(counts, marginal_model, max_iterations, tolerance):
    results = []

    for gene_index in tqdm(range(counts.shape[1]), desc="Marginal MLE fitting"):
        values = counts[:, gene_index]

        if marginal_model == "nb":
            result = fit_nb_gene(values, max_iterations, tolerance)
        else:
            result = fit_zinb_gene(values, max_iterations, tolerance)

        results.append(result)

    return results


def merge_small_expected_bins(observed, expected, min_expected):
    merged_observed = []
    merged_expected = []
    current_observed = 0.0
    current_expected = 0.0

    for observed_value, expected_value in zip(observed, expected):
        current_observed += float(observed_value)
        current_expected += float(expected_value)

        if current_expected >= float(min_expected):
            merged_observed.append(current_observed)
            merged_expected.append(current_expected)
            current_observed = 0.0
            current_expected = 0.0

    if current_expected > 0.0:
        if merged_expected:
            merged_observed[-1] += current_observed
            merged_expected[-1] += current_expected
        else:
            merged_observed.append(current_observed)
            merged_expected.append(current_expected)

    return (
        np.asarray(merged_observed, dtype=np.float64),
        np.asarray(merged_expected, dtype=np.float64),
    )


def model_probabilities(
    max_count,
    mean,
    concentration,
    marginal_model,
    alpha_zi_probability,
):
    counts = np.arange(max_count + 1, dtype=np.int64)
    probability = concentration / (concentration + mean)

    nb_probability = nbinom.pmf(
        counts,
        concentration,
        probability,
    )

    if marginal_model == "nb":
        return nb_probability

    probabilities = (1.0 - alpha_zi_probability) * nb_probability
    probabilities[0] += alpha_zi_probability
    return probabilities


def fit_diagnostics(
    x,
    mean,
    concentration,
    marginal_model,
    alpha_zi_probability,
    min_expected,
):
    x = np.asarray(x, dtype=np.int32)
    n = int(x.size)
    max_count = int(x.max())

    observed = np.bincount(x, minlength=max_count + 1).astype(np.float64)

    probabilities = model_probabilities(
        max_count,
        mean,
        concentration,
        marginal_model,
        alpha_zi_probability,
    )

    expected = float(n) * probabilities
    probability = concentration / (concentration + mean)
    tail_probability = nbinom.sf(max_count, concentration, probability)

    if marginal_model == "zinb":
        tail_probability *= 1.0 - alpha_zi_probability

    observed_with_tail = np.append(observed, 0.0)
    expected_with_tail = np.append(expected, float(n) * tail_probability)

    merged_observed, merged_expected = merge_small_expected_bins(
        observed_with_tail,
        expected_with_tail,
        min_expected,
    )

    valid = np.isfinite(merged_expected) & (merged_expected > 0.0)
    merged_observed = merged_observed[valid]
    merged_expected = merged_expected[valid]

    chi2_value = float(
        np.sum((merged_observed - merged_expected) ** 2 / merged_expected)
    )

    n_parameters = 2 if marginal_model == "nb" else 3
    degrees_of_freedom = int(merged_expected.size - 1 - n_parameters)
    reduced_chi2 = chi2_value / degrees_of_freedom if degrees_of_freedom > 0 else np.nan

    empirical_cdf = np.cumsum(observed) / float(n)
    model_cdf = np.cumsum(probabilities)
    cdf_max_abs = float(np.max(np.abs(empirical_cdf - model_cdf)))

    return chi2_value, degrees_of_freedom, reduced_chi2, cdf_max_abs


def expected_counts_censored(
    n,
    mean,
    concentration,
    marginal_model,
    alpha_zi_probability,
    max_count,
):
    max_count = int(max_count)

    if max_count <= 0:
        return np.array([float(n)], dtype=np.float64)

    probability = concentration / (concentration + mean)
    counts = np.arange(max_count, dtype=np.int64)
    nb_values = nbinom.pmf(counts, concentration, probability)
    nb_tail = nbinom.sf(max_count - 1, concentration, probability)

    expected = np.empty(max_count + 1, dtype=np.float64)

    if marginal_model == "nb":
        expected[:max_count] = float(n) * nb_values
        expected[max_count] = float(n) * nb_tail
    else:
        expected[:max_count] = float(n) * (1.0 - alpha_zi_probability) * nb_values
        expected[max_count] = float(n) * (1.0 - alpha_zi_probability) * nb_tail
        expected[0] += float(n) * alpha_zi_probability

    return expected


def save_marginal_fit_plot(
    x,
    gene,
    mean,
    concentration,
    marginal_model,
    alpha_zi_probability,
    reduced_chi2,
    cdf_max_abs,
    out_path,
    clip_quantile,
):
    x = np.asarray(x, dtype=np.int32)
    n = int(x.size)
    observed_max = int(x.max())

    if observed_max <= 0:
        max_count = 0
    else:
        max_count = int(np.ceil(np.quantile(x, float(clip_quantile))))
        max_count = max(1, min(max_count, observed_max))

    clipped = np.minimum(x, max_count)
    observed = np.bincount(clipped, minlength=max_count + 1).astype(np.float64)

    expected = expected_counts_censored(
        n=n,
        mean=mean,
        concentration=concentration,
        marginal_model=marginal_model,
        alpha_zi_probability=alpha_zi_probability,
        max_count=max_count,
    )

    count_axis = np.arange(max_count + 1)
    probability = concentration / (concentration + mean)
    nb_zero = float(nbinom.pmf(0, concentration, probability))

    if marginal_model == "nb":
        model_zero = nb_zero
    else:
        model_zero = alpha_zi_probability + (1.0 - alpha_zi_probability) * nb_zero

    figure, axes = plt.subplots(1, 2, figsize=(13, 5), sharex=True)

    for axis, log_scale in zip(axes, [False, True]):
        axis.bar(
            count_axis,
            observed,
            width=0.85,
            alpha=0.65,
            label="Observed cells",
        )

        expected_plot = np.where(expected > 0.0, expected, np.nan)

        axis.step(
            count_axis,
            expected_plot,
            where="mid",
            linewidth=2.0,
            label=f"{marginal_model.upper()} expected cells",
        )

        axis.scatter(count_axis, expected_plot, s=18)

        if log_scale:
            axis.set_yscale("log")
            axis.set_ylim(bottom=0.8)
            axis.set_title("Log cell count")
        else:
            axis.set_title("Linear cell count")

        axis.set_xlabel(f"Count, final bin is ≥{max_count}")
        axis.set_ylabel("Cells")
        axis.legend(frameon=False)

    reduced_text = f"{reduced_chi2:.3g}" if np.isfinite(reduced_chi2) else "NA"
    cdf_text = f"{cdf_max_abs:.3g}" if np.isfinite(cdf_max_abs) else "NA"

    title = (
        f"{gene}: {marginal_model.upper()} marginal fit\n"
        f"mean={mean:.4g}, concentration={concentration:.4g}"
    )

    if marginal_model == "zinb":
        title += f", structural-zero probability={alpha_zi_probability:.4g}"

    title += (
        f", reduced χ²={reduced_text}, max |ΔCDF|={cdf_text}\n"
        f"observed mean={np.mean(x):.4g}, "
        f"observed variance={np.var(x, ddof=1):.4g}, "
        f"observed P(0)={np.mean(x == 0):.4g}, "
        f"model P(0)={model_zero:.4g}"
    )

    figure.suptitle(title)
    figure.tight_layout(rect=[0.0, 0.0, 1.0, 0.87])
    figure.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(figure)


def save_worst_fit_plots(
    counts,
    genes,
    mean,
    concentration,
    alpha_zi_probability,
    reduced_chi2,
    cdf_max_abs,
    fit_indices,
    marginal_model,
    out_dir,
    n_plots,
    metric,
    clip_quantile,
):
    if int(n_plots) <= 0:
        return

    os.makedirs(out_dir, exist_ok=True)
    values = reduced_chi2 if metric == "reduced_chi2" else cdf_max_abs
    fit_indices = np.asarray(fit_indices, dtype=np.int64)
    finite_indices = fit_indices[np.isfinite(values[fit_indices])]

    if finite_indices.size == 0:
        print("No finite marginal diagnostics were available for plotting.")
        return

    order = np.argsort(values[finite_indices])[::-1]
    selected = finite_indices[order[: min(int(n_plots), order.size)]]
    rows = []

    for rank, gene_index in enumerate(
        tqdm(selected, desc="Saving worst marginal-fit plots"),
        start=1,
    ):
        gene = str(genes[gene_index])
        filename = f"{rank:02d}_{slugify(gene)}_{marginal_model}_{metric}.pdf"

        save_marginal_fit_plot(
            x=counts[:, gene_index],
            gene=gene,
            mean=float(mean[gene_index]),
            concentration=float(concentration[gene_index]),
            marginal_model=marginal_model,
            alpha_zi_probability=float(alpha_zi_probability[gene_index]),
            reduced_chi2=float(reduced_chi2[gene_index]),
            cdf_max_abs=float(cdf_max_abs[gene_index]),
            out_path=os.path.join(out_dir, filename),
            clip_quantile=clip_quantile,
        )

        rows.append(
            {
                "rank": rank,
                "gene": gene,
                "marginal_model": marginal_model,
                "metric": metric,
                "metric_value": float(values[gene_index]),
                "mean": float(mean[gene_index]),
                "concentration": float(concentration[gene_index]),
                "alpha_zi_probability": float(alpha_zi_probability[gene_index]),
                "fit_reduced_chi2": float(reduced_chi2[gene_index]),
                "fit_cdf_max_abs": float(cdf_max_abs[gene_index]),
                "plot": filename,
            }
        )

    pd.DataFrame(rows).to_csv(
        os.path.join(out_dir, "worst_marginal_fits.csv"),
        index=False,
    )


def sample_gene_pairs(
    correlation_matrix,
    n_bins,
    pairs_per_bin,
    sampling_mode,
    seed,
    top_pairs,
    tail_quantile,
):
    upper_triangle = np.triu_indices(correlation_matrix.shape[0], k=1)
    correlation_values = correlation_matrix[upper_triangle]
    absolute_values = np.abs(correlation_values)
    finite = np.isfinite(absolute_values)
    candidate_indices = np.flatnonzero(finite)

    if candidate_indices.size == 0:
        raise ValueError("No finite gene-pair correlations were available.")

    rng = np.random.default_rng(int(seed))
    selected_flat = []
    selected_bin = []

    if sampling_mode == "fixed":
        bin_edges = np.linspace(
            0.0,
            1.0,
            int(n_bins) + 1,
            dtype=np.float32,
        )
        candidate_groups = []

        for bin_index in range(int(n_bins)):
            lower = bin_edges[bin_index]
            upper = bin_edges[bin_index + 1]

            if bin_index < int(n_bins) - 1:
                mask = finite & (absolute_values >= lower) & (absolute_values < upper)
            else:
                mask = finite & (absolute_values >= lower) & (absolute_values <= upper)

            candidate_groups.append(np.flatnonzero(mask))
    elif sampling_mode in {"quantile", "quantile_tail"}:
        ordered = candidate_indices[np.argsort(absolute_values[candidate_indices])]
        candidate_groups = np.array_split(ordered, int(n_bins))
        quantiles = np.linspace(0.0, 1.0, int(n_bins) + 1)
        bin_edges = np.quantile(
            absolute_values[candidate_indices],
            quantiles,
        ).astype(np.float32)
    else:
        raise ValueError(f"Unsupported pair sampling mode: {sampling_mode}")

    for bin_index, available in enumerate(candidate_groups):
        if available.size == 0:
            continue

        take = min(int(pairs_per_bin), available.size)
        chosen = rng.choice(available, size=take, replace=False)
        selected_flat.extend(chosen.tolist())
        selected_bin.extend([bin_index] * take)

    if sampling_mode == "quantile_tail" and int(top_pairs) > 0:
        if not 0.0 < float(tail_quantile) < 1.0:
            raise ValueError("--tail_quantile must be in (0, 1).")

        already_selected = set(selected_flat)
        tail_cutoff = np.quantile(
            absolute_values[candidate_indices],
            float(tail_quantile),
        )
        tail_candidates = candidate_indices[
            absolute_values[candidate_indices] >= tail_cutoff
        ]
        tail_candidates = np.asarray(
            [index for index in tail_candidates if index not in already_selected],
            dtype=np.int64,
        )

        if tail_candidates.size:
            tail_order = np.argsort(absolute_values[tail_candidates])[::-1]
            tail_candidates = tail_candidates[tail_order]
            take = min(int(top_pairs), tail_candidates.size)
            chosen_tail = tail_candidates[:take]
            selected_flat.extend(chosen_tail.tolist())
            selected_bin.extend([int(n_bins)] * take)

    selected_flat = np.asarray(selected_flat, dtype=np.int64)
    selected_bin = np.asarray(selected_bin, dtype=np.int32)

    if selected_flat.size == 0:
        raise ValueError("No gene pairs were sampled.")

    selected_i = upper_triangle[0][selected_flat]
    selected_j = upper_triangle[1][selected_flat]
    selected_corr = correlation_values[selected_flat].astype(np.float32)

    return (
        selected_i,
        selected_j,
        selected_corr,
        selected_bin,
        bin_edges,
    )


def build_parser():
    parser = argparse.ArgumentParser()

    parser.add_argument("--h5ad", required=True)
    parser.add_argument(
        "--out_h5",
        default="mi_pairs_all_naive_cd4_library_corrected.h5",
    )
    parser.add_argument("--out_marginals_csv", default=None)
    parser.add_argument("--counts_layer", default="raw")

    parser.add_argument("--cell_type_key", default="annotation_detailed")
    parser.add_argument("--cell_type", default="T CD4 naive")
    parser.add_argument(
        "--cell_type_filter",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Restrict to one exact cell-type annotation.",
    )
    parser.add_argument("--status_key", default="COVID_status")
    parser.add_argument(
        "--allowed_statuses",
        default="COVID-19,Healthy,Post-COVID-19",
    )
    parser.add_argument("--sample_key", default="auto")
    parser.add_argument(
        "--qc_mode",
        choices=["meyer", "historical"],
        default="meyer",
        help=(
            "meyer applies hard QC plus sample-wise MAD filters; historical "
            "applies only hard QC, optional top detected-gene removal, and "
            "Scrublet."
        ),
    )
    parser.add_argument(
        "--remove_top_gene_count_fraction",
        type=float,
        default=0.0,
    )
    parser.add_argument("--max_cells", type=int, default=0)
    parser.add_argument(
        "--sampling_strata",
        default="annotation_detailed,COVID_status",
        help="Comma-separated obs columns used when --max_cells is active.",
    )

    parser.add_argument("--min_genes_qc", type=int, default=300)
    parser.add_argument("--min_counts_qc", type=int, default=1000)
    parser.add_argument("--mt_pct_hard", type=float, default=10.0)
    parser.add_argument("--hb_pct_hard", type=float, default=2.0)
    parser.add_argument("--qc_nmads", type=float, default=4.0)

    parser.add_argument(
        "--scrublet",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument(
        "--scrublet_expected_doublet_rate",
        type=float,
        default=0.06,
    )
    parser.add_argument("--scrublet_threshold", type=float, default=0.2)

    parser.add_argument(
        "--library_size_mode",
        choices=["none", "meyer_outlier_thin", "quantile_thin"],
        default="quantile_thin",
    )
    parser.add_argument(
        "--library_size_target_quantile",
        type=float,
        default=0.25,
    )
    parser.add_argument(
        "--library_size_sigma",
        type=float,
        default=3.0,
    )
    parser.add_argument(
        "--drop_below_library_target",
        action=argparse.BooleanOptionalAction,
        default=True,
    )

    parser.add_argument(
        "--min_detection_fraction",
        type=float,
        default=0.05,
    )
    parser.add_argument("--min_cells_per_gene", type=int, default=3)
    parser.add_argument(
        "--exclude_nuisance_genes",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument(
        "--exclude_receptor_genes",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument("--n_top_genes", type=int, default=2000)

    parser.add_argument(
        "--pair_sampling",
        choices=["fixed", "quantile", "quantile_tail"],
        default="fixed",
    )
    parser.add_argument("--n_bins", type=int, default=10)
    parser.add_argument("--pairs_per_bin", type=int, default=50)
    parser.add_argument("--top_pairs", type=int, default=100)
    parser.add_argument("--tail_quantile", type=float, default=0.995)

    parser.add_argument(
        "--marginal_model",
        choices=["nb", "zinb"],
        default="nb",
    )
    parser.add_argument("--mle_max_iterations", type=int, default=1000)
    parser.add_argument("--mle_tolerance", type=float, default=1e-9)

    parser.add_argument("--fit_min_expected", type=float, default=5.0)
    parser.add_argument("--fit_eval_cells", type=int, default=5000)
    parser.add_argument(
        "--hybrid_metric",
        choices=["reduced_chi2", "cdf"],
        default="cdf",
    )
    parser.add_argument(
        "--hybrid_reduced_chi2_threshold",
        type=float,
        default=3.0,
    )
    parser.add_argument("--hybrid_cdf_threshold", type=float, default=0.05)

    parser.add_argument("--min_pop", type=int, default=50)
    parser.add_argument("--min_expected", type=float, default=5.0)
    parser.add_argument("--empirical_pseudocount", type=float, default=0.5)

    parser.add_argument("--worst_fit_plots", type=int, default=12)
    parser.add_argument("--fit_plot_dir", default=None)
    parser.add_argument(
        "--fit_plot_metric",
        choices=["reduced_chi2", "cdf"],
        default="cdf",
    )
    parser.add_argument(
        "--fit_plot_clip_quantile",
        type=float,
        default=0.995,
    )

    parser.add_argument("--seed", type=int, default=42)

    return parser


def main():
    args = build_parser().parse_args()

    if not 0.0 < float(args.fit_plot_clip_quantile) <= 1.0:
        raise ValueError("--fit_plot_clip_quantile must be in (0, 1].")

    if args.pair_sampling == "quantile_tail":
        if not 0.0 < float(args.tail_quantile) < 1.0:
            raise ValueError("--tail_quantile must be in (0, 1).")

    prefix = output_prefix(args.out_h5)
    adata = sc.read_h5ad(args.h5ad)
    adata, counts_source = set_counts_as_x(adata, args.counts_layer)
    validate_integer_counts(adata.X)

    required_keys = []
    if args.cell_type_filter:
        required_keys.append(args.cell_type_key)
    if parse_list(args.allowed_statuses):
        required_keys.append(args.status_key)

    for key in required_keys:
        if key not in adata.obs:
            raise KeyError(f"{key!r} is not present in adata.obs.")

    sample_key = resolve_sample_key(adata, args.sample_key)
    print("Sample key used for MAD QC and Scrublet:", sample_key)
    print("Cells before whole-dataset QC:", adata.n_obs)

    if args.qc_mode == "meyer":
        adata = qc_full_pbmc(
            adata,
            sample_key=sample_key,
            min_genes=args.min_genes_qc,
            min_counts=args.min_counts_qc,
            mt_pct_hard=args.mt_pct_hard,
            hb_pct_hard=args.hb_pct_hard,
            qc_nmads=args.qc_nmads,
            run_scrublet=args.scrublet,
            scrublet_expected_doublet_rate=args.scrublet_expected_doublet_rate,
            scrublet_threshold=args.scrublet_threshold,
            seed=args.seed,
        )
    else:
        adata = qc_historical_pbmc(
            adata,
            sample_key=sample_key,
            min_genes=args.min_genes_qc,
            min_counts=args.min_counts_qc,
            mt_pct_hard=args.mt_pct_hard,
            hb_pct_hard=args.hb_pct_hard,
            remove_top_gene_count_fraction=(args.remove_top_gene_count_fraction),
            run_scrublet=args.scrublet,
            scrublet_expected_doublet_rate=(args.scrublet_expected_doublet_rate),
            scrublet_threshold=args.scrublet_threshold,
            seed=args.seed,
        )

    print("Cells after whole-dataset QC:", adata.n_obs)

    if args.cell_type_filter:
        cell_type_mask = (
            adata.obs[args.cell_type_key].astype(str).eq(str(args.cell_type)).to_numpy()
        )
    else:
        cell_type_mask = np.ones(adata.n_obs, dtype=bool)

    allowed_statuses = parse_list(args.allowed_statuses)

    if allowed_statuses:
        status_mask = (
            adata.obs[args.status_key].astype(str).isin(allowed_statuses).to_numpy()
        )
    else:
        status_mask = np.ones(adata.n_obs, dtype=bool)

    adata = adata[cell_type_mask & status_mask].copy()

    if adata.n_obs == 0:
        raise ValueError("No cells remain after cell-type and status filtering.")

    if args.cell_type_filter:
        print("Exact cell type:", args.cell_type)
    else:
        print("Cell-type filter disabled; retaining all PBMC annotations.")

    print("Cells after cell-type/status filtering:", adata.n_obs)
    if args.status_key in adata.obs:
        print("Status counts:")
        print(adata.obs[args.status_key].astype(str).value_counts())

    adata = cap_cells_stratified(
        adata,
        max_cells=args.max_cells,
        strata_keys=parse_list(args.sampling_strata),
        seed=args.seed,
    )

    adata, totals_before, totals_after, library_summary = apply_library_size_correction(
        adata,
        mode=args.library_size_mode,
        target_quantile=args.library_size_target_quantile,
        sigma_threshold=args.library_size_sigma,
        drop_below_target=args.drop_below_library_target,
        seed=args.seed,
    )

    print("Library-size correction:", library_summary)

    save_library_size_plot(
        totals_before,
        totals_after,
        f"{prefix}_library_size_correction.pdf",
    )

    selected_cells = adata.obs.copy()
    selected_cells.insert(0, "cell_id", adata.obs_names.astype(str))
    selected_cells.to_csv(
        f"{prefix}_selected_cells.csv.gz",
        index=False,
        compression="gzip",
    )

    adata, min_detection_cells = filter_genes_by_detection(
        adata,
        min_detection_fraction=args.min_detection_fraction,
        min_cells_per_gene=args.min_cells_per_gene,
    )

    adata = drop_nuisance_genes(
        adata,
        exclude_nuisance_genes=args.exclude_nuisance_genes,
        exclude_receptor_genes=args.exclude_receptor_genes,
    )

    if adata.n_vars < 2:
        raise ValueError("Fewer than two genes remain after gene filtering.")

    hvg_source = adata.copy()

    sc.pp.highly_variable_genes(
        hvg_source,
        n_top_genes=min(int(args.n_top_genes), hvg_source.n_vars),
        flavor="seurat_v3",
        subset=False,
    )

    hvg_mask = hvg_source.var["highly_variable"].to_numpy()
    hvg_names = hvg_source.var_names[hvg_mask].to_numpy()

    if hvg_names.size < 2:
        raise ValueError("Fewer than two highly variable genes were selected.")

    raw_hvg_int = dense_int_counts(adata[:, hvg_mask].X)
    raw_hvg = raw_hvg_int.astype(np.float32)

    transformed = adata[:, hvg_mask].copy()
    sc.pp.normalize_total(transformed, target_sum=1e4)
    sc.pp.log1p(transformed)

    if sparse.issparse(transformed.X):
        transformed_hvg = transformed.X.toarray().astype(np.float32)
    else:
        transformed_hvg = np.asarray(transformed.X).astype(np.float32)

    transformed_centered = transformed_hvg - transformed_hvg.mean(
        axis=0,
        keepdims=True,
    )
    transformed_std = transformed_centered.std(axis=0, ddof=1)
    transformed_std[transformed_std == 0] = 1.0
    transformed_z = transformed_centered / transformed_std

    corr_transformed = (transformed_z.T @ transformed_z) / (transformed_z.shape[0] - 1)
    corr_transformed = np.clip(corr_transformed, -1.0, 1.0).astype(np.float32)

    raw_centered = raw_hvg - raw_hvg.mean(axis=0, keepdims=True)
    raw_std = raw_centered.std(axis=0, ddof=1)
    raw_std[raw_std == 0] = 1.0
    raw_z = raw_centered / raw_std
    corr_raw = (raw_z.T @ raw_z) / (raw_z.shape[0] - 1)
    corr_raw = np.clip(corr_raw, -1.0, 1.0).astype(np.float32)

    (
        selected_i,
        selected_j,
        selected_corr,
        selected_bin,
        bin_edges,
    ) = sample_gene_pairs(
        corr_transformed,
        n_bins=args.n_bins,
        pairs_per_bin=args.pairs_per_bin,
        sampling_mode=args.pair_sampling,
        seed=args.seed,
        top_pairs=args.top_pairs,
        tail_quantile=args.tail_quantile,
    )

    selected_corr_raw = corr_raw[selected_i, selected_j].astype(np.float32)
    selected_abs_corr = np.abs(selected_corr).astype(np.float32)
    gene1 = hvg_names[selected_i]
    gene2 = hvg_names[selected_j]

    fit_indices = np.unique(np.concatenate([selected_i, selected_j])).astype(np.int64)
    fit_counts = raw_hvg_int[:, fit_indices]

    fitted = fit_marginals(
        fit_counts,
        marginal_model=args.marginal_model,
        max_iterations=args.mle_max_iterations,
        tolerance=args.mle_tolerance,
    )

    n_hvgs = len(hvg_names)
    mean = np.full(n_hvgs, np.nan, dtype=np.float64)
    concentration = np.full(n_hvgs, np.nan, dtype=np.float64)
    alpha_zi_probability = np.full(n_hvgs, np.nan, dtype=np.float64)
    negative_log_likelihood = np.full(n_hvgs, np.nan, dtype=np.float64)
    moment_concentration = np.full(n_hvgs, np.nan, dtype=np.float64)
    fit_converged = np.zeros(n_hvgs, dtype=bool)
    fit_iterations = np.full(n_hvgs, -1, dtype=np.int32)
    fit_message = np.full(n_hvgs, "", dtype=object)

    for local_index, gene_index in enumerate(fit_indices):
        result = fitted[local_index]
        mean[gene_index] = result["mean"]
        concentration[gene_index] = result["concentration"]
        alpha_zi_probability[gene_index] = result["alpha_zi_probability"]
        negative_log_likelihood[gene_index] = result["negative_log_likelihood"]
        moment_concentration[gene_index] = result["moment_concentration"]
        fit_converged[gene_index] = result["converged"]
        fit_iterations[gene_index] = result["iterations"]
        fit_message[gene_index] = result["message"]

    fit_chi2 = np.full(n_hvgs, np.nan, dtype=np.float64)
    fit_dof = np.full(n_hvgs, -1, dtype=np.int32)
    fit_reduced_chi2 = np.full(n_hvgs, np.nan, dtype=np.float64)
    fit_cdf_max_abs = np.full(n_hvgs, np.nan, dtype=np.float64)

    diagnostic_rng = np.random.default_rng(int(args.seed) + 1)

    if int(args.fit_eval_cells) > 0 and fit_counts.shape[0] > int(args.fit_eval_cells):
        fit_eval_indices = np.sort(
            diagnostic_rng.choice(
                fit_counts.shape[0],
                size=int(args.fit_eval_cells),
                replace=False,
            )
        )
    else:
        fit_eval_indices = np.arange(fit_counts.shape[0])

    for local_index, gene_index in enumerate(
        tqdm(fit_indices, desc="Marginal fit diagnostics")
    ):
        (
            chi2_value,
            degrees_of_freedom,
            reduced_chi2,
            cdf_max_abs,
        ) = fit_diagnostics(
            x=raw_hvg_int[fit_eval_indices, gene_index],
            mean=mean[gene_index],
            concentration=concentration[gene_index],
            marginal_model=args.marginal_model,
            alpha_zi_probability=alpha_zi_probability[gene_index],
            min_expected=args.fit_min_expected,
        )

        fit_chi2[gene_index] = chi2_value
        fit_dof[gene_index] = degrees_of_freedom
        fit_reduced_chi2[gene_index] = reduced_chi2
        fit_cdf_max_abs[gene_index] = cdf_max_abs

    if args.hybrid_metric == "reduced_chi2":
        poor_fit = ~np.isfinite(fit_reduced_chi2) | (
            fit_reduced_chi2 > float(args.hybrid_reduced_chi2_threshold)
        )
    else:
        poor_fit = ~np.isfinite(fit_cdf_max_abs) | (
            fit_cdf_max_abs > float(args.hybrid_cdf_threshold)
        )

    fit_plot_dir = (
        args.fit_plot_dir
        if args.fit_plot_dir is not None
        else f"{prefix}_worst_marginal_fits"
    )

    save_worst_fit_plots(
        counts=raw_hvg_int,
        genes=hvg_names,
        mean=mean,
        concentration=concentration,
        alpha_zi_probability=alpha_zi_probability,
        reduced_chi2=fit_reduced_chi2,
        cdf_max_abs=fit_cdf_max_abs,
        fit_indices=fit_indices,
        marginal_model=args.marginal_model,
        out_dir=fit_plot_dir,
        n_plots=args.worst_fit_plots,
        metric=args.fit_plot_metric,
        clip_quantile=args.fit_plot_clip_quantile,
    )

    n_pairs = len(selected_i)
    mi_knn_raw = np.empty(n_pairs, dtype=np.float32)
    mi_knn_transformed = np.empty(n_pairs, dtype=np.float32)
    mi_mimiq_fitted = np.empty(n_pairs, dtype=np.float32)
    mi_mimiq_empirical = np.empty(n_pairs, dtype=np.float32)
    mi_mimiq_hybrid = np.empty(n_pairs, dtype=np.float32)
    hybrid_uses_empirical = np.empty(n_pairs, dtype=bool)

    for pair_index in tqdm(range(n_pairs), desc="Gene pairs"):
        i = int(selected_i[pair_index])
        j = int(selected_j[pair_index])
        pair_seed = int(args.seed) + pair_index * 3

        mi_knn_raw[pair_index] = symmetric_mi(
            raw_hvg[:, i],
            raw_hvg[:, j],
            random_state=pair_seed,
        )

        mi_knn_transformed[pair_index] = symmetric_mi(
            transformed_hvg[:, i],
            transformed_hvg[:, j],
            random_state=pair_seed + 1,
        )

        pair_counts = raw_hvg_int[:, [i, j]]
        pair_mean = np.asarray([mean[i], mean[j]], dtype=np.float64)
        pair_concentration = np.asarray(
            [concentration[i], concentration[j]],
            dtype=np.float64,
        )

        if args.marginal_model == "nb":
            fitted_mi, _, _ = mi_negative_binomial_crossfit(
                pair_counts,
                pair_mean,
                pair_concentration,
                min_pop=int(args.min_pop),
                seed=pair_seed,
                min_expected=float(args.min_expected),
            )
        else:
            pair_alpha = np.asarray(
                [alpha_zi_probability[i], alpha_zi_probability[j]],
                dtype=np.float64,
            )

            fitted_mi, _, _ = mi_zero_inflated_negative_binomial_crossfit(
                pair_counts,
                pair_mean,
                pair_concentration,
                pair_alpha,
                min_pop=int(args.min_pop),
                seed=pair_seed,
                min_expected=float(args.min_expected),
            )

        empirical_mi, _, _ = mi_negative_binomial_crossfit(
            pair_counts,
            pair_mean,
            pair_concentration,
            min_pop=int(args.min_pop),
            seed=pair_seed,
            min_expected=float(args.min_expected),
            use_empirical_marginals=True,
            empirical_pseudocount=float(args.empirical_pseudocount),
        )

        fitted_value = float(fitted_mi[0, 1])
        empirical_value = float(empirical_mi[0, 1])
        use_empirical = bool(poor_fit[i] or poor_fit[j])

        mi_mimiq_fitted[pair_index] = fitted_value
        mi_mimiq_empirical[pair_index] = empirical_value
        mi_mimiq_hybrid[pair_index] = empirical_value if use_empirical else fitted_value
        hybrid_uses_empirical[pair_index] = use_empirical

    alpha_nb_weight = 1.0 - alpha_zi_probability

    marginals_df = pd.DataFrame(
        {
            "gene": hvg_names[fit_indices].astype(str),
            "marginal_model": args.marginal_model,
            "mean": mean[fit_indices],
            "concentration": concentration[fit_indices],
            "moment_concentration": moment_concentration[fit_indices],
            "alpha_zi_probability": alpha_zi_probability[fit_indices],
            "alpha_nb_weight": alpha_nb_weight[fit_indices],
            "negative_log_likelihood": negative_log_likelihood[fit_indices],
            "fit_converged": fit_converged[fit_indices],
            "fit_iterations": fit_iterations[fit_indices],
            "fit_message": fit_message[fit_indices],
            "fit_chi2": fit_chi2[fit_indices],
            "fit_dof": fit_dof[fit_indices],
            "fit_reduced_chi2": fit_reduced_chi2[fit_indices],
            "fit_cdf_max_abs": fit_cdf_max_abs[fit_indices],
            "poor_fit": poor_fit[fit_indices],
        }
    )

    marginals_csv = (
        args.out_marginals_csv
        if args.out_marginals_csv is not None
        else f"{prefix}_marginals.csv"
    )
    marginals_df.to_csv(marginals_csv, index=False)

    metadata = {
        "h5ad": args.h5ad,
        "counts_source": counts_source,
        "cell_type_key": args.cell_type_key,
        "cell_type": args.cell_type,
        "cell_type_filter": bool(args.cell_type_filter),
        "qc_mode": args.qc_mode,
        "remove_top_gene_count_fraction": float(args.remove_top_gene_count_fraction),
        "max_cells": int(args.max_cells),
        "sampling_strata": parse_list(args.sampling_strata),
        "status_key": args.status_key,
        "allowed_statuses": allowed_statuses,
        "sample_key": sample_key,
        "n_cells_final": int(adata.n_obs),
        "n_genes_after_detection_and_nuisance_filtering": int(adata.n_vars),
        "min_detection_fraction": float(args.min_detection_fraction),
        "min_detection_cells": int(min_detection_cells),
        "min_cells_per_gene": int(args.min_cells_per_gene),
        "exclude_nuisance_genes": bool(args.exclude_nuisance_genes),
        "exclude_receptor_genes": bool(args.exclude_receptor_genes),
        "library_size_correction": library_summary,
        "n_hvgs": int(len(hvg_names)),
        "pair_sampling": args.pair_sampling,
        "top_pairs": int(args.top_pairs),
        "tail_quantile": float(args.tail_quantile),
        "n_pairs": int(n_pairs),
        "marginal_model": args.marginal_model,
        "marginal_fitter": "scipy_correct_nb2_mle",
        "hybrid_metric": args.hybrid_metric,
        "hybrid_cdf_threshold": float(args.hybrid_cdf_threshold),
        "hybrid_empirical_pairs": int(hybrid_uses_empirical.sum()),
        "hybrid_empirical_fraction": float(hybrid_uses_empirical.mean()),
    }

    with open(f"{prefix}_run_metadata.json", "w") as handle:
        json.dump(metadata, handle, indent=2, default=str)

    string_dtype = h5py.string_dtype(encoding="utf-8")

    with h5py.File(args.out_h5, "w") as output:
        output.create_dataset(
            "gene1",
            data=gene1.astype(object),
            dtype=string_dtype,
        )
        output.create_dataset(
            "gene2",
            data=gene2.astype(object),
            dtype=string_dtype,
        )
        output.create_dataset(
            "corr_transformed",
            data=selected_corr,
            dtype=np.float32,
        )
        output.create_dataset(
            "abs_corr_transformed",
            data=selected_abs_corr,
            dtype=np.float32,
        )
        output.create_dataset(
            "corr_raw_counts",
            data=selected_corr_raw,
            dtype=np.float32,
        )
        output.create_dataset(
            "corr_bin",
            data=selected_bin,
            dtype=np.int32,
        )
        output.create_dataset(
            "mi_raw_counts",
            data=mi_knn_raw,
            dtype=np.float32,
        )
        output.create_dataset(
            "mi_transformed_counts",
            data=mi_knn_transformed,
            dtype=np.float32,
        )
        output.create_dataset(
            "mi_knn_raw_counts",
            data=mi_knn_raw,
            dtype=np.float32,
        )
        output.create_dataset(
            "mi_knn_transformed_counts",
            data=mi_knn_transformed,
            dtype=np.float32,
        )
        output.create_dataset(
            "mi_mimiq_fitted",
            data=mi_mimiq_fitted,
            dtype=np.float32,
        )
        output.create_dataset(
            "mi_mimiq_parametric",
            data=mi_mimiq_fitted,
            dtype=np.float32,
        )
        output.create_dataset(
            f"mi_mimiq_{args.marginal_model}",
            data=mi_mimiq_fitted,
            dtype=np.float32,
        )
        output.create_dataset(
            "mi_mimiq_empirical",
            data=mi_mimiq_empirical,
            dtype=np.float32,
        )
        output.create_dataset(
            "mi_mimiq_hybrid",
            data=mi_mimiq_hybrid,
            dtype=np.float32,
        )
        output.create_dataset(
            "hybrid_uses_empirical",
            data=hybrid_uses_empirical,
            dtype=np.bool_,
        )
        output.create_dataset(
            "gene1_fit_reduced_chi2",
            data=fit_reduced_chi2[selected_i],
            dtype=np.float64,
        )
        output.create_dataset(
            "gene2_fit_reduced_chi2",
            data=fit_reduced_chi2[selected_j],
            dtype=np.float64,
        )
        output.create_dataset(
            "gene1_fit_cdf_max_abs",
            data=fit_cdf_max_abs[selected_i],
            dtype=np.float64,
        )
        output.create_dataset(
            "gene2_fit_cdf_max_abs",
            data=fit_cdf_max_abs[selected_j],
            dtype=np.float64,
        )
        output.create_dataset("bin_edges", data=bin_edges, dtype=np.float32)

        marginals = output.create_group("marginals")
        marginals.create_dataset(
            "gene",
            data=hvg_names[fit_indices].astype(object),
            dtype=string_dtype,
        )
        marginals.create_dataset(
            "mean",
            data=mean[fit_indices],
            dtype=np.float64,
        )
        marginals.create_dataset(
            "concentration",
            data=concentration[fit_indices],
            dtype=np.float64,
        )
        marginals.create_dataset(
            "moment_concentration",
            data=moment_concentration[fit_indices],
            dtype=np.float64,
        )
        marginals.create_dataset(
            "alpha_zi_probability",
            data=alpha_zi_probability[fit_indices],
            dtype=np.float64,
        )
        marginals.create_dataset(
            "alpha_nb_weight",
            data=alpha_nb_weight[fit_indices],
            dtype=np.float64,
        )
        marginals.create_dataset(
            "negative_log_likelihood",
            data=negative_log_likelihood[fit_indices],
            dtype=np.float64,
        )
        marginals.create_dataset(
            "fit_converged",
            data=fit_converged[fit_indices],
            dtype=np.bool_,
        )
        marginals.create_dataset(
            "fit_iterations",
            data=fit_iterations[fit_indices],
            dtype=np.int32,
        )
        marginals.create_dataset(
            "fit_chi2",
            data=fit_chi2[fit_indices],
            dtype=np.float64,
        )
        marginals.create_dataset(
            "fit_dof",
            data=fit_dof[fit_indices],
            dtype=np.int32,
        )
        marginals.create_dataset(
            "fit_reduced_chi2",
            data=fit_reduced_chi2[fit_indices],
            dtype=np.float64,
        )
        marginals.create_dataset(
            "fit_cdf_max_abs",
            data=fit_cdf_max_abs[fit_indices],
            dtype=np.float64,
        )
        marginals.create_dataset(
            "poor_fit",
            data=poor_fit[fit_indices],
            dtype=np.bool_,
        )

        selection = output.create_group("selection")
        selection.create_dataset(
            "cell_id",
            data=adata.obs_names.astype(str).to_numpy(dtype=object),
            dtype=string_dtype,
        )

        output.attrs["n_cells"] = int(adata.n_obs)
        output.attrs["n_hvgs"] = int(len(hvg_names))
        output.attrs["pairs_saved"] = int(n_pairs)
        output.attrs["n_bins"] = int(args.n_bins)
        output.attrs["pairs_per_bin_target"] = int(args.pairs_per_bin)
        output.attrs["counts_source"] = str(counts_source)
        output.attrs["cell_type"] = str(args.cell_type)
        output.attrs["cell_type_filter"] = bool(args.cell_type_filter)
        output.attrs["qc_mode"] = str(args.qc_mode)
        output.attrs["remove_top_gene_count_fraction"] = float(
            args.remove_top_gene_count_fraction
        )
        output.attrs["max_cells"] = int(args.max_cells)
        output.attrs["sampling_strata"] = json.dumps(parse_list(args.sampling_strata))
        output.attrs["sample_key"] = str(sample_key or "")
        output.attrs["min_detection_fraction"] = float(args.min_detection_fraction)
        output.attrs["min_detection_cells"] = int(min_detection_cells)
        output.attrs["min_cells_per_gene"] = int(args.min_cells_per_gene)
        output.attrs["exclude_nuisance_genes"] = bool(args.exclude_nuisance_genes)
        output.attrs["exclude_receptor_genes"] = bool(args.exclude_receptor_genes)
        output.attrs["pair_sampling"] = str(args.pair_sampling)
        output.attrs["top_pairs"] = int(args.top_pairs)
        output.attrs["tail_quantile"] = float(args.tail_quantile)
        output.attrs["library_size_correction"] = json.dumps(library_summary)
        output.attrs["marginal_model"] = str(args.marginal_model)
        output.attrs["marginal_fitter"] = "scipy_correct_nb2_mle"
        output.attrs["alpha_definition"] = "structural-zero probability"
        output.attrs["min_pop"] = int(args.min_pop)
        output.attrs["min_expected"] = float(args.min_expected)
        output.attrs["hybrid_metric"] = str(args.hybrid_metric)
        output.attrs["hybrid_cdf_threshold"] = float(args.hybrid_cdf_threshold)
        output.attrs["hybrid_reduced_chi2_threshold"] = float(
            args.hybrid_reduced_chi2_threshold
        )

    print("Final cell count:", adata.n_obs)
    print("Marginal model:", args.marginal_model.upper())
    print(
        "Hybrid used empirical marginals for "
        f"{hybrid_uses_empirical.sum()} of {n_pairs} pairs "
        f"({100.0 * hybrid_uses_empirical.mean():.1f}%)."
    )
    print(f"Wrote {args.out_h5}")
    print(f"Wrote {marginals_csv}")
    print(f"Wrote {prefix}_run_metadata.json")
    print(f"Wrote {prefix}_library_size_correction.pdf")
    print(f"Wrote marginal-fit plots to {fit_plot_dir}")


if __name__ == "__main__":
    main()

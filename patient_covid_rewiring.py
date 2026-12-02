#!/usr/bin/env python3


import argparse
import json
import math
import os
import re
import shutil
from itertools import combinations
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import sparse
from scipy.stats import chi2, kendalltau, mannwhitneyu, rankdata, spearmanr
from tqdm import tqdm

COVID_COLOR = "#FF715B"
HEALTHY_COLOR = "#1D3557"
NEUTRAL_COLOR = "#777777"


def slugify(value):
    value = re.sub(r"[^A-Za-z0-9._-]+", "_", str(value)).strip("_")
    return value or "NA"


def parse_list(value):
    return [item.strip() for item in str(value).split(",") if item.strip()]


def bh_adjust(p_values):
    p_values = np.asarray(p_values, dtype=float)
    adjusted = np.full(p_values.shape, np.nan, dtype=float)
    finite = np.isfinite(p_values)
    if not finite.any():
        return adjusted

    values = p_values[finite]
    order = np.argsort(values)
    ranked = values[order]
    n = ranked.size
    corrected = ranked * n / np.arange(1, n + 1, dtype=float)
    corrected = np.minimum.accumulate(corrected[::-1])[::-1]
    corrected = np.clip(corrected, 0.0, 1.0)

    restored = np.empty_like(corrected)
    restored[order] = corrected
    adjusted[finite] = restored
    return adjusted


def canonicalise_edges(frame):
    frame = frame.copy()
    frame["gene1"] = frame["gene1"].astype(str)
    frame["gene2"] = frame["gene2"].astype(str)

    gene1 = frame["gene1"].to_numpy(copy=True)
    gene2 = frame["gene2"].to_numpy(copy=True)
    swap = gene1 > gene2

    frame["gene1"] = np.where(swap, gene2, gene1)
    frame["gene2"] = np.where(swap, gene1, gene2)
    frame["edge"] = frame["gene1"] + "||" + frame["gene2"]
    return frame


def symmetrise_matrix(matrix):
    matrix = np.asarray(matrix, dtype=float)
    upper = np.triu(matrix, 1)
    lower = np.tril(matrix, -1)

    upper_nonzero = np.count_nonzero(np.isfinite(upper) & (upper != 0.0))
    lower_nonzero = np.count_nonzero(np.isfinite(lower) & (lower != 0.0))
    result = upper + upper.T if upper_nonzero >= lower_nonzero else lower + lower.T
    np.fill_diagonal(result, np.diag(matrix))
    return result


def run_empirical_mimiq(counts, min_pop, min_expected, seed):
    from mimiq import mi_empirical_crossfit_trace

    result = mi_empirical_crossfit_trace(
        np.asarray(counts, dtype=np.int32),
        min_pop=int(min_pop),
        seed=int(seed),
        min_expected=float(min_expected),
        empirical_pseudocount=0.5,
        inference_pseudocount=0.0,
    )
    # The native call also returns ||M^T M||_F^2 (two-moment reference); only the trace is used here.
    mi, chi2_matrix, baseline_df, trace_removed = (
        symmetrise_matrix(value) for value in result[:4]
    )
    trace_df = baseline_df - trace_removed
    valid = (
        np.isfinite(chi2_matrix)
        & np.isfinite(baseline_df)
        & np.isfinite(trace_removed)
        & (chi2_matrix >= 0)
        & (baseline_df >= 0)
        & (trace_removed >= -1e-8)
        & (trace_removed <= baseline_df + 1e-8)
    )
    pvalue = np.full(mi.shape, np.nan, dtype=float)
    positive = valid & (trace_df > 1e-12)
    pvalue[positive] = chi2.sf(chi2_matrix[positive], trace_df[positive])
    pvalue[valid & (trace_df <= 1e-12) & (chi2_matrix == 0)] = 1.0
    return mi, chi2_matrix, baseline_df, trace_removed, pvalue


def load_metadata(analysis_root):
    path = Path(analysis_root) / "run_metadata.json"
    if not path.exists():
        raise FileNotFoundError(f"Missing metadata file: {path}")
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def resolve_analysis(metadata, analysis_root, analysis_dir, cell_type):
    analyses = metadata.get("analyses", [])

    if analysis_dir not in (None, "", "auto"):
        for entry in analyses:
            if str(entry.get("dir")) == str(analysis_dir):
                return entry
        candidate = Path(analysis_root) / str(analysis_dir)
        if candidate.is_dir():
            return {
                "analysis": "COVID_vs_Not-COVID",
                "cell_type": None if cell_type == "auto" else cell_type,
                "dir": str(analysis_dir),
                "condition_key": "covid_binary",
                "cond0": "COVID",
                "cond1": "Not-COVID",
            }
        raise ValueError(f"No metadata entry matches {analysis_dir!r}.")

    matches = [
        entry for entry in analyses if entry.get("analysis") == "COVID_vs_Not-COVID"
    ]
    if cell_type not in (None, "", "auto"):
        matches = [
            entry for entry in matches if str(entry.get("cell_type")) == str(cell_type)
        ]

    if len(matches) == 1:
        return matches[0]
    if not matches:
        raise ValueError("No COVID_vs_Not-COVID analysis is present in the metadata.")

    raise ValueError(
        "Multiple COVID analyses are present. Supply --analysis-dir. "
        f"Candidates: {[entry.get('dir') for entry in matches]}"
    )


def find_edge_files(analysis_path, analysis_entry):
    condition_key = str(analysis_entry.get("condition_key", "covid_binary"))
    cond0 = str(analysis_entry.get("cond0", "COVID"))
    cond1 = str(analysis_entry.get("cond1", "Not-COVID"))

    path0 = Path(analysis_path) / f"edges_{condition_key}_{slugify(cond0)}.csv.gz"
    path1 = Path(analysis_path) / f"edges_{condition_key}_{slugify(cond1)}.csv.gz"
    if path0.exists() and path1.exists():
        return path0, path1

    candidates = sorted(Path(analysis_path).glob("edges_*.csv.gz"))
    if len(candidates) == 2:
        return candidates[0], candidates[1]

    raise FileNotFoundError(
        f"Could not identify the two saved edge tables in {analysis_path}."
    )


def bool_column(frame, name):
    if name not in frame:
        return np.zeros(len(frame), dtype=bool)
    return frame[name].astype(bool).to_numpy()


def select_fixed_edges(edges0, edges1, mode, max_edges):
    edges0 = canonicalise_edges(edges0)
    edges1 = canonicalise_edges(edges1)

    rename0 = {
        column: f"{column}_0"
        for column in edges0.columns
        if column not in {"gene1", "gene2", "edge"}
    }
    rename1 = {
        column: f"{column}_1"
        for column in edges1.columns
        if column not in {"gene1", "gene2", "edge"}
    }
    merged = edges0.rename(columns=rename0).merge(
        edges1.rename(columns=rename1),
        on=["gene1", "gene2", "edge"],
        how="inner",
    )

    sig0 = bool_column(merged, "significant_0")
    sig1 = bool_column(merged, "significant_1")

    if mode == "all":
        selected = merged.copy()
    elif mode == "sig_either":
        selected = merged[sig0 | sig1].copy()
    elif mode == "sig_both":
        selected = merged[sig0 & sig1].copy()
    elif mode == "top_union":
        selected = merged.copy()
    else:
        raise ValueError(f"Unknown edge mode: {mode}")

    score0 = pd.to_numeric(selected.get("mi_raw_0"), errors="coerce")
    score1 = pd.to_numeric(selected.get("mi_raw_1"), errors="coerce")
    selected["_rank_score"] = np.nanmax(
        np.column_stack([score0.to_numpy(), score1.to_numpy()]),
        axis=1,
    )

    if int(max_edges) > 0 and len(selected) > int(max_edges):
        selected = selected.nlargest(int(max_edges), "_rank_score")

    selected = selected.drop_duplicates("edge").reset_index(drop=True)
    if selected.empty:
        raise ValueError(
            "No fixed edges remain. Try --edge-set sig_either or --edge-set all."
        )
    return selected


def read_cell_ids(path):
    frame = pd.read_csv(path)
    for column in ["cell_id", "cell", "barcode", "obs_name", "index"]:
        if column in frame:
            return frame[column].astype(str).to_numpy()
    return frame.iloc[:, 0].astype(str).to_numpy()


def resolve_saved_cell_ids(analysis_root, analysis_path, selected_cells):
    candidates = []
    if selected_cells not in (None, "", "auto"):
        candidates.append(Path(selected_cells))

    candidates.extend(
        [
            Path(analysis_path) / "selected_cells.csv.gz",
            Path(analysis_path) / "selected_cells.csv",
            Path(analysis_root) / "selected_cells.csv.gz",
            Path(analysis_root) / "qc" / "qc_obs_metrics.csv.gz",
            Path(analysis_root) / "qc" / "qc_obs_metrics.csv",
        ]
    )

    for path in candidates:
        if not path.exists():
            continue
        if path.name.startswith("qc_obs_metrics"):
            frame = pd.read_csv(path, index_col=0)
            return frame.index.astype(str).to_numpy(), path
        return read_cell_ids(path), path

    return None, None


def choose_patient_key(obs, requested):
    if requested not in (None, "", "auto"):
        if requested not in obs:
            raise KeyError(f"{requested!r} is not present in adata.obs.")
        return requested

    preferred = [
        "patient_id",
        "Patient_ID",
        "patient",
        "Patient",
        "subject_id",
        "Subject_ID",
        "subject",
        "donor_id",
        "Donor_ID",
        "donor",
        "Donor",
        "individual_id",
        "individual",
        "sample_id",
        "Sample_ID",
        "sample",
        "Sample",
    ]
    for key in preferred:
        if key in obs and 2 <= obs[key].astype(str).nunique() < len(obs):
            return key

    candidates = [
        column
        for column in obs.columns
        if any(
            token in str(column).lower()
            for token in ["patient", "subject", "donor", "individual", "sample"]
        )
    ]
    raise ValueError(
        "Could not infer a patient identifier. Supply --patient-key. "
        f"Possible columns: {candidates}"
    )


def get_count_matrix(adata, counts_layer):
    if counts_layer in (None, "", "X"):
        matrix = adata.X
        source = "X"
    elif counts_layer == "auto":
        if "raw" in adata.layers:
            matrix = adata.layers["raw"]
            source = "raw"
        else:
            matrix = adata.X
            source = "X"
    else:
        if counts_layer not in adata.layers:
            raise KeyError(f"Layer {counts_layer!r} is not present.")
        matrix = adata.layers[counts_layer]
        source = counts_layer

    values = matrix.data if sparse.issparse(matrix) else np.asarray(matrix)
    if np.any(values < 0) or not np.allclose(values, np.rint(values), atol=1e-6):
        raise ValueError(f"Count source {source!r} is not integer count data.")
    return matrix, source


def thin_outlier_libraries(adata, sigma_threshold, seed):
    adata = adata.copy()
    counts = (
        adata.X.toarray().astype(np.int32, copy=False)
        if sparse.issparse(adata.X)
        else np.asarray(adata.X, dtype=np.int32)
    )
    totals = counts.sum(axis=1)
    target = int(np.median(totals))
    upper = target + float(sigma_threshold) * float(np.std(totals, ddof=1))
    rng = np.random.default_rng(int(seed))

    for index, total in enumerate(totals):
        if total > upper and total > target:
            counts[index] = rng.binomial(
                counts[index].astype(np.int64),
                float(target) / float(total),
            )
    adata.X = sparse.csr_matrix(counts)
    return adata


def prepare_adata(
    args,
    metadata,
    analysis_entry,
    analysis_root,
    analysis_path,
):
    import scanpy as sc

    adata = sc.read_h5ad(args.h5ad)
    matrix, count_source = get_count_matrix(adata, args.counts_layer)
    adata.X = matrix.copy()

    saved_ids, saved_path = resolve_saved_cell_ids(
        analysis_root,
        analysis_path,
        args.selected_cells,
    )
    if saved_ids is not None:
        matched = pd.Index(saved_ids).intersection(adata.obs_names.astype(str))
        if matched.empty:
            raise ValueError(f"No saved cell IDs from {saved_path} matched the H5AD.")
        adata = adata[matched].copy()

    broad_key = str(metadata.get("broad_key", "annotation_detailed"))
    cell_type = analysis_entry.get("cell_type")
    if cell_type not in (None, "", "auto"):
        if broad_key not in adata.obs:
            raise KeyError(f"{broad_key!r} is not present in adata.obs.")
        adata = adata[
            adata.obs[broad_key].astype(str).eq(str(cell_type)).to_numpy()
        ].copy()

    if args.status_key not in adata.obs:
        raise KeyError(f"{args.status_key!r} is not present in adata.obs.")

    healthy_values = parse_list(args.healthy_values)
    covid_values = parse_list(args.covid_values)
    eligible = healthy_values + covid_values

    if str(metadata.get("not_covid_def", "Healthy+Post")) == "Healthy+Post":
        eligible.append("Post-COVID-19")

    adata = adata[
        adata.obs[args.status_key].astype(str).isin(eligible).to_numpy()
    ].copy()

    if bool(metadata.get("binomial_thin", False)):
        adata = thin_outlier_libraries(
            adata,
            sigma_threshold=float(metadata.get("binomial_thin_sigma", 3.0)),
            seed=int(metadata.get("seed", 0)),
        )

    status = adata.obs[args.status_key].astype(str)
    keep = status.isin(healthy_values + covid_values)
    adata = adata[keep.to_numpy()].copy()
    status = adata.obs[args.status_key].astype(str)

    cohort = np.where(status.isin(covid_values), "COVID", "Healthy")
    adata.obs["patient_cohort"] = pd.Categorical(
        cohort,
        categories=["Healthy", "COVID"],
    )
    return adata, count_source, saved_path


def prepare_npz_counts(args):
    matrices = []
    observations = []
    genes = None
    healthy_values = parse_list(args.healthy_values)
    covid_values = parse_list(args.covid_values)

    for arm, path in zip(("COVID", "Not-COVID"), args.counts, strict=True):
        with np.load(path, allow_pickle=False) as data:
            current_genes = data["genes"].astype(str)
            counts = data["counts"]
            donors = data["donors"].astype(str)
            status = data["covid_status"].astype(str)
            if counts.ndim != 2 or current_genes.shape != (counts.shape[1],):
                raise ValueError(f"Invalid count/gene dimensions in {path}.")
            if donors.shape != (counts.shape[0],) or status.shape != donors.shape:
                raise ValueError(f"Invalid donor/status dimensions in {path}.")
            if genes is None:
                genes = current_genes
            elif not np.array_equal(genes, current_genes):
                raise ValueError("Both count archives must have the same gene order.")

            keep = np.isin(status, healthy_values + covid_values)
            cell_ids = (
                data["cell_ids"].astype(str)
                if "cell_ids" in data
                else np.asarray([f"{arm}:{i}" for i in range(len(donors))])
            )
            matrices.append(np.asarray(counts[keep], dtype=np.int32))
            observations.append(
                pd.DataFrame(
                    {
                        "patient_id": donors[keep],
                        args.status_key: status[keep],
                        "patient_cohort": np.where(
                            np.isin(status[keep], covid_values), "COVID", "Healthy"
                        ),
                    },
                    index=pd.Index(cell_ids[keep], name="cell_id"),
                )
            )

    obs = pd.concat(observations)
    obs["patient_cohort"] = pd.Categorical(
        obs["patient_cohort"], categories=["Healthy", "COVID"]
    )
    return np.concatenate(matrices, axis=0), obs, pd.Index(genes, name="gene")


def validate_patients(obs, patient_key, min_cells):
    table = (
        obs.groupby(patient_key, observed=True)
        .agg(
            n_cells=(patient_key, "size"),
            n_cohorts=("patient_cohort", lambda x: x.astype(str).nunique()),
            cohort=("patient_cohort", lambda x: x.astype(str).iloc[0]),
        )
        .reset_index()
        .rename(columns={patient_key: "patient"})
    )
    if (table["n_cohorts"] != 1).any():
        bad = table.loc[table["n_cohorts"] != 1, "patient"].astype(str).tolist()
        raise ValueError(
            "Some patient IDs map to multiple cohorts. Check --patient-key. "
            f"Examples: {bad[:5]}"
        )

    table = table[table["n_cells"] >= int(min_cells)].copy()
    table["patient"] = table["patient"].astype(str)

    counts = table["cohort"].value_counts()
    if counts.get("Healthy", 0) < 2 or counts.get("COVID", 0) < 2:
        raise ValueError(
            "At least two retained patients per cohort are required. "
            f"Observed: {counts.to_dict()}"
        )
    return table.sort_values(["cohort", "patient"]).reset_index(drop=True)


def calculate_patient_networks(args, matrix, obs, patient_table, patient_key, genes, edges):
    gene_index = {gene: index for index, gene in enumerate(genes)}
    edge_i = edges["gene1"].map(gene_index).to_numpy(dtype=np.int64)
    edge_j = edges["gene2"].map(gene_index).to_numpy(dtype=np.int64)

    edge_rows = []
    summary_rows = []

    for number, row in enumerate(
        tqdm(list(patient_table.itertuples(index=False)), desc="Patient networks")
    ):
        patient = str(row.patient)
        cohort = str(row.cohort)
        mask = obs[patient_key].astype(str).eq(patient).to_numpy()
        current = matrix[mask]

        if int(args.max_cells_per_patient) > 0 and current.shape[0] > int(
            args.max_cells_per_patient
        ):
            rng = np.random.default_rng(int(args.seed) + number)
            indices = np.sort(
                rng.choice(
                    current.shape[0],
                    size=int(args.max_cells_per_patient),
                    replace=False,
                )
            )
            current = current[indices]

        counts = (
            current.toarray().astype(np.int32, copy=False)
            if sparse.issparse(current)
            else np.asarray(current, dtype=np.int32)
        )
        effective_min_pop = min(
            int(args.min_pop),
            max(2, counts.shape[0] // 8),
        )
        mi, chi2_matrix, baseline_df, trace_removed, pvalue = run_empirical_mimiq(
            counts,
            min_pop=effective_min_pop,
            min_expected=args.min_expected,
            seed=int(args.seed) + 1000 + number,
        )

        frame = edges[["edge", "gene1", "gene2"]].copy()
        frame["patient"] = patient
        frame["cohort"] = cohort
        frame["n_cells"] = counts.shape[0]
        frame["min_pop"] = effective_min_pop
        frame["mi"] = mi[edge_i, edge_j]
        frame["chi2"] = chi2_matrix[edge_i, edge_j]
        frame["baseline_df"] = baseline_df[edge_i, edge_j]
        frame["trace_removed"] = trace_removed[edge_i, edge_j]
        frame["trace_dof"] = (baseline_df - trace_removed)[edge_i, edge_j]
        frame["dof"] = frame["trace_dof"]
        frame["pvalue"] = pvalue[edge_i, edge_j]
        frame["significant"] = np.isfinite(frame["pvalue"]) & (
            frame["pvalue"] <= float(args.pvalue_threshold)
        )
        edge_rows.append(frame)

        summary_rows.append(
            {
                "patient": patient,
                "cohort": cohort,
                "n_cells": counts.shape[0],
                "min_pop": effective_min_pop,
                "mean_mi": float(np.nanmean(frame["mi"])),
                "median_mi": float(np.nanmedian(frame["mi"])),
                "significant_edges": int(frame["significant"].sum()),
            }
        )

    return pd.concat(edge_rows, ignore_index=True), pd.DataFrame(summary_rows)


def permutation_test_matrix(values, labels, permutations, seed, max_exact=100000):
    values = np.asarray(values, dtype=float)
    labels = np.asarray(labels, dtype=str)
    healthy = labels == "Healthy"
    covid = labels == "COVID"

    observed = np.nanmean(values[covid], axis=0) - np.nanmean(values[healthy], axis=0)
    n_patients = len(labels)
    n_covid = int(covid.sum())
    exact_count = math.comb(n_patients, n_covid)

    exceed = np.zeros(values.shape[1], dtype=np.int64)
    valid_count = np.zeros(values.shape[1], dtype=np.int64)

    if exact_count <= int(max_exact):
        assignments = combinations(range(n_patients), n_covid)
        generated = exact_count
    else:
        rng = np.random.default_rng(int(seed))

        def random_assignments():
            for _ in range(int(permutations)):
                yield tuple(
                    np.sort(rng.choice(n_patients, size=n_covid, replace=False))
                )

        assignments = random_assignments()
        generated = int(permutations)

    for covid_indices in assignments:
        perm_covid = np.zeros(n_patients, dtype=bool)
        perm_covid[list(covid_indices)] = True
        delta = np.nanmean(values[perm_covid], axis=0) - np.nanmean(
            values[~perm_covid], axis=0
        )
        valid = np.isfinite(delta) & np.isfinite(observed)
        exceed[valid] += np.abs(delta[valid]) >= np.abs(observed[valid])
        valid_count[valid] += 1

    pvalue = np.full(observed.shape, np.nan, dtype=float)
    valid = valid_count > 0
    pvalue[valid] = (exceed[valid] + 1.0) / (valid_count[valid] + 1.0)
    return observed, pvalue, generated


def make_edge_matrix(patient_edges, patients, edge_order):
    return patient_edges.pivot(index="patient", columns="edge", values="mi").reindex(
        index=patients, columns=edge_order
    )


def make_connectivity_table(patient_edges):
    left = patient_edges[["patient", "cohort", "gene1", "mi"]].rename(
        columns={"gene1": "gene"}
    )
    right = patient_edges[["patient", "cohort", "gene2", "mi"]].rename(
        columns={"gene2": "gene"}
    )
    long = pd.concat([left, right], ignore_index=True)

    return (
        long.groupby(["patient", "cohort", "gene"], observed=True)
        .agg(
            mean_connectivity=("mi", "mean"),
            sum_connectivity=("mi", "sum"),
            degree=("mi", "size"),
        )
        .reset_index()
    )


def test_genes(connectivity, patients, labels, permutations, seed):
    genes = sorted(connectivity["gene"].astype(str).unique())
    matrix = connectivity.pivot(
        index="patient",
        columns="gene",
        values="mean_connectivity",
    ).reindex(index=patients, columns=genes)
    values = matrix.to_numpy(dtype=float)
    delta, pvalue, generated = permutation_test_matrix(
        values,
        labels,
        permutations,
        seed,
    )
    healthy = labels == "Healthy"
    covid = labels == "COVID"

    result = pd.DataFrame(
        {
            "gene": genes,
            "mean_healthy": np.nanmean(values[healthy], axis=0),
            "mean_covid": np.nanmean(values[covid], axis=0),
            "delta_covid_minus_healthy": delta,
            "pvalue": pvalue,
        }
    )
    result["qvalue"] = bh_adjust(result["pvalue"])
    result["abs_delta"] = np.abs(result["delta_covid_minus_healthy"])
    result["n_permutations"] = generated
    return result.sort_values(
        ["qvalue", "abs_delta"],
        ascending=[True, False],
        na_position="last",
    ).reset_index(drop=True)


def test_edges(edge_matrix, labels, edges, permutations, seed):
    values = edge_matrix.to_numpy(dtype=float)
    delta, pvalue, generated = permutation_test_matrix(
        values,
        labels,
        permutations,
        seed,
    )
    healthy = labels == "Healthy"
    covid = labels == "COVID"

    result = edges[["edge", "gene1", "gene2"]].copy()
    result["mean_healthy"] = np.nanmean(values[healthy], axis=0)
    result["mean_covid"] = np.nanmean(values[covid], axis=0)
    result["delta_covid_minus_healthy"] = delta
    result["pvalue"] = pvalue
    result["qvalue"] = bh_adjust(pvalue)
    result["abs_delta"] = np.abs(delta)
    result["n_permutations"] = generated
    return result.sort_values(
        ["qvalue", "abs_delta"],
        ascending=[True, False],
        na_position="last",
    ).reset_index(drop=True)


def incident_edge_indices(edges, genes):
    result = {gene: [] for gene in genes}
    for index, row in enumerate(edges.itertuples(index=False)):
        result[str(row.gene1)].append(index)
        result[str(row.gene2)].append(index)
    return {
        gene: np.asarray(indices, dtype=np.int64) for gene, indices in result.items()
    }


def calculate_rewiring(edge_matrix, patient_table, edges, genes):
    patients = patient_table["patient"].astype(str).tolist()
    labels = (
        patient_table.set_index("patient")
        .loc[patients, "cohort"]
        .astype(str)
        .to_numpy()
    )
    values = edge_matrix.loc[patients].to_numpy(dtype=float)
    healthy = labels == "Healthy"
    covid = labels == "COVID"

    mean_healthy = np.nanmean(values[healthy], axis=0)
    mean_covid = np.nanmean(values[covid], axis=0)
    cohort_delta = mean_covid - mean_healthy
    incident = incident_edge_indices(edges, genes)

    cohort_rows = []
    for gene in genes:
        indices = incident[gene]
        if len(indices) == 0:
            continue
        cohort_rows.append(
            {
                "gene": gene,
                "cohort_rewiring_score": float(
                    np.nansum(np.abs(cohort_delta[indices]))
                ),
                "cohort_signed_connectivity_difference": float(
                    np.nanmean(cohort_delta[indices])
                ),
                "degree": len(indices),
            }
        )

    patient_rows = []
    for patient_index, patient in enumerate(patients):
        cohort = labels[patient_index]
        same = labels == cohort
        same[patient_index] = False
        opposite = labels != cohort

        same_mean = np.nanmean(values[same], axis=0)
        opposite_mean = np.nanmean(values[opposite], axis=0)
        current = values[patient_index]

        same_delta = current - same_mean
        opposite_delta = current - opposite_mean

        for gene in genes:
            indices = incident[gene]
            if len(indices) == 0:
                continue
            patient_rows.append(
                {
                    "patient": patient,
                    "cohort": cohort,
                    "gene": gene,
                    "rewiring_vs_same_cohort_loo": float(
                        np.nansum(np.abs(same_delta[indices]))
                    ),
                    "rewiring_vs_opposite_cohort": float(
                        np.nansum(np.abs(opposite_delta[indices]))
                    ),
                    "signed_connectivity_vs_same_cohort_loo": float(
                        np.nanmean(same_delta[indices])
                    ),
                    "signed_connectivity_vs_opposite_cohort": float(
                        np.nanmean(opposite_delta[indices])
                    ),
                    "degree": len(indices),
                }
            )

    return pd.DataFrame(patient_rows), pd.DataFrame(cohort_rows)


def make_connectivity_matrix(connectivity, patients):
    genes = sorted(connectivity["gene"].astype(str).unique())
    matrix = connectivity.pivot(
        index="patient",
        columns="gene",
        values="mean_connectivity",
    ).reindex(index=patients, columns=genes)
    return matrix


def leave_one_patient_out_validation(
    connectivity,
    patient_table,
    top_k,
):
    """
    Select a top-k connectivity signature without the held-out patient and
    evaluate that signature in the held-out patient.

    For a held-out COVID patient, the patient-specific contrast is

        patient connectivity - training Healthy mean.

    For a held-out Healthy patient, it is

        training COVID mean - patient connectivity.

    This contrast is then multiplied by the sign of the training
    COVID-minus-Healthy effect. Positive aligned values therefore indicate
    support for the direction learned from the training patients, regardless
    of whether the gene is more connected in COVID or Healthy.
    """
    patients = patient_table["patient"].astype(str).tolist()
    cohort_map = patient_table.set_index("patient").loc[patients, "cohort"].astype(str)
    labels = cohort_map.to_numpy()
    matrix = make_connectivity_matrix(connectivity, patients)
    genes = matrix.columns.astype(str).tolist()
    values = matrix.to_numpy(dtype=float)

    patient_rows = []
    gene_rows = []
    selected_sets = {}

    for patient_index, patient in enumerate(patients):
        cohort = labels[patient_index]
        training = np.ones(len(patients), dtype=bool)
        training[patient_index] = False

        healthy_training = training & (labels == "Healthy")
        covid_training = training & (labels == "COVID")

        if healthy_training.sum() == 0 or covid_training.sum() == 0:
            raise ValueError(
                "Leave-one-patient-out validation requires at least one "
                "training patient in each cohort for every fold."
            )

        healthy_mean = np.nanmean(values[healthy_training], axis=0)
        covid_mean = np.nanmean(values[covid_training], axis=0)
        training_delta = covid_mean - healthy_mean

        patient_values = values[patient_index]

        if cohort == "COVID":
            patient_oriented = patient_values - healthy_mean
        elif cohort == "Healthy":
            patient_oriented = covid_mean - patient_values
        else:
            raise ValueError(f"Unsupported cohort: {cohort!r}")

        training_direction = np.sign(training_delta)
        aligned_effect = training_direction * patient_oriented

        selectable = (
            np.isfinite(training_delta)
            & np.isfinite(patient_oriented)
            & (training_direction != 0.0)
        )
        selectable_indices = np.flatnonzero(selectable)

        if selectable_indices.size == 0:
            raise ValueError(
                f"No finite genes were available in the fold holding out {patient}."
            )

        ordered = selectable_indices[
            np.argsort(np.abs(training_delta[selectable_indices]))[::-1]
        ]
        selected_indices = ordered[: min(int(top_k), ordered.size)]
        selected_set = {genes[index] for index in selected_indices}
        selected_sets[patient] = selected_set

        finite_aligned = np.isfinite(aligned_effect)
        percentile = np.full(len(genes), np.nan, dtype=float)
        finite_indices = np.flatnonzero(finite_aligned)

        if finite_indices.size:
            ranks = rankdata(
                aligned_effect[finite_indices],
                method="average",
            )
            percentile[finite_indices] = (ranks - 0.5) / float(finite_indices.size)

        selected_scores = aligned_effect[selected_indices]
        selected_scores = selected_scores[np.isfinite(selected_scores)]

        other_indices = np.setdiff1d(
            finite_indices,
            selected_indices,
            assume_unique=False,
        )
        other_scores = aligned_effect[other_indices]
        other_scores = other_scores[np.isfinite(other_scores)]

        if selected_scores.size and other_scores.size:
            rank_sum = mannwhitneyu(
                selected_scores,
                other_scores,
                alternative="greater",
                method="auto",
            )
            rank_enrichment_auc = float(
                rank_sum.statistic / (selected_scores.size * other_scores.size)
            )
            rank_enrichment_pvalue = float(rank_sum.pvalue)
        else:
            rank_enrichment_auc = np.nan
            rank_enrichment_pvalue = np.nan

        selected_valid = selected_indices[np.isfinite(aligned_effect[selected_indices])]

        if selected_valid.size:
            direction_concordance = float(np.mean(aligned_effect[selected_valid] > 0.0))
            signature_score = float(np.median(aligned_effect[selected_valid]))
            mean_aligned_effect = float(np.mean(aligned_effect[selected_valid]))
            mean_rank_percentile = float(np.nanmean(percentile[selected_valid]))
        else:
            direction_concordance = np.nan
            signature_score = np.nan
            mean_aligned_effect = np.nan
            mean_rank_percentile = np.nan

        if selected_valid.size >= 3:
            spearman = spearmanr(
                np.abs(training_delta[selected_valid]),
                aligned_effect[selected_valid],
                nan_policy="omit",
            )
            kendall = kendalltau(
                np.abs(training_delta[selected_valid]),
                aligned_effect[selected_valid],
                nan_policy="omit",
            )
            spearman_rho = float(spearman.statistic)
            spearman_pvalue = float(spearman.pvalue)
            kendall_tau = float(kendall.statistic)
            kendall_pvalue = float(kendall.pvalue)
        else:
            spearman_rho = np.nan
            spearman_pvalue = np.nan
            kendall_tau = np.nan
            kendall_pvalue = np.nan

        patient_rows.append(
            {
                "patient": patient,
                "cohort": cohort,
                "n_training_healthy": int(healthy_training.sum()),
                "n_training_covid": int(covid_training.sum()),
                "top_k_requested": int(top_k),
                "top_k_evaluated": int(selected_valid.size),
                "direction_concordance": direction_concordance,
                "signature_score": signature_score,
                "mean_aligned_effect": mean_aligned_effect,
                "mean_selected_rank_percentile": mean_rank_percentile,
                "rank_enrichment_auc": rank_enrichment_auc,
                "rank_enrichment_pvalue": rank_enrichment_pvalue,
                "spearman_rho_within_signature": spearman_rho,
                "spearman_pvalue_within_signature": spearman_pvalue,
                "kendall_tau_within_signature": kendall_tau,
                "kendall_pvalue_within_signature": kendall_pvalue,
                "selected_genes": ";".join(genes[index] for index in selected_indices),
            }
        )

        training_rank = np.full(len(genes), np.nan, dtype=float)
        training_rank[ordered] = np.arange(
            1,
            ordered.size + 1,
            dtype=float,
        )

        selected_mask = np.zeros(len(genes), dtype=bool)
        selected_mask[selected_indices] = True

        for gene_index, gene in enumerate(genes):
            gene_rows.append(
                {
                    "patient": patient,
                    "cohort": cohort,
                    "gene": gene,
                    "selected": bool(selected_mask[gene_index]),
                    "training_delta_covid_minus_healthy": float(
                        training_delta[gene_index]
                    ),
                    "abs_training_delta": float(abs(training_delta[gene_index])),
                    "training_rank": float(training_rank[gene_index]),
                    "patient_oriented_effect": float(patient_oriented[gene_index]),
                    "aligned_effect": float(aligned_effect[gene_index]),
                    "aligned_rank_percentile": float(percentile[gene_index]),
                }
            )

    patient_metrics = pd.DataFrame(patient_rows)
    gene_evaluations = pd.DataFrame(gene_rows)

    stability = (
        gene_evaluations.groupby("gene", observed=True)
        .agg(
            selection_count=("selected", "sum"),
            selection_fraction=("selected", "mean"),
            mean_training_rank=("training_rank", "mean"),
            median_training_rank=("training_rank", "median"),
            mean_abs_training_delta=("abs_training_delta", "mean"),
            median_aligned_effect=("aligned_effect", "median"),
            mean_aligned_effect=("aligned_effect", "mean"),
            direction_concordance_when_selected=(
                "aligned_effect",
                lambda values: (
                    float(
                        np.mean(
                            np.asarray(values, dtype=float)[
                                np.isfinite(np.asarray(values, dtype=float))
                            ]
                            > 0.0
                        )
                    )
                    if np.isfinite(np.asarray(values, dtype=float)).any()
                    else np.nan
                ),
            ),
        )
        .reset_index()
        .sort_values(
            ["selection_fraction", "mean_abs_training_delta"],
            ascending=[False, False],
        )
        .reset_index(drop=True)
    )

    jaccard_rows = []
    for patient_a, patient_b in combinations(patients, 2):
        set_a = selected_sets[patient_a]
        set_b = selected_sets[patient_b]
        union = set_a | set_b
        intersection = set_a & set_b
        jaccard_rows.append(
            {
                "patient_a": patient_a,
                "cohort_a": cohort_map.loc[patient_a],
                "patient_b": patient_b,
                "cohort_b": cohort_map.loc[patient_b],
                "intersection": len(intersection),
                "union": len(union),
                "jaccard": (len(intersection) / len(union) if union else np.nan),
            }
        )

    jaccard = pd.DataFrame(jaccard_rows)

    return patient_metrics, gene_evaluations, stability, jaccard


def plot_loo_validation_summary(
    patient_metrics,
    stability,
    frequency_genes,
    path,
):
    palette = {
        "Healthy": HEALTHY_COLOR,
        "COVID": COVID_COLOR,
    }

    fig, axes = plt.subplots(2, 2, figsize=(14, 11))

    panels = [
        (
            axes[0, 0],
            "signature_score",
            "Held-out signature score",
            0.0,
            "A",
        ),
        (
            axes[0, 1],
            "direction_concordance",
            "Direction concordance",
            0.5,
            "B",
        ),
        (
            axes[1, 0],
            "rank_enrichment_auc",
            "Rank-enrichment AUC",
            0.5,
            "C",
        ),
    ]

    for ax, column, ylabel, reference, panel in panels:
        if np.isfinite(patient_metrics[column]).any():
            sns.boxplot(
                data=patient_metrics,
                x="cohort",
                y=column,
                order=["Healthy", "COVID"],
                hue="cohort",
                hue_order=["Healthy", "COVID"],
                palette=palette,
                dodge=False,
                fliersize=0,
                linewidth=1.5,
                ax=ax,
            )
            sns.stripplot(
                data=patient_metrics,
                x="cohort",
                y=column,
                order=["Healthy", "COVID"],
                hue="cohort",
                hue_order=["Healthy", "COVID"],
                palette=palette,
                dodge=False,
                jitter=0.18,
                size=6,
                edgecolor="white",
                linewidth=0.5,
                ax=ax,
            )
        else:
            ax.set_xticks([0, 1], ["Healthy", "COVID"])
            ax.text(0.5, 0.5, "Not estimable", transform=ax.transAxes, ha="center", va="center")
        legend = ax.get_legend()
        if legend is not None:
            legend.remove()
        ax.axhline(
            reference,
            linestyle="--",
            color="gray",
            linewidth=1.5,
        )
        ax.set_xlabel("")
        ax.set_ylabel(ylabel)
        ax.text(
            0.02,
            0.98,
            panel,
            transform=ax.transAxes,
            ha="left",
            va="top",
            fontsize=20,
        )

    top = stability.head(int(frequency_genes)).sort_values(
        ["selection_fraction", "mean_abs_training_delta"],
        ascending=[True, True],
    )

    axes[1, 1].barh(
        top["gene"],
        top["selection_fraction"],
        color=NEUTRAL_COLOR,
    )
    axes[1, 1].set_xlim(0.0, 1.0)
    axes[1, 1].set_xlabel("Leave-one-patient-out selection frequency")
    axes[1, 1].set_ylabel("Gene")
    axes[1, 1].text(
        0.02,
        0.98,
        "D",
        transform=axes[1, 1].transAxes,
        ha="left",
        va="top",
        fontsize=20,
    )

    save_figure(fig, path)


def plot_loo_selection_heatmap(
    gene_evaluations,
    patient_table,
    stability,
    frequency_genes,
    path,
):
    top_genes = stability.head(int(frequency_genes))["gene"].astype(str).tolist()
    patient_order = (
        patient_table.sort_values(["cohort", "patient"])["patient"].astype(str).tolist()
    )

    matrix = (
        gene_evaluations[gene_evaluations["gene"].isin(top_genes)]
        .pivot(
            index="gene",
            columns="patient",
            values="selected",
        )
        .reindex(index=top_genes, columns=patient_order)
        .astype(float)
    )

    fig, ax = plt.subplots(
        figsize=(max(10, 0.45 * len(patient_order)), max(6, 0.35 * len(top_genes)))
    )
    sns.heatmap(
        matrix,
        cmap=sns.color_palette(["white", "#333333"], as_cmap=True),
        vmin=0,
        vmax=1,
        linewidths=0.3,
        linecolor="lightgray",
        cbar=False,
        ax=ax,
    )
    ax.set_xlabel("Held-out patient")
    ax.set_ylabel("Gene")

    cohort_map = patient_table.set_index("patient")["cohort"].astype(str)
    for tick in ax.get_xticklabels():
        patient = tick.get_text()
        tick.set_color(
            HEALTHY_COLOR if cohort_map.loc[patient] == "Healthy" else COVID_COLOR
        )

    save_figure(fig, path)


def plot_loo_aligned_effect_heatmap(
    gene_evaluations,
    patient_table,
    stability,
    frequency_genes,
    path,
):
    top_genes = stability.head(int(frequency_genes))["gene"].astype(str).tolist()
    patient_order = (
        patient_table.sort_values(["cohort", "patient"])["patient"].astype(str).tolist()
    )

    matrix = (
        gene_evaluations[gene_evaluations["gene"].isin(top_genes)]
        .pivot(
            index="gene",
            columns="patient",
            values="aligned_effect",
        )
        .reindex(index=top_genes, columns=patient_order)
    )

    fig, ax = plt.subplots(
        figsize=(max(10, 0.45 * len(patient_order)), max(6, 0.35 * len(top_genes)))
    )
    sns.heatmap(
        matrix,
        cmap="vlag",
        center=0.0,
        linewidths=0.2,
        linecolor="white",
        cbar_kws={
            "label": "Held-out aligned connectivity effect",
        },
        ax=ax,
    )
    ax.set_xlabel("Held-out patient")
    ax.set_ylabel("Gene")

    cohort_map = patient_table.set_index("patient")["cohort"].astype(str)
    for tick in ax.get_xticklabels():
        patient = tick.get_text()
        tick.set_color(
            HEALTHY_COLOR if cohort_map.loc[patient] == "Healthy" else COVID_COLOR
        )

    save_figure(fig, path)


def plot_loo_jaccard(jaccard, patient_table, path):
    patients = (
        patient_table.sort_values(["cohort", "patient"])["patient"].astype(str).tolist()
    )
    matrix = pd.DataFrame(
        np.eye(len(patients), dtype=float),
        index=patients,
        columns=patients,
    )

    for row in jaccard.itertuples(index=False):
        matrix.loc[str(row.patient_a), str(row.patient_b)] = float(row.jaccard)
        matrix.loc[str(row.patient_b), str(row.patient_a)] = float(row.jaccard)

    fig, ax = plt.subplots(figsize=(9, 8))
    sns.heatmap(
        matrix,
        cmap="viridis",
        vmin=0.0,
        vmax=1.0,
        square=True,
        cbar_kws={"label": "Top-list Jaccard similarity"},
        ax=ax,
    )
    ax.set_xlabel("Held-out patient")
    ax.set_ylabel("Held-out patient")
    save_figure(fig, path)


def save_figure(fig, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=300, bbox_inches="tight")
    fig.savefig(path.with_suffix(".png"), dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_cohort_edge_scatter(edge_tests, path):
    fig, ax = plt.subplots(figsize=(7, 7))
    ax.scatter(
        edge_tests["mean_healthy"],
        edge_tests["mean_covid"],
        s=18,
        alpha=0.45,
        linewidths=0,
        rasterized=True,
    )
    finite = np.isfinite(edge_tests["mean_healthy"]) & np.isfinite(
        edge_tests["mean_covid"]
    )
    if finite.any():
        lower = min(
            edge_tests.loc[finite, "mean_healthy"].min(),
            edge_tests.loc[finite, "mean_covid"].min(),
        )
        upper = max(
            edge_tests.loc[finite, "mean_healthy"].max(),
            edge_tests.loc[finite, "mean_covid"].max(),
        )
        ax.plot([lower, upper], [lower, upper], "--", color="gray")
    ax.set_xlabel("Mean patient MI: Healthy")
    ax.set_ylabel("Mean patient MI: COVID-19")
    save_figure(fig, path)


def plot_network_similarity(edge_matrix, patient_table, path):
    order = patient_table.sort_values(["cohort", "patient"])["patient"].astype(str)
    correlation = edge_matrix.T.corr(method="spearman").loc[order, order]

    fig, ax = plt.subplots(figsize=(9, 8))
    sns.heatmap(
        correlation,
        cmap="vlag",
        vmin=-1,
        vmax=1,
        square=True,
        cbar_kws={"label": "Spearman correlation of edge MI"},
        ax=ax,
    )
    ax.set_xlabel("Patient")
    ax.set_ylabel("Patient")
    save_figure(fig, path)


def plot_gene_tests(gene_tests, top_genes, path):
    frame = gene_tests.copy()
    frame["neglog10_q"] = -np.log10(
        np.maximum(frame["qvalue"].to_numpy(dtype=float), 1e-300)
    )

    fig, ax = plt.subplots(figsize=(8, 7))
    ax.scatter(
        frame["delta_covid_minus_healthy"],
        frame["neglog10_q"],
        s=22,
        alpha=0.55,
        linewidths=0,
    )
    ax.axvline(0.0, linestyle="--", color="gray")

    for row in frame[frame["gene"].isin(top_genes)].itertuples(index=False):
        ax.text(
            row.delta_covid_minus_healthy,
            row.neglog10_q,
            row.gene,
            fontsize=9,
        )

    ax.set_xlabel("Mean connectivity difference: COVID − Healthy")
    ax.set_ylabel(r"$-\log_{10}$(patient-level FDR)")
    save_figure(fig, path)


def plot_top_connectivity(connectivity, top_genes, path):
    frame = connectivity[connectivity["gene"].isin(top_genes)].copy()
    frame["gene"] = pd.Categorical(frame["gene"], categories=top_genes, ordered=True)

    fig, ax = plt.subplots(figsize=(max(10, 0.65 * len(top_genes)), 7))
    sns.boxplot(
        data=frame,
        x="gene",
        y="mean_connectivity",
        hue="cohort",
        hue_order=["Healthy", "COVID"],
        palette={"Healthy": HEALTHY_COLOR, "COVID": COVID_COLOR},
        fliersize=0,
        ax=ax,
    )
    sns.stripplot(
        data=frame,
        x="gene",
        y="mean_connectivity",
        hue="cohort",
        hue_order=["Healthy", "COVID"],
        palette={"Healthy": HEALTHY_COLOR, "COVID": COVID_COLOR},
        dodge=True,
        size=4,
        edgecolor="white",
        linewidth=0.4,
        ax=ax,
    )
    handles, labels = ax.get_legend_handles_labels()
    ax.legend(handles[:2], labels[:2], frameon=False)
    ax.tick_params(axis="x", rotation=60)
    ax.set_xlabel("Gene")
    ax.set_ylabel("Mean incident-edge MI")
    save_figure(fig, path)


def plot_patient_opposite_contrast(rewiring, gene_tests, top_genes, path):
    frame = rewiring[rewiring["gene"].isin(top_genes)].copy()
    frame["gene"] = pd.Categorical(
        frame["gene"],
        categories=top_genes,
        ordered=True,
    )

    frame["oriented_connectivity_difference"] = np.where(
        frame["cohort"].eq("COVID"),
        frame["signed_connectivity_vs_opposite_cohort"],
        -frame["signed_connectivity_vs_opposite_cohort"],
    )

    cohort_difference = gene_tests.set_index("gene")[
        "delta_covid_minus_healthy"
    ].to_dict()

    fig, ax = plt.subplots(figsize=(max(10, 0.7 * len(top_genes)), 7))

    sns.stripplot(
        data=frame,
        x="gene",
        y="oriented_connectivity_difference",
        hue="cohort",
        order=top_genes,
        hue_order=["Healthy", "COVID"],
        palette={
            "Healthy": HEALTHY_COLOR,
            "COVID": COVID_COLOR,
        },
        dodge=True,
        jitter=0.18,
        size=5,
        alpha=0.85,
        ax=ax,
    )

    for index, gene in enumerate(top_genes):
        value = cohort_difference.get(gene, np.nan)
        if np.isfinite(value):
            ax.hlines(
                value,
                index - 0.35,
                index + 0.35,
                color="black",
                linewidth=2.2,
            )

    ax.axhline(
        0.0,
        linestyle="--",
        color="gray",
        linewidth=1.5,
    )
    ax.set_xlabel("Gene")
    ax.set_ylabel("Patient connectivity difference, oriented COVID − Healthy")
    ax.tick_params(axis="x", rotation=65)
    ax.legend(frameon=False, title=None)

    save_figure(fig, path)


def plot_rewiring_scatter(rewiring, cohort_rewiring, top_genes, path):
    frame = rewiring[rewiring["gene"].isin(top_genes)].merge(
        cohort_rewiring[["gene", "cohort_rewiring_score"]],
        on="gene",
        how="left",
    )

    fig, ax = plt.subplots(figsize=(8, 7))
    for cohort, color in [("Healthy", HEALTHY_COLOR), ("COVID", COVID_COLOR)]:
        current = frame[frame["cohort"] == cohort]
        ax.scatter(
            current["cohort_rewiring_score"],
            current["rewiring_vs_opposite_cohort"],
            color=color,
            label=cohort,
            s=35,
            alpha=0.75,
        )

    for gene in top_genes:
        current = frame[frame["gene"] == gene]
        if not current.empty:
            ax.text(
                current["cohort_rewiring_score"].iloc[0],
                current["rewiring_vs_opposite_cohort"].median(),
                gene,
                fontsize=8,
            )

    ax.set_xlabel("Cohort-average rewiring score")
    ax.set_ylabel("Patient rewiring versus opposite-cohort mean")
    ax.legend(frameon=False)
    save_figure(fig, path)


def plot_connectivity_heatmap(connectivity, patient_table, top_genes, path):
    order = patient_table.sort_values(["cohort", "patient"])["patient"].astype(str)
    matrix = connectivity.pivot(
        index="patient",
        columns="gene",
        values="mean_connectivity",
    ).reindex(index=order, columns=top_genes)

    standardized = matrix.copy()
    for column in standardized:
        values = standardized[column].to_numpy(dtype=float)
        mean = np.nanmean(values)
        sd = np.nanstd(values, ddof=1)
        standardized[column] = (values - mean) / sd if sd > 0 else values - mean

    fig, ax = plt.subplots(figsize=(max(9, 0.55 * len(top_genes)), 8))
    sns.heatmap(
        standardized,
        cmap="vlag",
        center=0.0,
        cbar_kws={"label": "Patient z-score"},
        ax=ax,
    )
    ax.set_xlabel("Gene")
    ax.set_ylabel("Patient")
    save_figure(fig, path)


def plot_individual_patient(
    patient,
    cohort,
    edge_matrix,
    patient_table,
    rewiring,
    top_n,
    out_dir,
):
    cohort_map = patient_table.set_index("patient")["cohort"].astype(str)
    same = cohort_map[(cohort_map == cohort) & (cohort_map.index != patient)].index
    opposite = cohort_map[cohort_map != cohort].index

    current = edge_matrix.loc[patient]
    same_mean = edge_matrix.loc[same].mean(axis=0)
    opposite_mean = edge_matrix.loc[opposite].mean(axis=0)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for ax, reference, label in [
        (axes[0], same_mean, "Other same-cohort patients"),
        (axes[1], opposite_mean, "Opposite cohort"),
    ]:
        ax.scatter(reference, current, s=14, alpha=0.5, linewidths=0)
        finite = np.isfinite(reference) & np.isfinite(current)
        if finite.any():
            lower = min(reference[finite].min(), current[finite].min())
            upper = max(reference[finite].max(), current[finite].max())
            ax.plot([lower, upper], [lower, upper], "--", color="gray")
        ax.set_xlabel(f"{label}: mean edge MI")
        ax.set_ylabel(f"{patient}: edge MI")

    fig.suptitle(f"{patient} ({cohort})")
    save_figure(fig, Path(out_dir) / f"{slugify(patient)}_edge_scatter.pdf")

    top = (
        rewiring[rewiring["patient"] == patient]
        .nlargest(int(top_n), "rewiring_vs_opposite_cohort")
        .sort_values("rewiring_vs_opposite_cohort")
    )
    fig, ax = plt.subplots(figsize=(7, max(4, 0.28 * len(top))))
    ax.barh(
        top["gene"],
        top["rewiring_vs_opposite_cohort"],
        color=HEALTHY_COLOR if cohort == "Healthy" else COVID_COLOR,
    )
    ax.set_xlabel("Rewiring versus opposite-cohort mean")
    ax.set_ylabel("Gene")
    ax.set_title(f"{patient} ({cohort})")
    save_figure(fig, Path(out_dir) / f"{slugify(patient)}_top_rewiring.pdf")


def build_parser():
    parser = argparse.ArgumentParser()
    parser.add_argument("--h5ad")
    parser.add_argument("--analysis-root")
    parser.add_argument("--analysis-dir", default="auto")
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--counts", nargs=2, type=Path, metavar=("COVID", "CONTROL"))
    parser.add_argument("--case-edges", type=Path)
    parser.add_argument("--control-edges", type=Path)
    parser.add_argument("--render-only", action="store_true")

    parser.add_argument("--cell-type", default="auto")
    parser.add_argument("--selected-cells", default="auto")
    parser.add_argument("--patient-key", default="auto")
    parser.add_argument("--status-key", default="COVID_status")
    parser.add_argument("--counts-layer", default="X")
    parser.add_argument("--healthy-values", default="Healthy")
    parser.add_argument("--covid-values", default="COVID-19")

    parser.add_argument(
        "--edge-set",
        choices=["all", "sig_either", "sig_both", "top_union"],
        default="sig_either",
    )
    parser.add_argument("--max-edges", type=int, default=10000)
    parser.add_argument("--min-cells-per-patient", type=int, default=200)
    parser.add_argument("--max-cells-per-patient", type=int, default=0)
    parser.add_argument("--min-pop", type=int, default=25)
    parser.add_argument("--min-expected", type=float, default=5.0)
    parser.add_argument("--pvalue-threshold", type=float, default=0.05)
    parser.add_argument("--permutations", type=int, default=5000)
    parser.add_argument("--top-genes", type=int, default=20)
    parser.add_argument("--individual-top-genes", type=int, default=20)
    parser.add_argument(
        "--loo-validation",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument("--loo-top-genes", type=int, default=10)
    parser.add_argument("--loo-frequency-genes", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    return parser


def render_patient_outputs(args, out_dir, patient_table, edge_matrix, connectivity, gene_tests, edge_tests, patient_rewiring, cohort_rewiring, top_genes, loo_patient_metrics, loo_gene_evaluations, loo_stability, loo_jaccard):
    plot_dir = Path(out_dir) / "plots"
    patient_plot_dir = plot_dir / "patients"
    patient_plot_dir.mkdir(parents=True, exist_ok=True)
    np.random.seed(int(args.seed))
    patient_stems = {
        f"{slugify(patient)}_{kind}"
        for patient in patient_table["patient"].astype(str)
        for kind in ("edge_scatter", "top_rewiring")
    }
    for kind in ("edge_scatter", "top_rewiring"):
        for suffix in ("pdf", "png"):
            for old_path in patient_plot_dir.glob(f"*_{kind}.{suffix}"):
                if old_path.stem not in patient_stems:
                    old_path.unlink()

    plot_cohort_edge_scatter(edge_tests, plot_dir / "cohort_mean_edge_mi.pdf")
    plot_network_similarity(
        edge_matrix,
        patient_table,
        plot_dir / "patient_network_similarity.pdf",
    )
    plot_gene_tests(
        gene_tests,
        top_genes,
        plot_dir / "gene_connectivity_cohort_test.pdf",
    )
    plot_top_connectivity(
        connectivity,
        top_genes,
        plot_dir / "top_gene_patient_connectivity.pdf",
    )
    plot_patient_opposite_contrast(
        patient_rewiring,
        gene_tests,
        top_genes,
        plot_dir / "top_gene_patient_vs_opposite_cohort.pdf",
    )
    plot_rewiring_scatter(
        patient_rewiring,
        cohort_rewiring,
        top_genes,
        plot_dir / "patient_vs_cohort_rewiring.pdf",
    )
    plot_connectivity_heatmap(
        connectivity,
        patient_table,
        top_genes,
        plot_dir / "top_gene_connectivity_heatmap.pdf",
    )

    if args.loo_validation:
        plot_loo_validation_summary(
            loo_patient_metrics,
            loo_stability,
            args.loo_frequency_genes,
            plot_dir / "loo_signature_validation.pdf",
        )
        plot_loo_selection_heatmap(
            loo_gene_evaluations,
            patient_table,
            loo_stability,
            args.loo_frequency_genes,
            plot_dir / "loo_top_gene_selection_heatmap.pdf",
        )
        plot_loo_aligned_effect_heatmap(
            loo_gene_evaluations,
            patient_table,
            loo_stability,
            args.loo_frequency_genes,
            plot_dir / "loo_top_gene_aligned_effect_heatmap.pdf",
        )
        plot_loo_jaccard(
            loo_jaccard,
            patient_table,
            plot_dir / "loo_top_list_jaccard.pdf",
        )

    for row in patient_table.itertuples(index=False):
        plot_individual_patient(
            str(row.patient),
            str(row.cohort),
            edge_matrix,
            patient_table,
            patient_rewiring,
            args.individual_top_genes,
            patient_plot_dir,
        )

    contrast = "top_gene_patient_vs_opposite_cohort"
    for suffix in ("pdf", "png"):
        shutil.copyfile(
            plot_dir / f"{contrast}.{suffix}",
            plot_dir / f"{contrast}_samefig.{suffix}",
        )
    stems = [
        "cohort_mean_edge_mi",
        "patient_network_similarity",
        "gene_connectivity_cohort_test",
        "top_gene_patient_connectivity",
        contrast,
        f"{contrast}_samefig",
        "patient_vs_cohort_rewiring",
        "top_gene_connectivity_heatmap",
    ]
    loo_stems = [
        "loo_signature_validation",
        "loo_top_gene_selection_heatmap",
        "loo_top_gene_aligned_effect_heatmap",
        "loo_top_list_jaccard",
    ]
    if args.loo_validation:
        stems.extend(loo_stems)
    else:
        for stem in loo_stems:
            for suffix in ("pdf", "png"):
                (plot_dir / f"{stem}.{suffix}").unlink(missing_ok=True)
    generated = [
        f"plots/{stem}.{suffix}"
        for stem in stems
        for suffix in ("pdf", "png")
    ] + [
        f"plots/patients/{stem}.{suffix}"
        for stem in sorted(patient_stems)
        for suffix in ("pdf", "png")
    ]
    manifest = {
        "figures": generated,
        "patients": patient_table["patient"].astype(str).tolist(),
        "seed": int(args.seed),
        "samefig_source": f"plots/{contrast}.pdf",
    }
    (Path(out_dir) / "figure_manifest.json").write_text(json.dumps(manifest, indent=2))



def render_saved_outputs(args):
    out_dir = Path(args.out_dir)
    summary = json.loads((out_dir / "run_summary.json").read_text())
    args.loo_validation = bool(summary["loo_validation"])
    args.loo_frequency_genes = int(summary["loo_frequency_genes"])
    args.seed = int(summary.get("seed", args.seed))
    args.individual_top_genes = int(summary.get("individual_top_genes", args.individual_top_genes))
    patient_table = pd.read_csv(out_dir / "patient_cohorts.csv", dtype={"patient": str})
    edge_matrix = pd.read_csv(out_dir / "patient_edge_mi_matrix.csv.gz", index_col=0)
    edge_matrix.index = edge_matrix.index.astype(str)
    connectivity = pd.read_csv(out_dir / "patient_gene_connectivity.csv.gz", dtype={"patient": str})
    gene_tests = pd.read_csv(out_dir / "gene_connectivity_cohort_tests.csv")
    edge_tests = pd.read_csv(out_dir / "edge_mi_cohort_tests.csv.gz")
    patient_rewiring = pd.read_csv(out_dir / "patient_gene_rewiring.csv.gz", dtype={"patient": str})
    cohort_rewiring = pd.read_csv(out_dir / "cohort_gene_rewiring.csv")
    loo_patient_metrics = loo_gene_evaluations = loo_stability = loo_jaccard = None
    if args.loo_validation:
        loo_patient_metrics = pd.read_csv(out_dir / "loo_patient_signature_metrics.csv", dtype={"patient": str})
        loo_gene_evaluations = pd.read_csv(out_dir / "loo_gene_evaluations.csv.gz", dtype={"patient": str})
        loo_stability = pd.read_csv(out_dir / "loo_gene_selection_stability.csv")
        loo_jaccard = pd.read_csv(out_dir / "loo_top_list_jaccard.csv")
    top_genes = summary["top_genes"]
    render_patient_outputs(args, out_dir, patient_table, edge_matrix, connectivity, gene_tests, edge_tests, patient_rewiring, cohort_rewiring, top_genes, loo_patient_metrics, loo_gene_evaluations, loo_stability, loo_jaccard)
    print("Regenerated patient and LOO figures:", out_dir / "plots")


def main():
    parser = build_parser()
    args = parser.parse_args()
    if args.render_only:
        render_saved_outputs(args)
        return
    if bool(args.case_edges) != bool(args.control_edges):
        parser.error("--case-edges and --control-edges must be supplied together")
    if args.counts and not args.case_edges:
        parser.error("--counts requires --case-edges and --control-edges")
    if args.counts and args.h5ad:
        parser.error("Use either --counts or --h5ad")
    if not args.counts and (not args.h5ad or not args.analysis_root):
        parser.error("Supply --counts or both --h5ad and --analysis-root")

    out_dir = Path(args.out_dir)
    if args.counts:
        analysis_root = None
        analysis_entry = {"dir": None, "cell_type": args.cell_type}
        edge0_path, edge1_path = args.case_edges, args.control_edges
        matrix, obs, source_genes = prepare_npz_counts(args)
        count_source, selected_source = "processed cohort NPZ counts", None
    else:
        analysis_root = Path(args.analysis_root)
        metadata = load_metadata(analysis_root)
        analysis_entry = resolve_analysis(
            metadata,
            analysis_root,
            args.analysis_dir,
            args.cell_type,
        )
        analysis_path = analysis_root / str(analysis_entry["dir"])
        edge0_path, edge1_path = (
            (args.case_edges, args.control_edges)
            if args.case_edges
            else find_edge_files(analysis_path, analysis_entry)
        )
        adata, count_source, selected_source = prepare_adata(
            args,
            metadata,
            analysis_entry,
            analysis_root,
            analysis_path,
        )
        matrix, obs, source_genes = adata.X, adata.obs, adata.var_names

    fixed_edges = select_fixed_edges(
        pd.read_csv(edge0_path),
        pd.read_csv(edge1_path),
        args.edge_set,
        args.max_edges,
    )
    genes = sorted(
        set(fixed_edges["gene1"].astype(str)) | set(fixed_edges["gene2"].astype(str))
    )

    missing = sorted(set(genes) - set(source_genes.astype(str)))
    if missing:
        raise ValueError(
            f"{len(missing)} saved network genes are missing from the counts. "
            f"Examples: {missing[:5]}"
        )

    patient_key = choose_patient_key(obs, args.patient_key)
    patient_table = validate_patients(
        obs,
        patient_key,
        args.min_cells_per_patient,
    )
    keep_patients = patient_table["patient"].astype(str)
    keep = obs[patient_key].astype(str).isin(keep_patients).to_numpy()
    matrix = matrix[keep][:, source_genes.get_indexer(genes)]
    obs = obs.loc[keep].copy()

    patient_edges, patient_summary = calculate_patient_networks(
        args,
        matrix,
        obs,
        patient_table,
        patient_key,
        genes,
        fixed_edges,
    )

    patients = patient_table["patient"].astype(str).tolist()
    labels = (
        patient_table.set_index("patient")
        .loc[patients, "cohort"]
        .astype(str)
        .to_numpy()
    )
    edge_matrix = make_edge_matrix(
        patient_edges,
        patients,
        fixed_edges["edge"].astype(str).tolist(),
    )
    connectivity = make_connectivity_table(patient_edges)
    gene_tests = test_genes(
        connectivity,
        patients,
        labels,
        args.permutations,
        args.seed + 5000,
    )
    edge_tests = test_edges(
        edge_matrix,
        labels,
        fixed_edges,
        args.permutations,
        args.seed + 6000,
    )
    patient_rewiring, cohort_rewiring = calculate_rewiring(
        edge_matrix,
        patient_table,
        fixed_edges,
        genes,
    )
    gene_tests = gene_tests.merge(cohort_rewiring, on="gene", how="left")

    loo_patient_metrics = None
    loo_gene_evaluations = None
    loo_stability = None
    loo_jaccard = None

    if args.loo_validation:
        (
            loo_patient_metrics,
            loo_gene_evaluations,
            loo_stability,
            loo_jaccard,
        ) = leave_one_patient_out_validation(
            connectivity=connectivity,
            patient_table=patient_table,
            top_k=args.loo_top_genes,
        )

    significant = gene_tests[
        np.isfinite(gene_tests["qvalue"]) & (gene_tests["qvalue"] <= 0.05)
    ]
    source = significant if len(significant) >= args.top_genes else gene_tests
    top_genes = (
        source.sort_values(
            ["qvalue", "abs_delta"],
            ascending=[True, False],
            na_position="last",
        )
        .head(args.top_genes)["gene"]
        .astype(str)
        .tolist()
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    patient_edges.to_csv(
        out_dir / "patient_edges.csv.gz",
        index=False,
        compression="gzip",
    )
    edge_matrix.to_csv(
        out_dir / "patient_edge_mi_matrix.csv.gz",
        compression="gzip",
    )
    patient_summary.to_csv(out_dir / "patient_summary.csv", index=False)
    patient_table.to_csv(out_dir / "patient_cohorts.csv", index=False)
    connectivity.to_csv(
        out_dir / "patient_gene_connectivity.csv.gz",
        index=False,
        compression="gzip",
    )
    patient_rewiring.to_csv(
        out_dir / "patient_gene_rewiring.csv.gz",
        index=False,
        compression="gzip",
    )
    cohort_rewiring.to_csv(out_dir / "cohort_gene_rewiring.csv", index=False)
    gene_tests.to_csv(
        out_dir / "gene_connectivity_cohort_tests.csv",
        index=False,
    )
    edge_tests.to_csv(
        out_dir / "edge_mi_cohort_tests.csv.gz",
        index=False,
        compression="gzip",
    )
    fixed_edges.to_csv(
        out_dir / "fixed_edge_set.csv.gz",
        index=False,
        compression="gzip",
    )

    if args.loo_validation:
        loo_patient_metrics.to_csv(
            out_dir / "loo_patient_signature_metrics.csv",
            index=False,
        )
        loo_gene_evaluations.to_csv(
            out_dir / "loo_gene_evaluations.csv.gz",
            index=False,
            compression="gzip",
        )
        loo_stability.to_csv(
            out_dir / "loo_gene_selection_stability.csv",
            index=False,
        )
        loo_jaccard.to_csv(
            out_dir / "loo_top_list_jaccard.csv",
            index=False,
        )


    summary = {
        "h5ad": str(args.h5ad) if args.h5ad else None,
        "counts": list(map(str, args.counts)) if args.counts else None,
        "case_edges": str(edge0_path),
        "control_edges": str(edge1_path),
        "analysis_root": str(analysis_root) if analysis_root else None,
        "analysis_dir": analysis_entry["dir"],
        "cell_type": analysis_entry.get("cell_type"),
        "patient_key": patient_key,
        "count_source": count_source,
        "selected_cell_index_source": (
            str(selected_source) if selected_source is not None else None
        ),
        "n_cells": int(matrix.shape[0]),
        "n_patients": int(len(patient_table)),
        "patients_per_cohort": patient_table["cohort"].value_counts().to_dict(),
        "n_genes": len(genes),
        "n_edges": len(fixed_edges),
        "edge_set": args.edge_set,
        "top_genes": top_genes,
        "loo_validation": bool(args.loo_validation),
        "loo_top_genes": int(args.loo_top_genes),
        "loo_frequency_genes": int(args.loo_frequency_genes),
        "individual_top_genes": int(args.individual_top_genes),
        "min_cells_per_patient": int(args.min_cells_per_patient),
        "max_cells_per_patient": int(args.max_cells_per_patient),
        "permutations": int(args.permutations),
        "seed": int(args.seed),
        "empirical_pseudocount": 0.5,
        "inference_pseudocount": 0.0,
        "patient_pvalue_method": "empirical Fisher trace: chi2.sf(Q, baseline_df - trace_removed)",
        "loo_mean_direction_concordance": (
            float(loo_patient_metrics["direction_concordance"].mean())
            if args.loo_validation and np.isfinite(loo_patient_metrics["direction_concordance"]).any()
            else None
        ),
        "loo_mean_rank_enrichment_auc": (
            float(loo_patient_metrics["rank_enrichment_auc"].mean())
            if args.loo_validation and np.isfinite(loo_patient_metrics["rank_enrichment_auc"]).any()
            else None
        ),
        "loo_median_signature_score": (
            float(loo_patient_metrics["signature_score"].median())
            if args.loo_validation and np.isfinite(loo_patient_metrics["signature_score"]).any()
            else None
        ),
        "mi_mode": "cross-fitted empirical marginals",
        "note": (
            "Patients are the independent units. A fixed edge set from the "
            "saved cohort analysis is used for every patient."
        ),
    }
    with (out_dir / "run_summary.json").open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)

    render_patient_outputs(args, out_dir, patient_table, edge_matrix, connectivity, gene_tests, edge_tests, patient_rewiring, cohort_rewiring, top_genes, loo_patient_metrics, loo_gene_evaluations, loo_stability, loo_jaccard)

    print("Patient key:", patient_key)
    print(patient_table["cohort"].value_counts())
    print("Genes:", len(genes))
    print("Edges:", len(fixed_edges))
    print("Top genes:", ", ".join(top_genes))
    if args.loo_validation:
        print(
            "LOO mean direction concordance:",
            loo_patient_metrics["direction_concordance"].mean(),
        )
        print(
            "LOO mean rank-enrichment AUC:",
            loo_patient_metrics["rank_enrichment_auc"].mean(),
        )
    print("Wrote:", out_dir)


if __name__ == "__main__":
    main()

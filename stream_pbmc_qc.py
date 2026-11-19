from contextlib import contextmanager

import anndata
import h5py
import numpy as np
import pandas as pd
from scipy import sparse


def retained_features(names):
    nuisance = ("GAPDH", "ACTB", "ACTG1", "MALAT1", "B2M", "EEF1A1", "TMSB10", "TMSB4X")
    prefixes = ("RPS", "RPL", "MT-", "HBA", "HBB", "HBD", "HBE", "HBG", "HBM", "HBQ", "HBZ")
    return ~(names.str.startswith(prefixes) | names.isin(nuisance))


def stream_csc(group, pointers, block_nnz=4_000_000):
    start = 0
    while start < pointers.size - 1:
        end = int(np.searchsorted(pointers, pointers[start] + block_nnz, side="right") - 1)
        end = min(pointers.size - 1, max(start + 1, end))
        lo, hi = pointers[start], pointers[end]
        yield start, end, group["indices"][lo:hi], group["data"][lo:hi], np.diff(pointers[start:end + 1])
        start = end


def raw_annotations(path):
    backed = anndata.read_h5ad(path, backed="r")
    try:
        return backed.obs.copy(), backed.var.copy()
    finally:
        backed.file.close()


def naive_cd4_scope(obs):
    return (obs["annotation_detailed"].astype(str).eq("T CD4 naive") &
            obs["COVID_status"].astype(str).isin(("COVID-19", "Healthy", "Post-COVID-19"))).to_numpy()


def extract_csc(x, pointers, keep_columns, keep_rows, size, progress):
    if size == 0:
        raise ValueError("no counts remained for the selected PBMC cells")
    row_map = np.full(keep_rows.size, -1, dtype=np.int32)
    row_map[keep_rows] = np.arange(keep_rows.sum(), dtype=np.int32)
    lengths_new = np.zeros(keep_columns.sum(), dtype=np.int64)
    out_data = np.empty(size, dtype=x["data"].dtype)
    out_rows = np.empty(size, dtype=np.int32)
    values_ptr = col_ptr = 0
    for b, (start, end, rows, values, lengths) in enumerate(stream_csc(x, pointers)):
        col_keep = keep_columns[start:end]
        selected = np.repeat(col_keep, lengths) & (row_map[rows] >= 0) & (values > 0)
        within = np.r_[0, selected.cumsum(dtype=np.int32)]
        edges = np.r_[0, lengths.cumsum(dtype=np.int64)]
        nnz = np.diff(within[edges])[col_keep]
        n_selected = int(selected.sum())
        out_rows[values_ptr:values_ptr + n_selected] = row_map[rows[selected]]
        out_data[values_ptr:values_ptr + n_selected] = values[selected]
        lengths_new[col_ptr:col_ptr + len(nnz)] = nnz
        values_ptr += n_selected
        col_ptr += len(nnz)
        if b % 25 == 0:
            progress(f"Extracted retained counts through column {end:,}/{keep_columns.size:,}", flush=True)
    if values_ptr != size or col_ptr != len(lengths_new):
        raise ValueError("streamed matrix counts do not match the prefilter totals")
    indptr = np.r_[0, lengths_new.cumsum()]
    matrix = sparse.csc_matrix((out_data, out_rows, indptr), shape=(keep_rows.sum(), keep_columns.sum()))
    return matrix.tocsr()


def load_saved_qc_counts(path, cells_path, progress=print):
    obs, var = raw_annotations(path)
    saved_ids = pd.read_csv(cells_path, usecols=[0], dtype=str).iloc[:, 0]
    if saved_ids.empty or saved_ids.isna().any() or saved_ids.duplicated().any():
        raise ValueError("saved QC table needs one unique original cell ID in the first column per row")
    missing = ~saved_ids.isin(obs.index)
    if missing.any():
        raise ValueError(f"{missing.sum():,} saved QC cell IDs are absent from the original H5AD")
    keep_rows = obs.index.isin(saved_ids) & naive_cd4_scope(obs)
    keep_columns = retained_features(var.index.str.upper())
    progress(f"Saved QC retains {keep_rows.sum():,} eligible naive CD4 cells", flush=True)
    with h5py.File(path) as archive:
        x = archive["X"]
        pointers = x["indptr"][:]
        if pointers.size != len(var) + 1:
            raise ValueError("the original archive must store X as CSC")
        size = 0
        for b, (start, end, rows, values, lengths) in enumerate(stream_csc(x, pointers)):
            selected = np.repeat(keep_columns[start:end], lengths) & keep_rows[rows] & (values > 0)
            size += int(selected.sum())
            if b % 25 == 0:
                progress(f"Counted saved QC entries through column {end:,}/{len(var):,}", flush=True)
        matrix = extract_csc(x, pointers, keep_columns, keep_rows, size, progress)
    ad = anndata.AnnData(matrix, obs=obs.loc[keep_rows].copy(), var=var.loc[keep_columns].copy())
    return ad, (len(obs), int(keep_columns.sum()))


def filtered_original_counts(path, paper, progress=print, checkpoint=None, subtype_qc=False):
    obs, var = raw_annotations(path)
    n = len(obs)
    keep_columns = retained_features(var.index.str.upper())
    scope = naive_cd4_scope(obs) if subtype_qc else np.ones(n, dtype=bool)
    if checkpoint is not None and checkpoint.is_file():
        with np.load(checkpoint, allow_pickle=False) as saved:
            counts, detected = saved["counts"], saved["detected"]
        reuse = True
    else:
        counts = np.zeros(n)
        detected = np.zeros(n, dtype=np.int64)
        reuse = False
    with h5py.File(path) as archive:
        x = archive["X"]
        pointers = x["indptr"][:]
        if pointers.size != len(var) + 1:
            raise ValueError("the original archive must store X as CSC")
        if not reuse:
            for b, (start, end, rows, values, lengths) in enumerate(stream_csc(x, pointers)):
                keep = np.repeat(keep_columns[start:end], lengths)
                counts += np.bincount(rows[keep], weights=values[keep], minlength=n)
                detected += np.bincount(rows[keep & (values > 0)], minlength=n)
                if b % 25 == 0:
                    progress(f"QC totals through column {end:,}/{len(var):,}", flush=True)
            if checkpoint is not None:
                np.savez_compressed(checkpoint, counts=counts, detected=detected)
        basic = (counts >= 1000) & (detected >= 300)
        lo_genes, hi_genes = paper._mad_bounds(detected[scope], nmads=4, side="both", log1p=True)
        lo_counts, hi_counts = paper._mad_bounds(counts[scope], nmads=4, side="both", log1p=True)
        mad = ((detected >= max(300, lo_genes)) & (detected <= hi_genes) &
               (counts >= max(1000, lo_counts)) & (counts <= hi_counts))
        keep_rows = scope & basic & mad
        progress(f"Basic/MAD thresholds retain {keep_rows.sum():,}/{scope.sum():,} eligible cells", flush=True)
        size = int(detected[keep_rows].sum())
        matrix = extract_csc(x, pointers, keep_columns, keep_rows, size, progress)
    ad = anndata.AnnData(matrix, obs=obs.loc[keep_rows].copy(), var=var.loc[keep_columns].copy())
    return ad, (n, int(keep_columns.sum()))


@contextmanager
def replay_initial_qc(paper):
    original = paper._mad_bounds

    def bounds(values, nmads, side, log1p):
        if log1p:
            return -np.inf, np.inf
        return original(values, nmads=nmads, side=side, log1p=log1p)

    paper._mad_bounds = bounds
    try:
        yield
    finally:
        paper._mad_bounds = original


def sparse_thinning(ad, paper, seed):
    matrix = ad.X.tocsr(copy=True)
    totals = np.asarray(matrix.sum(axis=1, dtype=np.int64)).ravel()
    target = int(np.median(totals))
    sd = np.std(totals, ddof=1) if len(totals) > 1 else 0.0
    upper = float(target + 3.0 * sd)
    selected = np.flatnonzero((totals > upper) & (totals > target))
    rng = np.random.default_rng(seed)
    for i in selected:
        lo, hi = matrix.indptr[i:i + 2]
        output = paper._binomial_thin_row(matrix[i].toarray().ravel(), target, rng)
        matrix.data[lo:hi] = output[matrix.indices[lo:hi]]
    matrix.eliminate_zeros()
    ad.X = matrix
    return {"target_mode": "median", "target_total": target, "sigma_threshold": 3.0,
            "upper_bound": upper, "n_cells_thinned": int(selected.size)}

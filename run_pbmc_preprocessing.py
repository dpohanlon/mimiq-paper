import argparse
import hashlib
import importlib.util
import json
import os
from contextlib import contextmanager, nullcontext
from pathlib import Path
from time import perf_counter

os.environ.setdefault("OMP_NUM_THREADS", "6")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("KMP_USE_SHM", "0")

import anndata
import numpy as np
import pandas as pd
from scipy import sparse

from paper_counts import counts_int32
from stream_pbmc_qc import (filtered_original_counts, naive_cd4_scope, raw_annotations,
                            replay_initial_qc, retained_features, sparse_thinning)


def load_paper(path):
    spec = importlib.util.spec_from_file_location("meyer_conditions", path)
    paper = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(paper)
    return paper


def filtered_raw(path):
    backed = anndata.read_h5ad(path, backed="r")
    try:
        names = backed.var_names.str.upper()
        keep = retained_features(names)
        matrix = backed.X.to_memory()[:, keep]
        if sparse.issparse(matrix):
            matrix = matrix.tocsr(copy=False)
        return anndata.AnnData(matrix, obs=backed.obs.copy(), var=backed.var.loc[keep].copy())
    finally:
        backed.file.close()


def dump_arms(ad, genes, args):
    counts_dir = args.out / "arms"
    counts_dir.mkdir(exist_ok=True)
    info = {}
    for offset, name in enumerate(("COVID", "Not-COVID")):
        positions = np.flatnonzero(ad.obs["covid_binary"].eq(name).to_numpy())
        if positions.size > args.max_cells:
            positions = np.random.default_rng(args.seed + offset).choice(positions, size=args.max_cells, replace=False)
        arm = ad[positions, genes]
        patient = arm.obs["patient_id"]
        if patient.isna().any():
            raise ValueError(f"Missing donor labels in {name}")
        matrix = counts_int32(arm.X)
        np.savez_compressed(counts_dir / f"counts_{name}.npz", counts=matrix, genes=genes,
                            donors=patient.astype(str).to_numpy(dtype=str),
                            covid_status=arm.obs["COVID_status"].astype(str).to_numpy(dtype=str),
                            cell_ids=arm.obs_names.to_numpy(dtype=str))
        info[name] = {"cells": matrix.shape[0], "donors": int(patient.nunique()),
                      "zero_fraction": float(np.mean(matrix == 0)), "genes": len(genes)}
        print(f"Exported {name}: {info[name]}", flush=True)
    return info


def restore_cell_metadata(args, qc_path):
    obs, _ = raw_annotations(args.h5ad)
    saved_ids = pd.read_csv(qc_path, usecols=[0], dtype=str).iloc[:, 0]
    if saved_ids.empty or saved_ids.isna().any() or saved_ids.duplicated().any():
        raise ValueError("saved QC table needs unique original cell IDs in its first column")
    if not saved_ids.isin(obs.index).all():
        raise ValueError("saved QC cell IDs are absent from the original H5AD")
    obs = obs.loc[obs.index.isin(saved_ids) & naive_cd4_scope(obs)]
    for offset, name in enumerate(("COVID", "Not-COVID")):
        is_case = obs["COVID_status"].astype(str).eq("COVID-19").to_numpy()
        positions = np.flatnonzero(is_case if name == "COVID" else ~is_case)
        if positions.size > args.max_cells:
            positions = np.random.default_rng(args.seed + offset).choice(
                positions, size=args.max_cells, replace=False)
        arm = obs.iloc[positions]
        path = (args.metadata_counts[offset] if args.metadata_counts else
                args.out / "arms" / f"counts_{name}.npz")
        with np.load(path, allow_pickle=False) as archive:
            payload = {key: archive[key] for key in archive.files}
        donors = arm["patient_id"].astype(str).to_numpy(dtype=str)
        if payload["counts"].shape[0] != len(arm) or not np.array_equal(payload["donors"], donors):
            raise ValueError(f"{name} rows do not match the original QC selection and export seed")
        cell_ids = arm.index.to_numpy(dtype=str)
        if "cell_ids" in payload and not np.array_equal(payload["cell_ids"], cell_ids):
            raise ValueError(f"{name} stored cell IDs differ from the supplied QC selection")
        payload["covid_status"] = arm["COVID_status"].astype(str).to_numpy(dtype=str)
        payload["cell_ids"] = cell_ids
        temporary = path.with_suffix(".metadata.tmp.npz")
        np.savez_compressed(temporary, **payload)
        temporary.replace(path)
        print(f"Restored {name} cell metadata for {len(arm):,} saved count rows", flush=True)


@contextmanager
def sparse_scrublet_pca():
    from scanpy.preprocessing._scrublet import pipeline
    from scanpy.preprocessing._utils import _get_mean_var
    from sklearn.decomposition import PCA

    original_zscore, original_pca = pipeline.zscore, pipeline.pca

    def zscore(scrub):
        _, variance = _get_mean_var(scrub._counts_obs_norm, axis=0)
        inverse_sd = 1.0 / np.sqrt(variance)
        scrub._counts_obs_norm = scrub._counts_obs_norm.multiply(inverse_sd).tocsc()
        scrub._counts_sim_norm = scrub._counts_sim_norm.multiply(inverse_sd).tocsc()

    def pca(scrub, n_prin_comps=50, *, random_state=0, svd_solver="arpack"):
        fit = PCA(n_components=n_prin_comps, random_state=random_state, svd_solver=svd_solver)
        fitted = fit.fit(scrub._counts_obs_norm)
        scrub.set_manifold(fitted.transform(scrub._counts_obs_norm), fitted.transform(scrub._counts_sim_norm))

    pipeline.zscore, pipeline.pca = zscore, pca
    try:
        yield
    finally:
        pipeline.zscore, pipeline.pca = original_zscore, original_pca


@contextmanager
def batch_scrublet(paper, obs_key, cache, input_path):
    import scanpy as sc

    original = paper.sce.pp.scrublet
    cache.mkdir(parents=True, exist_ok=True)
    source_stat = input_path.stat()

    def per_batch(adata, *args, **kwargs):
        labels = adata.obs[obs_key]
        if labels.isna().any():
            raise ValueError(f"Missing values in Scrublet batch column {obs_key!r}")
        options = kwargs | {"batch_key": None}
        groups = adata.obs.groupby(obs_key, observed=True, sort=False).indices
        scores = np.empty(adata.n_obs, dtype=float)
        doublets = np.empty(adata.n_obs, dtype=bool)
        for index, positions in enumerate(groups.values(), start=1):
            settings = (str(input_path.resolve()), source_stat.st_size, source_stat.st_mtime_ns,
                        sc.__version__, obs_key, options, adata.obs_names[positions].tolist())
            key = hashlib.sha256(json.dumps(settings).encode()).hexdigest()
            checkpoint = cache / f"{key}.npz"
            if checkpoint.is_file():
                with np.load(checkpoint, allow_pickle=False) as saved:
                    scores[positions] = saved["scores"]
                    doublets[positions] = saved["doublets"]
                print(f"Reused Scrublet batch {index}/{len(groups)}: {len(positions):,} cells", flush=True)
            else:
                print(f"Scrublet batch {index}/{len(groups)}: {len(positions):,} cells", flush=True)
                batch = adata[positions].copy()
                original(batch, *args, **options)
                calls = batch.obs["predicted_doublet"]
                if calls.isna().any():
                    raise ValueError(f"Scrublet did not classify every cell in batch {index}")
                scores[positions] = batch.obs["doublet_score"].to_numpy(dtype=float)
                doublets[positions] = calls.to_numpy(dtype=bool)
                temporary = checkpoint.with_suffix(f".{os.getpid()}.tmp.npz")
                np.savez_compressed(temporary, scores=scores[positions], doublets=doublets[positions])
                temporary.replace(checkpoint)
        adata.obs["doublet_score"] = scores
        adata.obs["predicted_doublet"] = doublets

    paper.sce.pp.scrublet = per_batch
    try:
        yield
    finally:
        paper.sce.pp.scrublet = original


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--h5ad", type=Path, required=True)
    p.add_argument("--paper-script", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--max-cells", type=int, default=20000)
    p.add_argument("--hvg-top", type=int, default=2000)
    p.add_argument("--network-genes", type=int, default=300)
    p.add_argument("--reuse-qc", action="store_true")
    p.add_argument("--qc-cells", type=Path, help="reuse the paper's saved post-QC cell table")
    p.add_argument("--gene-from-cache", type=Path, help="reuse the ordered gene column in the paper's marginals cache")
    p.add_argument("--sparse-scrublet-pca", action="store_true")
    p.add_argument("--stream-qc", action="store_true")
    p.add_argument("--subtype-qc", action="store_true")
    p.add_argument("--scrublet-batch-key", help="run Scrublet independently for each value of this obs column")
    p.add_argument("--binomial-thin", action="store_true")
    p.add_argument("--metadata-only", action="store_true")
    p.add_argument("--metadata-counts", type=Path, nargs=2)
    args = p.parse_args()
    if args.subtype_qc and not args.stream_qc:
        p.error("--subtype-qc requires --stream-qc")
    if args.reuse_qc and args.qc_cells:
        p.error("choose --reuse-qc or --qc-cells")
    if (args.qc_cells or args.reuse_qc) and (args.subtype_qc or args.scrublet_batch_key):
        p.error("saved QC cells already determine the included cells")
    args.out.mkdir(parents=True, exist_ok=True)
    qc_path = args.qc_cells
    if args.reuse_qc:
        qc_path = args.out / "qc" / "qc_obs_metrics.csv.gz"
    if args.metadata_only:
        if qc_path is None:
            p.error("--metadata-only requires the original --qc-cells table")
        restore_cell_metadata(args, qc_path)
        return
    import scanpy as sc

    paper = load_paper(args.paper_script)
    started = perf_counter()
    sc.settings.verbosity = 2
    print(f"Reading original count matrix from {args.h5ad}", flush=True)
    if qc_path is not None:
        from stream_pbmc_qc import load_saved_qc_counts

        ad, initial = load_saved_qc_counts(args.h5ad, qc_path)
    elif args.stream_qc:
        ad, initial = filtered_original_counts(args.h5ad, paper, checkpoint=args.out / "initial_qc_metrics.npz",
                                               subtype_qc=args.subtype_qc)
    else:
        ad = filtered_raw(args.h5ad)
        initial = ad.shape
    print(f"Loaded count matrix after original feature exclusions {initial}", flush=True)
    if qc_path is None:
        pca = sparse_scrublet_pca() if args.sparse_scrublet_pca else nullcontext()
        basic_mad = replay_initial_qc(paper) if args.stream_qc else nullcontext()
        scrublet = batch_scrublet(paper, args.scrublet_batch_key, args.out / "scrublet_batches",
                                  args.h5ad) if args.scrublet_batch_key else nullcontext()
        with pca, basic_mad, scrublet:
            ad = paper.qc_filter_tcells(
                ad, sample_key=None, min_genes=300, min_counts=1000, mt_pct_hard=10.0,
                hb_pct_hard=2.0, qc_nmads=4.0, scrublet_expected_doublet_rate=0.06,
                scrublet_threshold=0.2, tcell_margin=0.05, require_cd3=True,
                out_dir=args.out / "qc", seed=args.seed,
            )
    after_qc = ad.shape
    status = ad.obs["COVID_status"].astype(str)
    eligible = ad.obs["annotation_detailed"].astype(str).eq("T CD4 naive")
    eligible &= status.isin(("COVID-19", "Healthy", "Post-COVID-19"))
    ad = ad[eligible.to_numpy()].copy()
    ad.obs["covid_binary"] = pd.Categorical(
        np.where(ad.obs["COVID_status"].eq("COVID-19"), "COVID", "Not-COVID"),
        categories=["COVID", "Not-COVID"],
    )
    print(f"Completed paper QC: {after_qc}; selected T CD4 naive: {ad.shape}", flush=True)
    thinning = sparse_thinning(ad, paper, args.seed) if args.binomial_thin else None
    if thinning is not None:
        print(f"Applied paper binomial thinning: {thinning}", flush=True)
    if args.gene_from_cache:
        genes = pd.read_csv(args.gene_from_cache, dtype={"gene": str})["gene"].to_numpy(dtype=str)
        if len(genes) < 2 or len(set(genes)) != len(genes) or not pd.Index(genes).isin(ad.var_names).all():
            raise ValueError("the marginals cache must contain the original ordered gene panel")
    else:
        genes = paper._select_genes(ad, args.hvg_top, args.network_genes)
    info = dump_arms(ad, genes, args)
    metadata = {"h5ad": str(args.h5ad), "paper_script": str(args.paper_script), "initial_after_gene_filter": initial,
                "after_qc": after_qc, "selected_before_subsampling": ad.shape, "arm_counts": info,
                "seed": args.seed, "network_genes": len(genes), "hvg_top": args.hvg_top,
                "max_cells": args.max_cells,
                "sparse_scrublet_pca": args.sparse_scrublet_pca, "stream_qc": args.stream_qc,
                "subtype_qc": args.subtype_qc,
                "scrublet_batch_key": args.scrublet_batch_key,
                "saved_qc_cells": str(qc_path) if qc_path else None,
                "saved_gene_panel": str(args.gene_from_cache) if args.gene_from_cache else None,
                "binomial_thinning": thinning,
                "scanpy": sc.__version__, "anndata": anndata.__version__, "seconds": perf_counter() - started}
    (args.out / "preprocessing.json").write_text(json.dumps(metadata, indent=2) + "\n")
    paper.run_scanpy_de_and_save(ad, args.out / "de", "T CD4 naive: COVID vs Not-COVID", "covid_binary",
                                 "COVID", "Not-COVID", max_cells=args.max_cells, seed=args.seed,
                                 method="wilcoxon")
    print("Completed original differential-expression procedure", flush=True)


if __name__ == "__main__":
    main()

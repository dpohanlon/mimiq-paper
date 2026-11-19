import argparse
import json
import os
from pathlib import Path
from time import perf_counter

os.environ.setdefault("OMP_NUM_THREADS", "8")

import mimiq
import numpy as np
import pandas as pd
from scipy.stats import chi2

from paper_counts import counts_digest, counts_int32


MIMIQ_COMMIT = "47a1dcb366bcf8f8656ab6e7d1368776fbfe6c39"


def empirical_pair_results(matrix, *, min_pop, min_expected, seed, pseudocount,
                           inference_min_pop=None, inference_pseudocount=None):
    options = {} if inference_pseudocount is None else {"inference_pseudocount": inference_pseudocount}
    mi, q, df, tau = mimiq.mi_empirical_crossfit_trace(
        matrix, min_pop=min_pop, seed=seed, min_expected=min_expected,
        empirical_pseudocount=pseudocount, inference_min_pop=inference_min_pop, **options,
    )
    upper = np.triu_indices(matrix.shape[1], 1)
    mi, q, df, tau = (item[upper] for item in (mi, q, df, tau))
    nu = df - tau
    valid = np.isfinite(q) & np.isfinite(df) & np.isfinite(tau) & (q >= 0)
    valid &= (df >= 0) & (tau >= -1e-8) & (tau <= df + 1e-8)
    degenerate = valid & (nu <= 1e-12) & (q == 0)
    trace = np.full(q.shape, np.nan)
    nominal = np.full(q.shape, np.nan)
    positive = valid & (nu > 1e-12)
    trace[positive] = chi2.sf(q[positive], nu[positive])
    trace[degenerate] = 1.0
    nominal[valid & (df > 0)] = chi2.sf(q[valid & (df > 0)], df[valid & (df > 0)])
    nominal[valid & (df == 0) & (q == 0)] = 1.0
    log_trace = np.full(q.shape, np.nan)
    with np.errstate(divide="ignore"):
        log_trace[positive] = np.log(trace[positive])
    log_trace[degenerate] = 0.0
    return upper, mi, q, df, tau, trace, nominal, log_trace


def arm_edges(counts, genes, *, min_pop, min_expected, seed, pseudocount, inference_pseudocount, alpha):
    started = perf_counter()
    ij, mi, q, df, tau, p, nominal, log_p = empirical_pair_results(
        counts, min_pop=min_pop, min_expected=min_expected, seed=seed, pseudocount=pseudocount,
        inference_pseudocount=inference_pseudocount,
    )
    left, right = genes[ij[0]], genes[ij[1]]
    swap = left > right
    threshold = np.quantile(mi[np.isfinite(mi)], 0.90)
    retained = np.isfinite(mi) & np.isfinite(p) & (p <= alpha) & (mi >= threshold)
    edges = pd.DataFrame({
        "gene1": np.where(swap, right, left), "gene2": np.where(swap, left, right),
        "mi_raw": mi, "chi2_cv": q, "dof_cv": df, "trace_removed": tau,
        "trace_dof": df - tau, "pval": p, "pval_nominal": nominal,
        "log_pval": log_p, "significant": retained, "mi_sig": np.where(retained, mi, 0.0),
    })
    diagnostics = {"rows": counts.shape[0], "genes": counts.shape[1], "pairs": len(edges),
                   "finite_p": int(np.isfinite(p).sum()), "zero_df": int((df == 0).sum()),
                   "trace_p_underflow": int((p == 0).sum()), "mi_p90": float(threshold),
                   "both_thresholds": int(retained.sum()), "elapsed_seconds": perf_counter() - started,
                   "seed": seed}
    return edges, diagnostics


def prepare_npz(paths):
    for name, path in zip(("COVID", "Not-COVID"), paths, strict=True):
        with np.load(path, allow_pickle=False) as data:
            donors = data["donors"].astype(str) if "donors" in data else None
            yield name, counts_int32(data["counts"]), data["genes"].astype(str), donors


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--counts", type=Path, nargs=2, required=True, metavar=("COVID", "CONTROL"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--min-pop", type=int, default=25)
    parser.add_argument("--min-expected", type=float, default=5.0)
    parser.add_argument("--pseudocount", type=float, default=0.5)
    parser.add_argument("--inference-pseudocount", type=float)
    parser.add_argument("--alpha", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    config = {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()}
    config["counts"] = list(map(str, args.counts))
    manifest = {"base_mimiq_commit": MIMIQ_COMMIT, "mimiq_module": mimiq.__file__, "parameters": config,
                "analytical_null": "pooled IID product marginals", "cohorts": {}}
    first_genes = None
    for index, (name, matrix, genes, donors) in enumerate(prepare_npz(args.counts)):
        if genes.shape != (matrix.shape[1],) or np.unique(genes).size != len(genes):
            raise ValueError("genes must contain a unique name for every count column")
        if donors is not None and donors.shape != (matrix.shape[0],):
            raise ValueError("donors must have one value per count row")
        if first_genes is not None and not np.array_equal(first_genes, genes):
            raise ValueError("both arms must have the same genes in the original column order")
        first_genes = genes
        frame, diagnostics = arm_edges(
            matrix, genes, min_pop=args.min_pop, min_expected=args.min_expected,
            seed=args.seed + index, pseudocount=args.pseudocount,
            inference_pseudocount=args.inference_pseudocount, alpha=args.alpha,
        )
        diagnostics["donors"] = int(np.unique(donors).size) if donors is not None else None
        diagnostics["counts_sha256"] = counts_digest(args.counts[index])
        frame.to_csv(args.out / f"edges_{name}_empirical_trace.csv.gz", index=False)
        manifest["cohorts"][name] = diagnostics
        print(f"{name}: {diagnostics}", flush=True)
    (args.out / "empirical_run.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main()

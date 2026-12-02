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


REFERENCES = ("trace", "satterthwaite")


def reference_scale_dof(df, tau, tau2, reference="trace"):
    """Scale a and dof b of the a * chi2_b reference for the cross-fit Pearson statistic.

    Under the fitted product null the statistic tends to sum_i lambda_i chi2_1, where the
    lambda_i are the eigenvalues of I - V V^T - M M^T on the df-dimensional residual space.
    With tau = tr(M M^T) and tau2 = ||M^T M||_F^2,
        sum lambda = df - tau,   sum lambda^2 = df - 2 tau + tau2.
    "satterthwaite" matches both moments; "trace" matches only the mean (a = 1).
    """
    if reference not in REFERENCES:
        raise ValueError(f"reference must be one of {REFERENCES}")
    first = df - tau
    if reference == "trace":
        return np.ones_like(first), first
    second = df - 2.0 * tau + tau2
    with np.errstate(divide="ignore", invalid="ignore"):
        return second / first, first**2 / second


def empirical_pair_statistics(matrix, *, min_pop, min_expected, seed, pseudocount,
                              inference_min_pop=None, inference_pseudocount=None):
    """Upper-triangle MI, cross-fit Pearson statistic, df, tr(MM^T) and ||M^T M||_F^2."""
    options = {} if inference_pseudocount is None else {"inference_pseudocount": inference_pseudocount}
    mi, q, df, tau, tau2 = mimiq.mi_empirical_crossfit_trace(
        matrix, min_pop=min_pop, seed=seed, min_expected=min_expected,
        empirical_pseudocount=pseudocount, inference_min_pop=inference_min_pop, **options,
    )
    upper = np.triu_indices(matrix.shape[1], 1)
    return (upper, *(item[upper] for item in (mi, q, df, tau, tau2)))


def empirical_pair_results(matrix, *, min_pop, min_expected, seed, pseudocount,
                           inference_min_pop=None, inference_pseudocount=None,
                           reference="trace"):
    upper, mi, q, df, tau, tau2 = empirical_pair_statistics(
        matrix, min_pop=min_pop, min_expected=min_expected, seed=seed, pseudocount=pseudocount,
        inference_min_pop=inference_min_pop, inference_pseudocount=inference_pseudocount,
    )
    pval, nominal, log_pval = pair_pvalues(q, df, tau, tau2, reference)
    return upper, mi, q, df, tau, pval, nominal, log_pval


def pair_pvalues(q, df, tau, tau2, reference="trace"):
    """Reference p-value, nominal chi2_df p-value and log reference p-value."""
    nu = df - tau
    valid = np.isfinite(q) & np.isfinite(df) & np.isfinite(tau) & np.isfinite(tau2) & (q >= 0)
    valid &= (df >= 0) & (tau >= -1e-8) & (tau <= df + 1e-8)
    valid &= (tau2 >= -1e-8) & (tau2 <= tau + 1e-8)
    degenerate = valid & (nu <= 1e-12) & (q == 0)
    scale, dof = reference_scale_dof(df, tau, tau2, reference)
    positive = valid & (nu > 1e-12) & (scale > 0) & (dof > 0)
    pval = np.full(q.shape, np.nan)
    nominal = np.full(q.shape, np.nan)
    pval[positive] = chi2.sf(q[positive] / scale[positive], dof[positive])
    pval[degenerate] = 1.0
    nominal[valid & (df > 0)] = chi2.sf(q[valid & (df > 0)], df[valid & (df > 0)])
    nominal[valid & (df == 0) & (q == 0)] = 1.0
    log_pval = np.full(q.shape, np.nan)
    log_pval[positive] = chi2.logsf(q[positive] / scale[positive], dof[positive])
    log_pval[degenerate] = 0.0
    return pval, nominal, log_pval


def arm_edges(counts, genes, *, min_pop, min_expected, seed, pseudocount, inference_pseudocount, alpha,
              reference="trace", marginals="empirical"):
    started = perf_counter()
    if marginals == "empirical":
        ij, mi, q, df, tau, tau2 = empirical_pair_statistics(
            counts, min_pop=min_pop, min_expected=min_expected, seed=seed, pseudocount=pseudocount,
            inference_pseudocount=inference_pseudocount,
        )
    else:
        from parametric_paper import parametric_pair_statistics  # imports pair_pvalues from here
        ij, mi, q, df, tau, tau2 = parametric_pair_statistics(
            counts, model=marginals, min_pop=min_pop, min_expected=min_expected, seed=seed,
        )
    p, nominal, log_p = pair_pvalues(q, df, tau, tau2, reference)
    scale, ref_dof = reference_scale_dof(df, tau, tau2, reference)
    left, right = genes[ij[0]], genes[ij[1]]
    swap = left > right
    threshold = np.quantile(mi[np.isfinite(mi)], 0.90)
    retained = np.isfinite(mi) & np.isfinite(p) & (p <= alpha) & (mi >= threshold)
    edges = pd.DataFrame({
        "gene1": np.where(swap, right, left), "gene2": np.where(swap, left, right),
        "mi_raw": mi, "chi2_cv": q, "dof_cv": df, "trace_removed": tau,
        "trace_dof": df - tau, "trace_squared": tau2, "reference_scale": scale,
        "reference_dof": ref_dof, "pval": p, "pval_nominal": nominal,
        "log_pval": log_p, "significant": retained, "mi_sig": np.where(retained, mi, 0.0),
    })
    diagnostics = {"rows": counts.shape[0], "genes": counts.shape[1], "pairs": len(edges),
                   "finite_p": int(np.isfinite(p).sum()), "zero_df": int((df == 0).sum()),
                   "trace_p_underflow": int((p == 0).sum()), "mi_p90": float(threshold),
                   "both_thresholds": int(retained.sum()), "elapsed_seconds": perf_counter() - started,
                   "seed": seed, "reference": reference, "marginals": marginals}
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
    parser.add_argument("--reference", choices=REFERENCES, default="trace")
    parser.add_argument("--marginals", choices=("empirical", "nb", "zinb"), default="empirical",
                        help="empirical CDFs, or ML-fitted NB/ZINB with the Fisher-information correction")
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
            reference=args.reference, marginals=args.marginals,
        )
        diagnostics["donors"] = int(np.unique(donors).size) if donors is not None else None
        diagnostics["counts_sha256"] = counts_digest(args.counts[index])
        # Downstream scripts read the empirical name; the reference is recorded in the manifest.
        suffix = "empirical_trace" if args.marginals == "empirical" else f"{args.marginals}_fisher"
        frame.to_csv(args.out / f"edges_{name}_{suffix}.csv.gz", index=False)
        manifest["cohorts"][name] = diagnostics
        print(f"{name}: {diagnostics}", flush=True)
    (args.out / "empirical_run.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main()

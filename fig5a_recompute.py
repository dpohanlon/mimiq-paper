"""Recompute the Fig. 5A MIMIQ values with and without the plug-in bias correction.

Inputs are the saved outputs of mi_data.py (historical-range ZINB run): the 700 pairs, the 50,000
selected cell IDs and the fitted ZINB marginals. kNN values are not recomputed (unchanged).
The uncorrected values are checked against the stored ones before the corrected ones are written.
"""
import argparse

import anndata as ad
import h5py
import numpy as np
import pandas as pd
import scipy.sparse as sp

import mimiq

ap = argparse.ArgumentParser()
ap.add_argument("--h5ad", required=True)
ap.add_argument("--pairs-h5", required=True)
ap.add_argument("--out-csv", required=True)
ap.add_argument("--min-pop", type=int, default=50)
ap.add_argument("--min-expected", type=float, default=5.0)
ap.add_argument("--pseudocount", type=float, default=0.5)
ap.add_argument("--seed", type=int, default=42)
args = ap.parse_args()

f = h5py.File(args.pairs_h5, "r")
dec = lambda a: np.array([x.decode() if isinstance(x, bytes) else str(x) for x in a])
cells = dec(f["selection/cell_id"][:])
gene1, gene2 = dec(f["gene1"][:]), dec(f["gene2"][:])
marg = pd.DataFrame({
    "gene": dec(f["marginals/gene"][:]),
    "mean": f["marginals/mean"][:],
    "concentration": f["marginals/concentration"][:],
    "alpha": f["marginals/alpha_zi_probability"][:],
    "poor_fit": f["marginals/poor_fit"][:],
}).set_index("gene")
stored = {k: f[k][:].astype(np.float64) for k in
          ["mi_mimiq_fitted", "mi_mimiq_empirical", "mi_mimiq_hybrid", "mi_knn_raw_counts"]}
hybrid_flag = f["hybrid_uses_empirical"][:].astype(bool)
assert f.attrs["counts_source"] == "X" and f.attrs["marginal_model"] == "zinb"
assert int(f.attrs["min_pop"]) == args.min_pop

adata = ad.read_h5ad(args.h5ad, backed="r")
genes = list(marg.index)
gidx = adata.var_names.get_indexer(genes)
cidx = adata.obs_names.get_indexer(cells)
assert (gidx >= 0).all() and (cidx >= 0).all()
order = np.argsort(cidx)
X = adata.X[np.sort(cidx)]  # backed mode needs sorted row indices
X = X.toarray() if sp.issparse(X) else np.asarray(X)
X = X[:, gidx]
inv = np.empty_like(order)
inv[order] = np.arange(order.size)
X = X[inv]  # restore the saved cell order
assert np.allclose(X, np.rint(X))
counts = np.rint(X).astype(np.int32)
col = {g: k for k, g in enumerate(genes)}
print(f"cells {counts.shape[0]}, genes {counts.shape[1]}, pairs {len(gene1)}", flush=True)


def compute(correct):
    mimiq.set_bias_correction(correct)
    fitted = np.empty(len(gene1))
    emp_old = np.empty(len(gene1))
    emp_trace = np.empty(len(gene1))
    for p, (a, b) in enumerate(zip(gene1, gene2)):
        pc = np.ascontiguousarray(counts[:, [col[a], col[b]]])
        mean = marg.loc[[a, b], "mean"].to_numpy(np.float64)
        conc = marg.loc[[a, b], "concentration"].to_numpy(np.float64)
        alpha = marg.loc[[a, b], "alpha"].to_numpy(np.float64)
        seed = args.seed + 3 * p
        fitted[p] = mimiq.mi_zero_inflated_negative_binomial_crossfit(
            pc, mean, conc, alpha, min_pop=args.min_pop, seed=seed,
            min_expected=args.min_expected)[0][0, 1]
        emp_old[p] = mimiq.mi_negative_binomial_crossfit(
            pc, mean, conc, min_pop=args.min_pop, seed=seed, min_expected=args.min_expected,
            use_empirical_marginals=True, empirical_pseudocount=args.pseudocount)[0][0, 1]
        emp_trace[p] = mimiq.mi_empirical_crossfit_trace(
            pc, min_pop=args.min_pop, seed=seed, min_expected=args.min_expected,
            empirical_pseudocount=args.pseudocount)[0][0, 1]
    return fitted, emp_old, emp_trace


fit_u, emp_u, trace_u = compute(False)
print("uncorrected vs stored (max abs diff):",
      f"fitted {np.max(np.abs(fit_u - stored['mi_mimiq_fitted'])):.2e}",
      f"empirical {np.max(np.abs(emp_u - stored['mi_mimiq_empirical'])):.2e}",
      f"trace-vs-empirical {np.max(np.abs(trace_u - emp_u)):.2e}", flush=True)
fit_c, emp_c_naive, trace_c = compute(True)
mimiq.set_bias_correction(True)

out = pd.DataFrame({
    "gene1": gene1, "gene2": gene2,
    "mi_knn_raw_counts": stored["mi_knn_raw_counts"],
    "hybrid_uses_empirical": hybrid_flag,
    "mi_mimiq_fitted_uncorrected": fit_u,
    "mi_mimiq_empirical_uncorrected": emp_u,
    "mi_mimiq_fitted": fit_c,
    "mi_mimiq_empirical": trace_c,  # nu = L - 1 - tau for empirical marginals
    "mi_mimiq_empirical_leafonly": emp_c_naive,  # nu = L - 1 only, for reference
})
out["mi_mimiq_parametric"] = out["mi_mimiq_fitted"]
out["mi_mimiq_hybrid"] = np.where(hybrid_flag, out["mi_mimiq_empirical"], out["mi_mimiq_fitted"])
out["fixed_mi"] = out["mi_knn_raw_counts"]
out.to_csv(args.out_csv, index=False)
for name in ["fitted", "empirical", "hybrid"]:
    d = out[f"mi_mimiq_{name}"] - out["fixed_mi"]
    print(f"{name}: median signed {np.median(d):.5f}, median abs {np.median(np.abs(d)):.5f}")
print("wrote", args.out_csv)

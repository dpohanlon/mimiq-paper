import argparse
import json
import os
from pathlib import Path
from time import perf_counter

os.environ.setdefault("OMP_NUM_THREADS", "6")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import matplotlib
import mimiq
import numpy as np
import pandas as pd
from scipy.stats import nbinom, norm, t

from discrete_mi import discrete_gaussian_copula_mi
from empirical_paper import REFERENCES, empirical_pair_statistics, pair_pvalues
from paper_plot_style import plot_leaf_sensitivity, plot_power, plot_type1_from_summary


RHOS = (0.0, 0.05, 0.10, 0.20, 0.50)
LEVELS = np.array([0.001, 0.01, 0.05, 0.10])
LEAVES = (20, 50, 100, 200, 500, 1000)


def simulate(n, size, shapes, probabilities, rng):
    latent = rng.standard_normal((n, len(shapes)))
    factors = rng.standard_normal((n, len(RHOS)))
    for block, rho in enumerate(RHOS):
        columns = slice(block * size, (block + 1) * size)
        latent[:, columns] *= np.sqrt(1 - rho)
        latent[:, columns] += np.sqrt(rho) * factors[:, block, None]
    u = np.clip(norm.cdf(latent), np.finfo(float).eps, 1 - np.finfo(float).eps)
    return nbinom.ppf(u, shapes, probabilities).astype(np.int32)


def model_data(n, args, rep, shape, probability, stage):
    rng = np.random.default_rng(np.random.SeedSequence([args.seed, stage, n, rep]))
    x = simulate(n, args.block_size, shape, probability, rng)
    return x, int(rng.integers(0, 2**63 - 1))


def evaluate(x, seed, leaf, pseudocount, inference_pseudocount):
    """Return MI, p-values for each reference, nominal p-values, df, trace and seconds."""
    started = perf_counter()
    _, mi, q, df, tau, tau2 = empirical_pair_statistics(
        x, min_pop=leaf, min_expected=5.0, seed=seed, pseudocount=pseudocount,
        inference_pseudocount=inference_pseudocount,
    )
    seconds = perf_counter() - started
    pvalues = {reference: pair_pvalues(q, df, tau, tau2, reference)[0] for reference in REFERENCES}
    nominal = pair_pvalues(q, df, tau, tau2)[1]
    return mi, pvalues, nominal, df, tau, seconds


def render(data, leaf_data, output, variant, reference="trace"):
    selection = data[(data.alpha == 0.05) & (data.method == f"empirical_{reference}")]
    null = selection[selection.rho == 0].pivot(index="N", columns="replicate", values="rejection")
    type1 = null.mean(axis=1)
    prefix = output / f"chi2_validation_nb_crossfit_empirical_{reference}_{variant}"
    plot_type1_from_summary(null.index, type1, null.std(axis=1, ddof=0), 0.05, prefix)
    if (type1 < 0.02).any() or (type1 > 0.085).any():
        print("The original paper axis clips one or more Type I means; see the full numeric table.", flush=True)
    power = {i: selection[selection.rho == rho].pivot(index="N", columns="replicate", values="rejection").to_numpy()
             for i, rho in enumerate(RHOS) if rho > 0}
    plot_power(null.index, power, RHOS, 0.05, prefix)
    path = output / "revision_empirical_leaf_sensitivity.csv"
    leaf_data.to_csv(path, index=False)
    plot_leaf_sensitivity(path, output / f"revision_empirical_{variant}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--block-size", type=int, default=10)
    parser.add_argument("--reps", type=int, default=16)
    parser.add_argument("--leaf-reps", type=int, default=18)
    parser.add_argument("--nmin", type=int, default=100)
    parser.add_argument("--nmax", type=int, default=100000)
    parser.add_argument("--npoints", type=int, default=18)
    parser.add_argument("--pseudocount", type=float, default=0.5)
    parser.add_argument("--inference-pseudocount", type=float)
    parser.add_argument("--variant", default="candidate")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--render-only", action="store_true")
    parser.add_argument("--reference", choices=REFERENCES, default="trace")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    results_path = args.out / "empirical_calibration_replicates.csv"
    if args.render_only:
        render(pd.read_csv(results_path), pd.read_csv(args.out / "revision_empirical_leaf_sensitivity.csv"), args.out,
               args.variant, args.reference)
        return
    panel = np.random.default_rng(np.random.SeedSequence([args.seed, 0]))
    shape = panel.uniform(1, 20, args.block_size * len(RHOS))
    probability = panel.uniform(0.05, 0.7, len(shape))
    left, right = np.triu_indices(len(shape), 1)
    same_block = left // args.block_size == right // args.block_size
    pair_rho = np.where(same_block, np.asarray(RHOS)[left // args.block_size], 0)
    groups = {rho: pair_rho == rho for rho in RHOS}
    null = groups[0.0]
    signal = ~null
    sample_sizes = np.unique(np.rint(np.geomspace(args.nmin, args.nmax, args.npoints)).astype(int))
    rows, timings, leaf_rows = [], [], []
    for n in sample_sizes:
        for rep in range(args.reps):
            x, seed = model_data(n, args, rep, shape, probability, 1)
            _, pvalues, nominal, df, tau, seconds = evaluate(x, seed, 50, args.pseudocount, args.inference_pseudocount)
            timings.append({"N": n, "replicate": rep, "seconds": seconds,
                            "median_fraction_df_removed": np.median((tau[df > 0] / df[df > 0])) if np.any(df > 0) else np.nan,
                            "null_zero_df": np.mean(df[null] == 0)})
            methods = {f"empirical_{reference}": p for reference, p in pvalues.items()}
            for method, values in (methods | {"empirical_nominal": nominal}).items():
                for rho, group in groups.items():
                    vg = values[group]
                    for alpha in LEVELS:
                        indicator = vg <= alpha
                        finite = np.isfinite(vg)
                        rows.append({"N": n, "replicate": rep, "method": method, "rho": rho, "alpha": alpha,
                                     "tests": len(vg), "finite": finite.sum(), "rejection": indicator.mean(),
                                     "rejection_positive_df": indicator[df[group] > 0].mean() if np.any(df[group] > 0) else np.nan})
        pd.DataFrame(rows).to_csv(results_path, index=False)
        pd.DataFrame(timings).to_csv(args.out / "empirical_simulation_diagnostics.csv", index=False)
        print(f"Completed empirical sample-size panel at N={n}", flush=True)
    data = pd.DataFrame(rows)
    summary = data.groupby(["N", "method", "rho", "alpha"], as_index=False).agg(
        rejection=("rejection", "mean"), sd=("rejection", "std"), reps=("rejection", "size"),
        tests=("tests", "sum"), finite=("finite", "sum"), rejection_positive_df=("rejection_positive_df", "mean"),
    )
    half_width = t.ppf(0.975, summary.reps - 1) * summary.sd / np.sqrt(summary.reps)
    summary["ci95_low"] = (summary.rejection - half_width).clip(lower=0)
    summary["ci95_high"] = (summary.rejection + half_width).clip(upper=1)
    summary.to_csv(args.out / "empirical_calibration_summary.csv", index=False)
    truth = np.array([discrete_gaussian_copula_mi(shape[i], probability[i], shape[j], probability[j], rho)
                      for i, j, rho in zip(left[signal], right[signal], pair_rho[signal])])
    for rep in range(args.leaf_reps):
        x, seed = model_data(10000, args, rep, shape, probability, 2)
        for leaf in LEAVES:
            mi, pvalues, _, df, tau, _ = evaluate(x, seed, leaf, args.pseudocount, args.inference_pseudocount)
            p = pvalues[args.reference]
            leaf_rows.append({"N": 10000, "min_pop": leaf, "replicate": rep,
                              "mi_median_absolute_error": np.median(np.abs(mi[signal] - truth)),
                              "type1_error": np.mean(p[null] <= 0.05),
                              "valid_null_fraction": np.isfinite(p[null]).mean(),
                              "zero_df_fraction": np.mean(df[null] == 0),
                              "median_trace_removed": np.median(tau[null])})
        print(f"Completed empirical leaf replicate {rep + 1}/{args.leaf_reps}", flush=True)
    render(data, pd.DataFrame(leaf_rows), args.out, args.variant, args.reference)
    metadata = vars(args) | {"out": str(args.out), "sample_sizes": sample_sizes.tolist(), "rhos": RHOS,
                             "mimiq": mimiq.__file__, "matplotlib": matplotlib.__version__, "leaves": LEAVES}
    (args.out / "empirical_simulation_run.json").write_text(json.dumps(metadata, indent=2) + "\n")


if __name__ == "__main__":
    main()

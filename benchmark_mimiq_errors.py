"""Per-pair MIMIQ errors against the exact discrete MI on the Fig. 3A benchmark design.

Repeats the Fig. 3A negative-binomial benchmark (25 genes, 10^4 observations, maximum leaf content 50,
with and without 20% zero inflation) over several seeds and records, for every gene pair, the latent
correlation, the exact discrete MI and the bias-corrected MIMIQ estimate. Used by plot_exact_mi_comparison.py.

python benchmark_mimiq_errors.py --out figures/exact_mi_comparison/mimiq_pair_errors.csv
"""
import argparse
import os

import numpy as np
import pandas as pd

os.environ.setdefault("OMP_NUM_THREADS", "8")

import mimiq
from fast_mi_plots import get_mi_estimate_nb


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="figures/exact_mi_comparison/mimiq_pair_errors.csv")
    ap.add_argument("--seeds", type=int, default=20)
    ap.add_argument("--n-genes", type=int, default=25)
    ap.add_argument("--n-samples", type=int, default=10000)
    ap.add_argument("--min-bin-content", type=int, default=50)
    args = ap.parse_args()
    assert mimiq.get_bias_correction(), "expected the bias-corrected MIMIQ build"

    rows = []
    upper = np.triu_indices(args.n_genes, 1)
    for alpha in (0.0, 0.2):
        for seed in range(args.seeds):
            np.random.seed(seed)
            mi, exact, corr, _ = get_mi_estimate_nb(
                min_bin_content=args.min_bin_content, n_genes=args.n_genes,
                n_samples=args.n_samples, alpha=alpha,
            )
            rows.append(pd.DataFrame({
                "alpha": alpha, "seed": seed, "rho": corr[upper],
                "exact_mi": exact[upper], "mimiq_mi": mi[upper],
            }))
        print(f"alpha={alpha}: done", flush=True)
    data = pd.concat(rows, ignore_index=True)
    data["mimiq_minus_exact"] = data["mimiq_mi"] - data["exact_mi"]
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    data.to_csv(args.out, index=False)
    for alpha, frame in data.groupby("alpha"):
        d = frame["mimiq_minus_exact"]
        print(f"alpha={alpha}: pairs {len(frame)}, |rho| range {frame.rho.abs().min():.2f}-{frame.rho.abs().max():.2f}, "
              f"median diff {d.median():.2e}, median |diff| {d.abs().median():.2e}")


if __name__ == "__main__":
    main()

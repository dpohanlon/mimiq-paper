import matplotlib as mpl

mpl.use("Agg")
import argparse
import colorsys
import csv
import os
import resource
import subprocess
import sys
import timeit

import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
from mimiq import (
    mi_negative_binomial,
    mi_negative_binomial_zi,
    mi_normal,
)
from fastGeneMI import mim_MM_cpp
from matplotlib import rcParams
from scipy.stats import nbinom, norm
from sklearn.feature_selection import mutual_info_regression

os.environ["OMP_NUM_THREADS"] = os.environ.get("OMP_NUM_THREADS", "8")

rcParams["axes.facecolor"] = "FFFFFF"
rcParams["savefig.facecolor"] = "FFFFFF"
rcParams["xtick.direction"] = "in"
rcParams["ytick.direction"] = "in"
rcParams.update({"figure.autolayout": True})
rcParams["figure.figsize"] = (9, 9)

np.random.seed(42)


def _peak_rss_mb():
    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return r / (1024.0**2)  # Mac -> in bytes


def nb_mean(true_r, true_p):
    return true_r * (1 - true_p) / true_p


def load_results_from_csv(csv_path):
    all_results = {}
    with open(csv_path, "r", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            if not row:
                continue

            dist = row.get("dist")
            method = row.get("method")
            if not dist or not method:
                continue

            n_genes = int(row["n_genes"])
            n_samples = int(row["n_samples"])

            mean_t = row.get("mean_seconds", None)
            if mean_t is None or mean_t == "":
                mean_t = row.get("seconds", None)
            mean_t = float(mean_t)

            se_t = row.get("se_seconds", None)
            if se_t is None or se_t == "":
                se_t = row.get("se", None)
            se_t = float(se_t) if (se_t is not None and se_t != "") else 0.0

            peak_mb = row.get("peak_rss_mb", None)
            if peak_mb is None or peak_mb == "":
                peak_mb = row.get("peak_mb", None)
            peak_mb = float(peak_mb) if (peak_mb is not None and peak_mb != "") else 0.0

            all_results.setdefault(dist, {}).setdefault(method, {}).setdefault(
                n_samples, []
            ).append((n_genes, mean_t, se_t, peak_mb))

    for dist in all_results:
        for method in all_results[dist]:
            for n_samples in all_results[dist][method]:
                all_results[dist][method][n_samples].sort(key=lambda t: t[0])

    return all_results


def gaussian_copula_corr(n_vars, n_factors=10):
    A = np.random.randn(n_vars, n_factors)
    cov = np.dot(A, A.T)
    d = np.sqrt(np.diag(cov))
    corr_matrix = cov / np.outer(d, d)
    np.fill_diagonal(corr_matrix, 1.0)
    return corr_matrix


def generate_normal_samples(n_genes, n_samples, std_dev=10.0, offset=200.0):
    n_factors = 10
    B = np.random.randn(n_genes, n_factors)
    cov_latent = np.dot(B, B.T)
    d = np.sqrt(np.diag(cov_latent))
    corr_matrix = cov_latent / np.outer(d, d)
    np.fill_diagonal(corr_matrix, 1.0)

    mean = np.zeros(n_genes)
    sigmas = np.ones(n_genes) * std_dev
    cov = corr_matrix * np.outer(sigmas, sigmas)
    samples = np.random.multivariate_normal(mean, cov, size=n_samples)
    samples += offset

    means = np.mean(samples, axis=0)
    stds = np.sqrt(np.var(samples, axis=0))
    return samples, means, stds


def generate_nb_samples(n_genes, n_samples, alpha=0.0):
    r_list = np.random.randint(2, 10, size=n_genes)
    p_list = np.random.uniform(0.7, 0.7, size=n_genes)
    corr_matrix = gaussian_copula_corr(n_genes, n_factors=10)

    mean = np.zeros(n_genes)
    z = np.random.multivariate_normal(mean, corr_matrix, size=n_samples)
    u = norm.cdf(z)
    u = np.clip(u, 1e-15, 1.0 - 1e-15)

    samples = np.zeros_like(u)
    if alpha > 0:
        for i in range(n_genes):
            ui = u[:, i]
            samples[:, i] = np.where(
                ui < alpha,
                0,
                nbinom.ppf((ui - alpha) / (1 - alpha), r_list[i], p_list[i]),
            )
    else:
        for i in range(n_genes):
            samples[:, i] = nbinom.ppf(u[:, i], r_list[i], p_list[i])

    means = nb_mean(r_list, p_list)
    return samples, means, r_list, alpha


def compute_mi_regression(matrix):
    n_cells, n_genes = matrix.shape
    mi_matrix = np.zeros((n_genes, n_genes))

    for i in range(n_genes):
        xi = matrix[:, i].reshape(-1, 1)
        for j in range(i + 1, n_genes):
            mi_ij = mutual_info_regression(xi, matrix[:, j], n_jobs=1)[0]
            mi_ji = mutual_info_regression(
                matrix[:, j].reshape(-1, 1), matrix[:, i], n_jobs=1
            )[0]
            mi_val = 0.5 * (mi_ij + mi_ji)
            mi_matrix[i, j] = mi_val
            mi_matrix[j, i] = mi_val

    return mi_matrix


def prep_dataset(dist, n_genes, n_samples, zi):
    if dist == "normal":
        samples, means, stds = generate_normal_samples(
            n_genes, n_samples, std_dev=10.0, offset=200.0
        )

        return dist, samples, means, stds, None, None
    if dist == "nb":
        samples, means, r_list, alpha = generate_nb_samples(
            n_genes, n_samples, alpha=0.0
        )

        return dist, samples, means, None, r_list, alpha
    if dist == "nb_zi":
        samples, means, r_list, alpha = generate_nb_samples(
            n_genes, n_samples, alpha=zi
        )

        return dist, samples, means, None, r_list, alpha
    raise ValueError(dist)


def bench_fastmi(dist, samples, means, stds, r_list, alpha, min_bin_content):
    if dist == "normal":
        x = np.asarray(samples, dtype=np.int32)
        means = np.asarray(means, dtype=np.float64).reshape(-1, 1)
        stds = np.asarray(stds, dtype=np.float64).reshape(-1, 1)

        def run():
            mi, _ = mi_normal(x, means, stds, min_pop=min_bin_content)
            return mi

        return timeit.timeit(run, number=1)

    x = np.asarray(samples, dtype=np.int32)
    means_f = np.asarray(means, dtype=np.float64).reshape(-1, 1)
    r_f = np.asarray(r_list, dtype=np.float64).reshape(-1, 1)

    if alpha is not None and alpha > 0:
        alphas = np.full(len(r_list), alpha, dtype=np.float64).reshape(-1, 1)

        def run():
            mi, _ = mi_negative_binomial_zi(x, means_f, r_f, alphas, min_bin_content)
            return mi

        return timeit.timeit(run, number=1)
    else:

        def run():
            mi, _ = mi_negative_binomial(x, means_f, r_f, min_bin_content)
            return mi

        return timeit.timeit(run, number=1)


def bench_sklearn(samples):
    x = np.asarray(samples, dtype=np.int32)

    def run():
        return compute_mi_regression(x)

    return timeit.timeit(run, number=1)


def bench_fastgenemi(samples, n_cores):

    x = np.asarray(samples, dtype=np.int32)

    def run():
        return mim_MM_cpp(x, n_cores=n_cores)

    return timeit.timeit(run, number=1)


def _adjust_lightness(rgb, delta_l):
    h, l, s = colorsys.rgb_to_hls(*rgb)
    l = float(np.clip(l + delta_l, 0.0, 1.0))
    return colorsys.hls_to_rgb(h, l, s)


def _adjust_lightness(rgb, delta_l):
    h, l, s = colorsys.rgb_to_hls(*rgb)
    l = float(np.clip(l + delta_l, 0.0, 1.0))
    return colorsys.hls_to_rgb(h, l, s)


def plot_results(all_results, out_prefix="timing_methods"):
    dists = sorted(all_results.keys())
    method_order = ["MIMIQ", "scikit-learn", "FastGeneMI"]

    method_hex = {
        "MIMIQ": "#FF715B",
        "scikit-learn": "#1D3557",
        "FastGeneMI": "#1EA896",
    }

    sample_lightness = {
        10_000: +0.12,
        100_000: -0.12,
    }

    for dist in dists:
        fig, ax = plt.subplots(figsize=(7, 7))

        for method in method_order:
            series = all_results.get(dist, {}).get(method, {})
            if not series:
                continue

            base_rgb = mcolors.to_rgb(method_hex[method])

            for n_samples in sorted(series.keys()):
                pts = sorted(series[n_samples], key=lambda t: t[0])
                xs = [p[0] for p in pts]
                ys = [p[1] for p in pts]
                es = [p[2] for p in pts]
                if not xs:
                    continue

                delta = sample_lightness.get(n_samples, 0.0)
                c = _adjust_lightness(base_rgb, delta)

                ax.errorbar(
                    xs,
                    ys,
                    yerr=es,
                    marker="o",
                    markersize=8,
                    lw=3,
                    elinewidth=2,
                    capsize=6,
                    color=c,
                    label=f"{method} ({n_samples:,} samples)",
                )

        ys_all = []
        for m in all_results.get(dist, {}).values():
            for pts in m.values():
                ys_all.extend([pt[1] for pt in pts])
        if ys_all:
            ymin = float(np.min(ys_all))
            ymax = float(np.max(ys_all))
            ax.set_ylim(ymin * 0.9, ymax * 1.1)

        ax.set_xlabel("N genes", fontsize=21)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_ylabel("Time (sec)", fontsize=21)
        ax.tick_params(axis="both", which="major", labelsize=16)
        ax.legend(loc="best", fontsize=12, frameon=False)

        fig.savefig(f"{out_prefix}_{dist}.png", dpi=300, bbox_inches="tight")
        fig.savefig(f"{out_prefix}_{dist}.pdf", dpi=300, bbox_inches="tight")
        plt.close(fig)


def plot_memory_results(all_results, out_prefix="memory_methods"):
    dists = sorted(all_results.keys())
    method_order = ["MIMIQ", "scikit-learn", "FastGeneMI"]

    method_hex = {
        "MIMIQ": "#FF715B",
        "scikit-learn": "#1D3557",
        "FastGeneMI": "#1EA896",
    }

    sample_lightness = {
        10_000: +0.12,
        100_000: -0.12,
    }

    for dist in dists:
        fig, ax = plt.subplots(figsize=(7, 7))

        for method in method_order:
            series = all_results.get(dist, {}).get(method, {})
            if not series:
                continue

            base_rgb = mcolors.to_rgb(method_hex[method])

            for n_samples in sorted(series.keys()):
                pts = sorted(series[n_samples], key=lambda t: t[0])
                xs = [p[0] for p in pts]
                ys = [p[3] if len(p) >= 4 else 0.0 for p in pts]
                if not xs:
                    continue

                delta = sample_lightness.get(n_samples, 0.0)
                c = _adjust_lightness(base_rgb, delta)

                ax.plot(
                    xs,
                    ys,
                    marker="o",
                    markersize=8,
                    lw=3,
                    color=c,
                    label=f"{method} ({n_samples:,} samples)",
                )

        ys_all = []
        for m in all_results.get(dist, {}).values():
            for pts in m.values():
                ys_all.extend([pt[3] for pt in pts if len(pt) >= 4])
        if ys_all:
            ymin = float(np.min(ys_all))
            ymax = float(np.max(ys_all))
            ax.set_ylim(ymin * 0.9, ymax * 1.1)

        ax.set_xlabel("N genes", fontsize=21)
        ax.set_xscale("log")
        ax.set_ylabel("Memory (MB)", fontsize=21)
        ax.tick_params(axis="both", which="major", labelsize=16)
        ax.legend(loc="best", fontsize=12, frameon=False)

        fig.savefig(f"{out_prefix}_{dist}.png", dpi=300, bbox_inches="tight")
        fig.savefig(f"{out_prefix}_{dist}.pdf", dpi=300, bbox_inches="tight")
        plt.close(fig)


def bench_repeated(method, dist, n_genes, n_samples, zi, n_repeats):
    n_cores = int(os.environ.get("OMP_NUM_THREADS", "8"))
    min_bin_content = int(min(25, n_samples ** (1.0 / 3.0)))

    times = []
    peaks_mb = []

    for _ in range(n_repeats):
        dist_name, samples, means, stds, r_list, alpha = prep_dataset(
            dist, n_genes, n_samples, zi
        )

        if method == "fastmi":
            t = bench_fastmi(
                dist_name, samples, means, stds, r_list, alpha, min_bin_content
            )
        elif method == "sklearn":
            t = bench_sklearn(samples)
        else:
            t = bench_fastgenemi(samples, n_cores=n_cores)

        times.append(float(t))
        peaks_mb.append(_peak_rss_mb())

    times = np.array(times, dtype=float)
    mean = float(np.mean(times))
    se = float(np.std(times, ddof=1) / np.sqrt(n_repeats)) if n_repeats > 1 else 0.0
    peak_mb = float(np.max(peaks_mb))
    return mean, se, peak_mb


def plot_from_csv(
    csv_path, timing_prefix="timing_methods", memory_prefix="memory_methods"
):
    all_results = load_results_from_csv(csv_path)
    plot_results(all_results, out_prefix=timing_prefix)
    plot_memory_results(all_results, out_prefix=memory_prefix)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--mode", choices=["worker", "controller"], default="controller"
    )
    parser.add_argument("--method", choices=["fastmi", "sklearn", "fastgenemi"])
    parser.add_argument("--dist", choices=["normal", "nb", "nb_zi"])
    parser.add_argument("--n_genes", type=int)
    parser.add_argument("--n_samples", type=int)
    parser.add_argument("--n_repeats", type=int, default=3)
    parser.add_argument("--zi", type=float, default=0.2)
    parser.add_argument("--csv", type=str, default=None)

    parser.add_argument("--max_sklearn", type=int, default=50)

    args = parser.parse_args()

    if args.csv is not None:
        plot_from_csv(
            args.csv, timing_prefix="timing_methods", memory_prefix="memory_methods"
        )
        sys.exit(0)

    if args.mode == "worker":
        mean, se, peak_mb = bench_repeated(
            method=args.method,
            dist=args.dist,
            n_genes=args.n_genes,
            n_samples=args.n_samples,
            zi=args.zi,
            n_repeats=args.n_repeats,
        )

        if args.method == "fastmi":
            mname = "MIMIQ"
        elif args.method == "sklearn":
            mname = "scikit-learn"
        else:
            mname = "FastGeneMI"

        print(
            f"{args.dist},{mname},{args.n_genes},{args.n_samples},{mean},{se},{peak_mb},{args.n_repeats}"
        )
        sys.exit(0)

    n_genes_list = np.unique(
        np.round(np.logspace(np.log10(10), np.log10(10000), num=8)).astype(int)
    )

    n_samples_list = [10_000]
    dists = ["normal", "nb"]

    all_results = {
        d: {"MIMIQ": {}, "scikit-learn": {}, "FastGeneMI": {}} for d in dists
    }
    csv_lines = [
        "dist,method,n_genes,n_samples,mean_seconds,se_seconds,peak_rss_mb,n_repeats"
    ]

    for dist in dists:
        for n_samples in n_samples_list:
            for n_genes in reversed(n_genes_list):
                print(dist, n_samples, n_genes)

                row_times = {}

                # --- FastMI ---
                result = subprocess.run(
                    [
                        sys.executable,
                        __file__,
                        "--mode",
                        "worker",
                        "--method",
                        "fastmi",
                        "--dist",
                        dist,
                        "--n_genes",
                        str(n_genes),
                        "--n_samples",
                        str(n_samples),
                        "--zi",
                        str(args.zi),
                        "--n_repeats",
                        str(args.n_repeats),
                    ],
                    stdout=subprocess.PIPE,
                    check=True,
                    text=True,
                )
                line = result.stdout.strip()
                csv_lines.append(line)
                d, m, g, s, mean_t, se_t, peak_mb, nrep = line.split(",")
                peak_mb = float(peak_mb)
                g = int(g)
                s = int(s)
                mean_t = float(mean_t)
                se_t = float(se_t)
                all_results[d][m].setdefault(s, []).append((g, mean_t, se_t, peak_mb))
                row_times[m] = mean_t

                # --- FastGeneMI ---
                result = subprocess.run(
                    [
                        sys.executable,
                        __file__,
                        "--mode",
                        "worker",
                        "--method",
                        "fastgenemi",
                        "--dist",
                        dist,
                        "--n_genes",
                        str(n_genes),
                        "--n_samples",
                        str(n_samples),
                        "--zi",
                        str(args.zi),
                        "--n_repeats",
                        str(args.n_repeats),
                    ],
                    stdout=subprocess.PIPE,
                    check=True,
                    text=True,
                )
                line = result.stdout.strip()
                csv_lines.append(line)
                d, m, g, s, mean_t, se_t, peak_mb, nrep = line.split(",")
                peak_mb = float(peak_mb)
                g = int(g)
                s = int(s)
                mean_t = float(mean_t)
                se_t = float(se_t)
                all_results[d][m].setdefault(s, []).append((g, mean_t, se_t, peak_mb))
                row_times[m] = mean_t

                # --- scikit-learn (possibly skipped / truncated) ---
                if not n_genes > args.max_sklearn:
                    result = subprocess.run(
                        [
                            sys.executable,
                            __file__,
                            "--mode",
                            "worker",
                            "--method",
                            "sklearn",
                            "--dist",
                            dist,
                            "--n_genes",
                            str(n_genes),
                            "--n_samples",
                            str(n_samples),
                            "--zi",
                            str(args.zi),
                            "--n_repeats",
                            str(args.n_repeats),
                        ],
                        stdout=subprocess.PIPE,
                        check=True,
                        text=True,
                    )
                    line = result.stdout.strip()
                    csv_lines.append(line)
                    d, m, g, s, mean_t, se_t, peak_mb, nrep = line.split(",")
                    peak_mb = float(peak_mb)
                    g = int(g)
                    s = int(s)
                    mean_t = float(mean_t)
                    se_t = float(se_t)
                    all_results[d][m].setdefault(s, []).append(
                        (g, mean_t, se_t, peak_mb)
                    )
                    row_times[m] = mean_t

    with open("timing_methods.csv", "w") as f:
        f.write("\n".join(csv_lines) + "\n")

    plot_results(all_results, out_prefix="timing_methods")
    plot_memory_results(all_results, out_prefix="memory_methods")

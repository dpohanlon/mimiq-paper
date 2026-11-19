#!/usr/bin/env python3
"""Benchmark pairwise MI methods on the real cell/gene selection saved by mi_data.py.

The mi_data output HDF5 stores the selected cell IDs, gene pairs, and fitted
NB/ZINB marginal parameters, but not the count matrix. This script therefore
also requires the source H5AD file. It reconstructs the exact selected count
matrix using ``selection/cell_id`` and the genes in ``marginals/gene``.

Timing excludes HDF5/H5AD loading and matrix preparation. Peak RSS is measured
for the complete worker process and therefore includes the resident input data.
"""

from __future__ import annotations

import argparse
import colorsys
import csv
import importlib.util
import json
import os
import platform
import resource
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable

import h5py
import matplotlib as mpl

mpl.use("Agg")

import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
from scipy import sparse
from sklearn.feature_selection import mutual_info_regression

os.environ.setdefault("OMP_NUM_THREADS", "8")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")


METHOD_DISPLAY = {
    "fastmi": "MIMIQ",
    "sklearn": "scikit-learn (kNN)",
    "fastgenemi": "FastGeneMI",
}

METHOD_COLOURS = {
    "MIMIQ": "#FF715B",
    "scikit-learn (kNN)": "#1D3557",
    "FastGeneMI": "#1EA896",
}


@dataclass(frozen=True)
class RealDataset:
    counts: np.ndarray
    genes: np.ndarray
    means: np.ndarray
    concentrations: np.ndarray
    alpha_zi: np.ndarray
    marginal_model: str
    counts_source: str
    total_selected_cells: int
    total_available_genes: int


def decode_strings(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values)
    return np.asarray(
        [
            value.decode("utf-8")
            if isinstance(value, (bytes, np.bytes_))
            else str(value)
            for value in values
        ],
        dtype=str,
    )


def parse_csv_list(value: str | None) -> list[str]:
    if value is None:
        return []
    return [item.strip() for item in str(value).split(",") if item.strip()]


def parse_positive_int_list(value: str | None) -> list[int]:
    values = []
    for item in parse_csv_list(value):
        parsed = int(item)
        if parsed <= 0:
            raise ValueError("List values must be positive integers.")
        values.append(parsed)
    return sorted(set(values))


def _peak_rss_mb() -> float:
    value = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    if platform.system() == "Darwin":
        return value / (1024.0**2)
    return value / 1024.0


def _current_rss_mb() -> float:
    try:
        import psutil

        return psutil.Process().memory_info().rss / (1024.0**2)
    except Exception:
        return float("nan")


def _dataset_value(group: h5py.Group, names: Iterable[str]) -> np.ndarray:
    for name in names:
        if name in group:
            return np.asarray(group[name][()])
    joined = ", ".join(names)
    raise KeyError(f"None of the expected datasets are present: {joined}")


def read_mi_data_metadata(pairs_h5: str) -> dict:
    with h5py.File(pairs_h5, "r") as handle:
        if "selection/cell_id" not in handle:
            raise KeyError(
                "The HDF5 file has no selection/cell_id dataset. "
                "Use an mi_data.py output that records selected cell IDs."
            )
        if "marginals" not in handle:
            raise KeyError("The HDF5 file has no marginals group.")

        marginal_group = handle["marginals"]
        genes = decode_strings(_dataset_value(marginal_group, ["gene"]))
        means = np.asarray(
            _dataset_value(marginal_group, ["mean", "mu"]), dtype=np.float64
        )
        concentrations = np.asarray(
            _dataset_value(marginal_group, ["concentration", "r"]),
            dtype=np.float64,
        )

        if "alpha_zi_probability" in marginal_group:
            alpha_zi = np.asarray(
                marginal_group["alpha_zi_probability"][()], dtype=np.float64
            )
        elif "alpha_nb_weight" in marginal_group:
            alpha_zi = 1.0 - np.asarray(
                marginal_group["alpha_nb_weight"][()], dtype=np.float64
            )
        elif "alpha" in marginal_group:
            raw_alpha = np.asarray(marginal_group["alpha"][()], dtype=np.float64)
            definition = str(handle.attrs.get("alpha_definition_saved", "")).lower()
            if "nb component weight" in definition:
                alpha_zi = 1.0 - raw_alpha
            elif "structural" in definition or "zero" in definition:
                alpha_zi = raw_alpha
            else:
                raise ValueError(
                    "The HDF5 file contains marginals/alpha but does not state "
                    "whether alpha is a structural-zero probability or an NB weight."
                )
        else:
            alpha_zi = np.zeros(genes.size, dtype=np.float64)

        cell_ids = decode_strings(handle["selection/cell_id"][()])
        counts_source = str(handle.attrs.get("counts_source", "X"))
        marginal_model = str(handle.attrs.get("marginal_model", "zinb")).lower()
        min_pop = int(handle.attrs.get("min_pop", 50))

        gene1 = decode_strings(handle["gene1"][()]) if "gene1" in handle else None
        gene2 = decode_strings(handle["gene2"][()]) if "gene2" in handle else None

    if not (genes.size == means.size == concentrations.size == alpha_zi.size):
        raise ValueError("Marginal parameter arrays have inconsistent lengths.")

    if np.unique(genes).size != genes.size:
        raise ValueError("marginals/gene contains duplicate gene names.")

    return {
        "genes": genes,
        "means": means,
        "concentrations": concentrations,
        "alpha_zi": np.clip(alpha_zi, 0.0, 1.0),
        "cell_ids": cell_ids,
        "counts_source": counts_source,
        "marginal_model": marginal_model,
        "min_pop": min_pop,
        "gene1": gene1,
        "gene2": gene2,
    }


def order_genes(metadata: dict, mode: str, seed: int) -> np.ndarray:
    genes = metadata["genes"]

    if mode == "h5":
        return np.arange(genes.size, dtype=np.int64)

    if mode == "random":
        rng = np.random.default_rng(int(seed))
        return rng.permutation(genes.size).astype(np.int64)

    if mode == "pair_frequency":
        gene1 = metadata.get("gene1")
        gene2 = metadata.get("gene2")
        if gene1 is None or gene2 is None:
            raise ValueError("pair_frequency ordering requires gene1 and gene2 datasets.")

        counts = {gene: 0 for gene in genes}
        for gene in np.concatenate([gene1, gene2]):
            if gene in counts:
                counts[gene] += 1

        return np.asarray(
            sorted(
                range(genes.size),
                key=lambda index: (-counts[genes[index]], genes[index]),
            ),
            dtype=np.int64,
        )

    raise ValueError(f"Unsupported gene ordering mode: {mode}")


def resolve_counts_matrix(adata, counts_layer: str, h5_source: str):
    source = h5_source if counts_layer == "auto" else counts_layer

    if source in {"", "X", "None", "none"}:
        return adata.X, "X"

    if source not in adata.layers:
        raise KeyError(
            f"Requested count layer {source!r} is not present. "
            f"Available layers: {list(adata.layers.keys())}"
        )

    return adata.layers[source], source


def validate_counts(matrix) -> None:
    values = matrix.data if sparse.issparse(matrix) else np.asarray(matrix)
    if np.any(values < 0) or not np.allclose(values, np.rint(values), atol=1e-6):
        raise ValueError("The selected count matrix is not non-negative integer data.")


def load_real_dataset(
    pairs_h5: str,
    h5ad: str,
    counts_layer: str,
    n_genes: int,
    n_samples: int,
    gene_order: str,
    seed: int,
) -> RealDataset:
    metadata = read_mi_data_metadata(pairs_h5)
    order = order_genes(metadata, gene_order, seed)

    n_genes = min(int(n_genes), order.size)
    if n_genes < 2:
        raise ValueError("At least two genes are required for an MI benchmark.")

    selected_parameter_indices = order[:n_genes]
    selected_genes = metadata["genes"][selected_parameter_indices]

    import scanpy as sc

    adata = sc.read_h5ad(h5ad, backed="r")

    cell_positions = adata.obs_names.get_indexer(metadata["cell_ids"])
    missing_cells = cell_positions < 0
    if np.any(missing_cells):
        examples = metadata["cell_ids"][missing_cells][:5]
        raise KeyError(
            f"{missing_cells.sum()} selected cell IDs are absent from the H5AD; "
            f"examples: {examples.tolist()}"
        )

    gene_positions = adata.var_names.get_indexer(selected_genes)
    missing_genes = gene_positions < 0
    if np.any(missing_genes):
        examples = selected_genes[missing_genes][:5]
        raise KeyError(
            f"{missing_genes.sum()} selected genes are absent from the H5AD; "
            f"examples: {examples.tolist()}"
        )

    rng = np.random.default_rng(int(seed) + 1)
    if n_samples <= 0 or n_samples >= cell_positions.size:
        chosen_cell_positions = cell_positions
    else:
        chosen = np.sort(
            rng.choice(cell_positions.size, size=int(n_samples), replace=False)
        )
        chosen_cell_positions = cell_positions[chosen]

    # AnnData backed indexing is more reliable with sorted indices. Restore the
    # requested gene order after reading.
    gene_sort = np.argsort(gene_positions)
    sorted_gene_positions = gene_positions[gene_sort]
    inverse_gene_sort = np.argsort(gene_sort)
    sorted_cell_positions = np.sort(chosen_cell_positions)

    subset = adata[sorted_cell_positions, sorted_gene_positions].to_memory()
    matrix, source = resolve_counts_matrix(subset, counts_layer, metadata["counts_source"])
    validate_counts(matrix)

    if sparse.issparse(matrix):
        counts = matrix.toarray()
    else:
        counts = np.asarray(matrix)

    counts = np.asarray(np.rint(counts), dtype=np.int32)[:, inverse_gene_sort]
    adata.file.close()

    return RealDataset(
        counts=counts,
        genes=selected_genes,
        means=metadata["means"][selected_parameter_indices],
        concentrations=metadata["concentrations"][selected_parameter_indices],
        alpha_zi=metadata["alpha_zi"][selected_parameter_indices],
        marginal_model=metadata["marginal_model"],
        counts_source=source,
        total_selected_cells=int(metadata["cell_ids"].size),
        total_available_genes=int(metadata["genes"].size),
    )


def compute_mi_regression(matrix: np.ndarray, random_state: int) -> np.ndarray:
    n_cells, n_genes = matrix.shape
    result = np.zeros((n_genes, n_genes), dtype=np.float64)

    for i in range(n_genes):
        x_i = matrix[:, i].reshape(-1, 1)
        for j in range(i + 1, n_genes):
            mi_ij = mutual_info_regression(
                x_i,
                matrix[:, j],
                n_jobs=1,
                random_state=int(random_state) + i * n_genes + j,
            )[0]
            mi_ji = mutual_info_regression(
                matrix[:, j].reshape(-1, 1),
                matrix[:, i],
                n_jobs=1,
                random_state=int(random_state) + j * n_genes + i,
            )[0]
            value = 0.5 * (mi_ij + mi_ji)
            result[i, j] = value
            result[j, i] = value

    return result


def import_mimiq_functions() -> tuple[Callable, Callable]:
    from mimiq import mi_negative_binomial, mi_negative_binomial_zi

    return mi_negative_binomial, mi_negative_binomial_zi


def run_mimiq(dataset: RealDataset, min_pop: int):
    nb_function, zinb_function = import_mimiq_functions()

    means = np.asarray(dataset.means, dtype=np.float64).reshape(-1)
    concentrations = np.asarray(
        dataset.concentrations, dtype=np.float64
    ).reshape(-1)

    use_zinb = dataset.marginal_model == "zinb" and np.any(dataset.alpha_zi > 0)

    if use_zinb:
        if zinb_function is None:
            raise ImportError(
                "This mimiq build exposes no non-crossfit "
                "ZINB MI function."
            )
        alpha = np.asarray(dataset.alpha_zi, dtype=np.float64).reshape(-1)
        return zinb_function(dataset.counts, means, concentrations, alpha, int(min_pop))

    return nb_function(dataset.counts, means, concentrations, int(min_pop))


def run_fastgenemi(dataset: RealDataset, n_cores: int):
    from fastGeneMI import mim_MM_cpp

    return mim_MM_cpp(dataset.counts, n_cores=int(n_cores))


def benchmark_callable(function: Callable, n_repeats: int, warmup: int) -> tuple[float, float, list[float]]:
    for _ in range(int(warmup)):
        result = function()
        del result

    times = []
    for _ in range(int(n_repeats)):
        start = time.perf_counter()
        result = function()
        elapsed = time.perf_counter() - start
        del result
        times.append(float(elapsed))

    values = np.asarray(times, dtype=np.float64)
    mean = float(np.mean(values))
    se = (
        float(np.std(values, ddof=1) / np.sqrt(values.size))
        if values.size > 1
        else 0.0
    )
    return mean, se, times


def run_worker(args: argparse.Namespace) -> dict:
    dataset = load_real_dataset(
        pairs_h5=args.pairs_h5,
        h5ad=args.h5ad,
        counts_layer=args.counts_layer,
        n_genes=args.n_genes,
        n_samples=args.n_samples,
        gene_order=args.gene_order,
        seed=args.seed,
    )

    n_cores = int(os.environ.get("OMP_NUM_THREADS", "8"))
    baseline_rss_mb = _current_rss_mb()

    if args.method == "fastmi":
        function = lambda: run_mimiq(dataset, args.min_pop)
    elif args.method == "sklearn":
        function = lambda: compute_mi_regression(dataset.counts, args.seed)
    elif args.method == "fastgenemi":
        function = lambda: run_fastgenemi(dataset, n_cores)
    else:
        raise ValueError(f"Unsupported method: {args.method}")

    mean, se, times = benchmark_callable(
        function,
        n_repeats=args.n_repeats,
        warmup=args.warmup,
    )

    return {
        "dataset": "real_pbmc",
        "method": METHOD_DISPLAY[args.method],
        "method_key": args.method,
        "marginal_model": dataset.marginal_model,
        "n_genes": int(dataset.counts.shape[1]),
        "n_samples": int(dataset.counts.shape[0]),
        "mean_seconds": mean,
        "se_seconds": se,
        "repeat_seconds": times,
        "peak_rss_mb": _peak_rss_mb(),
        "baseline_rss_mb": baseline_rss_mb,
        "n_repeats": int(args.n_repeats),
        "warmup": int(args.warmup),
        "min_pop": int(args.min_pop),
        "counts_source": dataset.counts_source,
        "total_selected_cells": dataset.total_selected_cells,
        "total_available_genes": dataset.total_available_genes,
        "pairs_h5": str(Path(args.pairs_h5).resolve()),
        "h5ad": str(Path(args.h5ad).resolve()),
    }


def make_default_gene_sizes(max_genes: int, minimum: int, points: int) -> list[int]:
    if max_genes < 2:
        raise ValueError("The HDF5 file contains fewer than two marginal genes.")

    minimum = min(max(2, int(minimum)), max_genes)
    values = np.unique(
        np.round(
            np.logspace(
                np.log10(minimum),
                np.log10(max_genes),
                num=max(2, int(points)),
            )
        ).astype(int)
    )
    return sorted(set(int(value) for value in values if 2 <= value <= max_genes))


def resolve_sample_sizes(specification: str, total_cells: int) -> list[int]:
    result = []
    for item in parse_csv_list(specification):
        if item.lower() == "all":
            result.append(total_cells)
        else:
            value = int(item)
            if value <= 0:
                raise ValueError("Sample sizes must be positive or 'all'.")
            result.append(min(value, total_cells))
    if not result:
        result = [total_cells]
    return sorted(set(result))


def method_available(method: str) -> bool:
    if method == "fastmi":
        return importlib.util.find_spec("mimiq") is not None
    if method == "fastgenemi":
        return importlib.util.find_spec("fastGeneMI") is not None
    return True


def write_results_csv(rows: list[dict], path: str) -> None:
    fieldnames = [
        "dataset",
        "method",
        "method_key",
        "marginal_model",
        "n_genes",
        "n_samples",
        "mean_seconds",
        "se_seconds",
        "peak_rss_mb",
        "baseline_rss_mb",
        "n_repeats",
        "warmup",
        "min_pop",
        "counts_source",
        "total_selected_cells",
        "total_available_genes",
        "pairs_h5",
        "h5ad",
        "repeat_seconds",
    ]

    with open(path, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            serialised = dict(row)
            serialised["repeat_seconds"] = json.dumps(row["repeat_seconds"])
            writer.writerow(serialised)


def load_results_csv(path: str) -> list[dict]:
    rows = []
    with open(path, "r", newline="") as handle:
        for row in csv.DictReader(handle):
            row["n_genes"] = int(row["n_genes"])
            row["n_samples"] = int(row["n_samples"])
            row["mean_seconds"] = float(row["mean_seconds"])
            row["se_seconds"] = float(row["se_seconds"])
            row["peak_rss_mb"] = float(row["peak_rss_mb"])
            row["baseline_rss_mb"] = (
                float(row["baseline_rss_mb"])
                if row.get("baseline_rss_mb") not in {None, ""}
                else float("nan")
            )
            rows.append(row)
    return rows


def adjust_lightness(rgb, delta_l: float):
    hue, lightness, saturation = colorsys.rgb_to_hls(*rgb)
    lightness = float(np.clip(lightness + delta_l, 0.0, 1.0))
    return colorsys.hls_to_rgb(hue, lightness, saturation)


def sample_colour(method: str, sample_index: int, n_sample_sizes: int):
    base = mcolors.to_rgb(METHOD_COLOURS[method])
    if n_sample_sizes <= 1:
        return base
    offsets = np.linspace(0.15, -0.15, n_sample_sizes)
    return adjust_lightness(base, float(offsets[sample_index]))


def plot_results(rows: list[dict], out_prefix: str) -> None:
    methods = [
        "MIMIQ",
        "scikit-learn (kNN)",
        "FastGeneMI",
    ]
    sample_sizes = sorted({int(row["n_samples"]) for row in rows})

    fig, ax = plt.subplots(figsize=(7, 7))

    for method in methods:
        method_rows = [row for row in rows if row["method"] == method]
        for sample_index, n_samples in enumerate(sample_sizes):
            series = sorted(
                [row for row in method_rows if int(row["n_samples"]) == n_samples],
                key=lambda row: int(row["n_genes"]),
            )
            if not series:
                continue

            ax.errorbar(
                [row["n_genes"] for row in series],
                [row["mean_seconds"] for row in series],
                yerr=[row["se_seconds"] for row in series],
                marker="o",
                markersize=8,
                linewidth=3,
                elinewidth=2,
                capsize=6,
                color=sample_colour(method, sample_index, len(sample_sizes)),
                label=f"{method} ({n_samples:,} cells)",
            )

    ax.set_xlabel("N genes", fontsize=21)
    ax.set_ylabel("Time (seconds)", fontsize=21)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.tick_params(axis="both", which="major", labelsize=16)
    ax.legend(loc="best", fontsize=11, frameon=False)
    fig.tight_layout()
    fig.savefig(f"{out_prefix}_timing.png", dpi=300, bbox_inches="tight")
    fig.savefig(f"{out_prefix}_timing.pdf", dpi=300, bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 7))

    for method in methods:
        method_rows = [row for row in rows if row["method"] == method]
        for sample_index, n_samples in enumerate(sample_sizes):
            series = sorted(
                [row for row in method_rows if int(row["n_samples"]) == n_samples],
                key=lambda row: int(row["n_genes"]),
            )
            if not series:
                continue

            ax.plot(
                [row["n_genes"] for row in series],
                [row["peak_rss_mb"] for row in series],
                marker="o",
                markersize=8,
                linewidth=3,
                color=sample_colour(method, sample_index, len(sample_sizes)),
                label=f"{method} ({n_samples:,} cells)",
            )

    ax.set_xlabel("N genes", fontsize=21)
    ax.set_ylabel("Peak process RSS (MB)", fontsize=21)
    ax.set_xscale("log")
    ax.tick_params(axis="both", which="major", labelsize=16)
    ax.legend(loc="best", fontsize=11, frameon=False)
    fig.tight_layout()
    fig.savefig(f"{out_prefix}_memory.png", dpi=300, bbox_inches="tight")
    fig.savefig(f"{out_prefix}_memory.pdf", dpi=300, bbox_inches="tight")
    plt.close(fig)


def parse_worker_result(stdout: str) -> dict:
    for line in reversed(stdout.splitlines()):
        if line.startswith("RESULT\t"):
            return json.loads(line.split("\t", 1)[1])
    raise RuntimeError(f"Worker produced no RESULT line. Output:\n{stdout}")


def run_controller(args: argparse.Namespace) -> None:
    metadata = read_mi_data_metadata(args.pairs_h5)
    max_genes = int(metadata["genes"].size)
    total_cells = int(metadata["cell_ids"].size)

    gene_sizes = parse_positive_int_list(args.n_genes_list)
    if gene_sizes:
        gene_sizes = [value for value in gene_sizes if value <= max_genes]
    else:
        gene_sizes = make_default_gene_sizes(
            max_genes=max_genes,
            minimum=args.min_genes,
            points=args.n_gene_points,
        )

    if not gene_sizes:
        raise ValueError("No requested gene sizes are available in the HDF5 file.")

    sample_sizes = resolve_sample_sizes(args.n_samples_list, total_cells)
    requested_methods = parse_csv_list(args.methods)

    invalid_methods = [
        method for method in requested_methods if method not in METHOD_DISPLAY
    ]
    if invalid_methods:
        raise ValueError(f"Unknown methods: {invalid_methods}")

    methods = []
    for method in requested_methods:
        if not method_available(method):
            print(f"Skipping unavailable method: {method}", file=sys.stderr)
            continue
        methods.append(method)

    if not methods:
        raise RuntimeError("None of the requested benchmark methods is available.")

    min_pop = int(args.min_pop if args.min_pop is not None else metadata["min_pop"])
    rows = []

    for n_samples in sample_sizes:
        for n_genes in gene_sizes:
            for method in methods:
                if method == "sklearn" and n_genes > int(args.max_sklearn):
                    continue
                if method == "fastgenemi" and n_genes > int(args.max_fastgenemi):
                    continue

                command = [
                    sys.executable,
                    str(Path(__file__).resolve()),
                    "--mode",
                    "worker",
                    "--pairs_h5",
                    args.pairs_h5,
                    "--h5ad",
                    args.h5ad,
                    "--counts_layer",
                    args.counts_layer,
                    "--method",
                    method,
                    "--n_genes",
                    str(n_genes),
                    "--n_samples",
                    str(n_samples),
                    "--n_repeats",
                    str(args.n_repeats),
                    "--warmup",
                    str(args.warmup),
                    "--min_pop",
                    str(min_pop),
                    "--gene_order",
                    args.gene_order,
                    "--seed",
                    str(args.seed),
                ]

                print(
                    f"Benchmarking {METHOD_DISPLAY[method]}: "
                    f"{n_genes} genes, {n_samples} cells",
                    flush=True,
                )

                completed = subprocess.run(
                    command,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    check=False,
                    text=True,
                )

                if completed.returncode != 0:
                    raise RuntimeError(
                        f"Worker failed with exit code {completed.returncode}.\n"
                        f"Command: {' '.join(command)}\n"
                        f"STDOUT:\n{completed.stdout}\n"
                        f"STDERR:\n{completed.stderr}"
                    )

                result = parse_worker_result(completed.stdout)
                rows.append(result)

                write_results_csv(rows, f"{args.out_prefix}.csv")
                plot_results(rows, args.out_prefix)

    print(f"Wrote {args.out_prefix}.csv")
    print(f"Wrote {args.out_prefix}_timing.pdf/.png")
    print(f"Wrote {args.out_prefix}_memory.pdf/.png")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Benchmark MI methods on cells and genes selected by mi_data.py."
    )

    parser.add_argument(
        "--mode",
        choices=["controller", "worker", "plot"],
        default="controller",
    )
    parser.add_argument("--pairs_h5")
    parser.add_argument("--h5ad")
    parser.add_argument(
        "--counts_layer",
        default="auto",
        help="Count layer name, X, or auto to use the mi_data HDF5 attribute.",
    )
    parser.add_argument("--out_prefix", default="timing_real_pbmc")
    parser.add_argument("--csv", default=None)

    parser.add_argument(
        "--methods",
        default="fastmi,sklearn,fastgenemi",
        help="Comma-separated subset of fastmi, sklearn, fastgenemi.",
    )
    parser.add_argument("--n_genes_list", default=None)
    parser.add_argument("--n_samples_list", default="all")
    parser.add_argument("--min_genes", type=int, default=10)
    parser.add_argument("--n_gene_points", type=int, default=8)
    parser.add_argument("--max_sklearn", type=int, default=50)
    parser.add_argument("--max_fastgenemi", type=int, default=10000)
    parser.add_argument("--n_repeats", type=int, default=3)
    parser.add_argument("--warmup", type=int, default=0)
    parser.add_argument("--min_pop", type=int, default=None)
    parser.add_argument(
        "--gene_order",
        choices=["h5", "random", "pair_frequency"],
        default="random",
    )
    parser.add_argument("--seed", type=int, default=42)

    # Worker-only arguments.
    parser.add_argument("--method", choices=list(METHOD_DISPLAY))
    parser.add_argument("--n_genes", type=int)
    parser.add_argument("--n_samples", type=int)

    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    if args.mode == "plot":
        if args.csv is None:
            parser.error("--csv is required in plot mode.")
        rows = load_results_csv(args.csv)
        plot_results(rows, args.out_prefix)
        return

    if args.pairs_h5 is None or args.h5ad is None:
        parser.error("--pairs_h5 and --h5ad are required.")

    if args.mode == "worker":
        required = {
            "--method": args.method,
            "--n_genes": args.n_genes,
            "--n_samples": args.n_samples,
            "--min_pop": args.min_pop,
        }
        missing = [name for name, value in required.items() if value is None]
        if missing:
            parser.error(f"Worker mode requires: {', '.join(missing)}")

        result = run_worker(args)
        print("RESULT\t" + json.dumps(result, sort_keys=True))
        return

    run_controller(args)


if __name__ == "__main__":
    main()

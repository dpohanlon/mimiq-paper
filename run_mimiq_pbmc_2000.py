#!/usr/bin/env python3
"""Run the 2,000-gene naïve CD4 paper workflow on ruben."""

import argparse
import csv
import fcntl
import gzip
import importlib.util
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys


N_GENES = 2000
N_PAIRS = N_GENES * (N_GENES - 1) // 2
ARMS = {"COVID": (4261, 23), "Not-COVID": (8257, 54)}
STATUSES = {"COVID-19": "COVID", "Healthy": "Not-COVID", "Post-COVID-19": "Not-COVID"}
DE_PLOT = "de/plots/de_top_covid_binary_COVID_vs_Not-COVID.pdf"


def parse_args():
    home = Path.home()
    raw = home / "meyer_pbmcs" / "meyer_nikolic_covid_pbmc_raw.h5ad"
    if not raw.is_file() and (home / raw.name).is_file():
        raw = home / raw.name
    revision = home / "mimiq_pbmc_revision"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=home / "OUT_TCELL_REWIRING_5N_BOTH_SUBTYPES")
    parser.add_argument("--raw-h5ad", type=Path, default=raw)
    parser.add_argument("--suite", type=Path, default=home / "mi_empirical_work")
    parser.add_argument("--mimiq-python", type=Path, default=revision / "mi_empirical_work/mimiq-build/python",
                        help="Python module directory of the existing patched MIMIQ build")
    parser.add_argument("--out", type=Path, help="New run directory under ~/mimiq_pbmc_revision by default")
    parser.add_argument("--binomial-thin", action="store_true", help="Use November-style thinning before HVG selection")
    parser.add_argument("--resume", action="store_true", help="Continue a run created by this script with the same inputs")
    parser.add_argument("--check", action="store_true", help="Check inputs and the Python environment without starting a run")
    args = parser.parse_args()
    if args.out is None:
        suffix = "_thinned" if args.binomial_thin else ""
        args.out = revision / f"pbmc_empirical_run_2000{suffix}"
    for name in ("archive", "raw_h5ad", "suite", "mimiq_python", "out"):
        setattr(args, name, getattr(args, name).expanduser().resolve())
    return args


def execute(*arguments):
    command = [sys.executable, *map(str, arguments)]
    print(shlex.join(command), flush=True)
    subprocess.run(command, check=True)


def preflight(args, qc_cells):
    scripts = ["run_pbmc_preprocessing.py", "meyer_conditions.py", "empirical_paper.py", "render_pbmc_paper.py"]
    for path in [args.raw_h5ad, qc_cells, *(args.suite / name for name in scripts)]:
        if not path.is_file():
            raise ValueError(f"Missing input or workflow script: {path}")
    module = args.mimiq_python / "mimiq" / "__init__.py"
    if not module.is_file():
        raise ValueError(f"Patched MIMIQ module missing: {module}. Pass --mimiq-python with the build's Python directory.")

    os.environ.setdefault("OMP_NUM_THREADS", os.environ.get("SLURM_CPUS_PER_TASK", "4"))
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    os.environ.setdefault("MPLBACKEND", "Agg")
    os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
    os.environ["PYTHONPATH"] = os.pathsep.join(filter(None, (str(args.mimiq_python), os.environ.get("PYTHONPATH"))))
    packages = ["numpy", "pandas", "scipy", "h5py", "anndata", "scanpy", "skmisc", "matplotlib", "networkx", "pymupdf"]
    missing = [name for name in packages if importlib.util.find_spec(name) is None]
    if missing:
        raise ValueError(f"Use the paper's Python environment. Missing modules: {', '.join(missing)}")
    execute("-c", "from pathlib import Path; import sys, mimiq; "
            "assert Path(mimiq.__file__).resolve() == Path(sys.argv[1]).resolve(), mimiq.__file__; "
            "assert callable(mimiq.mi_empirical_crossfit_trace)", module)


def write_json(path, payload):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def validate_export(count_paths, qc_cells, archive, prep_dir, thinned):
    import numpy as np

    expected = {arm: {} for arm in ARMS}
    with gzip.open(qc_cells, "rt", newline="") as source:
        for row in csv.DictReader(source):
            status = row["COVID_status"]
            if row["annotation_detailed"] == "T CD4 naive" and status in STATUSES:
                expected[STATUSES[status]][row["index"]] = (row["patient_id"], status)

    genes = None
    for (arm, (n_cells, n_donors)), path in zip(ARMS.items(), count_paths, strict=True):
        with np.load(path, allow_pickle=False) as data:
            missing = {"counts", "genes", "cell_ids", "donors", "covid_status"}.difference(data.files)
            if missing:
                raise ValueError(f"{path} lacks {', '.join(sorted(missing))}. Use the newer ~/mi_empirical_work suite.")
            counts = data["counts"]
            if counts.shape != (n_cells, N_GENES) or counts.dtype.kind not in "iu":
                raise ValueError(f"{path} requires integer counts with shape {(n_cells, N_GENES)}; found {counts.shape}")
            del counts
            arm_genes = data["genes"].astype(str).tolist()
            if len(arm_genes) != N_GENES or len(set(arm_genes)) != N_GENES or "" in arm_genes:
                raise ValueError(f"{path} must have {N_GENES} unique gene names")
            if genes is not None and arm_genes != genes:
                raise ValueError("COVID and Not-COVID have different ordered gene panels")
            genes = arm_genes
            ids, donors, statuses = (data[key].astype(str).tolist() for key in ("cell_ids", "donors", "covid_status"))
            labels = dict(zip(ids, zip(donors, statuses, strict=True), strict=True))
            if len(ids) != n_cells or len(labels) != n_cells or len(set(donors)) != n_donors or labels != expected[arm]:
                raise ValueError(f"{path} does not match the {arm} cells, donors and statuses in archived QC")

    with (prep_dir / "gene_panel.csv").open("w", newline="", encoding="utf-8") as destination:
        writer = csv.writer(destination)
        writer.writerow(("gene",))
        writer.writerows((gene,) for gene in genes)

    panel = {"genes": N_GENES, "source": "HVGs reconstructed from archived QC cells", "binomial_thinning": thinned}
    marginals = (archive / "T_CD4_naive_covid_vs_notcovid_Healthy_Post/cache"
                 / "nb_marginals_covid_binary_COVID.csv.gz")
    if marginals.is_file():
        with gzip.open(marginals, "rt", newline="") as source:
            old_genes = [row["gene"] for row in csv.DictReader(source)]
        panel.update(archived_panel=str(marginals), archived_genes_in_new_panel=len(set(old_genes) & set(genes)),
                     archived_order_matches_prefix=old_genes == genes[:len(old_genes)])
    write_json(prep_dir / "panel_provenance.json", panel)
    print(json.dumps(panel), flush=True)


def require_outputs(paths):
    for path in paths:
        if not path.is_file() or path.stat().st_size == 0:
            raise ValueError(f"Missing or empty stage output: {path}")


def run_workflow(args, qc_cells):
    root = args.out
    prep = root / "preprocessing"
    trace = root / "trace_unsmoothed"
    figures = root / "figure_candidates_unsmoothed_trace"
    counts = [prep / "arms" / f"counts_{arm}.npz" for arm in ARMS]
    edges = [trace / f"edges_{arm}_empirical_trace.csv.gz" for arm in ARMS]
    de = prep / DE_PLOT
    paper = args.suite / "meyer_conditions.py"
    os.environ.setdefault("MPLCONFIGDIR", str(root / ".matplotlib"))
    os.environ.setdefault("NUMBA_CACHE_DIR", str(root / ".numba"))

    prep_outputs = [*counts, de, prep / "preprocessing.json", prep / "gene_panel.csv", prep / "panel_provenance.json"]
    prep_done = root / ".preprocessing-complete"
    if not prep_done.is_file():
        thinning = ["--binomial-thin"] if args.binomial_thin else []
        execute(args.suite / "run_pbmc_preprocessing.py", "--h5ad", args.raw_h5ad, "--qc-cells", qc_cells,
                "--paper-script", paper, "--out", prep, "--hvg-top", N_GENES, "--network-genes", N_GENES,
                "--seed", 0, *thinning)
        require_outputs([*counts, de, prep / "preprocessing.json"])
        validate_export(counts, qc_cells, args.archive, prep, args.binomial_thin)
        require_outputs(prep_outputs)
        prep_done.touch()
    require_outputs(prep_outputs)

    trace_summary = trace / "empirical_run.json"
    trace_done = root / ".trace-complete"
    if not trace_done.is_file():
        execute(args.suite / "empirical_paper.py", "--counts", *counts, "--out", trace, "--seed", 0,
                "--min-pop", 25, "--min-expected", 5, "--pseudocount", 0.5, "--inference-pseudocount", 0)
        require_outputs([*edges, trace_summary])
        cohorts = json.loads(trace_summary.read_text(encoding="utf-8"))["cohorts"]
        for arm in ARMS:
            if (cohorts[arm]["genes"], cohorts[arm]["pairs"]) != (N_GENES, N_PAIRS):
                raise ValueError(f"{arm} did not test all {N_PAIRS:,} pairs")
        trace_done.touch()
    require_outputs([*edges, trace_summary])

    plots = [figures / name for name in ("mi_volcano.pdf", "covid_rewiring.pdf")]
    figure_summary = figures / "figure_summary.json"
    figure_outputs = [*plots, figure_summary, figures / "gene_rewiring.csv.gz",
                      figures / "differential_edges.csv.gz"]
    figure_done = root / ".figures-complete"
    if not figure_done.is_file():
        execute(args.suite / "render_pbmc_paper.py", "--case-edges", edges[0], "--control-edges", edges[1],
                "--meyer-script", paper, "--de-panel", de, "--output", figures, "--seed", 0,
                "--p-threshold", 0.05, "--mi-quantile", 0.9)
        require_outputs(figure_outputs)
        if not json.loads(figure_summary.read_text(encoding="utf-8"))["ego_network_plotted"]:
            raise ValueError(f"Figure 6 lacks the ego-network panels; see {figure_summary}")
        figure_done.touch()
    require_outputs(figure_outputs)
    print(f"Paper figures: {plots[0]} and {plots[1]}", flush=True)


def file_identity(path):
    stat = path.stat()
    return {"path": str(path), "bytes": stat.st_size, "mtime_ns": stat.st_mtime_ns}


def main():
    args = parse_args()
    qc_cells = args.archive / "qc/qc_obs_metrics.csv.gz"
    if args.out.is_relative_to(args.archive) or args.out.is_relative_to(args.suite):
        raise ValueError("Use a separate output directory outside the archive and workflow source")
    preflight(args, qc_cells)
    print(f"QC cells: {qc_cells}\nRaw input: {args.raw_h5ad}\nOutput: {args.out}\n"
          f"Panel: {N_GENES} HVGs ({N_PAIRS:,} pairs per arm); thinning: {args.binomial_thin}", flush=True)
    if args.check:
        return

    manifest = args.out / "runner_inputs.json"
    run_inputs = {"genes": N_GENES, "raw_h5ad": file_identity(args.raw_h5ad), "qc_cells": file_identity(qc_cells),
                  "binomial_thinning": args.binomial_thin, "suite": str(args.suite),
                  "mimiq_python": str(args.mimiq_python), "interpreter": sys.executable}
    os.umask(0o077)
    if args.resume:
        if not manifest.is_file():
            raise ValueError(f"No runner_inputs.json in {args.out}; start a fresh run in a new directory")
    else:
        args.out.mkdir(parents=True, exist_ok=False)
    with (args.out / ".run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.resume:
            if json.loads(manifest.read_text(encoding="utf-8")) != run_inputs:
                raise ValueError("Inputs or preprocessing differ from the saved run; use a new --out directory")
        else:
            write_json(manifest, run_inputs)
        run_workflow(args, qc_cells)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, subprocess.CalledProcessError) as exc:
        sys.exit(f"Run stopped: {exc}")

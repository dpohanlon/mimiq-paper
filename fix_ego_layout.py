#!/usr/bin/env python3
"""Regenerate Figure 6 from the saved graphs with padding for nodes and labels."""

import argparse
import csv
import fcntl
import gzip
import inspect
import json
import os
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace

home = Path.home()
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--out", type=Path, default=home / "mimiq_pbmc_revision/pbmc_empirical_run_2000",
                    help="Output directory of a completed 2,000-gene run")
parser.add_argument("--suite", type=Path, default=home / "mi_empirical_work",
                    help="Directory containing the workflow's plotting scripts")
args = parser.parse_args()
root = args.out.expanduser().resolve()
suite = args.suite.expanduser().resolve()
figures = root / "figure_candidates_unsmoothed_trace"
components = figures / "components"
os.environ.setdefault("MPLCONFIGDIR", str(root / ".matplotlib"))
os.environ.setdefault("MPLBACKEND", "Agg")
sys.dont_write_bytecode = True
sys.path.insert(0, str(suite))

import networkx as nx
import pymupdf
import render_pbmc_paper as renderer

with (root / ".run.lock").open("r+") as lock:
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    if not (root / ".figures-complete").is_file():
        raise RuntimeError("The saved figures are incomplete")
    case, control = "COVID", "Not-COVID"
    summary = json.loads((figures / "figure_summary.json").read_text())
    with gzip.open(components / "rewiring_ego_neighbors.csv.gz", "rt", newline="") as source:
        neighbors = list(csv.DictReader(source))
    focal_gene = summary["focal_gene"]
    if not neighbors or any(row["focal_gene"] != focal_gene for row in neighbors):
        raise RuntimeError("Saved neighbour rows do not match the focal gene")

    graphs = {name: nx.read_graphml(components / f"rewiring_ego_{name}.graphml") for name in (case, control)}
    layout_graph = nx.Graph()
    layout_graph.add_nodes_from([focal_gene, *(row["neighbor"] for row in neighbors)])
    for graph in graphs.values():
        for left, right, attrs in graph.edges(data=True):
            weight = max(float(attrs["weight"]), layout_graph.get_edge_data(left, right, {}).get("weight", 0.0))
            layout_graph.add_edge(left, right, weight=weight)
    positions = nx.spring_layout(layout_graph, seed=0, weight="weight")

    paper = renderer.import_plotters(suite / "meyer_conditions.py")
    graph_source = inspect.getsource(paper._plot_graph_fixed_pos)
    old_bounds = "xy = np.array(list(label_pos.values()), dtype=float)"
    new_bounds = "xy = np.array([*pos.values(), *label_pos.values()], dtype=float)"
    if graph_source.count(old_bounds) != 1 or graph_source.count("0.08 * max(") != 4:
        raise RuntimeError("The existing graph plotter does not have the expected label-only bounds")
    patched = graph_source.replace(old_bounds, new_bounds).replace("0.08 * max(", "0.12 * max(")
    exec(compile(patched, "ego_plot_with_node_bounds", "exec"), paper.__dict__)

    with TemporaryDirectory(dir=figures, prefix=".ego-layout-") as temporary:
        stage = Path(temporary)
        for name, graph in graphs.items():
            paper._plot_graph_fixed_pos(graph, positions, stage / f"rewiring_ego_{name}.pdf", name, "", focal_gene)
        with pymupdf.open() as document:
            page = document.new_page(width=renderer.REWIRING_SIZE[0], height=renderer.REWIRING_SIZE[1])
            rects = renderer.REWIRING_RECTS
            renderer.put_pdf(page, rects["rewiring_top"], components / "rewiring_top.pdf")
            renderer.put_pdf(page, rects["neighbor_bars"], components / "neighbor_bars.pdf")
            de_panel = root / "preprocessing/de/plots/de_top_covid_binary_COVID_vs_Not-COVID.pdf"
            renderer.put_de(page, SimpleNamespace(de_panel=de_panel))
            for name, key, position in ((control, "control_network", (91, 597)), (case, "case_network", (516, 597))):
                renderer.put_pdf(page, rects[key], stage / f"rewiring_ego_{name}.pdf")
                page.insert_text(position, name.replace("-", " "), fontsize=34, fontname="hebo")
            document.save(stage / "covid_rewiring.pdf", garbage=4, deflate=True)

        backups = figures / ".unadjusted_ego_layout"
        backups.mkdir(exist_ok=True)
        replacements = [components / f"rewiring_ego_{name}.pdf" for name in graphs] + [figures / "covid_rewiring.pdf"]
        for target in replacements:
            original = backups / target.name
            if not original.exists():
                shutil.copy2(target, original)
        for target in replacements:
            (stage / target.name).replace(target)

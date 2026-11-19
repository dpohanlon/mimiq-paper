import argparse
import importlib.util
import json
import re
from pathlib import Path
from zipfile import ZipFile

import matplotlib
import numpy as np
import pandas as pd
import pymupdf

matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D


VOLCANO_SIZE = (1060, 1040)
REWIRING_SIZE = (1510, 980)
REWIRING_RECTS = {
    "rewiring_top": (6, 3, 763, 493),
    "neighbor_bars": (776, 12, 1510, 492),
    "control_network": (0, 618, 375, 903),
    "case_network": (391, 618, 767, 903),
    "de": (784, 512, 1510, 980),
}
COLORS = {
    "neither": "#DDDDDD",
    "p_only": "#1EA896",
    "mi_only": "#1D3557",
    "both": "#FF715B",
}
LABELS = {
    "neither": "Fails both",
    "p_only": "Passes p-value",
    "mi_only": "Passes MI",
    "both": "Passes both",
}


def import_plotters(path):
    spec = importlib.util.spec_from_file_location("meyer_conditions", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def read_edges(path):
    edges = pd.read_csv(path)
    if edges[["gene1", "gene2"]].isna().any(axis=None):
        raise ValueError(f"{path} contains empty gene identifiers")
    edge_pairs = np.sort(edges[["gene1", "gene2"]].astype(str).to_numpy(), axis=1)
    edges[["gene1", "gene2"]] = edge_pairs
    if edges.duplicated(["gene1", "gene2"]).any() or (edge_pairs[:, 0] == edge_pairs[:, 1]).any():
        raise ValueError(f"{path} contains duplicate or self edges")
    edges["mi_raw"] = pd.to_numeric(edges["mi_raw"], errors="raise")
    return edges


def threshold_edges(edges, p_column, alpha, quantile, *, require_top_mi_coverage=False):
    edges = edges.copy()
    mi = edges["mi_raw"]
    p = pd.to_numeric(edges[p_column], errors="raise")
    if not np.isfinite(mi).any() or not np.isfinite(p).any() or (p.dropna() < 0).any() or (p.dropna() > 1).any():
        raise ValueError(f"edge tables must contain finite MI and {p_column} in [0, 1]")
    threshold = float(mi[np.isfinite(mi)].quantile(quantile))
    eligible_mi = np.isfinite(mi) & (mi >= threshold)
    eligible_p = np.isfinite(p) & (p <= alpha)
    if require_top_mi_coverage and (eligible_mi & ~np.isfinite(p)).any():
        raise ValueError(f"{p_column} is missing p-values for edges that pass the MI cutoff")
    edges["pval"] = p
    edges["significant"] = eligible_mi & eligible_p
    edges["mi_sig"] = mi.where(edges.significant, 0.0)
    edges["category"] = np.select(
        [edges.significant, eligible_p, eligible_mi], ["both", "p_only", "mi_only"], default="neither"
    )
    return edges, threshold


def axes_from_pdf_rect(fig, rect, size):
    x0, y0, x1, y1 = rect
    w, h = size
    return fig.add_axes((x0 / w, 1 - y1 / h, (x1 - x0) / w, (y1 - y0) / h))


def plot_volcano(edges, mi_threshold, alpha, destination, log_p_column):
    selected = edges[np.isfinite(edges.mi_raw) & np.isfinite(edges.pval)]
    neglog = -np.log10(selected.pval.clip(lower=1e-300))
    if log_p_column is not None:
        log_p = pd.to_numeric(selected[log_p_column], errors="raise")
        neglog = (-log_p / np.log(10)).where(np.isfinite(log_p), neglog)
    else:
        log_p = None
    unresolved_tail = (selected.pval == 0) if log_p is None else ((selected.pval == 0) & ~np.isfinite(log_p))
    coordinates = selected.assign(negative_log_p=neglog)
    w, h = VOLCANO_SIZE
    fig = plt.figure(figsize=(w / 72, h / 72))
    zoom = axes_from_pdf_rect(fig, (119.7, 14.4, 1040.2, 935.4), VOLCANO_SIZE)
    inset_frame = axes_from_pdf_rect(fig, (560, 14.4, 1040.2, 501), VOLCANO_SIZE)
    inset_frame.set_xticks([])
    inset_frame.set_yticks([])
    inset_frame.patch.set_facecolor("white")
    for spine in inset_frame.spines.values():
        spine.set_linewidth(2)
    inset = axes_from_pdf_rect(fig, (622.6, 26.9, 1016.8, 446.8), VOLCANO_SIZE)

    p_line = -np.log10(alpha)
    for ax, factor in ((zoom, 1.83), (inset, 0.827)):
        for category, color in COLORS.items():
            group = coordinates[coordinates.category.eq(category)]
            ax.scatter(group.mi_raw, group.negative_log_p, c=color,
                       s=22 * factor**2, alpha=0.35 if category == "neither" else 0.9,
                       linewidths=0, rasterized=True)
        ax.axhline(p_line, color="black", linestyle="--", linewidth=1.2 * factor)
        ax.axvline(mi_threshold, color="black", linestyle="--", linewidth=1.2 * factor)
        ax.tick_params(labelsize=16 * factor, width=0.8 * factor, length=3.5 * factor)
        for spine in ax.spines.values():
            spine.set_linewidth(0.8 * factor)
        ax.set_xlabel("Mutual information", fontsize=22 * factor)
        ax.set_ylabel("-log10 p-value", fontsize=22 * factor)
    zoom.set(xlim=(0, 0.015), ylim=(0, 10))
    legend = [
        Line2D([], [], linestyle="", marker="o", markersize=np.sqrt(22) * 1.83,
               markerfacecolor=color, markeredgecolor="black", label=LABELS[category])
        for category, color in COLORS.items() if coordinates.category.eq(category).any()
    ]
    zoom.legend(handles=legend, loc="upper left", fontsize=18 * 1.83, framealpha=1.0)
    if unresolved_tail.any():
        inset.text(0.01, 0.985, f"{unresolved_tail.sum()} p-values clipped at 300",
                   ha="left", va="top", fontsize=9, transform=inset.transAxes)
    fig.savefig(destination, dpi=200)
    plt.close(fig)


def plot_neighbors(frame, case, control, focal_gene, path):
    neighbors = frame.sort_values("abs_delta_mi", ascending=False)
    x = np.arange(len(neighbors))
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.bar(x - 0.21, neighbors[f"mi_sig_{case}"], width=0.42, label=case, color="#FF715B")
    ax.bar(x + 0.21, neighbors[f"mi_sig_{control}"], width=0.42, label=control, color="#1D3557")
    ax.set_xticks(x, neighbors.neighbor, rotation=70, ha="right", fontsize=12, rotation_mode="anchor")
    ax.set_ylabel(f"Significant MI with {focal_gene}", fontsize=12)
    ax.legend(fontsize=12)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def put_pdf(page, destination, source, *, clip=None):
    with pymupdf.open(source) as document:
        page.show_pdf_page(pymupdf.Rect(destination), document, 0, clip=clip, keep_proportion=False)


def put_de(page, args):
    de_rect = REWIRING_RECTS["de"]
    if args.de_panel:
        put_pdf(page, de_rect, args.de_panel)
    else:
        with ZipFile(args.submitted_archive) as archive:
            panel = archive.read("figs/covid_rewiring.pdf")
        with pymupdf.open(stream=panel, filetype="pdf") as source:
            rect = pymupdf.Rect(de_rect)
            page.show_pdf_page(rect, source, 0, clip=rect)


def render_rewiring(module, case, control, args, components, output):
    diff = module.differential_network(control, case).sort_values("abs_delta_mi", ascending=False)
    ranking = module.per_gene_rewiring(diff, use_sig_only=True).sort_values("rewiring_score", ascending=False)
    diff.to_csv(output / "differential_edges.csv.gz", index=False)
    ranking.to_csv(output / "gene_rewiring.csv.gz", index=False)
    if ranking.empty:
        (output / "covid_rewiring.pdf").unlink(missing_ok=True)
        return None, False
    tc_receptor = re.compile(r"^(TRAV|TRAJ|TRAC|TRBV|TRBJ|TRBC|TRDV|TRDJ|TRDC)")
    hub_candidates = ranking[~ranking.gene.str.match(tc_receptor)]
    if hub_candidates.empty:
        hub_candidates = ranking

    hub = str(hub_candidates.iloc[0].gene)
    top_panel = components / "rewiring_top.pdf"
    module.plot_top_gene_rewiring(hub_candidates, "", top_panel, top_n=30)
    prefix = components / "rewiring"
    have_graphs = module.write_and_plot_ego_across_conditions(
        {args.case_name: case, args.control_name: control}, hub, str(prefix), "",
        top_k_neighbors=args.ego_top_k, seed=args.seed,
    )
    if have_graphs:
        neighbor_table = pd.read_csv(f"{prefix}_ego_neighbors.csv.gz")
        plot_neighbors(neighbor_table, args.case_name, args.control_name, hub, components / "neighbor_bars.pdf")
    else:
        (components / "neighbor_bars.pdf").unlink(missing_ok=True)

    with pymupdf.open() as composite:
        page = composite.new_page(width=REWIRING_SIZE[0], height=REWIRING_SIZE[1])
        put_pdf(page, REWIRING_RECTS["rewiring_top"], top_panel)
        put_de(page, args)
        if have_graphs:
            put_pdf(page, REWIRING_RECTS["neighbor_bars"], components / "neighbor_bars.pdf")
            for name, key, position in ((args.control_name, "control_network", (91, 597)),
                                        (args.case_name, "case_network", (516, 597))):
                put_pdf(page, REWIRING_RECTS[key], f"{prefix}_ego_{module._slug(name)}.pdf")
                page.insert_text(position, name.replace("-", " "), fontsize=34, fontname="hebo")
        destination = output / "covid_rewiring.pdf"
        temporary = destination.with_suffix(".tmp.pdf")
        composite.save(temporary, garbage=4, deflate=True)
        temporary.replace(destination)
    return hub, have_graphs


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--case-edges", type=Path, required=True)
    parser.add_argument("--control-edges", type=Path, required=True)
    parser.add_argument("--meyer-script", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    de = parser.add_mutually_exclusive_group(required=True)
    de.add_argument("--de-panel", type=Path)
    de.add_argument("--submitted-archive", type=Path)
    parser.add_argument("--p-column", default="pval")
    parser.add_argument("--log-p-column")
    parser.add_argument("--network-p-column")
    parser.add_argument("--p-threshold", type=float, default=0.05)
    parser.add_argument("--mi-quantile", type=float, default=0.9)
    parser.add_argument("--case-name", default="COVID")
    parser.add_argument("--control-name", default="Not-COVID")
    parser.add_argument("--ego-top-k", type=int, default=5)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    if not 0.0 < args.p_threshold < 1.0 or not 0.0 < args.mi_quantile < 1.0:
        parser.error("--p-threshold and --mi-quantile must lie between zero and one")
    if args.ego_top_k < 1 or args.case_name == args.control_name:
        parser.error("provide positive --ego-top-k and distinct condition names")

    raw_case, raw_control = read_edges(args.case_edges), read_edges(args.control_edges)
    case, cutoff_case = threshold_edges(raw_case, args.p_column, args.p_threshold, args.mi_quantile)
    control, cutoff_control = threshold_edges(raw_control, args.p_column, args.p_threshold, args.mi_quantile)
    network_p_column = args.network_p_column or args.p_column
    if args.network_p_column is None:
        network_case, network_control = case, control
    else:
        network_case, _ = threshold_edges(raw_case, network_p_column, args.p_threshold, args.mi_quantile,
                                          require_top_mi_coverage=True)
        network_control, _ = threshold_edges(raw_control, network_p_column, args.p_threshold, args.mi_quantile,
                                             require_top_mi_coverage=True)
    log_p_column = args.log_p_column
    if log_p_column is None and args.p_column == "pval" and "log_pval" in case:
        log_p_column = "log_pval"
    case_keys = pd.MultiIndex.from_frame(case[["gene1", "gene2"]])
    control_keys = pd.MultiIndex.from_frame(control[["gene1", "gene2"]])
    gene_count = pd.Index(case_keys.get_level_values(0).union(case_keys.get_level_values(1))).nunique()
    if len(case_keys) != gene_count * (gene_count - 1) // 2 or len(case_keys) != len(control_keys) or not case_keys.isin(control_keys).all():
        raise ValueError("The case and control tables must contain every pair in the same gene panel")
    output = args.output
    components = output / "components"
    components.mkdir(parents=True, exist_ok=True)
    module = import_plotters(args.meyer_script)
    plot_volcano(case, cutoff_case, args.p_threshold, output / "mi_volcano.pdf", log_p_column)
    hub, have_graphs = render_rewiring(module, network_case, network_control, args, components, output)
    for name, table in ((args.case_name, network_case), (args.control_name, network_control)):
        table.to_csv(output / f"edges_paper_{module._slug(name)}.csv.gz", index=False)
    summary = {
        "p_column": args.p_column,
        "network_p_column": network_p_column,
        "p_threshold": args.p_threshold,
        "mi_quantile": args.mi_quantile,
        "case_mi_threshold": cutoff_case,
        "control_mi_threshold": cutoff_control,
        "case_categories": case.category.value_counts().to_dict(),
        "control_categories": control.category.value_counts().to_dict(),
        "network_case_edges": int(network_case.significant.sum()),
        "network_control_edges": int(network_control.significant.sum()),
        "focal_gene": hub,
        "ego_network_plotted": have_graphs,
    }
    (output / "figure_summary.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()

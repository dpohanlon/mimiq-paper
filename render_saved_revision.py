import argparse
import json
from pathlib import Path

import h5py
import pandas as pd

from fast_mi_spike_slab_80zi import plot_method_bars, save_distribution_diagnostic
from fast_mi_timing_real import load_results_csv, plot_results
from mi_violin import normalise_comparison_columns, plot_marginal_comparison


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-dir", type=Path, default=Path(__file__).parent / "revision_data")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    prefix = "figure3a_spike_slab_80zi"
    summary = pd.read_csv(args.source_dir / f"{prefix}_summary.csv")
    metadata = json.loads((args.source_dir / f"{prefix}_metadata.json").read_text())
    plot_method_bars(summary, str(args.output / prefix))
    with h5py.File(args.source_dir / f"{prefix}_data.h5", "r") as source:
        samples = source["first_samples"][()]
    save_distribution_diagnostic(
        samples, slab_r=metadata["slab_r"], slab_p=metadata["slab_p"],
        zero_probability=metadata["zero_probability"], out_prefix=str(args.output / prefix),
    )

    comparisons = pd.read_csv(args.source_dir / "figure5A_marginal_comparison_data.csv")
    comparisons = normalise_comparison_columns(comparisons)
    plot_marginal_comparison(
        comparisons, n_bins=8, min_bin_count=5,
        out_path=str(args.output / "figure5A_marginal_comparison.pdf"),
    )
    timings = load_results_csv(str(args.source_dir / "timing_real_pbmc.csv"))
    plot_results(timings, str(args.output / "timing_real_pbmc"))

    filenames = [
        "figure3a_spike_slab_80zi.pdf",
        "figure3a_spike_slab_80zi_marginal.pdf",
        "figure5A_marginal_comparison.pdf",
        "figure5A_marginal_comparison_tight.pdf",
        "timing_real_pbmc_timing.pdf",
        "timing_real_pbmc_memory.pdf",
    ]
    manifest = {
        "source_directory": str(args.source_dir.resolve()),
        "source": "saved numerical results from the paper revision",
        "quantity": "MI estimator comparisons and MI-only timing",
        "figures": filenames,
    }
    (args.output / "revision_mi_figures.json").write_text(json.dumps(manifest, indent=2) + "\n")
    for filename in filenames:
        print(args.output / filename)


if __name__ == "__main__":
    main()

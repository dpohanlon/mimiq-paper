# MIMIQ paper results

This repository contains the analysis and figure scripts for *MIMIQ: Fast mutual information calculation and significance testing for single-cell RNA sequencing analysis*.

| Manuscript analysis | Entry point |
| --- | --- |
| Figure 2 and the leaf-size sensitivity analysis | [`render_empirical_simulation.py`](render_empirical_simulation.py) |
| Figure 3A spike-and-slab comparison and marginal diagnostic | [`fast_mi_spike_slab_80zi.py`](fast_mi_spike_slab_80zi.py) |
| Figure 3B estimator comparison | [`fast_mi_plots.py`](fast_mi_plots.py) |
| Figure 4 synthetic timing benchmarks | [`fast_mi_timing.py`](fast_mi_timing.py) |
| Real PBMC timing and memory revision panels | [`fast_mi_timing_real.py`](fast_mi_timing_real.py) |
| Figure 5A empirical and fitted marginal comparison | [`mi_data.py`](mi_data.py) and [`mi_violin.py`](mi_violin.py) |
| Figures 5B and 6 pooled naïve CD4 analysis | [`run_mimiq_pbmc_2000.py`](run_mimiq_pbmc_2000.py) and [`fix_ego_layout.py`](fix_ego_layout.py) |

The trace-calibrated analyses use the patched MIMIQ build at the revision described in [the native build instructions](native/README.md). On `ruben`, the runner defaults to the existing build at `~/mimiq_pbmc_revision/mi_empirical_work/mimiq-build/python`. The standalone simulation command needs that directory on `PYTHONPATH`. The original estimator comparison and timing benchmarks also use [pyFastGeneMI](https://github.com/dpohanlon/pyfastgenemi).

## Rerun Figures 5B and 6 on `ruben`

The runner reuses the archived QC cell IDs, reads the [Yoshida et al.](https://www.nature.com/articles/s41586-021-04345-x) raw H5AD, and reconstructs the ordered 2,000-gene panel without thinning. It tests 1,999,000 pairs per arm using the cross-fitted trace-adjusted reference, with `min_pop=25`, minimum expected count 5, MI pseudocount 0.5, inference pseudocount 0, and fold seeds 0 and 1. The comparison is COVID versus Healthy plus Post-COVID.

Run from the checkout on the Mac. Use an unused output directory for a fresh run. The commands use the verified `~/mi_empirical_work` suite on `ruben`. If you place this checkout on `ruben`, pass its path as `--suite` to both commands to use its scripts.

```bash
ssh -T -o ServerAliveInterval=30 -o ServerAliveCountMax=3 ruben \
  'PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 "$HOME/miniforge3/bin/python3" - --out "$HOME/mimiq_pbmc_revision/pbmc_empirical_run_2000_reproduction"' \
  < run_mimiq_pbmc_2000.py && \
ssh -T ruben \
  'OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 "$HOME/miniforge3/bin/python3" - --out "$HOME/mimiq_pbmc_revision/pbmc_empirical_run_2000_reproduction"' \
  < fix_ego_layout.py
```

The PDFs are `mi_volcano.pdf` and `covid_rewiring.pdf` under `figure_candidates_unsmoothed_trace/` in the run directory. The layout script reuses the saved graphs and retains the initial PDFs in `.unadjusted_ego_layout`. Run the first command alone with `--check` for preflight, or add `--resume` to continue an interrupted run in the same directory. The verified 2,000-gene run is in `~/mimiq_pbmc_revision/pbmc_empirical_run_2000` on `ruben`.

## Simulations and saved revision panels

With the patched MIMIQ on `PYTHONPATH`, this command regenerates Figure 2 and the leaf-size sensitivity analysis. The saved simulation outputs are in `figures_unsmoothed/`.

```bash
OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 python render_empirical_simulation.py \
  --reps 16 --leaf-reps 18 --inference-pseudocount 0 \
  --variant unsmoothed_inference --out simulated_figures
```

Render six revision PDFs for the spike-and-slab, marginal comparison, and real-data timing analyses from the numerical inputs in `revision_data/`.

```bash
python render_saved_revision.py --output revision_figures/mi_comparisons
```

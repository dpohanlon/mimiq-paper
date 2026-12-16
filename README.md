# MIMIQ paper results

Analysis and figure scripts for *MIMIQ: Fast mutual information calculation and significance testing for single-cell RNA sequencing analysis*.

## Setup

Build the patched MIMIQ following [native/README.md](native/README.md) and put the build's `python` directory on `PYTHONPATH`. Figures 3 and 4 and the real-data timings also need [pyFastGeneMI](https://github.com/dpohanlon/pyfastgenemi).

The PBMC analyses use the raw H5AD from [Yoshida et al.](https://www.nature.com/articles/s41586-021-04345-x), written as `pbmc.h5ad` below.

## Simulations and benchmarks

```bash
# Figure 2 and leaf-size sensitivity
python render_empirical_simulation.py --inference-pseudocount 0 --variant unsmoothed_inference --out simulated_figures

# Figure 3A
python fast_mi_spike_slab_80zi.py

# Figure 3B
python fast_mi_plots.py

# Figure 4
python fast_mi_timing.py
```

## PBMC analyses

```bash
# Figure 5A
python mi_data.py --h5ad pbmc.h5ad --out_h5 pairs.h5
python mi_violin.py --h5ad pbmc.h5ad --pairs-h5 pairs.h5

# Real-data timing and memory
python fast_mi_timing_real.py --h5ad pbmc.h5ad --pairs_h5 pairs.h5
```

Figures 5B and 6 also need the archived QC table at `<archive>/qc/qc_obs_metrics.csv.gz`. The output directory must be new and outside this checkout.

```bash
python run_mimiq_pbmc_2000.py --suite . --archive <archive> --raw-h5ad pbmc.h5ad \
  --mimiq-python <build>/python --out ../pbmc_run
python fix_ego_layout.py --suite . --out ../pbmc_run
```

Figure S4 uses the count matrices from that run. The plot also needs a `donor_metadata.csv` in `../loo_run` with columns `donor` and `group` (`Adult` or `Paediatric`).

```bash
python true_loo_fixed_genes.py --arms ../pbmc_run/preprocessing/arms --out ../loo_run \
  --genes TNFAIP3,NFKBIA,JUN,PPP1R15A,FTH1,EIF1,RGS1,TSC22D3,EEF2,FOS,UBC,JUNB,TUBA1A,KLF6,CD69,DUSP1,ZFP36,PTGER4,YPEL5,HLA-B
python summarise_true_loo.py ../loo_run
python plot_true_loo_fig_s4.py --data ../loo_run --out loo_true_fixed_genes.pdf
```

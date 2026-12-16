import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest

if len(sys.argv) != 2:
    sys.exit("usage: python summarise_true_loo.py LOO_OUTPUT_DIR")
D = Path(sys.argv[1])
rec = pd.read_csv(D / "loo_records.csv")
ranks = pd.read_csv(D / "loo_training_ranks.csv")
units = pd.read_csv(D / "units.csv").set_index("donor")
fixed = ranks.gene.unique().tolist()
FOCUS = ["TNFAIP3", "NFKBIA", "JUN", "FOS", "PPP1R15A", "ZFP36"]
pd.set_option("display.width", 250, "display.max_rows", 400)
rng = np.random.default_rng(0)

print("== training rank of fixed genes under true LOO (41 folds)")
r = ranks.groupby("gene").agg(median_rank=("train_rank", "median"), worst=("train_rank", "max"),
                             in_top20=("train_rank", lambda x: (x <= 20).mean()),
                             median_degree=("degree", "median")).loc[fixed]
print(r.to_string())

cfg_rows, gene_rows, unit_rows = [], [], []
for (cut, siz, cdef, met), g in rec[rec.gene != "__null__"].groupby(["cutoff", "sizing", "cohort_def", "metric"]):
    held = g.held_out.unique()
    tag = "all" if siz == "all" else f"down{cut}"
    null = np.stack([np.load(D / f"null_{h}_{cut}_{tag}_{cdef}_{met}.npy") for h in held])  # units x genes
    eligible = np.isfinite(null).all(0)
    conc_all = (null[:, eligible] > 0).mean(0)
    for gene, gg in g.groupby("gene"):
        k, n = int((gg.aligned > 0).sum()), len(gg)
        c = k / n
        gene_rows.append(dict(cutoff=cut, sizing=siz, cohort_def=cdef, metric=met, gene=gene, n=n,
                              concordance=round(c, 3), median_aligned=gg.aligned.median(),
                              sign_p=binomtest(k, n, 0.5, alternative="greater").pvalue,
                              pct_vs_all_genes=round((conc_all < c).mean() + 0.5 * (conc_all == c).mean(), 3)))
    piv = g.pivot(index="held_out", columns="gene", values="aligned")
    fixed_conc = (piv[fixed] > 0).mean(0).mean()
    # random 20-gene sets from eligible genes
    rand = np.array([conc_all[rng.choice(len(conc_all), len(fixed), replace=False)].mean() for _ in range(20000)])
    n_cov = int((units.loc[held].cohort == "COVID").sum())
    cfg_rows.append(dict(cutoff=cut, sizing=siz, cohort_def=cdef, metric=met, n_units=len(held), n_covid=n_cov,
                         n_noncovid=len(held) - n_cov, set_concordance=round(fixed_conc, 3),
                         null_median_gene=round(np.median(conc_all), 3),
                         random_set_mean=round(rand.mean(), 3),
                         set_perm_p=(1 + (rand >= fixed_conc).sum()) / (1 + len(rand))))
    if met == "edgewise" and siz == "all" and cdef == "Healthy+Post":
        for h, row in piv.iterrows():
            unit_rows.append(dict(cutoff=cut, held_out=h, cohort=units.loc[h].cohort, status=units.loc[h].status,
                                  n_cells=units.loc[h].n_cells, frac_fixed_aligned=round((row[fixed] > 0).mean(), 2),
                                  TNFAIP3=round(row["TNFAIP3"], 3), NFKBIA=round(row["NFKBIA"], 3)))

cfg = pd.DataFrame(cfg_rows)
genes = pd.DataFrame(gene_rows)
unit = pd.DataFrame(unit_rows)
cfg.to_csv(D / "summary_configs.csv", index=False)
genes.to_csv(D / "summary_genes.csv", index=False)
unit.to_csv(D / "summary_units.csv", index=False)
r.to_csv(D / "summary_training_ranks.csv")

print("\n== set-level: 20 fixed genes vs random 20-gene sets")
print(cfg.to_string(index=False))
print("\n== focus genes")
f = genes[genes.gene.isin(FOCUS)].copy()
f["cell"] = f.concordance.map("{:.2f}".format) + " (p" + f.sign_p.map("{:.3f}".format) + ", pct" + f.pct_vs_all_genes.map("{:.2f}".format) + ")"
print(f.pivot_table(index=["metric", "sizing", "cohort_def", "cutoff"], columns="gene", values="cell", aggfunc="first")[FOCUS].to_string())
print("\n== all fixed genes, main config (edgewise, all cells, Healthy+Post)")
m = genes[(genes.metric == "edgewise") & (genes.sizing == "all") & (genes.cohort_def == "Healthy+Post")]
print(m.pivot(index="gene", columns="cutoff", values=["concordance", "pct_vs_all_genes", "sign_p"]).loc[fixed].round(3).to_string())
print("\n== per held-out unit (edgewise, all cells, Healthy+Post)")
print(unit.sort_values(["cutoff", "cohort", "frac_fixed_aligned"]).to_string(index=False))

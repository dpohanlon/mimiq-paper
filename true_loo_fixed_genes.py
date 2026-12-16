"""True leave-one-individual-out validation of fixed candidate rewiring genes.

For every held-out individual, the pooled COVID and non-COVID analyses are refitted
without any of that individual's cells (in either arm), so the retained edge sets
E0 and E1, the per-edge pooled MI differences and the training rewiring ranking are all
independent of the held-out donor. The candidate gene list is fixed in advance.

Per-donor MI is computed once per donor unit (all 2000 genes), with all cells and
downsampled to the cutoff. Donor units are (individual, status) with >= cutoff cells.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest

import mimiq
from empirical_paper import empirical_pair_statistics, pair_pvalues

MIN_POP, MIN_EXPECTED, PSEUDO, INF_PSEUDO, ALPHA, MI_Q = 25, 5.0, 0.5, 0.0, 0.05, 0.90
ARM_SEED = {"COVID": 0, "Not-COVID": 1}


def load_arms(base):
    arms = {}
    genes = None
    for arm in ("COVID", "Not-COVID"):
        with np.load(base / f"counts_{arm}.npz", allow_pickle=False) as d:
            arms[arm] = dict(
                counts=np.asarray(d["counts"], dtype=np.int32),
                donors=d["donors"].astype(str),
                status=d["covid_status"].astype(str),
            )
            g = d["genes"].astype(str)
            assert genes is None or np.array_equal(genes, g)
            genes = g
    return arms, genes


def pooled_fit(arms, exclude):
    """Retained-edge masks and MI for both arms, excluding one individual's cells."""
    out = {}
    for arm, a in arms.items():
        keep = a["donors"] != exclude if exclude else np.ones(len(a["donors"]), bool)
        x = np.ascontiguousarray(a["counts"][keep])
        _, mi, q, df, tau, tau2 = empirical_pair_statistics(
            x, min_pop=MIN_POP, min_expected=MIN_EXPECTED, seed=ARM_SEED[arm],
            pseudocount=PSEUDO, inference_pseudocount=INF_PSEUDO,
        )
        p, _, _ = pair_pvalues(q, df, tau, tau2, "trace")
        thr = np.quantile(mi[np.isfinite(mi)], MI_Q)
        out[arm] = dict(mi=mi.astype(np.float32),
                        keep=np.isfinite(mi) & np.isfinite(p) & (p <= ALPHA) & (mi >= thr),
                        n_cells=int(keep.sum()))
    both = out["COVID"]["keep"] & out["Not-COVID"]["keep"]
    delta = out["COVID"]["mi"] - out["Not-COVID"]["mi"]
    return both, delta, {a: (int(v["keep"].sum()), v["n_cells"]) for a, v in out.items()}


def donor_mi(counts, seed):
    n = counts.shape[0]
    min_pop = min(MIN_POP, max(2, n // 8))  # same rule as patient_covid_rewiring.py
    _, mi, *_ = empirical_pair_statistics(
        np.ascontiguousarray(counts), min_pop=min_pop, min_expected=MIN_EXPECTED, seed=seed,
        pseudocount=PSEUDO, inference_pseudocount=INF_PSEUDO,
    )
    return mi.astype(np.float32)


def gene_sum(values, iu, ju, n_genes):
    return (np.bincount(iu, weights=values, minlength=n_genes)
            + np.bincount(ju, weights=values, minlength=n_genes))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--genes", required=True)
    ap.add_argument("--cutoffs", default="100,200")
    ap.add_argument("--min-edges", type=int, default=5)
    ap.add_argument("--max-folds", type=int, default=0, help="smoke test")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    log = open(args.out / "progress.log", "a")

    def say(msg):
        line = f"{time.strftime('%H:%M:%S')} {msg}"
        print(line, flush=True)
        log.write(line + "\n")
        log.flush()

    arms, genes = load_arms(args.arms)
    G = len(genes)
    iu, ju = np.triu_indices(G, 1)
    gidx = {g: i for i, g in enumerate(genes)}
    fixed = [g for g in args.genes.split(",")]
    missing = [g for g in fixed if g not in gidx]
    assert not missing, missing
    fixed_idx = np.array([gidx[g] for g in fixed])
    cutoffs = [int(c) for c in args.cutoffs.split(",")]

    # Donor units: (individual, status) with >= min cutoff cells.
    rows = []
    for arm, a in arms.items():
        frame = pd.DataFrame({"donor": a["donors"], "status": a["status"]})
        for (d, s), n in frame.groupby(["donor", "status"]).size().items():
            rows.append(dict(arm=arm, donor=d, status=s, n_cells=int(n)))
    units = pd.DataFrame(rows)
    units["cohort"] = np.where(units.status == "COVID-19", "COVID", "non-COVID")
    units = units[units.n_cells >= min(cutoffs)].reset_index(drop=True)
    units["unit"] = units.donor + "|" + units.status
    assert units.donor.is_unique, "an individual has two qualifying units"
    units.to_csv(args.out / "units.csv", index=False)
    say(f"{len(units)} units >= {min(cutoffs)} cells: {units.groupby('status').size().to_dict()}")

    # Sanity check: the full-data pooled fit reproduces the paper's edge counts and ranking.
    both_full, delta_full, counts_full = pooled_fit(arms, None)
    r_full = gene_sum(np.where(both_full, np.abs(delta_full), 0.0), iu, ju, G)
    top_full = [genes[i] for i in np.argsort(-r_full)[:20]]
    say(f"full fit retained {counts_full}; top5 {top_full[:5]}; "
        f"TNFAIP3 R={r_full[gidx['TNFAIP3']]:.4f}")
    json.dump(dict(retained=counts_full, top20=top_full,
                   fixed_matches_full_top20=top_full == fixed),
              open(args.out / "full_fit_check.json", "w"), indent=1)

    # Per-donor MI, computed once; 'all' uses every cell, 'down<c>' a random c-cell subset.
    donor_cache = args.out / "donor_mi.npz"
    if donor_cache.exists():
        dm = dict(np.load(donor_cache))
    else:
        dm = {}
        for k, u in units.iterrows():
            a = arms[u.arm]
            x = a["counts"][(a["donors"] == u.donor) & (a["status"] == u.status)]
            dm[f"{u.unit}::all"] = donor_mi(x, 1000 + k)
            for c in cutoffs:
                if u.n_cells >= c:
                    sub = np.random.default_rng(7 + k).choice(len(x), c, replace=False)
                    dm[f"{u.unit}::down{c}"] = donor_mi(x[np.sort(sub)], 2000 + k)
            say(f"donor MI {k + 1}/{len(units)} {u.unit} n={u.n_cells}")
        np.savez(donor_cache, **dm)

    folds = units.donor.tolist()
    if args.max_folds:
        folds = folds[: args.max_folds]
    records, ranks = [], []
    for f, held in enumerate(folds):
        t0 = time.time()
        both, delta, counts = pooled_fit(arms, held)
        e = np.flatnonzero(both)
        ei, ej = iu[e], ju[e]
        degree = gene_sum(np.ones(len(e)), ei, ej, G)
        r_train = gene_sum(np.abs(delta[e]), ei, ej, G)
        order = np.argsort(-r_train)
        rank = np.empty(G, int)
        rank[order] = np.arange(1, G + 1)
        for g in fixed:
            ranks.append(dict(held_out=held, gene=g, train_rank=int(rank[gidx[g]]),
                              train_R=float(r_train[gidx[g]]), degree=int(degree[gidx[g]])))
        d_sign = np.sign(delta[e])

        for cutoff in cutoffs:
            for sizing in ("all", f"down{cutoff}"):
                for cohort_def in ("Healthy+Post", "Healthy-only"):
                    sel = units[units.n_cells >= cutoff]
                    if cohort_def == "Healthy-only":
                        sel = sel[sel.status != "Post-COVID-19"]
                    if held not in set(sel.donor):
                        continue
                    # Per-unit normalised edge MI: divide by the unit's mean MI on the fold network.
                    X = np.stack([dm[f"{u}::{sizing}"][e] for u in sel.unit])
                    X = X / X.mean(axis=1, keepdims=True)
                    lab = sel.cohort.to_numpy()
                    h = np.flatnonzero(sel.donor.to_numpy() == held)[0]
                    tr = np.arange(len(sel)) != h
                    covid_tr, non_tr = tr & (lab == "COVID"), tr & (lab == "non-COVID")
                    is_covid = lab[h] == "COVID"
                    # (A) normalised gene connectivity, aligned to training-donor direction.
                    with np.errstate(invalid="ignore", divide="ignore"):
                        conn = np.stack([gene_sum(row, ei, ej, G) for row in X]) / degree
                    mc, mn = conn[covid_tr].mean(0), conn[non_tr].mean(0)
                    s = np.sign(mc - mn)
                    a_conn = s * (conn[h] - mn) if is_covid else s * (mc - conn[h])
                    # (B) edge-wise agreement with the pooled-training MI difference direction.
                    ec, en = X[covid_tr].mean(0), X[non_tr].mean(0)
                    dev = (X[h] - en) if is_covid else (ec - X[h])
                    with np.errstate(invalid="ignore", divide="ignore"):
                        a_edge = gene_sum(d_sign * dev, ei, ej, G) / degree
                    ok = degree >= args.min_edges
                    for name, val in (("connectivity", a_conn), ("edgewise", a_edge)):
                        v = np.where(ok, val, np.nan)
                        for gi in fixed_idx:
                            records.append(dict(held_out=held, cohort=lab[h], cutoff=cutoff,
                                                sizing="all" if sizing == "all" else "downsampled",
                                                cohort_def=cohort_def, metric=name,
                                                gene=genes[gi], aligned=float(v[gi])))
                        # Null: summary over all eligible genes for this unit.
                        records.append(dict(held_out=held, cohort=lab[h], cutoff=cutoff,
                                            sizing="all" if sizing == "all" else "downsampled",
                                            cohort_def=cohort_def, metric=name, gene="__null__",
                                            aligned=float(np.nanmean(v > 0)), n_null=int(ok.sum())))
                        np.save(args.out / f"null_{held}_{cutoff}_{sizing}_{cohort_def}_{name}.npy",
                                v.astype(np.float32))
        say(f"fold {f + 1}/{len(folds)} held={held} retained={counts} "
            f"TNFAIP3 rank={rank[gidx['TNFAIP3']]} ({time.time() - t0:.0f}s)")
        pd.DataFrame(records).to_csv(args.out / "loo_records.csv", index=False)
        pd.DataFrame(ranks).to_csv(args.out / "loo_training_ranks.csv", index=False)
    say("done")


if __name__ == "__main__":
    main()

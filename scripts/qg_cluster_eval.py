#!/usr/bin/env python3
"""Cluster-level evaluation of the Quark-Gluon jet benchmarks (issue #8): what is inside the clusters, not just the MSE.

Steps:
  capture <dataset>  re-fit seed 0 of bench_<dataset> exactly as the runner does (same start, same recipes, same per-k
                     o-means index), keep the centroids after every budget and compare the test MSE with the stored rows.
                     The difference must be exactly 0.  -> cluster_eval/centroids_seed0.npz, repro.json
  analyze <dataset>  figures f1-f7 for that dataset (f5, the jet pictures, only for the particle-list version).
  singletons <dataset>  table of the one-jet k-means clusters (f6_one_jet_clusters.csv).
  summary            figures f8 (cost against k, both versions) and f9 (the extra preprocessing checks).

Every figure is written as <name>.png (light), <name>_dark.png and <name>.csv (the plotted numbers) in
results/bench_<dataset>/cluster_eval/ (f8 and f9 in bench_qgjets150). Pictures of one set of clusters use seed 0; cost
numbers use all three seeds. Quark/gluon labels are used only here, after clustering.
Usage: uv run python scripts/qg_cluster_eval.py {capture,analyze,singletons,summary} [qgjets150|qgfeat7]
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from calo_cluster_eval import (  # noqa: E402 (needs the sys.path line above)
    ALGOS,
    EPOCHS,
    LLOYD_ITERS,
    SEED,
    budgets,
    canvas,
    cost_table,
    legend,  # noqa: E402
    sample_sqdist,
    save,
    skey,
    summarize_cost,
)
from keo.algos.base import Budget  # noqa: E402
from keo.algos.emeans import EMeans  # noqa: E402
from keo.algos.init import random_row_init  # noqa: E402
from keo.algos.lloyd import Lloyd  # noqa: E402
from keo.algos.omeans import OMeans  # noqa: E402
from keo.analysis.figures import MARKER, NAME  # noqa: E402
from keo.bench.experiment import load_experiment_config  # noqa: E402
from keo.config import load_dataset_config  # noqa: E402
from keo.data.prep import fit_standardizer, load_raw, prepare  # noqa: E402
from keo.metrics.core import assign, mse  # noqa: E402

DATASETS = ("qgjets150", "qgfeat7")
# The first measured budget at or above every median "passes to match Lloyd@25" of the main runs (largest median 2.95).
MATCHED = 3.0
LABEL3 = [("k-means, 25 passes", "lloyd"), ("e-means, 3 passes", "emeans"), ("o-means, 3 passes", "omeans")]
VARIANT_NAMES = [  # (experiment, dataset, short name used on the extra-check figure)
    ("bench_qgjets150", "qgjets150", "main: 50 particles"),
    ("ablate_qgjets96", "qgjets96", "32 particles"),
    ("ablate_qgjets300", "qgjets300", "100 particles"),
    ("ablate_qgjets150phys", "qgjets150phys", "50 particles, physical scale"),
    ("bench_qgfeat7", "qgfeat7", "7 summary numbers"),
]


# ======================================================================================================= measures
def greedy_match_share(a: np.ndarray, b: np.ndarray, k: int) -> float:
    """Share of rows in matched clusters when clusters of `a` and `b` are paired one-to-one, largest overlap first.

    Greedy pairing is a lower bound on the best (Hungarian) pairing; it is used because k reaches 16,384.
    """
    code, count = np.unique(a.astype(np.int64) * k + b.astype(np.int64), return_counts=True)
    used_a, used_b = np.zeros(k, dtype=bool), np.zeros(k, dtype=bool)
    total = 0
    for i in np.argsort(-count, kind="stable"):
        x, y = divmod(int(code[i]), k)
        if not used_a[x] and not used_b[y]:
            used_a[x] = used_b[y] = True
            total += int(count[i])
    return total / a.shape[0]


def held_out_information(
    train_group: np.ndarray, train_label: np.ndarray, test_group: np.ndarray, test_label: np.ndarray, n_groups: int
) -> float:
    """Bits about the quark/gluon label gained by knowing a jet's group, measured on rows not used for the estimate.

    The quark share of every group is estimated on the train rows (add one half to each count); the result is the entropy
    of the test labels minus their mean log loss under those shares. 0 = the group says nothing, 1 = it settles the label.
    """
    n = np.bincount(train_group, minlength=n_groups).astype(np.float64)
    q = np.bincount(train_group, weights=train_label.astype(np.float64), minlength=n_groups)
    p = (q + 0.5) / (n + 1.0)
    y = test_label.astype(np.float64)
    loss = -np.mean(y * np.log2(p[test_group]) + (1 - y) * np.log2(1 - p[test_group]))
    base = y.mean()
    entropy = -(base * np.log2(base) + (1 - base) * np.log2(1 - base))
    return float(entropy - loss)


def variance_explained(group: np.ndarray, values: np.ndarray, n_groups: int) -> float:
    """Share of the variance of `values` that lies between the groups (1 = the group fixes the value, 0 = unrelated)."""
    v = values.astype(np.float64)
    n = np.bincount(group, minlength=n_groups)
    s = np.bincount(group, weights=v, minlength=n_groups)
    ok = n > 0
    between = float((n[ok] * (s[ok] / n[ok] - v.mean()) ** 2).sum())
    total = float(((v - v.mean()) ** 2).sum())
    return between / total if total > 0 else 0.0


def group_gaps(d2_method: np.ndarray, d2_reference: np.ndarray, groups: dict) -> dict:
    """Per group of rows: mean squared error of a method relative to the reference partition, minus 1."""
    return {name: float(d2_method[m].mean() / d2_reference[m].mean() - 1.0) for name, m in groups.items()}


def particle_groups(train_n: np.ndarray, test_n: np.ndarray, label: np.ndarray) -> dict:
    """Masks over the test rows: everything, quark, gluon and four particle-count groups (quartiles of the train rows)."""
    q1, q2, q3 = (int(v) for v in np.quantile(train_n, [0.25, 0.5, 0.75]))
    out = {"all jets": np.ones(len(test_n), dtype=bool), "quark": label == 1, "gluon": label == 0}
    out[f"1-{q1} particles"] = test_n <= q1
    out[f"{q1 + 1}-{q2} particles"] = (test_n > q1) & (test_n <= q2)
    out[f"{q2 + 1}-{q3} particles"] = (test_n > q2) & (test_n <= q3)
    out[f"{q3 + 1}+ particles"] = test_n > q3
    return out


def one_jet_clusters(first: np.ndarray, last: np.ndarray, start_rows: np.ndarray, k: int) -> dict:
    """Jets that sit alone in a cluster after the first and the last pass of one run, and whether they are starting jets."""
    a = np.flatnonzero((np.bincount(first, minlength=k) == 1)[first])
    b = np.flatnonzero((np.bincount(last, minlength=k) == 1)[last])
    return dict(
        alone_after_first=len(a),
        alone_after_last=len(b),
        alone_both_times=len(np.intersect1d(a, b)),
        alone_after_last_on_own_start=int((np.asarray(start_rows)[last[b]] == b).sum()),
        rows=b,
    )


# ======================================================================================================= setup
class Ctx:
    def __init__(self, dataset: str):
        self.dataset = dataset
        self.exp_name = f"bench_{dataset}"
        self.exp = load_experiment_config(self.exp_name)
        self.cfg = load_dataset_config(dataset)
        self.out = ROOT / "results" / self.exp_name / "cluster_eval"
        self.out.mkdir(parents=True, exist_ok=True)
        self._prep = None

    @property
    def prep(self):
        if self._prep is None:
            self._prep = prepare(self.cfg)
        return self._prep

    @property
    def ks(self):
        return list(self.exp.k_grid)

    def rows(self) -> pd.DataFrame:
        df = pd.read_parquet(ROOT / "results" / self.exp_name / "results.parquet")
        return df[df.status == "ok"]

    def omeans_params(self, k: int) -> dict:
        for r in self.exp.runs:
            if r.algo == "omeans" and r.backend == "reference" and (r.ks is None or k in r.ks):
                return dict(r.params)
        raise KeyError(k)

    def centroids(self) -> dict:
        f = self.out / "centroids_seed0.npz"
        if not f.is_file():
            raise SystemExit(f"{f} not found: run the capture step first")
        with np.load(f, allow_pickle=False) as z:
            return {key: z[key] for key in z.files}


def theme_items(th, labels=LABEL3):
    return [(name, th.series[a], MARKER[a]) for name, a in labels]


def log_passes(a, label: bool):
    a.set_xscale("log")
    a.set_xticks([1, 2, 5, 10, 25])
    a.set_xticklabels(["1", "2", "5", "10", "25"])
    a.minorticks_off()
    a.set_xlabel("passes over the data" if label else "")


# ======================================================================================================= capture
def capture(ctx: Ctx) -> None:
    X, test = ctx.prep.train, ctx.prep.test
    rows = ctx.rows()
    rows = rows[(rows.backend == "reference") & (rows.seed == SEED)]
    f = ctx.out / "centroids_seed0.npz"
    snaps, repro = {}, []
    for k in ctx.ks:
        C0 = random_row_init(X, k, SEED)[0]
        t0 = time.time()
        res = Lloyd().fit(
            X, k, Budget(iterations=max(LLOYD_ITERS)), seed=SEED, init_centroids=C0, checkpoints=LLOYD_ITERS
        )
        for i in LLOYD_ITERS:
            snaps[f"k{k}__lloyd_{i}"] = res.diagnostics["snapshots"][i][0]
        for e in EPOCHS:
            snaps[f"k{k}__emeans_{e:g}"] = (
                EMeans(recipe="official").fit(X, k, Budget(epochs=e), seed=SEED, init_centroids=C0).centroids
            )
            snaps[f"k{k}__omeans_{e:g}"] = (
                OMeans(**ctx.omeans_params(k)).fit(X, k, Budget(epochs=e), seed=SEED, init_centroids=C0).centroids
            )
        for algo in ALGOS:
            for b in budgets(algo):
                m = mse(test, snaps[f"k{k}__{skey(algo, b)}"])
                st = rows[(rows.k == k) & (rows.algo == algo) & (rows.budget == float(b))]
                stored = float(st.test_mse.iloc[0])
                repro.append(
                    dict(
                        k=k,
                        algo=algo,
                        budget=float(b),
                        test_mse=m,
                        stored=stored,
                        rel_diff=abs(m - stored) / stored,
                        exact=m == stored,
                    )
                )
        np.savez_compressed(f, **snaps)
        worst = max(r["rel_diff"] for r in repro)
        (ctx.out / "repro.json").write_text(
            json.dumps({"max_rel_diff": worst, "all_exact": all(r["exact"] for r in repro), "rows": repro}, indent=1)
        )
        print(f"k={k} done in {time.time() - t0:.0f}s; worst rel diff so far {worst:.2e}", flush=True)
    exact = all(r["exact"] for r in repro)
    print(
        f"max relative difference vs stored rows: {max(r['rel_diff'] for r in repro):.2e}; "
        f"exact for all {len(repro)}: {exact}"
    )
    if not exact:
        raise SystemExit("re-fit does not match the stored results exactly: see repro.json")


# ======================================================================================================= analyze
def collect(ctx: Ctx):
    """One pass over every (k, method, budget): exact assignments of train and test rows and the numbers drawn below."""
    from sklearn.metrics import adjusted_rand_score

    P = ctx.prep
    cent = ctx.centroids()
    ytr, yte = P.train_side["label"], P.test_side["label"]
    ntr, nte = P.train_side["nconst"].astype(np.int64), P.test_side["nconst"].astype(np.int64)
    groups = particle_groups(ntr, nte, yte)
    count_info = held_out_information(ntr, ytr, nte, yte, int(max(ntr.max(), nte.max())) + 1)
    agree, info, gaps, follow, sizes_all, sizes_rank, shares = [], [], [], [], [], [], []
    keep = {}
    for k in ctx.ks:
        t0 = time.time()
        ref_tr = assign(P.train, cent[f"k{k}__lloyd_25"])[0].numpy()
        ref_te = assign(P.test, cent[f"k{k}__lloyd_25"])[0].numpy()
        ref_d2 = sample_sqdist(P.test, cent[f"k{k}__lloyd_25"], ref_te)
        for algo in ALGOS:
            for b in budgets(algo):
                C = cent[f"k{k}__{skey(algo, b)}"]
                is_ref = algo == "lloyd" and b == 25
                tr = ref_tr if is_ref else assign(P.train, C)[0].numpy()
                te = ref_te if is_ref else assign(P.test, C)[0].numpy()
                d2 = ref_d2 if is_ref else sample_sqdist(P.test, C, te)
                base = dict(k=k, algo=algo, budget=float(b))
                if not is_ref:
                    agree.append(
                        dict(
                            **base,
                            ari=float(adjusted_rand_score(ref_tr, tr)),
                            matched_share=greedy_match_share(tr, ref_tr, k),
                        )
                    )
                    for name, v in group_gaps(d2, ref_d2, groups).items():
                        gaps.append(dict(**base, group=name, jets=int(groups[name].sum()), gap=v))
                info.append(
                    dict(
                        **base,
                        label_bits=held_out_information(tr, ytr, te, yte, k),
                        particle_count_alone_bits=count_info,
                    )
                )
                follow.append(dict(**base, particle_count_variance_explained=variance_explained(tr, ntr, k)))
                sz = np.bincount(tr, minlength=k)
                sizes_all.append(
                    dict(
                        **base,
                        empty=int((sz == 0).sum()),
                        one_jet=int((sz == 1).sum()),
                        under_10=int((sz < 10).sum()),
                        largest=int(sz.max()),
                        median=float(np.median(sz)),
                    )
                )
                if is_ref or (algo != "lloyd" and b == MATCHED):
                    q = np.bincount(tr, weights=ytr.astype(np.float64), minlength=k)
                    hist, edges = np.histogram(q[sz > 0] / sz[sz > 0], bins=20, range=(0, 1), weights=sz[sz > 0])
                    shares += [
                        dict(
                            k=k,
                            algo=algo,
                            quark_share_from=float(edges[i]),
                            quark_share_to=float(edges[i + 1]),
                            fraction_of_jets=float(h / sz.sum()),
                        )
                        for i, h in enumerate(hist)
                    ]
                    sizes_rank += [dict(k=k, algo=algo, rank=r, size=int(v)) for r, v in enumerate(np.sort(sz)[::-1])]
                    keep[(k, algo)] = dict(
                        labels=tr,
                        sizes=sz,
                        quark=np.divide(q, sz, out=np.zeros(k), where=sz > 0),
                        count=np.divide(np.bincount(tr, weights=ntr, minlength=k), sz, out=np.zeros(k), where=sz > 0),
                        centroids=C,
                    )
        print(f"k={k} measured in {time.time() - t0:.0f}s", flush=True)
    return (
        {
            n: pd.DataFrame(v)
            for n, v in dict(
                agree=agree, info=info, gaps=gaps, follow=follow, sizes=sizes_all, rank=sizes_rank, shares=shares
            ).items()
        },
        keep,
        count_info,
    )


def curves(ctx, a, th, t, k, col, algos=ALGOS):
    for algo in algos:
        d = t[(t.k == k) & (t.algo == algo)].sort_values("budget")
        a.plot(d.budget, d[col], color=th.series[algo], marker=MARKER[algo], lw=1.8, ms=5, markeredgecolor=th.surface)


def fig_agreement(ctx, T):
    t = T["agree"]

    def make(th):
        fig, ax = canvas(
            th,
            2,
            len(ctx.ks),
            "Do the cheap methods find the same clusters as k-means after 25 passes?",
            "Each point compares one method at one budget with k-means (Lloyd) after 25 passes, same data and same start. "
            "Top: adjusted Rand index (1 = identical, 0 = no better than chance). Bottom: share of jets that sit in the "
            "matching cluster.",
            f"{ctx.dataset}, seed 0, {len(ctx.prep.train):,} training jets. Clusters are paired one-to-one, largest overlap "
            "first, so the bottom row is a lower bound. k-means' own earlier passes are shown for scale.",
            panel=(4.2, 2.9),
        )
        for j, k in enumerate(ctx.ks):
            for i, (col, lab) in enumerate(
                (("ari", "adjusted Rand index"), ("matched_share", "share in matching cluster"))
            ):
                a = ax[i, j]
                curves(ctx, a, th, t, k, col)
                log_passes(a, i == 1)
                a.set_ylim(0, 1)
                a.set_ylabel(lab if j == 0 else "")
                if i == 0:
                    a.set_title(f"k = {k:,}", fontsize=10, color=th.ink)
        legend(fig, th, [(NAME[a], th.series[a], MARKER[a]) for a in ALGOS])
        return fig

    save(ctx, "f1_agreement", make, t)


def fig_quark(ctx, T, count_info):
    t, s = T["info"], T["shares"]
    s.to_csv(ctx.out / "f2_quark_share_per_cluster.csv", index=False)

    def make(th):
        fig, ax = canvas(
            th,
            2,
            len(ctx.ks),
            "Do the clusters separate quark jets from gluon jets?",
            "Top: information (in bits; 1 would settle every jet) that a jet's cluster gives about its quark/gluon label, "
            "measured on test jets. The dashed line is what the particle count alone gives. Bottom: how the training jets are "
            "spread over clusters with a low (mostly gluon) or high (mostly quark) quark share; there k-means is shown after 25 "
            f"passes, e-means and o-means after {MATCHED:g}.",
            f"{ctx.dataset}, seed 0. Labels were never given to the clustering. Cluster quark shares are estimated on "
            f"{len(ctx.prep.train):,} training jets and scored on {len(ctx.prep.test):,} test jets. This is a description of "
            "the clusters, not a tagger.",
            panel=(4.2, 2.9),
        )
        for j, k in enumerate(ctx.ks):
            a = ax[0, j]
            curves(ctx, a, th, t, k, "label_bits")
            a.axhline(count_info, color=th.muted, ls="--", lw=1)
            log_passes(a, True)
            a.set_ylim(0, max(float(t.label_bits.max()), count_info) * 1.15)
            a.set_ylabel("bits about quark / gluon" if j == 0 else "")
            a.set_title(f"k = {k:,}", fontsize=10, color=th.ink)
            a = ax[1, j]
            for algo in ALGOS:
                d = s[(s.k == k) & (s.algo == algo)]
                a.plot((d.quark_share_from + d.quark_share_to) / 2, d.fraction_of_jets, color=th.series[algo], lw=1.6)
            a.set_xlabel("quark share of the cluster")
            a.set_ylabel("share of jets" if j == 0 else "")
        legend(fig, th, [(NAME[a], th.series[a], MARKER[a]) for a in ALGOS])
        return fig

    save(ctx, "f2_quark_information", make, t)


def fig_gaps(ctx, T):
    t = T["gaps"]
    names = list(dict.fromkeys(t.group))

    def make(th):
        fig, ax = canvas(
            th,
            1,
            len(ctx.ks),
            "Is any kind of jet served worse by the cheap methods?",
            f"Error after {MATCHED:g} passes compared with k-means after 25 passes, separately for groups of test jets. "
            "Below the zero line means the cheap method has the smaller error for that group.",
            f"{ctx.dataset}, seed 0, {len(ctx.prep.test):,} test jets. Particle-count groups are quarters of the training "
            "jets. All budgets are in the CSV.",
            panel=(4.4, 3.4),
            sharey=True,
        )
        for j, k in enumerate(ctx.ks):
            a = ax[0, j]
            a.axhline(0, color=th.muted, lw=1)
            for off, algo in ((-0.12, "emeans"), (0.12, "omeans")):
                d = t[(t.k == k) & (t.algo == algo) & (t.budget == MATCHED)].set_index("group").loc[names]
                a.plot(
                    np.arange(len(names)) + off,
                    d.gap * 100,
                    ls="none",
                    marker=MARKER[algo],
                    ms=7,
                    color=th.series[algo],
                    markeredgecolor=th.surface,
                )
            a.set_xticks(range(len(names)))
            a.set_xticklabels(names, rotation=45, ha="right", fontsize=7.5)
            a.set_title(f"k = {k:,}", fontsize=10, color=th.ink)
            a.set_ylabel("error vs k-means@25 (%)" if j == 0 else "")
        fig.subplots_adjust(bottom=fig.subplotpars.bottom + 0.14)
        legend(fig, th, theme_items(th, LABEL3[1:]))
        return fig

    save(ctx, "f3_gap_by_jet_group", make, t)


def fig_count(ctx, T):
    t = T["follow"]

    def make(th):
        fig, ax = canvas(
            th,
            1,
            len(ctx.ks),
            "How much do the clusters simply follow the number of particles?",
            "Share of the spread in particle count that is explained by which cluster a jet is in. 100% would mean every "
            "cluster holds jets with one particle count; 0% would mean clusters ignore it.",
            f"{ctx.dataset}, seed 0, {len(ctx.prep.train):,} training jets. The particle count is a feature only in the "
            "7-number version.",
            panel=(4.2, 3.0),
            sharey=True,
        )
        for j, k in enumerate(ctx.ks):
            a = ax[0, j]
            d = t.assign(pct=t.particle_count_variance_explained * 100)
            curves(ctx, a, th, d, k, "pct")
            log_passes(a, True)
            a.set_ylim(0, 100)
            a.set_ylabel("particle-count spread explained (%)" if j == 0 else "")
            a.set_title(f"k = {k:,}", fontsize=10, color=th.ink)
        legend(fig, th, [(NAME[a], th.series[a], MARKER[a]) for a in ALGOS])
        return fig

    save(ctx, "f4_particle_count", make, t)


def fig_pictures(ctx, keep, k: int = 1024):
    """Four k-means clusters from mostly gluon to mostly quark, each beside the nearest e-means centre."""
    tr, _ = load_raw(ctx.cfg)
    mean, std = fit_standardizer(tr)
    del tr
    R, E = keep[(k, "lloyd")], keep[(k, "emeans")]
    big = np.flatnonzero(R["sizes"] >= np.median(R["sizes"][R["sizes"] > 0]))
    targets = np.quantile(R["quark"][big], [0.02, 0.35, 0.65, 0.98])
    chosen = [int(big[np.argmin(np.abs(R["quark"][big] - v))]) for v in targets]
    near = [int(np.argmin(((E["centroids"] - R["centroids"][c]) ** 2).sum(1))) for c in chosen]
    recs, pics = [], {}
    for col, (c, e) in enumerate(zip(chosen, near)):
        for algo, idx, src in (("lloyd", c, R), ("emeans", e, E)):
            v = (src["centroids"][idx].astype(np.float64) * std + mean).reshape(-1, 3)
            pt, dy, dphi = np.maximum(np.expm1(v[:, 0]), 0.0), v[:, 1], v[:, 2]
            info = dict(jets=int(src["sizes"][idx]), quark=float(src["quark"][idx]), count=float(src["count"][idx]))
            pics[(algo, col)] = (pt, dy, dphi, info)
            recs += [
                dict(
                    k=k,
                    column=col,
                    algo=algo,
                    cluster=idx,
                    jets=info["jets"],
                    quark_share=info["quark"],
                    mean_particles=info["count"],
                    particle_rank=r,
                    pt_gev=float(pt[r]),
                    dy=float(dy[r]),
                    dphi=float(dphi[r]),
                )
                for r in range(len(pt))
            ]

    def make(th):
        fig, ax = canvas(
            th,
            2,
            4,
            "What does a typical jet of a cluster look like?",
            f"Four of the {k:,} k-means clusters, from mostly gluon (left) to mostly quark (right), and below each the closest "
            f"e-means centre after {MATCHED:g} passes. Each dot is one particle slot of the cluster centre: position relative to "
            "the jet axis, area proportional to pT.",
            f"{ctx.dataset}, seed 0. A centre is the average of many jets, slot by slot (strongest first), and jets are not "
            "rotated to a common direction, so weak particles blur toward the middle. Slots under 0.5 GeV are not drawn.",
            panel=(3.1, 3.0),
        )
        for col in range(4):
            for i, algo in enumerate(("lloyd", "emeans")):
                a = ax[i, col]
                pt, dy, dphi, info = pics[(algo, col)]
                m = pt >= 0.5
                a.scatter(
                    dphi[m],
                    dy[m],
                    s=pt[m] * 3.0,
                    color=th.series[algo],
                    alpha=0.65,
                    linewidths=0.4,
                    edgecolors=th.surface,
                )
                a.set_xlim(-0.3, 0.3)
                a.set_ylim(-0.3, 0.3)
                a.set_aspect("equal")
                a.set_title(
                    f"{NAME[algo]}: {info['jets']:,} jets, {info['quark']:.0%} quark\n{info['count']:.0f} particles on average",
                    fontsize=8.5,
                    color=th.ink,
                )
                a.set_xlabel("angle around the beam, from axis" if i == 1 else "")
                a.set_ylabel("rapidity, from axis" if col == 0 else "")
        return fig

    save(ctx, "f5_cluster_pictures", make, pd.DataFrame(recs))


def fig_sizes(ctx, T):
    t, cn = T["rank"], T["sizes"]
    cn.to_csv(ctx.out / "f6_cluster_counts.csv", index=False)

    def make(th):
        fig, ax = canvas(
            th,
            1,
            len(ctx.ks),
            "Do the methods leave clusters empty or lopsided?",
            f"Cluster sizes on the training jets, largest first: k-means after 25 passes, e-means and o-means after {MATCHED:g} "
            "passes. A curve that drops sharply on the right has many tiny or empty clusters.",
            f"{ctx.dataset}, seed 0, {len(ctx.prep.train):,} training jets. Empty clusters are drawn at 0.5. Counts for every "
            "budget are in f6_cluster_counts.csv.",
            panel=(4.2, 3.0),
        )
        for j, k in enumerate(ctx.ks):
            a = ax[0, j]
            for algo in ALGOS:
                d = t[(t.k == k) & (t.algo == algo)]
                a.plot(d["rank"], np.maximum(d["size"], 0.5), color=th.series[algo], lw=1.6)
            a.set_yscale("log")
            a.set_title(f"k = {k:,}", fontsize=10, color=th.ink)
            a.set_xlabel("cluster, largest first")
            a.set_ylabel("jets in cluster" if j == 0 else "")
        legend(fig, th, theme_items(th))
        return fig

    save(ctx, "f6_cluster_sizes", make, t)


def fig_omeans(ctx):
    r = ctx.rows()
    r = r[(r.algo == "omeans") & (r.backend == "reference")]
    t = r[
        ["k", "budget", "seed", "missed_nearest_mean", "assign_fraction_actual", "assign_fraction_nominal"]
    ].sort_values(["k", "budget", "seed"])

    def make(th):
        fig, ax = canvas(
            th,
            2,
            len(ctx.ks),
            "What does o-means' shortcut cost and save?",
            "o-means compares each jet with only part of the centres. Top: how often the truly nearest centre is missed. "
            "Bottom: share of all centres actually compared (dashed: the index's nominal share).",
            f"{ctx.dataset}, 3 seeds (line: median; band: min to max). The index setting differs between k, so compare panels "
            "with care.",
            panel=(4.2, 2.7),
        )
        for j, k in enumerate(ctx.ks):
            d = t[t.k == k]
            for i, (col, lab) in enumerate(
                (
                    ("missed_nearest_mean", "missed nearest centre (%)"),
                    ("assign_fraction_actual", "centres compared (%)"),
                )
            ):
                a = ax[i, j]
                g = d.groupby("budget")[col]
                a.fill_between(
                    g.median().index, g.min() * 100, g.max() * 100, color=th.series["omeans"], alpha=0.2, linewidth=0
                )
                a.plot(
                    g.median().index,
                    g.median() * 100,
                    color=th.series["omeans"],
                    marker=MARKER["omeans"],
                    lw=1.8,
                    markeredgecolor=th.surface,
                )
                if col == "assign_fraction_actual":
                    a.axhline(float(d.assign_fraction_nominal.iloc[0]) * 100, color=th.muted, ls="--", lw=1)
                    a.set_ylim(0, 100)
                else:
                    a.set_ylim(0, max(float(t.missed_nearest_mean.max()) * 115, 0.1))
                log_passes(a, i == 1)
                a.set_ylabel(lab if j == 0 else "")
                if i == 0:
                    a.set_title(f"k = {k:,}", fontsize=10, color=th.ink)
        return fig

    save(ctx, "f7_omeans_shortcut", make, t)


def analyze(ctx: Ctx) -> None:
    repro = json.loads((ctx.out / "repro.json").read_text())
    if not repro["all_exact"] or len(repro["rows"]) != len(ctx.ks) * (len(LLOYD_ITERS) + 2 * len(EPOCHS)):
        raise SystemExit("capture is incomplete or not exact: see repro.json")
    T, keep, count_info = collect(ctx)
    fig_agreement(ctx, T)
    fig_quark(ctx, T, count_info)
    fig_gaps(ctx, T)
    fig_count(ctx, T)
    if ctx.cfg.d > 7:
        fig_pictures(ctx, keep)
    fig_sizes(ctx, T)
    fig_omeans(ctx)

    def at(frame, k, algo, col):
        b = 25.0 if algo == "lloyd" else MATCHED
        return float(frame[(frame.k == k) & (frame.algo == algo) & (frame.budget == b)][col].iloc[0])

    summary = {"matched_passes": MATCHED, "particle_count_alone_bits": count_info, "repro_exact": True, "by_k": {}}
    for k in ctx.ks:
        s = summary["by_k"][str(k)] = {}
        for algo in ALGOS:
            s[algo] = dict(
                label_bits=at(T["info"], k, algo, "label_bits"),
                particle_count_variance_explained=at(T["follow"], k, algo, "particle_count_variance_explained"),
                empty=at(T["sizes"], k, algo, "empty"),
                under_10=at(T["sizes"], k, algo, "under_10"),
            )
            if algo != "lloyd":
                s[algo]["ari_vs_lloyd25"] = at(T["agree"], k, algo, "ari")
                s[algo]["matched_share_vs_lloyd25"] = at(T["agree"], k, algo, "matched_share")
                g = T["gaps"]
                g = g[(g.k == k) & (g.algo == algo) & (g.budget == MATCHED)]
                s[algo]["gap_by_group"] = dict(zip(g.group, g.gap))
        a = T["agree"]
        s["lloyd"]["ari_10_vs_25"] = float(a[(a.k == k) & (a.algo == "lloyd") & (a.budget == 10)].ari.iloc[0])
    (ctx.out / "summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))


# ======================================================================================================= singletons
def singletons(ctx: Ctx) -> None:
    """k-means clusters that hold one jet: are they centres that never left the jet they started on? (seed 0)"""
    cent = ctx.centroids()
    X, count = ctx.prep.train, ctx.prep.train_side["nconst"]
    length = np.linalg.norm(X, axis=1)
    far = np.quantile(length, 0.99)
    out = []
    for k in ctx.ks:
        first = assign(X, cent[f"k{k}__lloyd_{LLOYD_ITERS[0]}"])[0].numpy()
        last = assign(X, cent[f"k{k}__lloyd_{LLOYD_ITERS[-1]}"])[0].numpy()
        r = one_jet_clusters(first, last, random_row_init(X, k, SEED)[1], k)
        rows = r.pop("rows")
        if len(rows):
            r.update(
                median_particles=float(np.median(count[rows])),
                median_length=float(np.median(length[rows])),
                share_beyond_99th_percentile=float((length[rows] > far).mean()),
            )
        out.append(
            dict(
                k=k,
                **r,
                all_jets_median_particles=float(np.median(count)),
                all_jets_median_length=float(np.median(length)),
            )
        )
    t = pd.DataFrame(out)
    t.to_csv(ctx.out / "f6_one_jet_clusters.csv", index=False)
    print(t.round(3).to_string(index=False))


# ======================================================================================================= summary
def costs(experiment: str) -> pd.DataFrame:
    class _Rows:
        def rows(self):
            df = pd.read_parquet(ROOT / "results" / experiment / "results.parquet")
            return df[df.status == "ok"]

    return cost_table(_Rows())


SERIES = [
    ("e-means (ours)", "emeans", "reference", -0.06),
    ("e-means (authors)", "emeans", "official", 0.0),
    ("o-means (ours)", "omeans", "reference", 0.06),
]


def seed_points(a, th, ct, xs, col):
    """Every seed as a dot (hollow if already at or below k-means@25 at the first budget) and the median as a bar."""
    for x, g in zip(xs, ct):
        for _, algo, backend, off in SERIES:
            d = g[(g.algo == algo) & (g.backend == backend) & g.crossed]
            if d.empty:
                continue
            colour = th.series[algo]
            marker = "D" if backend == "official" else MARKER[algo]
            for r in d.itertuples():
                a.plot(
                    x + off * 2.5,
                    getattr(r, col),
                    ls="none",
                    marker=marker,
                    ms=6,
                    color=colour,
                    markerfacecolor="none" if r.censored else colour,
                    alpha=0.85,
                )
            a.hlines(d[col].median(), x + off * 2.5 - 0.06, x + off * 2.5 + 0.06, color=colour, lw=2)


def series_legend(fig, th):
    legend(fig, th, [(n, th.series[a], "D" if b == "official" else MARKER[a]) for n, a, b, _ in SERIES])


def summary_figures() -> None:
    ctx = Ctx("qgjets150")
    per = {d: costs(f"bench_{d}") for d in DATASETS}
    t8 = pd.concat([v.assign(dataset=d) for d, v in per.items()], ignore_index=True)
    ks = ctx.ks
    foot = (
        "3 seeds; each dot is one seed, the bar is the median. A hollow dot was already at or below k-means@25 at the smallest "
        "budget (1 pass), so its value is an upper limit. o-means' index setting differs between k."
    )

    def make8(th):
        fig, ax = canvas(
            th,
            2,
            2,
            "How much work is needed to match k-means after 25 passes, as the number of clusters grows?",
            "Top: passes over the data. Bottom: full-scan equivalents, which counts o-means' skipped comparisons. Lower is "
            "cheaper. Each value is measured against k-means on the same version of the data.",
            foot,
            panel=(5.0, 3.0),
        )
        for j, d in enumerate(DATASETS):
            for i, (col, lab) in enumerate((("passes", "passes to match"), ("scans", "full scans to match"))):
                a = ax[i, j]
                seed_points(a, th, [per[d][per[d].k == k] for k in ks], range(len(ks)), col)
                a.set_xticks(range(len(ks)))
                a.set_xticklabels([f"{k:,}" for k in ks])
                a.set_xlabel("clusters (k)" if i == 1 else "")
                a.set_ylabel(lab if j == 0 else "")
                a.set_ylim(0, float(t8[t8.crossed][col].max()) * 1.1)
                if i == 0:
                    a.set_title(
                        "50-particle version" if d == "qgjets150" else "7-number version", fontsize=10, color=th.ink
                    )
        series_legend(fig, th)
        return fig

    save(ctx, "f8_cost_vs_k", make8, t8)

    rows = []
    for exp, ds, name in VARIANT_NAMES:
        c = costs(exp)
        rows.append(c[c.k == 4096].assign(experiment=exp, dataset=ds, variant=name))
    t9 = pd.concat(rows, ignore_index=True)

    note9 = foot.replace(
        " o-means' index setting differs between k.", " The authors' e-means was run only on the two main versions."
    )

    def make9(th):
        fig, ax = canvas(
            th,
            1,
            2,
            "Does the answer depend on how a jet is turned into numbers?",
            "Cost to match k-means after 25 passes at 4,096 clusters for each choice. Every choice is compared only with "
            "k-means on its own version of the data.",
            note9,
            panel=(5.0, 3.6),
        )
        for j, (col, lab) in enumerate((("passes", "passes to match"), ("scans", "full scans to match"))):
            a = ax[0, j]
            seed_points(a, th, [r for r in rows], range(len(rows)), col)
            a.set_xticks(range(len(rows)))
            a.set_xticklabels([v[2] for v in VARIANT_NAMES], rotation=35, ha="right", fontsize=8)
            a.set_ylabel(lab)
            a.set_ylim(0, float(t9[t9.crossed][col].max()) * 1.15)
        fig.subplots_adjust(bottom=fig.subplotpars.bottom + 0.16)
        series_legend(fig, th)
        return fig

    save(ctx, "f9_extra_checks", make9, t9)
    S = pd.concat([summarize_cost(costs(e)).assign(variant=n) for e, _, n in VARIANT_NAMES], ignore_index=True)
    S.to_csv(ctx.out / "cost_to_match.csv", index=False)
    print(
        S[
            [
                "variant",
                "k",
                "algo",
                "backend",
                "seeds_censored",
                "passes_median",
                "passes_min",
                "passes_max",
                "scans_median",
            ]
        ]
        .round(2)
        .to_string(index=False)
    )


def main(argv: list[str]) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("step", choices=["capture", "analyze", "singletons", "summary"])
    ap.add_argument("dataset", nargs="?", choices=DATASETS)
    a = ap.parse_args(argv)
    if a.step == "summary":
        summary_figures()
        return
    if a.dataset is None:
        ap.error("capture, analyze and singletons need a dataset")
    {"capture": capture, "analyze": analyze, "singletons": singletons}[a.step](Ctx(a.dataset))


if __name__ == "__main__":
    main(sys.argv[1:])

#!/usr/bin/env python3
"""Cluster-level evaluation of a CaloChallenge Dataset 1 benchmark (issue #11): what the clusters look like, not just the MSE.

Steps (run in this order, per particle type):
  capture   re-fit seed 0 of bench_calo1<particle> exactly as the runner does (same init, same recipes, same per-k o-means
            index), keep the centroids after every budget, and compare the test MSE with the stored rows. The difference must
            be exactly 0; anything else is reported, not tolerated.  -> cluster_eval/centroids_seed0.npz, repro.json
  analyze   figures B1-B4 (partition quality), C1-C6 (physical meaning), D1-D2 (robustness), cost tables and summary.json.
  ablation  figure D3: cost to match under each preprocessing recipe (needs results/ablate_<dataset>_* to exist).

Every figure is written as <name>.png (light), <name>_dark.png and <name>.csv (the plotted numbers) in
results/bench_<dataset>/cluster_eval/. Seed 0 is used for every picture of one partition; the three seeds for cost numbers.
Usage: uv run python scripts/calo_cluster_eval.py {capture,analyze,ablation} {photons,pions}
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import textwrap
import time
import xml.etree.ElementTree as ET
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from cross_dataset_table import crossing  # noqa: E402
from keo.algos.base import Budget  # noqa: E402
from keo.algos.emeans import EMeans  # noqa: E402
from keo.algos.init import random_row_init  # noqa: E402
from keo.algos.ivf_cells import CellIndex  # noqa: E402
from keo.algos.lloyd import Lloyd  # noqa: E402
from keo.algos.omeans import OMeans  # noqa: E402
from keo.analysis.figures import MARKER, NAME, THEMES, _font, _style  # noqa: E402
from keo.bench.experiment import load_experiment_config  # noqa: E402
from keo.config import load_dataset_config  # noqa: E402
from keo.data.download import dataset_dir, sha256_file  # noqa: E402
from keo.data.prep import apply_transform, fit_standardizer, load_raw, prepare  # noqa: E402
from keo.metrics.core import assign, mse  # noqa: E402

SEED = 0
LLOYD_ITERS = [1, 2, 3, 5, 10, 25]
EPOCHS = [1.0, 1.5, 2.0, 3.0, 5.0, 8.0, 12.8]
PARTICLES = {
    "photons": dict(
        dataset="calo1photons368",
        xml="binning_dataset_1_photons.xml",
        xml_sha="30786d54defff3d45dada4f4ecb2a4600a1622b3ca2004d40dae01774589a92f",
    ),
    "pions": dict(
        dataset="calo1pions533",
        xml="binning_dataset_1_pions.xml",
        xml_sha="3f3c618ff2a6d2a9242d836e7b75d5a8121da71e6b5138eaa206750552f95f44",
    ),
}
ALGOS = ("lloyd", "emeans", "omeans")
TWO = {"lloyd": 2, "emeans": 2.0, "omeans": 2.0}  # "two passes" in each method's own budget unit


def skey(algo: str, b) -> str:
    return f"lloyd_{int(b)}" if algo == "lloyd" else f"{algo}_{float(b):g}"


def budgets(algo: str):
    return LLOYD_ITERS if algo == "lloyd" else EPOCHS


# ======================================================================================================= setup
class Ctx:
    def __init__(self, particle: str):
        info = PARTICLES[particle]
        self.particle = particle
        self.dataset = info["dataset"]
        self.exp_name = f"bench_{self.dataset}"
        self.exp = load_experiment_config(self.exp_name)
        self.cfg = load_dataset_config(self.dataset)
        self.out = ROOT / "results" / self.exp_name / "cluster_eval"
        self.out.mkdir(parents=True, exist_ok=True)
        self.xml = dataset_dir(self.cfg) / info["xml"]
        self.xml_sha = info["xml_sha"]
        self._prep = None
        self._cent = None

    @property
    def prep(self):
        if self._prep is None:
            self._prep = prepare(self.cfg)
        return self._prep

    @property
    def cent(self):
        if self._cent is None:
            f = self.out / "centroids_seed0.npz"
            if not f.is_file():
                raise SystemExit(f"{f} not found: run the capture step first")
            self._cent = dict(np.load(f))
        return self._cent

    def C(self, k: int, key: str) -> np.ndarray:
        return self.cent[f"k{k}__{key}"]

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

    def inverse_stats(self):
        """mean, std of the log1p features on the train rows (what prepare() standardised with)."""
        tr, _ = load_raw(self.cfg)
        return fit_standardizer(apply_transform(tr, self.cfg.transform))

    def to_mev(self, z: np.ndarray) -> np.ndarray:
        """Undo z-score then log1p. NOTE expm1(mean of logs) is a geometric-style centre, not the mean energy in MeV."""
        if not hasattr(self, "_ms"):
            self._ms = self.inverse_stats()
        mean, std = self._ms
        return np.maximum(np.expm1(z.astype(np.float64) * std + mean), 0.0)


# ======================================================================================================= capture
def capture(ctx: Ctx) -> None:
    prep, X, test = ctx.prep, ctx.prep.train, ctx.prep.test
    rows = ctx.rows()
    rows = rows[(rows.backend == "reference") & (rows.seed == SEED)]
    snaps, repro, worst = {}, [], 0.0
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
                rel = abs(m - stored) / stored
                worst = max(worst, rel)
                repro.append(
                    dict(k=k, algo=algo, budget=float(b), test_mse=m, stored=stored, rel_diff=rel, exact=m == stored)
                )
        print(f"k={k} done in {time.time() - t0:.0f}s; worst rel diff so far {worst:.2e}", flush=True)
    np.savez_compressed(ctx.out / "centroids_seed0.npz", **snaps)
    (ctx.out / "repro.json").write_text(
        json.dumps({"max_rel_diff": worst, "all_exact": all(r["exact"] for r in repro), "rows": repro}, indent=1)
    )
    print(
        f"max relative difference vs stored rows: {worst:.2e}; exact for all {len(repro)}: {all(r['exact'] for r in repro)}"
    )


# ======================================================================================================= helpers
def save(ctx: Ctx, name: str, make, table: pd.DataFrame) -> None:
    """make(theme) -> figure. Writes <name>.png, <name>_dark.png and <name>.csv."""
    for tn in ("light", "dark"):
        fig = make(THEMES[tn])
        fig.savefig(
            ctx.out / (f"{name}.png" if tn == "light" else f"{name}_dark.png"), dpi=140, facecolor=fig.get_facecolor()
        )
        plt.close(fig)
    table.to_csv(ctx.out / f"{name}.csv", index=False)
    print(f"  {name}: {len(table)} rows", flush=True)


def canvas(th, nrows, ncols, title, sub, foot, panel=(4.4, 3.2), sharey=False):
    plt.rcParams.update(
        {
            "font.family": _font(),
            "text.color": th.ink,
            "axes.labelcolor": th.ink2,
            "xtick.color": th.muted,
            "ytick.color": th.muted,
        }
    )
    W = panel[0] * ncols + 1.0
    t = "\n".join(textwrap.wrap(title, int(W * 5.6)))
    s = "\n".join(textwrap.wrap(sub, int(W * 10.5)))
    f = "\n".join(textwrap.wrap(foot, int(W * 12.5)))
    top = 0.45 + 0.27 * (t.count("\n") + 1) + 0.19 * (s.count("\n") + 1) + 0.55
    bot = 0.35 + 0.15 * (f.count("\n") + 1) + 0.35
    H = panel[1] * nrows + top + bot
    fig, axes = plt.subplots(nrows, ncols, figsize=(W, H), squeeze=False, facecolor=th.surface, sharey=sharey)
    fig.subplots_adjust(left=0.8 / W, right=1 - 0.25 / W, top=1 - top / H, bottom=bot / H, wspace=0.28, hspace=0.5)
    fig.text(0.8 / W, 1 - 0.25 / H, t, fontsize=13.5, fontweight="bold", color=th.ink, va="top", linespacing=1.25)
    fig.text(
        0.8 / W, 1 - (0.3 + 0.27 * (t.count("\n") + 1)) / H, s, fontsize=9, color=th.ink2, va="top", linespacing=1.35
    )
    fig.text(0.8 / W, 0.12 / H, f, fontsize=7.6, color=th.muted, va="bottom", linespacing=1.4)
    for ax in axes.ravel():
        _style(ax, th)
    return fig, axes


def legend(fig, th, items, y=None):
    hs = [Line2D([], [], color=c, lw=2, marker=m, markersize=6, markeredgecolor=th.surface) for _, c, m in items]
    leg = fig.legend(
        hs,
        [n for n, _, _ in items],
        loc="upper right",
        ncol=len(items),
        frameon=False,
        fontsize=8.5,
        bbox_to_anchor=(0.985, 0.995 if y is None else y),
    )
    for t in leg.get_texts():
        t.set_color(th.ink2)


def sample_sqdist(X: np.ndarray, C: np.ndarray, lab: np.ndarray) -> np.ndarray:
    out = np.empty(X.shape[0])
    for s in range(0, X.shape[0], 65536):
        d = X[s : s + 65536].astype(np.float64) - C[lab[s : s + 65536]].astype(np.float64)
        out[s : s + 65536] = (d * d).sum(1)
    return out


class Assignments:
    """Exact nearest-centroid labels of train and test rows for every (k, method, budget), computed once."""

    def __init__(self, ctx: Ctx):
        self.ctx, self.tr, self.te = ctx, {}, {}
        for k in ctx.ks:
            for algo in ALGOS:
                for b in budgets(algo):
                    key = (k, skey(algo, b))
                    C = ctx.C(k, key[1])
                    self.tr[key] = assign(ctx.prep.train, C)[0].numpy()
                    self.te[key] = assign(ctx.prep.test, C)[0].numpy()
        print("assignments done", flush=True)


def cost_table(ctx: Ctx) -> pd.DataFrame:
    """One row per (k, algo, backend, seed): interpolated crossing of relative test MSE through 0 (passes and scans)."""
    df = ctx.rows()
    df = df[df.algo.isin(["emeans", "omeans"])].copy()
    df["scans"] = df.distance_computations / (df.n.astype(float) * df.k.astype(float))
    out = []
    for (k, algo, backend), g in df.groupby(["k", "algo", "backend"]):
        for seed, s in g.groupby("seed"):
            y = s.rel_test_vs_lloyd25_ref.to_numpy(float)
            p = crossing(s.budget.to_numpy(float), y)
            q = crossing(s.scans.to_numpy(float), y)
            out.append(
                dict(
                    k=int(k),
                    algo=algo,
                    backend=backend,
                    seed=int(seed),
                    passes=np.nan if p is None else p[0],
                    scans=np.nan if q is None else q[0],
                    censored=bool(p[1]) if p else False,
                    crossed=p is not None,
                    min_budget=float(s.budget.min()),
                    best_rel=float(np.nanmin(y)),
                )
            )
    return pd.DataFrame(out)


def summarize_cost(ct: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (k, algo, backend), g in ct.groupby(["k", "algo", "backend"]):
        c = g[g.crossed]
        rows.append(
            dict(
                k=k,
                algo=algo,
                backend=backend,
                seeds=len(g),
                seeds_crossed=len(c),
                seeds_censored=int(c.censored.sum()),
                passes_median=c.passes.median(),
                passes_min=c.passes.min(),
                passes_max=c.passes.max(),
                scans_median=c.scans.median(),
                scans_min=c.scans.min(),
                scans_max=c.scans.max(),
                per_seed_passes=";".join(
                    f"{r.seed}:{r.passes:.3f}{'*' if r.censored else ''}" if r.crossed else f"{r.seed}:none"
                    for r in g.itertuples()
                ),
            )
        )
    return pd.DataFrame(rows)


def matched_budget(ct: pd.DataFrame, k: int, algo: str) -> float:
    """Smallest measured epoch budget >= the median crossing of the reference runs (the last budget if a seed never crossed)."""
    g = ct[(ct.k == k) & (ct.algo == algo) & (ct.backend == "reference")]
    if g.empty or (~g.crossed).any():
        return EPOCHS[-1]
    med = float(g.passes.median())
    return next((e for e in EPOCHS if e >= med - 1e-9), EPOCHS[-1])


# ======================================================================================================= group B
def hungarian_agreement(a: np.ndarray, b: np.ndarray, k: int) -> tuple[float, float]:
    """(adjusted Rand index, fraction of rows in the Hungarian-matched cluster) between two labelings of the same rows."""
    from scipy.optimize import linear_sum_assignment
    from sklearn.metrics import adjusted_rand_score

    cont = np.zeros((k, k), dtype=np.int32)
    np.add.at(cont, (a, b), 1)
    r, c = linear_sum_assignment(-cont)
    return float(adjusted_rand_score(a, b)), float(cont[r, c].sum() / a.shape[0])


def fig_b1(ctx: Ctx, A: Assignments) -> dict:
    recs = []
    for k in ctx.ks:
        ref = A.te[(k, "lloyd_25")]
        for algo in ALGOS:
            for b in budgets(algo):
                if algo == "lloyd" and b == 25:
                    continue
                ari, match = hungarian_agreement(A.te[(k, skey(algo, b))], ref, k)
                recs.append(dict(k=k, algo=algo, budget=float(b), ari=ari, matched_fraction=match))
    t = pd.DataFrame(recs)

    def make(th):
        fig, ax = canvas(
            th,
            2,
            len(ctx.ks),
            "How similar are the cheap partitions to k-means after 25 passes?",
            "Each point compares the test-set cluster assignments of a method at a given budget with those of k-means "
            "(Lloyd) after 25 passes, same data and same start. Top: adjusted Rand index (1 = identical). "
            "Bottom: share of test showers that sit in the Hungarian-matched cluster.",
            f"{ctx.dataset}, seed 0, test set ({len(ctx.prep.test):,} showers). Cluster numbers differ between runs, so clusters are "
            "matched one-to-one by maximum overlap. Lloyd's own earlier passes are shown for scale. At high k each cluster holds "
            "only a few test showers, so these numbers are noisy.",
            panel=(4.2, 2.9),
        )
        for j, k in enumerate(ctx.ks):
            for i, col in enumerate(("ari", "matched_fraction")):
                a = ax[i, j]
                for algo in ALGOS:
                    d = t[(t.k == k) & (t.algo == algo)].sort_values("budget")
                    a.plot(
                        d.budget,
                        d[col],
                        color=th.series[algo],
                        marker=MARKER[algo],
                        lw=1.8,
                        ms=5,
                        markeredgecolor=th.surface,
                    )
                a.set_xscale("log")
                a.set_xticks([1, 2, 5, 10, 25])
                a.set_xticklabels(["1", "2", "5", "10", "25"])
                a.set_xlabel("passes over the data" if i == 1 else "")
                a.set_ylabel("adjusted Rand index" if col == "ari" and j == 0 else ("matched share" if j == 0 else ""))
                if i == 0:
                    a.set_title(f"k = {k:,}", fontsize=10, color=th.ink)
        legend(fig, th, [(NAME[a], th.series[a], MARKER[a]) for a in ALGOS])
        return fig

    save(ctx, "b1_agreement", make, t)
    return {"b1": t}


def fig_b2(ctx: Ctx) -> dict:
    recs, summ = [], []
    for k in ctx.ks:
        L = torch.from_numpy(ctx.C(k, "lloyd_25"))
        dll = torch.cdist(L.double(), L.double())
        dll.fill_diagonal_(float("inf"))
        spacing = float(dll.min(1).values.median())
        for algo in ALGOS:
            Cm = torch.from_numpy(ctx.C(k, skey(algo, TWO[algo])))
            d = torch.cdist(L.double(), Cm.double()).min(1).values.numpy()
            recs += [dict(k=k, method=f"{algo}@2", centroid=i, distance=float(v)) for i, v in enumerate(d)]
            summ.append(
                dict(
                    k=k, method=f"{algo}@2", median=float(np.median(d)), p90=float(np.quantile(d, 0.9)), spacing=spacing
                )
            )
    t = pd.DataFrame(recs)
    S = pd.DataFrame(summ)

    def make(th):
        fig, ax = canvas(
            th,
            1,
            len(ctx.ks),
            "How far is each k-means centroid from the nearest centroid of a cheap method?",
            "For every centroid of k-means after 25 passes, the distance (in standardised log-energy units) to the closest "
            "centroid of each method after 2 passes. The dashed line is the typical gap between neighbouring k-means "
            "centroids: a bar well to its left means the cheap method found a centroid in nearly the same place.",
            f"{ctx.dataset}, seed 0. Methods are all started from the same initial centroids. Median and 90th percentile in the CSV.",
            panel=(4.2, 3.0),
        )
        for j, k in enumerate(ctx.ks):
            a = ax[0, j]
            hi = float(t[t.k == k].distance.quantile(0.995))
            bins = np.linspace(0, hi, 40)
            for algo in ALGOS:
                v = t[(t.k == k) & (t.method == f"{algo}@2")].distance
                a.hist(v, bins=bins, histtype="step", lw=1.8, color=th.series[algo])
            a.axvline(float(S[S.k == k].spacing.iloc[0]), color=th.muted, ls="--", lw=1)
            a.set_title(f"k = {k:,}", fontsize=10, color=th.ink)
            a.set_xlabel("distance to nearest centroid of the method")
            a.set_ylabel("k-means centroids" if j == 0 else "")
        legend(fig, th, [(f"{NAME[a]} after 2 passes", th.series[a], MARKER[a]) for a in ALGOS])
        return fig

    save(ctx, "b2_matched_distance", make, t)
    S.to_csv(ctx.out / "b2_matched_distance_summary.csv", index=False)
    return {"b2": S}


def fig_b3(ctx: Ctx, A: Assignments) -> dict:
    recs, counts = [], []
    for k in ctx.ks:
        for algo in ALGOS:
            for b in budgets(algo):
                sz = np.bincount(A.tr[(k, skey(algo, b))], minlength=k)
                counts.append(
                    dict(
                        k=k,
                        algo=algo,
                        budget=float(b),
                        empty=int((sz == 0).sum()),
                        singleton=int((sz == 1).sum()),
                        dead_lt10=int((sz < 10).sum()),
                        largest=int(sz.max()),
                        median=float(np.median(sz)),
                        largest_over_mean=float(sz.max() / (sz.sum() / k)),
                    )
                )
                if b == TWO[algo] or (algo == "lloyd" and b == 25):
                    for r, v in enumerate(np.sort(sz)[::-1]):
                        recs.append(dict(k=k, method=skey(algo, b), rank=r, size=int(v)))
    t, cn = pd.DataFrame(recs), pd.DataFrame(counts)
    cn.to_csv(ctx.out / "b3_cluster_counts.csv", index=False)

    def make(th):
        fig, ax = canvas(
            th,
            1,
            len(ctx.ks),
            "Do the cheap methods leave clusters empty or lopsided?",
            "Cluster sizes on the training showers, largest first, for k-means after 25 passes and for each method after 2 passes. "
            "A curve that falls off a cliff on the right has many tiny or empty clusters.",
            f"{ctx.dataset}, seed 0, {len(ctx.prep.train):,} training showers. Empty clusters are drawn at 0.5 so they show on the log axis. "
            "Counts of empty, single-shower and under-10 clusters for every budget are in b3_cluster_counts.csv.",
            panel=(4.2, 3.0),
        )
        for j, k in enumerate(ctx.ks):
            a = ax[0, j]
            for algo in ALGOS:
                key = "lloyd_25" if algo == "lloyd" else skey(algo, TWO[algo])
                d = t[(t.k == k) & (t.method == key)]
                a.plot(d["rank"], np.maximum(d["size"], 0.5), color=th.series[algo], lw=1.6)
            a.set_yscale("log")
            a.set_title(f"k = {k:,}", fontsize=10, color=th.ink)
            a.set_xlabel("cluster, largest first")
            a.set_ylabel("showers in cluster" if j == 0 else "")
        legend(
            fig,
            th,
            [
                ("k-means, 25 passes", th.series["lloyd"], "o"),
                ("e-means, 2 passes", th.series["emeans"], "s"),
                ("o-means, 2 passes", th.series["omeans"], "^"),
            ],
        )
        return fig

    save(ctx, "b3_cluster_sizes", make, t)
    return {"b3": cn}


def fig_b4(ctx: Ctx, A: Assignments) -> dict:
    recs = []
    X = ctx.prep.train
    for k in ctx.ks:
        for algo in ALGOS:
            key = "lloyd_25" if algo == "lloyd" else skey(algo, TWO[algo])
            lab = A.tr[(k, key)]
            sd = sample_sqdist(X, ctx.C(k, key), lab)
            sz = np.bincount(lab, minlength=k)
            err = np.bincount(lab, weights=sd, minlength=k)
            for c in np.nonzero(sz)[0]:
                recs.append(dict(k=k, method=key, cluster=int(c), size=int(sz[c]), mean_sq_dist=float(err[c] / sz[c])))
    t = pd.DataFrame(recs)

    def make(th):
        fig, ax = canvas(
            th,
            len(ctx.ks),
            3,
            "Is the error spread evenly over the clusters?",
            "One dot per non-empty cluster: how many training showers it holds (across) and the mean squared distance of those "
            "showers from the centroid (up). A method that keeps a few big, loose clusters shows dots at the top right.",
            f"{ctx.dataset}, seed 0, training showers. Columns: k-means after 25 passes, e-means and o-means after 2 passes. "
            "Both axes logarithmic.",
            panel=(3.7, 2.7),
        )
        for i, k in enumerate(ctx.ks):
            for j, algo in enumerate(ALGOS):
                key = "lloyd_25" if algo == "lloyd" else skey(algo, TWO[algo])
                d = t[(t.k == k) & (t.method == key)]
                a = ax[i, j]
                a.scatter(d["size"], d.mean_sq_dist, s=6, color=th.series[algo], alpha=0.5, linewidths=0)
                a.set_xscale("log")
                a.set_yscale("log")
                a.set_title(f"{NAME[algo]}, k = {k:,}", fontsize=9.5, color=th.ink)
                a.set_xlabel("showers in cluster" if i == len(ctx.ks) - 1 else "")
                a.set_ylabel("mean squared distance" if j == 0 else "")
        return fig

    save(ctx, "b4_cluster_error", make, t)
    return {}


# ======================================================================================================= group C
def energy_index(ctx: Ctx):
    """Incident energies as integer bins 0..14 for train and test rows, and the list of energies."""
    levels = np.unique(ctx.prep.train_energy)
    ti = np.searchsorted(levels, ctx.prep.train_energy)
    te = np.searchsorted(levels, ctx.prep.test_energy)
    return levels, ti, te


def energy_label(e: float) -> str:
    e = float(e)
    return f"{e / 1000:.3g} GeV" if e < 1e6 else f"{e / 1e6:.3g} TeV"


def fig_c1(ctx: Ctx, A: Assignments) -> dict:
    from sklearn.metrics import normalized_mutual_info_score

    levels, ti, _ = energy_index(ctx)
    nbin = len(levels)
    recs, nmi = [], []
    mats = {}
    for k in ctx.ks:
        for algo in ALGOS:
            for b in budgets(algo):
                lab = A.tr[(k, skey(algo, b))]
                nmi.append(dict(k=k, algo=algo, budget=float(b), nmi=float(normalized_mutual_info_score(ti, lab))))
        for key in ("lloyd_25", "emeans_2"):
            lab = A.tr[(k, key)]
            M = np.zeros((k, nbin))
            np.add.at(M, (lab, ti), 1)
            sz = M.sum(1)
            ok = sz > 0
            mean_le = (M * np.log2(levels)[None, :]).sum(1) / np.maximum(sz, 1)
            order = np.argsort(np.where(ok, mean_le, np.inf), kind="stable")[: int(ok.sum())]
            F = M[order] / sz[order, None]
            mats[(k, key)] = F
            for r, c in enumerate(order):
                recs.append(
                    {
                        "k": k,
                        "method": key,
                        "row": r,
                        "cluster": int(c),
                        "size": int(sz[c]),
                        "mean_log2_energy": float(mean_le[c]),
                        **{f"frac_{int(levels[i])}": float(F[r, i]) for i in range(nbin)},
                    }
                )
    t, n = pd.DataFrame(recs), pd.DataFrame(nmi)
    n.to_csv(ctx.out / "c1_nmi.csv", index=False)

    def make(th):
        fig, ax = canvas(
            th,
            len(ctx.ks),
            2,
            "Which incident energies does each cluster contain?",
            "One row per cluster, sorted from low to high average energy; one column per incident energy (256 MeV to 4 TeV); "
            "colour = share of that cluster's training showers at that energy. A bright diagonal band means clusters are "
            "mostly one energy; a smear means a cluster mixes energies.",
            f"{ctx.dataset}, seed 0, training showers. Incident energy is a physical covariate recorded with each shower, not a "
            "ground-truth label, and the clustering never saw it. Left: k-means after 25 passes; right: e-means after 2 passes.",
            panel=(4.4, 3.1),
        )
        for i, k in enumerate(ctx.ks):
            for j, key in enumerate(("lloyd_25", "emeans_2")):
                a = ax[i, j]
                a.grid(False)
                a.imshow(
                    mats[(k, key)],
                    aspect="auto",
                    cmap="viridis" if th.name == "light" else "magma",
                    vmin=0,
                    vmax=1,
                    interpolation="nearest",
                )
                a.set_xticks([0, nbin // 2, nbin - 1])
                a.set_xticklabels(
                    [energy_label(levels[0]), energy_label(levels[nbin // 2]), energy_label(levels[-1])], fontsize=7.5
                )
                a.set_title(
                    f"{'k-means, 25 passes' if j == 0 else 'e-means, 2 passes'}, k = {k:,}", fontsize=9.5, color=th.ink
                )
                a.set_ylabel("clusters (low to high energy)" if j == 0 else "")
        return fig

    save(ctx, "c1_energy_composition", make, t)

    def make2(th):
        fig, ax = canvas(
            th,
            1,
            len(ctx.ks),
            "How much do the clusters line up with incident energy?",
            "Normalised mutual information (0 = unrelated, 1 = the clusters determine the energy bin) between each training "
            "shower's cluster and its incident-energy bin, by budget.",
            f"{ctx.dataset}, seed 0. Incident energy is a covariate, not a ground truth: a high value is not evidence of a "
            "better clustering. The point is whether the cheap methods land in the same place as k-means.",
            panel=(4.2, 2.9),
        )
        for j, k in enumerate(ctx.ks):
            a = ax[0, j]
            for algo in ALGOS:
                d = n[(n.k == k) & (n.algo == algo)].sort_values("budget")
                a.plot(
                    d.budget,
                    d.nmi,
                    color=th.series[algo],
                    marker=MARKER[algo],
                    lw=1.8,
                    ms=5,
                    markeredgecolor=th.surface,
                )
            a.set_xscale("log")
            a.set_xticks([1, 2, 5, 10, 25])
            a.set_xticklabels(["1", "2", "5", "10", "25"])
            a.set_xlabel("passes over the data")
            a.set_ylabel("NMI with energy" if j == 0 else "")
            a.set_title(f"k = {k:,}", fontsize=10, color=th.ink)
        legend(fig, th, [(NAME[a], th.series[a], MARKER[a]) for a in ALGOS])
        return fig

    save(ctx, "c1_nmi", make2, n)
    return {"c1_nmi": n}


def fig_c2(ctx: Ctx, A: Assignments, ct: pd.DataFrame) -> dict:
    levels, _, tei = energy_index(ctx)
    X = ctx.prep.test
    recs = []
    for k in ctx.ks:
        lab = A.te[(k, "lloyd_25")]
        base = np.bincount(tei, weights=sample_sqdist(X, ctx.C(k, "lloyd_25"), lab)) / np.bincount(tei)
        for algo in ("emeans", "omeans"):
            b = matched_budget(ct, k, algo)
            key = skey(algo, b)
            e = np.bincount(tei, weights=sample_sqdist(X, ctx.C(k, key), A.te[(k, key)])) / np.bincount(tei)
            for i in range(len(levels)):
                recs.append(
                    dict(
                        k=k,
                        algo=algo,
                        matched_budget=b,
                        incident_energy=float(levels[i]),
                        test_showers=int((tei == i).sum()),
                        mse_lloyd25=float(base[i]),
                        mse_method=float(e[i]),
                        gap_pct=float(100 * (e[i] / base[i] - 1)),
                    )
                )
    t = pd.DataFrame(recs)

    def make(th):
        fig, ax = canvas(
            th,
            1,
            len(ctx.ks),
            "Is the match to k-means the same at every incident energy?",
            "Test error of each method, at the smallest measured budget that matches k-means overall, relative to k-means "
            "after 25 passes on the same showers, one point per incident energy. Below 0 = the method is better at that energy.",
            f"{ctx.dataset}, seed 0, test showers split by incident energy (about 5,000 per energy below 262 GeV; fewer above, "
            "about 500 at 4 TeV, so the right-hand points are noisier). The budget used is in the CSV.",
            panel=(4.2, 3.0),
        )
        for j, k in enumerate(ctx.ks):
            a = ax[0, j]
            for algo in ("emeans", "omeans"):
                d = t[(t.k == k) & (t.algo == algo)]
                a.plot(
                    range(len(d)),
                    d.gap_pct,
                    color=th.series[algo],
                    marker=MARKER[algo],
                    lw=1.6,
                    ms=5,
                    markeredgecolor=th.surface,
                    label=f"{NAME[algo]}, {d.matched_budget.iloc[0]:g} {'pass' if d.matched_budget.iloc[0] == 1 else 'passes'}",
                )
            a.axhline(0, color=th.muted, lw=1)
            a.set_xticks([0, len(levels) // 2, len(levels) - 1])
            a.set_xticklabels(
                [energy_label(levels[0]), energy_label(levels[len(levels) // 2]), energy_label(levels[-1])], fontsize=8
            )
            a.set_ylabel("gap to k-means (%)" if j == 0 else "")
            a.set_title(f"k = {k:,}", fontsize=10, color=th.ink)
            a.legend(frameon=False, fontsize=7.5, labelcolor=th.ink2)
        return fig

    save(ctx, "c2_energy_strata", make, t)
    return {"c2": t}


def layer_map(ctx: Ctx) -> list:
    if sha256_file(ctx.xml) != ctx.xml_sha:
        raise SystemExit(f"{ctx.xml} does not match the pinned SHA-256")
    layers, off = [], 0
    for L in ET.parse(ctx.xml).getroot().iter("Layer"):
        edges = [float(v) for v in L.get("r_edges").split(",")]
        nr, na = len(edges) - 1, int(L.get("n_bin_alpha"))
        if nr * na == 0:
            continue
        layers.append(dict(id=int(L.get("id")), nr=nr, na=na, start=off, n=nr * na, r_edges=edges))
        off += nr * na
    assert off == ctx.cfg.d, (off, ctx.cfg.d)
    return layers


def pick_centroids(ctx: Ctx, A: Assignments, k: int) -> list:
    """Six k-means@25 clusters spread over low, medium and high incident energy (members >= 20), and the nearest e-means@2 centroid."""
    lab = A.tr[(k, "lloyd_25")]
    sz = np.bincount(lab, minlength=k)
    le = np.log2(ctx.prep.train_energy.astype(np.float64))
    mean_le = np.bincount(lab, weights=le, minlength=k) / np.maximum(sz, 1)
    ok = np.nonzero(sz >= 20)[0]
    order = ok[np.argsort(mean_le[ok], kind="stable")]
    picks = [int(order[int(q * (len(order) - 1))]) for q in (0.05, 0.15, 0.45, 0.55, 0.85, 0.95)]
    L, E = ctx.C(k, "lloyd_25"), ctx.C(k, "emeans_2")
    out = []
    for c in picks:
        j = int(((E.astype(np.float64) - L[c].astype(np.float64)) ** 2).sum(1).argmin())
        out.append(dict(lloyd=c, emeans=j, members=int(sz[c]), mean_log2_energy=float(mean_le[c])))
    return out


def fig_c3_c4(ctx: Ctx, A: Assignments, k: int) -> dict:
    layers = layer_map(ctx)
    picks = pick_centroids(ctx, A, k)
    recs = []
    for i, p in enumerate(picks):
        for m, key, idx in (("lloyd_25", "lloyd_25", p["lloyd"]), ("emeans_2", "emeans_2", p["emeans"])):
            mev = ctx.to_mev(ctx.C(k, key)[idx])
            for L in layers:
                recs.append(
                    dict(
                        k=k,
                        pick=i,
                        method=m,
                        centroid=int(idx),
                        members_lloyd_cluster=p["members"],
                        mean_log2_incident_energy=p["mean_log2_energy"],
                        layer=L["id"],
                        layer_energy_mev=float(mev[L["start"] : L["start"] + L["n"]].sum()),
                    )
                )
    t = pd.DataFrame(recs)

    def make(th):
        fig, ax = canvas(
            th,
            2,
            3,
            f"Do the cheap centroids have the same shower shape as k-means centroids? (k = {k:,})",
            "Energy per detector layer of six k-means centroids (low to high incident energy, left to right, top row then bottom row) "
            "and of the nearest e-means centroid after 2 passes.",
            f"{ctx.dataset}, seed 0. Centroids are mapped back to MeV by undoing the z-score and then log1p; because that inverts "
            "an average of logs, it is a geometric-style centre, not the mean MeV of the showers. Layers come from the "
            "CaloChallenge binning file (SHA-256 pinned). Log vertical axis; values below 0.001 MeV are drawn at 0.001.",
            panel=(3.6, 2.8),
        )
        ids = [L["id"] for L in layers]
        for i in range(6):
            a = ax[i // 3, i % 3]
            for m, algo, ls in (("lloyd_25", "lloyd", "-"), ("emeans_2", "emeans", "--")):
                d = t[(t.pick == i) & (t.method == m)].sort_values("layer")
                a.plot(
                    range(len(ids)),
                    np.maximum(d.layer_energy_mev, 1e-3),
                    color=th.series[algo],
                    marker=MARKER[algo],
                    ls=ls,
                    lw=1.6,
                    ms=5,
                    markeredgecolor=th.surface,
                )
            a.set_yscale("log")
            a.set_xticks(range(len(ids)))
            a.set_xticklabels([str(x) for x in ids], fontsize=8)
            a.set_title(
                f"centroid {i + 1}: mean log2 energy {picks[i]['mean_log2_energy']:.1f}", fontsize=9, color=th.ink
            )
            a.set_xlabel("detector layer" if i >= 3 else "")
            a.set_ylabel("MeV in layer" if i % 3 == 0 else "")
        legend(
            fig, th, [("k-means, 25 passes", th.series["lloyd"], "o"), ("e-means, 2 passes", th.series["emeans"], "s")]
        )
        return fig

    save(ctx, f"c3_layer_profiles_k{k}", make, t)

    # C4: per-layer images of the lowest- and highest-energy picks
    sel = [(0, "low energy"), (5, "high energy")]
    imgs = []
    vmax = 0.0
    for i, _ in sel:
        for key, idx in (("lloyd_25", picks[i]["lloyd"]), ("emeans_2", picks[i]["emeans"])):
            mev = ctx.to_mev(ctx.C(k, key)[idx])
            row = []
            for L in layers:
                im = np.log10(1.0 + mev[L["start"] : L["start"] + L["n"]]).reshape(
                    L["na"], L["nr"]
                )  # alpha-major, checked on the data
                row.append(im)
                vmax = max(vmax, float(im.max()))
            imgs.append((i, key, row))
    rec2 = []
    for i, key, row in imgs:
        for L, im in zip(layers, row):
            for a_ in range(im.shape[0]):
                for r_ in range(im.shape[1]):
                    rec2.append(
                        dict(
                            k=k,
                            pick=i,
                            method=key,
                            layer=L["id"],
                            alpha_bin=a_,
                            r_bin=r_,
                            log10_1p_mev=float(im[a_, r_]),
                        )
                    )
    t2 = pd.DataFrame(rec2)

    def make2(th):
        fig, ax = canvas(
            th,
            len(imgs),
            len(layers),
            f"What do two centroids look like on the detector? (k = {k:,})",
            "Voxel energy of the centroid in each populated layer: radial bin across, angular bin up. Rows: a low-energy and a "
            "high-energy k-means centroid, each with its nearest e-means centroid after 2 passes. One shared colour scale.",
            f"{ctx.dataset}, seed 0. Colour = log10(1 + MeV) after mapping the centroid back to MeV (geometric-style centre). "
            "Layers with one angular bin are a single row. Voxel order within a layer is angle-major, as measured on the data.",
            panel=(2.5, 1.9),
        )
        for r, (i, key, row) in enumerate(imgs):
            for c, (L, im) in enumerate(zip(layers, row)):
                a = ax[r, c]
                a.grid(False)
                h = a.imshow(
                    im,
                    aspect="auto",
                    cmap="viridis" if th.name == "light" else "magma",
                    vmin=0,
                    vmax=vmax,
                    origin="lower",
                )
                a.set_xticks([])
                a.set_yticks([])
                if r == 0:
                    a.set_title(f"layer {L['id']}", fontsize=8.5, color=th.ink)
                if c == 0:
                    a.set_ylabel(
                        f"{'low' if i == 0 else 'high'} E\n{'k-means' if key.startswith('lloyd') else 'e-means'}",
                        fontsize=8,
                    )
        return fig

    save(ctx, f"c4_detector_images_k{k}", make2, t2)
    return {f"c3_k{k}": pd.DataFrame(picks)}


def fig_c5(ctx: Ctx, k: int) -> dict:
    X = ctx.prep.train.astype(np.float64)
    mu = X.mean(0)
    w, V = np.linalg.eigh(np.cov((X - mu).T))
    o = np.argsort(w)[::-1]
    V2, share = V[:, o[:2]], float(w[o[:2]].sum() / w.sum())
    rng = np.random.default_rng(SEED + 1)
    idx = np.sort(rng.choice(ctx.prep.test.shape[0], size=20000, replace=False))
    P = (ctx.prep.test[idx].astype(np.float64) - mu) @ V2
    le = np.log2(ctx.prep.test_energy[idx].astype(np.float64))
    sets = [
        ("lloyd_1", "lloyd"),
        ("lloyd_2", "lloyd"),
        ("lloyd_25", "lloyd"),
        ("emeans_1", "emeans"),
        ("emeans_2", "emeans"),
        ("omeans_1", "omeans"),
        ("omeans_2", "omeans"),
    ]
    proj = {key: (ctx.C(k, key).astype(np.float64) - mu) @ V2 for key, _ in sets}
    recs = [
        dict(kind="shower", set="test_sample", x=float(P[i, 0]), y=float(P[i, 1]), log2_energy=float(le[i]))
        for i in range(len(idx))
    ]
    for key, _ in sets:
        recs += [dict(kind="centroid", set=key, x=float(a), y=float(b), log2_energy=np.nan) for a, b in proj[key]]
    t = pd.DataFrame(recs)

    def make(th):
        fig, ax = canvas(
            th,
            2,
            4,
            f"Where do the centroids sit among the showers? (k = {k:,})",
            f"20,000 test showers projected on the two leading principal components of the training showers "
            f"({100 * share:.1f}% of the spread), coloured by incident energy; dots are the centroids of each run at that budget.",
            f"{ctx.dataset}, seed 0. A picture of two directions out of {ctx.cfg.d}: it does not show that distances or "
            "neighbourhoods in the full space are preserved. Showers are coloured by energy, not by cluster.",
            panel=(3.0, 2.7),
        )
        flat = ax.ravel()
        for a, (key, algo) in zip(flat, sets):
            sc = a.scatter(P[:, 0], P[:, 1], c=le, s=1.5, cmap="cividis", linewidths=0, alpha=0.6, rasterized=True)
            a.scatter(
                proj[key][:, 0], proj[key][:, 1], s=7, color=th.series[algo], edgecolors=th.surface, linewidths=0.3
            )
            algoname = NAME[algo]
            a.set_title(
                f"{algoname}, {'pass' if key.endswith('_1') else 'passes'} {key.split('_')[1]}",
                fontsize=9,
                color=th.ink,
            )
            a.set_xticks([])
            a.set_yticks([])
        cb = fig.colorbar(sc, ax=flat[-1], fraction=0.6, pad=0.1)
        cb.set_label("log2 incident energy (MeV)", fontsize=8, color=th.ink2)
        cb.ax.tick_params(labelsize=7.5, colors=th.muted)
        flat[-1].set_axis_off()
        return fig

    save(ctx, f"c5_event_field_k{k}", make, t)
    return {f"c5_k{k}": pd.DataFrame([dict(k=k, pca_variance_share=share, n_test_sample=20000)])}


def fig_c6(ctx: Ctx, ct_rows: pd.DataFrame) -> dict:
    nprobes = [1, 2, 4, 6, 8, 12, 16, 24, 32]
    test = torch.from_numpy(np.ascontiguousarray(ctx.prep.test))
    recs, sizes_rec = [], []
    for k in ctx.ks:
        prm = ctx.omeans_params(k)
        C = torch.from_numpy(ctx.C(k, "omeans_2"))
        idx = CellIndex(
            k,
            ctx.cfg.d,
            nlist=prm.get("nlist"),
            nprobe=prm.get("nprobe"),
            cell_size=prm.get("cell_size", 128),
            seed=SEED,
        )
        idx.build(C)
        sizes = idx.cell_sizes().numpy()
        true_nn = assign(test, C)[0]
        true_cell = idx.cell_of[true_nn]
        cc = idx.centres
        s1 = (cc * cc).sum(1)[None, :] - 2.0 * test @ cc.T
        order = torch.argsort(s1, dim=1)
        sizes_t = torch.from_numpy(sizes)
        for p in nprobes:
            if p > idx.nlist:
                continue
            probed = order[:, :p]
            found = (probed == true_cell[:, None]).any(1)
            comps = idx.nlist + float(sizes_t[probed].sum(1).double().mean())
            recs.append(
                dict(
                    k=k,
                    nprobe=p,
                    nlist=idx.nlist,
                    cell_size_setting=idx.cell_size,
                    missed_nearest=float(1 - found.double().mean()),
                    actual_comparisons=comps,
                    actual_fraction=comps / k,
                    nominal_comparisons=idx.nlist + p * idx.cell_size,
                    nominal_fraction=(idx.nlist + p * idx.cell_size) / k,
                    configured=bool(p == idx.nprobe),
                )
            )
        sizes_rec += [dict(k=k, cell=i, size=int(s)) for i, s in enumerate(sizes)]
    t, st = pd.DataFrame(recs), pd.DataFrame(sizes_rec)
    cols = {256: "#2a78d6", 1024: "#eb6834", 4096: "#1baf7a"}

    def make(th):
        fig, ax = canvas(
            th,
            1,
            3,
            "Does the o-means search find the true nearest centroid?",
            "Measured on 2-pass o-means centroids with its cell index rebuilt on them: how often the exact nearest centroid "
            "is NOT inside the cells searched (left), how unevenly the centroids fall into cells (middle), and how many "
            "centroids are actually compared per shower, as a share of k, next to the nominal figure (right).",
            f"{ctx.dataset}, seed 0, {len(ctx.prep.test):,} test showers, the index settings of A65 (32 cells; circled = the setting "
            "used in the benchmark, nprobe 12). Actual counts use the true cell sizes, which are uneven; the pointer check "
            "for split centroids is not included.",
            panel=(4.1, 3.0),
        )
        a = ax[0, 0]
        for j, k in enumerate(ctx.ks):
            d = t[t.k == k]
            c = list(cols.values())[j]
            a.plot(d.nprobe, 100 * d.missed_nearest, color=c, marker="o", lw=1.6, ms=4, label=f"k = {k:,}")
            e = d[d.configured]
            a.scatter(
                e.nprobe, 100 * e.missed_nearest, s=70, facecolors="none", edgecolors=th.ink, linewidths=1.2, zorder=5
            )
        a.set_xlabel("cells searched (nprobe)")
        a.set_ylabel("nearest centroid missed (%)")
        a.legend(frameon=False, fontsize=8, labelcolor=th.ink2)
        a = ax[0, 1]
        for j, k in enumerate(ctx.ks):
            s = np.sort(st[st.k == k]["size"].to_numpy())[::-1]
            a.plot(range(len(s)), s / (k / len(s)), color=list(cols.values())[j], lw=1.6)
        a.set_xlabel("cell, largest first")
        a.set_ylabel("centroids in cell / average")
        a = ax[0, 2]
        for j, k in enumerate(ctx.ks):
            d = t[t.k == k]
            c = list(cols.values())[j]
            a.plot(d.nprobe, 100 * d.actual_fraction, color=c, marker="o", lw=1.6, ms=4)
            a.plot(d.nprobe, 100 * d.nominal_fraction, color=c, ls="--", lw=1)
        a.set_xlabel("cells searched (nprobe)")
        a.set_ylabel("centroids compared (% of k)")
        a.text(0.04, 0.93, "solid: actual, dashed: nominal", transform=a.transAxes, fontsize=8, color=th.ink2, va="top")
        return fig

    save(ctx, "c6_omeans_index", make, t)
    st.to_csv(ctx.out / "c6_cell_sizes.csv", index=False)
    r = ct_rows[(ct_rows.algo == "omeans") & (ct_rows.backend == "reference")]
    live = (
        r.groupby(["k", "budget"])
        .agg(
            missed_nearest_mean=("missed_nearest_mean", "median"),
            actual_fraction=("assign_fraction_actual", "median"),
            nominal_fraction=("assign_fraction_nominal", "median"),
        )
        .reset_index()
    )
    live.to_csv(ctx.out / "c6_training_time_probe.csv", index=False)
    return {"c6": t[t.configured], "c6_live": live}


# ======================================================================================================= group D
def fig_d1(ctx: Ctx, ct: pd.DataFrame) -> dict:
    d = ct[ct.backend == "reference"].copy()

    def make(th):
        fig, ax = canvas(
            th,
            1,
            len(ctx.ks),
            "How much does the cost to match k-means vary between repeats?",
            "Cost, in passes over the data, at which each repeat's test error first reaches that of k-means after 25 passes "
            "(linear interpolation between measured budgets). One dot per seed, line = median.",
            f"{ctx.dataset}. Hollow dot = censored: the method was already at or below k-means at its smallest budget (1 pass), so "
            "the true cost is at most that value. An x at the top = the seed never reached k-means within 12.8 passes.",
            panel=(4.0, 3.0),
        )
        ymax = float(np.nanmax(d.passes)) if d.passes.notna().any() else 3.0
        for j, k in enumerate(ctx.ks):
            a = ax[0, j]
            for xi, algo in enumerate(("emeans", "omeans")):
                g = d[(d.k == k) & (d.algo == algo)]
                c = th.series[algo]
                for r in g.itertuples():
                    x = xi + (r.seed - 1) * 0.12
                    if not r.crossed:
                        a.scatter([x], [ymax * 1.15], marker="x", color=c, s=40)
                    else:
                        a.scatter(
                            [x],
                            [r.passes],
                            s=44,
                            facecolors=th.surface if r.censored else c,
                            edgecolors=c,
                            linewidths=1.5,
                            zorder=4,
                        )
                med = g[g.crossed].passes.median()
                if np.isfinite(med):
                    a.hlines(med, xi - 0.3, xi + 0.3, color=c, lw=1.6)
            a.set_xticks([0, 1])
            a.set_xticklabels(["e-means", "o-means"])
            a.set_xlim(-0.6, 1.6)
            a.set_ylim(0, ymax * 1.25)
            a.set_ylabel("passes to match k-means" if j == 0 else "")
            a.set_title(f"k = {k:,}", fontsize=10, color=th.ink)
        return fig

    save(ctx, "d1_seed_spread", make, d)
    return {}


def fig_d2(ctx: Ctx, cs: pd.DataFrame) -> dict:
    d = cs[cs.backend == "reference"]

    def make(th):
        fig, ax = canvas(
            th,
            1,
            2,
            "Does the saving grow with the number of clusters?",
            "Cost to match k-means after 25 passes as k grows. Left: passes over the data. Right: full-scan equivalents "
            "(distance computations divided by n times k), which is where o-means' smaller search shows up. "
            "Line = median of 3 seeds, band = min to max.",
            f"{ctx.dataset}. For o-means the median is censored at its smallest budget (1 pass) wherever every seed was already "
            "at or below k-means there, so its passes value is an upper bound. k-means itself needs 25 passes (dashed).",
            panel=(5.0, 3.2),
        )
        for j, col in enumerate(("passes", "scans")):
            a = ax[0, j]
            for algo in ("emeans", "omeans"):
                g = d[d.algo == algo].sort_values("k")
                a.plot(
                    g.k,
                    g[f"{col}_median"],
                    color=th.series[algo],
                    marker=MARKER[algo],
                    lw=1.8,
                    ms=6,
                    markeredgecolor=th.surface,
                    label=NAME[algo],
                )
                a.fill_between(g.k, g[f"{col}_min"], g[f"{col}_max"], color=th.series[algo], alpha=0.18, linewidth=0)
            if col == "passes":
                a.axhline(25, color=th.series["lloyd"], ls="--", lw=1.2)
                a.text(ctx.ks[0], 25, " k-means: 25", va="bottom", fontsize=8, color=th.ink2)
                a.set_yscale("log")
            a.set_xscale("log")
            a.set_xticks(ctx.ks)
            a.set_xticklabels([f"{k:,}" for k in ctx.ks])
            a.set_xlabel("number of clusters k")
            a.set_ylabel("passes to match" if col == "passes" else "full scans to match")
            a.legend(frameon=False, fontsize=8.5, labelcolor=th.ink2, loc="center right")
        return fig

    save(ctx, "d2_cost_vs_k", make, d.drop(columns=["per_seed_passes"]))
    return {}


# ======================================================================================================= findings
def parity_table(df: pd.DataFrame) -> pd.DataFrame:
    keys = ["n", "k", "seed", "algo", "budget"]
    r = df[(df.backend == "reference") & df.algo.isin(["lloyd", "emeans"])]
    o = df[(df.backend == "official") & df.algo.isin(["lloyd", "emeans"])]
    m = r.merge(o[keys + ["test_mse", "train_mse"]], on=keys, suffixes=("", "_off"))
    m["diff_test_pct"] = 100 * (m.test_mse - m.test_mse_off) / m.test_mse_off
    m["diff_train_pct"] = 100 * (m.train_mse - m.train_mse_off) / m.train_mse_off
    return (
        m.groupby(["k", "algo"])
        .agg(
            pairs=("seed", "size"),
            max_abs_test_diff_pct=("diff_test_pct", lambda s: float(s.abs().max())),
            median_test_diff_pct=("diff_test_pct", "median"),
            max_abs_train_diff_pct=("diff_train_pct", lambda s: float(s.abs().max())),
        )
        .reset_index()
    )


def parity_by_budget(df: pd.DataFrame) -> pd.DataFrame:
    """Reference vs official e-means per (k, budget), with the share of rows the reference drops each epoch (A2: n mod batch)."""
    keys = ["n", "k", "seed", "budget"]
    r = df[(df.backend == "reference") & (df.algo == "emeans")]
    o = df[(df.backend == "official") & (df.algo == "emeans")]
    m = r.merge(o[keys + ["test_mse", "train_mse", "n_updates"]], on=keys, suffixes=("", "_off"))
    m["test_diff_pct"] = 100 * (m.test_mse - m.test_mse_off) / m.test_mse_off
    m["train_diff_pct"] = 100 * (m.train_mse - m.train_mse_off) / m.train_mse_off
    m["dropped_row_share"] = (m.n % m.batch_size) / m.n
    return (
        m.groupby(["k", "budget"])
        .agg(
            batch_size=("batch_size", "first"),
            dropped_row_share=("dropped_row_share", "first"),
            updates_reference=("n_updates", "median"),
            updates_official=("n_updates_off", "median"),
            median_test_diff_pct=("test_diff_pct", "median"),
            max_abs_test_diff_pct=("test_diff_pct", lambda s: float(s.abs().max())),
            median_train_diff_pct=("train_diff_pct", "median"),
        )
        .reset_index()
    )


def zero_shower_table(ctx: Ctx, A: Assignments) -> pd.DataFrame:
    """Where do the all-zero showers (real observations) go? Cluster id, how many showers share it, and what share of it they are."""
    raw_tr, raw_ev = load_raw(ctx.cfg)
    z_tr = ~raw_tr.any(axis=1)
    z_te = ~raw_ev[ctx.prep.test_rows].any(axis=1)
    recs = []
    for k in ctx.ks:
        for algo in ALGOS:
            b = 25 if algo == "lloyd" else 2.0
            key = skey(algo, b)
            lab = A.tr[(k, key)]
            sz = np.bincount(lab, minlength=k)
            cl = np.unique(lab[z_tr])
            for c in cl:
                members = lab == c
                recs.append(
                    dict(
                        k=k,
                        method=key,
                        cluster=int(c),
                        zero_train_in_cluster=int((members & z_tr).sum()),
                        cluster_size=int(sz[c]),
                        zero_share=float((members & z_tr).sum() / sz[c]),
                        zero_test_in_cluster=int(((A.te[(k, key)] == c) & z_te).sum()),
                    )
                )
    return pd.DataFrame(recs)


def extreme_z_table(ctx: Ctx) -> pd.DataFrame:
    tr = ctx.prep.train
    mx = np.abs(tr).max(0)
    raw_tr, _ = load_raw(ctx.cfg)
    nzf = (raw_tr != 0).mean(0)
    o = np.argsort(mx)[::-1][:8]
    return pd.DataFrame([dict(voxel=int(j), max_abs_z=float(mx[j]), train_nonzero_fraction=float(nzf[j])) for j in o])


# ======================================================================================================= drivers
def analyze(ctx: Ctx) -> None:
    t0 = time.time()
    rows = ctx.rows()
    ct = cost_table(ctx)
    cs = summarize_cost(ct)
    ct.to_csv(ctx.out / "cost_per_seed.csv", index=False)
    cs.to_csv(ctx.out / "cost_to_match.csv", index=False)
    A = Assignments(ctx)
    summary = {"dataset": ctx.dataset, "repro": json.loads((ctx.out / "repro.json").read_text())["max_rel_diff"]}
    fig_b1(ctx, A)
    fig_b2(ctx)
    summary["cluster_counts"] = fig_b3(ctx, A)["b3"].to_dict("records")
    fig_b4(ctx, A)
    summary["nmi"] = fig_c1(ctx, A)["c1_nmi"].to_dict("records")
    fig_c2(ctx, A, ct)
    for k in (1024, 4096):
        if k in ctx.ks:
            fig_c3_c4(ctx, A, k)
    summary["pca"] = []
    for k in ctx.ks:
        summary["pca"] += fig_c5(ctx, k)[f"c5_k{k}"].to_dict("records")
    c6 = fig_c6(ctx, rows)
    summary["omeans_index"] = c6["c6"].to_dict("records")
    summary["omeans_training_probe"] = c6["c6_live"].to_dict("records")
    fig_d1(ctx, ct)
    fig_d2(ctx, cs)
    par = parity_table(rows)
    par.to_csv(ctx.out / "parity_summary.csv", index=False)
    parity_by_budget(rows).to_csv(ctx.out / "parity_by_budget.csv", index=False)
    summary["parity_max_abs_test_diff_pct"] = float(par.max_abs_test_diff_pct.max())
    zs = zero_shower_table(ctx, A)
    zs.to_csv(ctx.out / "all_zero_showers.csv", index=False)
    ez = extreme_z_table(ctx)
    ez.to_csv(ctx.out / "extreme_z.csv", index=False)
    summary["done_seconds"] = time.time() - t0
    (ctx.out / "summary.json").write_text(json.dumps(summary, indent=1, default=float))
    print(f"analyze done in {time.time() - t0:.0f}s -> {ctx.out}")


RECIPES = [
    ("log1p + z-score (primary)", ""),
    ("raw MeV", "_raw"),
    ("raw MeV, z-scored", "_rawz"),
    ("energy fraction", "_frac"),
]


def ablation(ctx: Ctx) -> None:
    recs = []
    for label, suf in RECIPES:
        name = f"bench_{ctx.dataset}" if suf == "" else f"ablate_{ctx.dataset}{suf}"
        f = ROOT / "results" / name / "results.parquet"
        if not f.is_file():
            print(f"missing {f}")
            continue
        df = pd.read_parquet(f)
        df = df[
            (df.status == "ok")
            & (df.backend == "reference")
            & df.algo.isin(["emeans", "omeans"])
            & df.k.isin([1024, 4096])
        ].copy()
        df["scans"] = df.distance_computations / (df.n.astype(float) * df.k.astype(float))
        for (k, algo, seed), s in df.groupby(["k", "algo", "seed"]):
            y = s.rel_test_vs_lloyd25_ref.to_numpy(float)
            p, q = crossing(s.budget.to_numpy(float), y), crossing(s.scans.to_numpy(float), y)
            recs.append(
                dict(
                    recipe=label,
                    k=int(k),
                    algo=algo,
                    seed=int(seed),
                    passes=np.nan if p is None else p[0],
                    scans=np.nan if q is None else q[0],
                    censored=bool(p[1]) if p else False,
                    crossed=p is not None,
                    best_rel_gap=float(np.nanmin(y)),
                )
            )
    t = pd.DataFrame(recs)
    t.to_csv(ctx.out / "d3_ablation_per_seed.csv", index=False)
    labels = [r[0] for r in RECIPES if r[0] in set(t.recipe)]

    def make(th):
        fig, ax = canvas(
            th,
            2,
            2,
            "Does the cost to match k-means depend on how the showers are scaled?",
            "Cost to match each recipe's OWN k-means after 25 passes, for four ways of preparing the voxel energies. "
            "Top: passes over the data. Bottom: full-scan equivalents. One dot per seed, line = median; hollow = censored "
            "(already at or below k-means at 1 pass); x = never reached it.",
            f"{ctx.dataset}. Errors from different recipes are in different feature spaces and are NOT comparable with each "
            "other; only the cost to reach each recipe's own k-means answer is.",
            panel=(5.0, 3.0),
        )
        for j, k in enumerate((1024, 4096)):
            for i, col in enumerate(("passes", "scans")):
                a = ax[i, j]
                top = float(np.nanmax(t[col])) if t[col].notna().any() else 1.0
                for ri, lab in enumerate(labels):
                    for ai, algo in enumerate(("emeans", "omeans")):
                        g = t[(t.recipe == lab) & (t.k == k) & (t.algo == algo)]
                        c = th.series[algo]
                        x0 = ri + (ai - 0.5) * 0.3
                        for r in g.itertuples():
                            x = x0 + (r.seed - 1) * 0.04
                            if not r.crossed:
                                a.scatter([x], [top * 1.12], marker="x", color=c, s=36)
                            else:
                                a.scatter(
                                    [x],
                                    [getattr(r, col)],
                                    s=34,
                                    facecolors=th.surface if r.censored else c,
                                    edgecolors=c,
                                    linewidths=1.4,
                                    zorder=4,
                                )
                        m = g[g.crossed][col].median()
                        if np.isfinite(m):
                            a.hlines(m, x0 - 0.12, x0 + 0.12, color=c, lw=1.6)
                a.set_xticks(range(len(labels)))
                a.set_xticklabels([textwrap.fill(l, 14) for l in labels], fontsize=7.5)
                a.set_ylim(0, top * 1.25)
                a.set_ylabel("passes to match" if col == "passes" else "full scans to match")
                if i == 0:
                    a.set_title(f"k = {k:,}", fontsize=10, color=th.ink)
        legend(fig, th, [("e-means", th.series["emeans"], "s"), ("o-means", th.series["omeans"], "^")])
        return fig

    save(ctx, "d3_preprocessing_ablation", make, t)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=["capture", "analyze", "ablation"])
    ap.add_argument("particle", choices=sorted(PARTICLES))
    a = ap.parse_args()
    ctx = Ctx(a.particle)
    {"capture": capture, "analyze": analyze, "ablation": ablation}[a.step](ctx)


if __name__ == "__main__":
    main()

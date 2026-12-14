#!/usr/bin/env python3
"""Cross-dataset table: cost (passes, full-scan equivalents) for each method to match Lloyd@25.

Reads results/<experiment>/results.parquet for each experiment given (default: main_glove and every bench_*).
For every seed, the point where relative test MSE vs the reference Lloyd@25 first crosses 0 is found by linear
interpolation over the budgets; the table reports the median over seeds (min/max alongside). A seed that is already
at or below 0 at the smallest budget is "censored": its value is that budget, an upper bound (see seeds_censored).
Writes results/cross_dataset/tables/match_lloyd25.csv and prints one table per dataset group. Groups are never pooled
(docs/ASSUMPTIONS.md A59): embeddings, tabular physics features (HIGGS), calorimeter voxel energies (CaloChallenge), and jet data (Quark-Gluon, Top Quark Tagging).
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def group_of(dataset: str) -> str:
    if dataset.startswith("calo1"):
        return "calorimeter voxel energies"
    if dataset.startswith("higgs"):
        return "tabular physics features"
    if dataset.startswith(("qg", "top")):
        return "jet data"
    return "embeddings"


def crossing(x: np.ndarray, y: np.ndarray) -> tuple[float, bool] | None:
    """(x, censored): x where y first goes from >0 to <=0, interpolated linearly; None if it never does.

    If y is already <= 0 at the smallest budget the crossing happened at or before it: return that smallest x with
    censored=True (an upper bound on the true crossing).
    """
    o = np.argsort(x)
    x, y = x[o], y[o]
    if y[0] <= 0:
        return float(x[0]), True
    for i in range(1, len(x)):
        if y[i - 1] > 0 >= y[i]:
            return float(x[i - 1] + (x[i] - x[i - 1]) * y[i - 1] / (y[i - 1] - y[i])), False
    return None


def table(df: pd.DataFrame) -> pd.DataFrame:
    df = df[(df.status == "ok") & df.algo.isin(["emeans", "omeans"])].copy()
    df["scans"] = df.distance_computations / (df.n.astype(float) * df.k.astype(float))
    out = []
    for (ds, n, k, algo, backend), g in df.groupby(["dataset", "n", "k", "algo", "backend"]):
        per_seed = []
        for _, s in g.groupby("seed"):
            p = crossing(s.budget.to_numpy(float), s.rel_test_vs_lloyd25_ref.to_numpy(float))
            q = crossing(s.scans.to_numpy(float), s.rel_test_vs_lloyd25_ref.to_numpy(float))
            if p is not None and q is not None:
                per_seed.append((p[0], q[0], p[1]))
        if not per_seed:
            out.append(
                dict(
                    dataset=ds,
                    n=n,
                    k=k,
                    algo=algo,
                    backend=backend,
                    seeds_matched=0,
                    seeds_censored=0,
                    seeds=g.seed.nunique(),
                )
            )
            continue
        a = np.array(per_seed)
        out.append(
            dict(
                dataset=ds,
                n=n,
                k=k,
                algo=algo,
                backend=backend,
                seeds_matched=len(a),
                seeds_censored=int(a[:, 2].sum()),
                seeds=g.seed.nunique(),
                passes_med=np.median(a[:, 0]),
                passes_min=a[:, 0].min(),
                passes_max=a[:, 0].max(),
                scans_med=np.median(a[:, 1]),
                scans_min=a[:, 1].min(),
                scans_max=a[:, 1].max(),
            )
        )
    res = pd.DataFrame(out)
    res["group"] = res["dataset"].map(group_of)  # appended last: the columns that already existed keep their positions
    return res


def main(argv: list[str]) -> None:
    names = argv or ["main_glove"] + sorted(p.name for p in (ROOT / "results").glob("bench_*"))
    frames = []
    for nm in names:
        f = ROOT / "results" / nm / "results.parquet"
        if f.is_file():
            frames.append(pd.read_parquet(f))
        else:
            print(f"skip {nm}: no results.parquet", file=sys.stderr)
    t = table(pd.concat(frames, ignore_index=True))
    out = ROOT / "results" / "cross_dataset" / "tables"
    out.mkdir(parents=True, exist_ok=True)
    t.to_csv(out / "match_lloyd25.csv", index=False)
    show = t[t.backend.eq("reference") | t.algo.eq("emeans")].copy()
    cols = ["dataset", "n", "k", "algo", "backend", "seeds_matched", "seeds_censored", "passes_med", "scans_med"]
    for grp in ("embeddings", "tabular physics features", "calorimeter voxel energies", "jet data"):
        part = show[show.group.eq(grp)]
        if not part.empty:
            print(f"\n== {grp} ==")
            print(part[cols].round(2).to_string(index=False))
    print(f"\nwrote {out / 'match_lloyd25.csv'}")


if __name__ == "__main__":
    main(sys.argv[1:])

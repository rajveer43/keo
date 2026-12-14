"""Particle jets (a variable number of particles each) -> fixed-length vectors (issue #8, docs/ASSUMPTIONS.md A66, A67).

Source: Komiske, Metodiev, Thaler, "Pythia8 Quark and Gluon Jets for Energy Flow", Zenodo 3164691. Each `.npz` file
holds `X` (jets, particles, 4) = (pT, rapidity, azimuth phi, particle id), zero-padded at the end, and `y` (jets,) with
0 = gluon and 1 = quark. The particles are NOT sorted by pT and every jet points in its own direction, so two steps are
needed before k-means makes sense:

- centre each jet: subtract the pT-weighted mean rapidity and the pT-weighted circular mean of phi;
- sort the particles by pT before keeping a fixed number of them.

The particle id is dropped. Labels and particle counts are stored beside the features and never enter them.
Everything is deterministic given the source files, their order and the arguments.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np

JET_RADIUS = 0.4
SUMMARY_FEATURES = ("n_particles", "sum_pt", "mass", "width", "ptd", "les_houches_angularity", "z_max")
RECIPES = ("constituents", "constituents_physical", "summary")


class JetError(ValueError):
    pass


@dataclass(frozen=True)
class Variant:
    recipe: str  # one of RECIPES
    n_keep: int = 0  # particles kept per jet (constituent recipes only)

    @property
    def d(self) -> int:
        return len(SUMMARY_FEATURES) if self.recipe == "summary" else 3 * self.n_keep


# The five datasets of docs/ASSUMPTIONS.md A67: the primary vector, the summary vector and three sensitivity checks.
VARIANTS: Dict[str, Variant] = {
    "qgjets150": Variant("constituents", 50),
    "qgfeat7": Variant("summary"),
    "qgjets96": Variant("constituents", 32),
    "qgjets300": Variant("constituents", 100),
    "qgjets150phys": Variant("constituents_physical", 50),
}


def centre(X: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(n, M, 4) -> (pt, dy, dphi), all float64 (n, M). Offsets are from the jet centre; empty slots are exactly 0."""
    X = np.asarray(X, dtype=np.float64)
    if X.ndim != 3 or X.shape[2] < 3:
        raise JetError(f"expected jets of shape (n, particles, >=3), got {X.shape}")
    pt, rap, phi = X[..., 0], X[..., 1], X[..., 2]
    if not np.isfinite(X).all() or (pt < 0).any():
        raise JetError("particle values must be finite and pT must not be negative")
    real = pt > 0
    total = pt.sum(axis=1)
    if (total <= 0).any():
        raise JetError("every jet needs at least one particle with pT > 0")
    yc = (pt * rap).sum(axis=1) / total
    phic = np.arctan2((pt * np.sin(phi)).sum(axis=1), (pt * np.cos(phi)).sum(axis=1))
    dy = np.where(real, rap - yc[:, None], 0.0)
    # wrapped to (-pi, pi]
    dphi = np.where(real, np.pi - np.mod(np.pi - (phi - phic[:, None]), 2.0 * np.pi), 0.0)
    return pt, dy, dphi


def constituent_vectors(X: np.ndarray, n_keep: int, physical: bool = False, radius: float = JET_RADIUS) -> np.ndarray:
    """The `n_keep` highest-pT particles of each jet as (pT term, dy, dphi) triples, float32 (n, 3 * n_keep).

    Default: (log1p(pT in GeV), dy, dphi). physical=True: (pT share of the jet, dy / R, dphi / R) with R = `radius` (0.4 for the Quark-Gluon jets).
    Ties in pT keep the source order. Slots without a particle are all zero.
    """
    if n_keep < 1:
        raise JetError("n_keep must be at least 1")
    pt, dy, dphi = centre(X)
    total = pt.sum(axis=1, keepdims=True)  # all particles, including the ones that are cut off below
    order = np.argsort(-pt, axis=1, kind="stable")[:, :n_keep]
    cols = [np.take_along_axis(a, order, axis=1) for a in (pt, dy, dphi)]
    if physical:
        cols = [cols[0] / total, cols[1] / radius, cols[2] / radius]
    else:
        cols[0] = np.log1p(cols[0])
    out = np.zeros((pt.shape[0], n_keep, 3), dtype=np.float32)
    out[:, : order.shape[1]] = np.stack(cols, axis=2)
    return out.reshape(pt.shape[0], 3 * n_keep)


def summary_vectors(X: np.ndarray, radius: float = JET_RADIUS) -> np.ndarray:
    """Seven numbers per jet from all its particles (SUMMARY_FEATURES), float32 (n, 7). Particles are taken massless."""
    pt, dy, dphi = centre(X)
    total = pt.sum(axis=1)
    z = pt / total[:, None]
    dr = np.sqrt(dy * dy + dphi * dphi)
    # the invariant mass does not change under a rotation in phi or a boost along the beam, so centred angles can be used
    e = (pt * np.cosh(dy)).sum(axis=1)
    px = (pt * np.cos(dphi)).sum(axis=1)
    py = (pt * np.sin(dphi)).sum(axis=1)
    pz = (pt * np.sinh(dy)).sum(axis=1)
    mass = np.sqrt(np.maximum(e * e - px * px - py * py - pz * pz, 0.0))
    cols = [
        (pt > 0).sum(axis=1).astype(np.float64),
        total,
        mass,
        (z * dr).sum(axis=1),
        np.sqrt((pt * pt).sum(axis=1)) / total,
        (z * np.sqrt(dr / radius)).sum(axis=1),
        z.max(axis=1),
    ]
    return np.stack(cols, axis=1).astype(np.float32)


def vectorise(X: np.ndarray, variant: Variant) -> np.ndarray:
    if variant.recipe == "summary":
        return summary_vectors(X)
    if variant.recipe in ("constituents", "constituents_physical"):
        return constituent_vectors(X, variant.n_keep, physical=variant.recipe == "constituents_physical")
    raise JetError(f"unknown recipe {variant.recipe!r}; use one of {RECIPES}")


def _load(path: Path) -> Tuple[np.ndarray, np.ndarray]:
    with np.load(path, allow_pickle=False) as z:
        X, y = z["X"], z["y"]
    if y.ndim != 1 or y.shape[0] != X.shape[0]:
        raise JetError(f"{path.name}: one label per jet expected")
    if not np.isin(y, (0, 1)).all():
        raise JetError(f"{path.name}: labels must be 0 (gluon) or 1 (quark)")
    return X, y.astype(np.uint8)


def _count_jets(path: Path) -> int:
    with np.load(path, allow_pickle=False) as z:
        return int(z["y"].shape[0])


def build(files: Sequence[Path], out: Path, variant: Variant, test_n: int = 100_000, seed: int = 0) -> Dict[str, Any]:
    """Turn the source files into one HDF5 file with train/test features and train/test label and particle count.

    The held-out jets are a seeded random choice over all jets in file order, so every variant built from the same files
    with the same seed holds out the same jets.
    """
    import h5py

    files = [Path(f) for f in files]
    sizes = [_count_jets(f) for f in files]
    n = sum(sizes)
    if not 0 < test_n < n:
        raise JetError(f"test_n must be between 1 and {n - 1}")
    is_test = np.zeros(n, dtype=bool)
    is_test[np.random.default_rng(seed).permutation(n)[:test_n]] = True

    sides = {"train": n - test_n, "test": test_n}
    feats = {s: np.zeros((m, variant.d), dtype=np.float32) for s, m in sides.items()}
    label = {s: np.zeros(m, dtype=np.uint8) for s, m in sides.items()}
    nconst = {s: np.zeros(m, dtype=np.uint16) for s, m in sides.items()}
    fill = {"train": 0, "test": 0}
    start = 0
    truncated = 0
    for path, size in zip(files, sizes):
        X, y = _load(path)
        V = vectorise(X, variant)
        counts = (X[..., 0] > 0).sum(axis=1).astype(np.uint16)
        if variant.n_keep:
            truncated += int((counts > variant.n_keep).sum())
        mask = is_test[start : start + size]
        for side, sel in (("train", ~mask), ("test", mask)):
            m = int(sel.sum())
            a = fill[side]
            feats[side][a : a + m] = V[sel]
            label[side][a : a + m] = y[sel]
            nconst[side][a : a + m] = counts[sel]
            fill[side] = a + m
        start += size
        del X, V

    names: List[str] = (
        list(SUMMARY_FEATURES)
        if variant.recipe == "summary"
        else [
            f"{c}[{j}]"
            for j in range(variant.n_keep)
            for c in (
                ("z", "dy_over_R", "dphi_over_R")
                if variant.recipe == "constituents_physical"
                else ("log1p_pt", "dy", "dphi")
            )
        ]
    )
    rep: Dict[str, Any] = {
        "jets": n,
        "n_train": sides["train"],
        "n_test": sides["test"],
        "d": variant.d,
        "seed": seed,
        "recipe": variant.recipe,
        "n_keep": variant.n_keep,
        "jets_truncated": truncated,
        "quark_share": {s: float(label[s].mean()) for s in sides},
        "particles_per_jet_median": {s: float(np.median(nconst[s])) for s in sides},
    }
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    part = out.with_suffix(out.suffix + ".part")
    with h5py.File(part, "w") as f:
        for side in sides:
            f.create_dataset(side, data=feats[side])
            f.create_dataset(f"{side}_label", data=label[side])
            f.create_dataset(f"{side}_nconst", data=nconst[side])
        # file names only, so the same sources and arguments give byte-identical files wherever they are built
        f.attrs["spec"] = json.dumps(
            {**asdict(variant), "seed": seed, "test_n": test_n, "sources": [p.name for p in files]}
        )
        f.attrs["report"] = json.dumps(rep)
        f.attrs["features"] = json.dumps(names)
    part.replace(out)
    return rep

"""Top Quark Tagging jets (issue #7, docs/ASSUMPTIONS.md A72, A73) -> fixed-length vectors.

Source: Kasieczka, Plehn et al., "Top Quark Tagging Reference Dataset", Zenodo 2603256 (DOI 10.5281/zenodo.2603256,
CC BY 4.0). Each file is a pandas table stored as HDF5 (PyTables layout, blosc compressed, so `hdf5plugin` must be
installed): per jet 200 constituent slots of (E, PX, PY, PZ), interleaved, then the four parton-truth columns, and two
integers `ttv` and `is_signal_new` (1 = top jet, 0 = QCD jet). Slots are sorted by pT, real particles come first and
the rest is zero. Jets are anti-kT, R = 0.8, pT 550-650 GeV, |eta| < 2; the constituents are massless.

Three vectors are built (the same recipes as the Quark-Gluon jets, `keo.data.jets`, plus the published columns as they are):

- `constituents`: centre the jet, keep the highest-pT particles as (log1p pT, d_eta, d_phi), flatten;
- `summary`: seven substructure numbers per jet from all particles;
- `raw`: the 200 x (E, PX, PY, PZ) columns exactly as published.

The label, the particle count and the parton-truth columns are never features. Everything is deterministic given the
source files. The file is read in blocks, so the 1.2M-jet training file never sits in memory as float64.
"""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

from keo.data.jets import SUMMARY_FEATURES, JetError, constituent_vectors, summary_vectors

JET_RADIUS = 0.8
SLOTS = 200
RECIPES = ("constituents", "summary", "raw")
BLOCK = 50_000


@dataclass(frozen=True)
class Variant:
    recipe: str  # one of RECIPES
    n_keep: int = 0  # particles kept per jet (constituents recipe only)

    @property
    def d(self) -> int:
        if self.recipe == "summary":
            return len(SUMMARY_FEATURES)
        if self.recipe == "raw":
            return 4 * SLOTS
        return 3 * self.n_keep


VARIANTS: Dict[str, Variant] = {
    "topjets150": Variant("constituents", 50),
    "topfeat7": Variant("summary"),
    "topraw800": Variant("raw"),
}


def column_names(table) -> List[str]:
    """Names of the float block, read with a regex: the stored list is a pickle and a downloaded file is not trusted."""
    raw = bytes(table.attrs["values_block_0_kind"])
    return [m.decode() for m in re.findall(rb"S'([A-Za-z_0-9]+)'", raw)]


def check_layout(table) -> None:
    expect = [f"{c}_{i}" for i in range(SLOTS) for c in ("E", "PX", "PY", "PZ")] + [
        "truthE",
        "truthPX",
        "truthPY",
        "truthPZ",
    ]
    if column_names(table) != expect:
        raise JetError(
            "unexpected column layout in the float block (expected E_i, PX_i, PY_i, PZ_i for 200 slots + truth)"
        )
    ints = [m.decode() for m in re.findall(rb"S'([A-Za-z_0-9]+)'", bytes(table.attrs["values_block_1_kind"]))]
    if ints != ["ttv", "is_signal_new"]:
        raise JetError(f"unexpected integer columns {ints}")


def to_pt_eta_phi(X4: np.ndarray) -> np.ndarray:
    """(n, M, 4) of (E, PX, PY, PZ) -> (n, M, 4) of (pT, eta, phi, 0) in float64, the layout `keo.data.jets` reads.

    The particles are massless, so pseudorapidity equals rapidity. Empty slots (E == 0) are all zero.
    """
    X = np.asarray(X4, dtype=np.float64)
    if X.ndim != 3 or X.shape[2] != 4:
        raise JetError(f"expected (n, particles, 4), got {X.shape}")
    if not np.isfinite(X).all():
        raise JetError("non-finite value in the constituents")
    E, px, py, pz = X[..., 0], X[..., 1], X[..., 2], X[..., 3]
    real = E > 0
    pt = np.hypot(px, py)
    if (real & (pt <= 0)).any():
        raise JetError("a real particle with pT = 0 (it would be dropped as padding)")
    safe = np.where(real, pt, 1.0)
    out = np.zeros_like(X)
    out[..., 0] = np.where(real, pt, 0.0)
    out[..., 1] = np.where(real, np.arcsinh(pz / safe), 0.0)
    out[..., 2] = np.where(real, np.arctan2(py, px), 0.0)
    return out


def vectorise(raw: np.ndarray, variant: Variant) -> np.ndarray:
    """`raw` is the (n, 800) float block of the published columns without the truth columns."""
    if variant.recipe == "raw":
        return np.ascontiguousarray(raw, dtype=np.float32)
    X4 = raw.reshape(raw.shape[0], SLOTS, 4)
    m = int((X4[..., 0] > 0).sum(axis=1).max())  # real particles come first; do not carry the empty tail
    P = to_pt_eta_phi(X4[:, :m])
    if variant.recipe == "summary":
        return summary_vectors(P, radius=JET_RADIUS)
    if variant.recipe == "constituents":
        return constituent_vectors(P, variant.n_keep)
    raise JetError(f"unknown recipe {variant.recipe!r}; use one of {RECIPES}")


def _open(path: Path):
    import h5py

    try:
        import hdf5plugin  # noqa: F401  (registers the blosc filter the source files use)
    except ImportError as e:  # pragma: no cover
        raise JetError("reading the Top Quark Tagging files needs hdf5plugin: pip install hdf5plugin") from e
    f = h5py.File(path, "r")
    table = f["table"]["table"]
    check_layout(table)
    return f, table


def read_block(table, lo: int, hi: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(raw 800 floats, label uint8, ttv int8) for rows lo..hi."""
    raw = table["values_block_0"][lo:hi, : 4 * SLOTS]
    ints = table["values_block_1"][lo:hi]
    label, ttv = ints[:, 1], ints[:, 0]
    if not np.isin(label, (0, 1)).all():
        raise JetError("is_signal_new must be 0 or 1")
    return raw, label.astype(np.uint8), ttv.astype(np.int8)


def build(train_file: Path, test_file: Path, out: Path, variant: Variant) -> Dict[str, Any]:
    """One HDF5 file: `train` (from the train file) and `test` (from the test file, to be split val/test by prepare())."""
    import h5py

    sources = {"train": Path(train_file), "test": Path(test_file)}
    feats: Dict[str, np.ndarray] = {}
    label: Dict[str, np.ndarray] = {}
    nconst: Dict[str, np.ndarray] = {}
    ttv_seen: Dict[str, List[int]] = {}
    truncated = 0
    for side, path in sources.items():
        f, table = _open(path)
        try:
            n = table.shape[0]
            feats[side] = np.zeros((n, variant.d), dtype=np.float32)
            label[side] = np.zeros(n, dtype=np.uint8)
            nconst[side] = np.zeros(n, dtype=np.uint16)
            ttv = set()
            for lo in range(0, n, BLOCK):
                hi = min(lo + BLOCK, n)
                raw, y, t = read_block(table, lo, hi)
                feats[side][lo:hi] = vectorise(raw, variant)
                label[side][lo:hi] = y
                counts = (raw.reshape(-1, SLOTS, 4)[..., 0] > 0).sum(axis=1)
                nconst[side][lo:hi] = counts
                if variant.n_keep:
                    truncated += int((counts > variant.n_keep).sum())
                ttv.update(int(v) for v in np.unique(t))
            ttv_seen[side] = sorted(ttv)
        finally:
            f.close()

    names: List[str]
    if variant.recipe == "summary":
        names = list(SUMMARY_FEATURES)
    elif variant.recipe == "raw":
        names = [f"{c}_{i}" for i in range(SLOTS) for c in ("E", "PX", "PY", "PZ")]
    else:
        names = [f"{c}[{j}]" for j in range(variant.n_keep) for c in ("log1p_pt", "d_eta", "d_phi")]
    rep: Dict[str, Any] = {
        "n_train": int(feats["train"].shape[0]),
        "n_test": int(feats["test"].shape[0]),
        "d": variant.d,
        "recipe": variant.recipe,
        "n_keep": variant.n_keep,
        "jets_truncated": truncated,
        "signal_share": {s: float(label[s].mean()) for s in sources},
        "particles_per_jet_median": {s: float(np.median(nconst[s])) for s in sources},
        "ttv_values": ttv_seen,
    }
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    part = out.with_suffix(out.suffix + ".part")
    with h5py.File(part, "w") as f:
        for side in sources:
            f.create_dataset(side, data=feats[side])
            f.create_dataset(f"{side}_label", data=label[side])
            f.create_dataset(f"{side}_nconst", data=nconst[side])
        f.attrs["spec"] = json.dumps({**asdict(variant), "sources": [p.name for p in sources.values()]})
        f.attrs["report"] = json.dumps(rep)
        f.attrs["features"] = json.dumps(names)
    part.replace(out)
    return rep

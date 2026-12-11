"""Loading, dedup, normalisation and splitting. Pure-numpy helpers + a `prepare` driver.

Protocol follows e-means §4.1 "Scoring": held-out vectors are deduplicated against the training set
to avoid contamination, then split 50/50 into validation / test (A25).
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from typing import Any, Optional

import numpy as np

from keo.config import DatasetConfig
from keo.data.download import dataset_file


@dataclass
class Prepared:
    train: np.ndarray  # float32 [n, d]
    val: np.ndarray
    test: np.ndarray
    report: dict[str, Any] = field(default_factory=dict)
    # Optional per-row labels (incident energy) and the row each kept eval row had in the stored `test` array.
    train_energy: Optional[np.ndarray] = None
    val_energy: Optional[np.ndarray] = None
    test_energy: Optional[np.ndarray] = None
    val_rows: Optional[np.ndarray] = None
    test_rows: Optional[np.ndarray] = None
    # Named per-row extras (labels, counts) that travel with the rows but are never features (A66).
    train_side: dict[str, np.ndarray] = field(default_factory=dict)
    val_side: dict[str, np.ndarray] = field(default_factory=dict)
    test_side: dict[str, np.ndarray] = field(default_factory=dict)


# ---------------------------------------------------------------- hashing / dedup
def row_hashes(X: np.ndarray) -> list[bytes]:
    """128-bit blake2b digest of each row's raw bytes (exact-match hashing)."""
    X = np.ascontiguousarray(X)
    return [hashlib.blake2b(X[i].tobytes(), digest_size=16).digest() for i in range(X.shape[0])]


def dedup_eval_against_train(
    train: np.ndarray, eval_: np.ndarray, keep_all_zero: bool = False
) -> tuple[np.ndarray, dict[str, int]]:
    """Return indices of eval rows to keep (not present in train, first occurrence only).

    keep_all_zero: an all-zero row is a real observation (a shower that deposited nothing), not a copy-paste error,
    so it is never counted as a duplicate (A62). Every other row is deduplicated as usual.
    """
    train_set = set(row_hashes(train))
    zero = ~np.asarray(eval_).any(axis=1) if keep_all_zero else np.zeros(eval_.shape[0], dtype=bool)
    keep: list[int] = []
    seen: set[bytes] = set()
    removed_in_train = removed_internal = 0
    for i, h in enumerate(row_hashes(eval_)):
        if zero[i]:
            keep.append(i)
        elif h in train_set:
            removed_in_train += 1
        elif h in seen:
            removed_internal += 1
        else:
            seen.add(h)
            keep.append(i)
    report = {
        "eval_in": int(eval_.shape[0]),
        "eval_removed_present_in_train": removed_in_train,
        "eval_removed_internal_duplicates": removed_internal,
        "eval_kept": len(keep),
        "eval_all_zero_kept_by_rule": int(zero.sum()),
    }
    return np.asarray(keep, dtype=np.int64), report


def count_internal_duplicates(X: np.ndarray) -> int:
    hs = row_hashes(X)
    return len(hs) - len(set(hs))


# ---------------------------------------------------------------- normalisation
def norm_stats(X: np.ndarray) -> dict[str, float]:
    n = np.linalg.norm(X.astype(np.float64), axis=1)
    return {
        "min": float(n.min()),
        "p01": float(np.percentile(n, 1)),
        "median": float(np.median(n)),
        "mean": float(n.mean()),
        "p99": float(np.percentile(n, 99)),
        "max": float(n.max()),
        "frac_within_1e-3_of_1": float(np.mean(np.abs(n - 1.0) < 1e-3)),
        "n_zero": int(np.sum(n == 0.0)),
    }


def l2_normalize(X: np.ndarray, eps: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
    """Row-normalise to unit L2 norm in float64 then cast to float32.

    Returns (Xn, nonzero_mask). Rows with norm <= eps are NOT normalised and are flagged False.
    """
    norms = np.linalg.norm(X.astype(np.float64), axis=1)
    mask = norms > eps
    out = np.zeros_like(X, dtype=np.float32)
    out[mask] = (X[mask].astype(np.float64) / norms[mask, None]).astype(np.float32)
    return out, mask


def apply_transform(X: np.ndarray, name: str) -> np.ndarray:
    """Map raw features to the space that is clustered. Always float64 in and out, so nothing is rounded early.

    none: unchanged. log1p: log(1 + x) per entry (zeros stay zero; needs x > -1). fraction: each row divided by its sum,
    so only the shape of the deposit remains; an all-zero row stays all-zero (it is not divided by zero).
    """
    X = np.asarray(X, dtype=np.float64)
    if name == "none":
        return X
    if name == "log1p":
        if X.size and X.min() <= -1.0:
            raise ValueError("log1p transform needs every value > -1")
        return np.log1p(X)
    if name == "fraction":
        if X.size and X.min() < 0.0:
            raise ValueError("fraction transform needs non-negative values")
        tot = X.sum(axis=1, keepdims=True)
        return np.divide(X, tot, out=np.zeros_like(X), where=tot > 0.0)
    raise ValueError(f"unknown transform {name!r}")


def fit_standardizer(X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per-feature mean and scale (population std, float64). Zero-variance features get scale 1 (they become 0)."""
    X64 = X.astype(np.float64)
    mean = X64.mean(axis=0)
    std = X64.std(axis=0)
    std[std == 0.0] = 1.0
    return mean, std


def apply_standardizer(X: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    return ((X.astype(np.float64) - mean) / std).astype(np.float32)


# ---------------------------------------------------------------- splitting
def split_val_test(n: int, val_fraction: float, seed: int) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n)
    n_val = int(round(n * val_fraction))
    return np.sort(perm[:n_val]), np.sort(perm[n_val:])


def subset_train(X: np.ndarray, n: int | None, seed: int) -> np.ndarray:
    """Fixed-seed random subset of train rows (n=None -> all rows). Order is preserved (sorted indices)."""
    if n is None or n >= X.shape[0]:
        return X
    rng = np.random.default_rng(seed)
    idx = np.sort(rng.choice(X.shape[0], size=n, replace=False))
    return X[idx]


# ---------------------------------------------------------------- driver
def load_raw(cfg: DatasetConfig) -> tuple[np.ndarray, np.ndarray]:
    import h5py

    path = dataset_file(cfg)
    with h5py.File(path, "r") as f:
        train = np.asarray(f[cfg.source.train_key], dtype=np.float32)
        eval_ = np.asarray(f[cfg.source.eval_key], dtype=np.float32)
    return train, eval_


def load_energy(cfg: DatasetConfig) -> tuple[Optional[np.ndarray], Optional[np.ndarray]]:
    """(train, eval) label vectors, float32, or (None, None) when the dataset has none."""
    if not cfg.source.train_energy_key:
        return None, None
    import h5py

    with h5py.File(dataset_file(cfg), "r") as f:
        tr = np.asarray(f[cfg.source.train_energy_key], dtype=np.float32).reshape(-1)
        ev = np.asarray(f[cfg.source.eval_energy_key], dtype=np.float32).reshape(-1)
    return tr, ev


def load_side_arrays(cfg: DatasetConfig) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """(train, eval) extras named in `source.side_arrays`; empty dicts when the dataset has none."""
    if not cfg.source.side_arrays:
        return {}, {}
    import h5py

    with h5py.File(dataset_file(cfg), "r") as f:
        tr = {n: np.asarray(f[f"{cfg.source.train_key}_{n}"]) for n in cfg.source.side_arrays}
        ev = {n: np.asarray(f[f"{cfg.source.eval_key}_{n}"]) for n in cfg.source.side_arrays}
    return tr, ev


def _describe(a: np.ndarray) -> dict[str, Any]:
    out: dict[str, Any] = {
        "n": int(a.shape[0]),
        "min": float(a.min()),
        "median": float(np.median(a)),
        "mean": float(a.mean()),
        "max": float(a.max()),
    }
    u, c = np.unique(a, return_counts=True)
    if u.size <= 10:
        out["counts"] = {str(x.item()): int(y) for x, y in zip(u, c)}
    return out


def prepare(cfg: DatasetConfig) -> Prepared:
    train_raw, eval_raw = load_raw(cfg)
    train_e, eval_e = load_energy(cfg)
    if train_e is not None and (train_e.shape[0] != train_raw.shape[0] or eval_e.shape[0] != eval_raw.shape[0]):
        raise ValueError("energy vectors do not have one value per row")
    train_side, eval_side = load_side_arrays(cfg)
    for side, n_rows in ((train_side, train_raw.shape[0]), (eval_side, eval_raw.shape[0])):
        if any(v.shape[0] != n_rows for v in side.values()):
            raise ValueError("side arrays do not have one value per row")
    rep: dict[str, Any] = {"dataset": cfg.name}

    if train_raw.shape != (cfg.n_train, cfg.d):
        raise ValueError(f"train shape {train_raw.shape} != config ({cfg.n_train}, {cfg.d})")
    if eval_raw.shape != (cfg.n_eval, cfg.d):
        raise ValueError(f"eval shape {eval_raw.shape} != config ({cfg.n_eval}, {cfg.d})")
    if not (np.isfinite(train_raw).all() and np.isfinite(eval_raw).all()):
        raise ValueError("non-finite values in dataset")

    rep["train_shape"] = tuple(train_raw.shape)
    rep["eval_shape"] = tuple(eval_raw.shape)
    rep["raw_norm_stats_train"] = norm_stats(train_raw)
    rep["raw_norm_stats_eval"] = norm_stats(eval_raw)
    rep["train_internal_duplicates"] = count_internal_duplicates(train_raw)
    rep["raw_nonzero_fraction"] = {
        "train": float(np.count_nonzero(train_raw)) / train_raw.size,
        "eval": float(np.count_nonzero(eval_raw)) / eval_raw.size,
    }
    rep["raw_all_zero_rows"] = {
        "train": int((~train_raw.any(axis=1)).sum()),
        "eval": int((~eval_raw.any(axis=1)).sum()),
    }
    rep["raw_min"] = float(min(train_raw.min(), eval_raw.min()))
    rep["raw_max"] = float(max(train_raw.max(), eval_raw.max()))

    # Dedup on the RAW bytes (before any preprocessing), as exact-match hashing.
    keep, dd = dedup_eval_against_train(train_raw, eval_raw, keep_all_zero=cfg.dedup_keep_all_zero)
    rep["dedup"] = dd
    eval_raw = eval_raw[keep]
    eval_rows = keep  # row of each kept eval row in the stored `test` array
    if eval_e is not None:
        eval_e = eval_e[keep]
    eval_side = {n: v[keep] for n, v in eval_side.items()}

    train, eval_ = train_raw, eval_raw
    rep["normalize"] = cfg.normalize
    if cfg.normalize:
        train, m_tr = l2_normalize(train_raw)
        eval_, m_ev = l2_normalize(eval_raw)
        rep["zero_norm_dropped"] = {"train": int((~m_tr).sum()), "eval": int((~m_ev).sum())}
        train, eval_ = train[m_tr], eval_[m_ev]
        eval_rows = eval_rows[m_ev]
        if train_e is not None:
            train_e, eval_e = train_e[m_tr], eval_e[m_ev]
        train_side = {n: v[m_tr] for n, v in train_side.items()}
        eval_side = {n: v[m_ev] for n, v in eval_side.items()}

    rep["transform"] = cfg.transform
    if cfg.transform != "none":
        # float64 end to end; the cast to float32 happens once, after the optional standardisation
        rep["transform_all_zero_rows"] = {
            "train": int((~train.astype(np.float64).any(axis=1)).sum()),
            "eval": int((~eval_.astype(np.float64).any(axis=1)).sum()),
        }
        train, eval_ = apply_transform(train, cfg.transform), apply_transform(eval_, cfg.transform)
        if not cfg.standardize:
            train, eval_ = train.astype(np.float32), eval_.astype(np.float32)

    rep["standardize"] = cfg.standardize
    if cfg.standardize:
        # Fitted on the training rows only, so no validation/test information leaks into the transform.
        mean, std = fit_standardizer(train)
        n_const = int((train.astype(np.float64).std(axis=0) == 0.0).sum())
        train, eval_ = apply_standardizer(train, mean, std), apply_standardizer(eval_, mean, std)
        absmax = np.maximum(np.abs(train).max(axis=0), np.abs(eval_).max(axis=0))
        j = int(absmax.argmax())
        rep["standardizer"] = {
            "max_abs_z": float(absmax[j]),
            "max_abs_z_feature": j,
            "max_abs_z_feature_train_nonzero_fraction": float(np.mean(train_raw[:, j] != 0.0)),
            "fitted_on": "train",
            "n_features": int(mean.shape[0]),
            "n_constant_features": n_const,
            "raw_mean_min_max": [float(mean.min()), float(mean.max())],
            "raw_std_min_max": [float(std.min()), float(std.max())],
        }

    val_idx, test_idx = split_val_test(eval_.shape[0], cfg.split.val_fraction, cfg.split.seed)
    val, test = eval_[val_idx], eval_[test_idx]
    rep["sizes"] = {"train": int(train.shape[0]), "val": int(val.shape[0]), "test": int(test.shape[0])}
    if train_e is not None:

        def counts(e: np.ndarray) -> dict:
            u, c = np.unique(e, return_counts=True)
            return {str(int(a)): int(b) for a, b in zip(u, c)}

        rep["energy_counts"] = {
            "train": counts(train_e),
            "val": counts(eval_e[val_idx]),
            "test": counts(eval_e[test_idx]),
        }
    val_side = {n: v[val_idx] for n, v in eval_side.items()}
    test_side = {n: v[test_idx] for n, v in eval_side.items()}
    if train_side:
        rep["side_arrays"] = {
            n: {"train": _describe(train_side[n]), "val": _describe(val_side[n]), "test": _describe(test_side[n])}
            for n in train_side
        }
    return Prepared(
        train=train,
        val=val,
        test=test,
        report=rep,
        train_side=train_side,
        val_side=val_side,
        test_side=test_side,
        train_energy=train_e,
        val_energy=eval_e[val_idx] if eval_e is not None else None,
        test_energy=eval_e[test_idx] if eval_e is not None else None,
        val_rows=eval_rows[val_idx],
        test_rows=eval_rows[test_idx],
    )

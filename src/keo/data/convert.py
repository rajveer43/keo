"""Convert tabular / jet datasets (CSV, Parquet, plain HDF5 arrays) into the `train` / `test` HDF5 layout KEO reads.

The ann-benchmarks files already have that layout. Particle-physics data does not: it comes as CSV or Parquet tables,
sometimes with one variable-length list per jet (constituents). This module turns such a source into one fixed-width
float32 matrix, splits it with a fixed seed, and writes `train` and `test` arrays. Everything is deterministic given
the source file and the arguments, and the arguments are stored as HDF5 attributes next to the data.

Variable-length rows (docs/ASSUMPTIONS.md A37): a list-valued column is padded with `pad_value` or truncated to exactly
`list_len` entries, and the entries are then flattened into the row. Order is kept as the source gives it (jet datasets
list constituents by descending pT). No features are engineered here; use the dataset's own high-level columns.

Pre-split sources (docs/ASSUMPTIONS.md A62): `eval_source` reads a second file into the `test` array as it is, in file
order, and `test_fraction` is then ignored (recorded in the report). `energy_key` stores a per-row label vector from
the same HDF5 file(s) as `train_energy` / `test_energy` (float32), aligned row for row with `train` / `test`.

Standardisation is *not* applied here. It is a config option (`standardize: true`), fitted on the training rows only
inside `keo.data.prep.prepare`, so the converted file stays in the source's units.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any, Optional, Sequence

import numpy as np

SUPPORTED = ("csv", "parquet", "hdf5")


class ConvertError(ValueError):
    pass


@dataclass
class ConvertSpec:
    source: str
    out: str
    fmt: Optional[str] = None  # csv | parquet | hdf5; inferred from the suffix when None
    key: Optional[str] = None  # HDF5 dataset name (hdf5 source only)
    columns: Optional[Sequence[str]] = None  # keep only these columns (default: all numeric)
    exclude: Sequence[str] = field(default_factory=tuple)  # drop these columns (labels, ids, weights)
    list_len: Optional[int] = None  # pad / truncate list-valued columns to this length
    pad_value: float = 0.0
    test_fraction: float = 0.1
    seed: int = 0
    max_rows: Optional[int] = None  # take a seeded random subset of this many rows before splitting
    header: bool = True  # CSV only; False names the columns "0", "1", ...
    eval_source: Optional[str] = (
        None  # a second, already-held-out file: becomes `test` unchanged (test_fraction ignored)
    )
    energy_key: Optional[str] = (
        None  # HDF5 key of a per-row vector (e.g. incident energy) saved as train_energy/test_energy
    )


def infer_format(path: Path) -> str:
    name = path.name.lower()
    for ext, fmt in (
        (".csv", "csv"),
        (".csv.gz", "csv"),
        (".parquet", "parquet"),
        (".pq", "parquet"),
        (".h5", "hdf5"),
        (".hdf5", "hdf5"),
    ):
        if name.endswith(ext):
            return fmt
    raise ConvertError(f"cannot infer the format of {path.name}; pass fmt= one of {SUPPORTED}")


def _read(spec: ConvertSpec, fmt: str):
    path = Path(spec.source)
    if fmt == "csv":
        import pandas as pd

        df = pd.read_csv(path, header=0 if spec.header else None)
        df.columns = [str(c) for c in df.columns]
        return df
    if fmt == "parquet":
        import pandas as pd

        return pd.read_parquet(path)
    if fmt == "hdf5":
        import h5py

        with h5py.File(path, "r") as f:
            if spec.key is None:
                raise ConvertError(f"hdf5 source needs a dataset key; found {list(f.keys())}")
            return np.asarray(f[spec.key])
    raise ConvertError(f"unsupported format {fmt!r}; use one of {SUPPORTED}")


def _read_energy(path: Path, key: str, n_rows: int) -> np.ndarray:
    import h5py

    with h5py.File(path, "r") as f:
        if key not in f:
            raise ConvertError(f"energy_key {key!r} not in {path.name}; found {list(f.keys())}")
        e = np.asarray(f[key], dtype=np.float64)
    if e.ndim == 2 and e.shape[1] == 1:
        e = e[:, 0]
    if e.ndim != 1 or e.shape[0] != n_rows:
        raise ConvertError(f"{path.name}:{key} has shape {e.shape}, expected one value per row ({n_rows})")
    return e


def _flatten_list_column(col, list_len: int, pad_value: float) -> np.ndarray:
    out = np.full((len(col), list_len), pad_value, dtype=np.float64)
    for i, v in enumerate(col):
        a = np.asarray(v, dtype=np.float64).reshape(-1)
        m = min(a.shape[0], list_len)
        out[i, :m] = a[:m]
    return out


def table_to_matrix(table: Any, spec: ConvertSpec) -> tuple[np.ndarray, list[str]]:
    """DataFrame or ndarray -> (float64 [n, d], feature names). Names are 'col' or 'col[i]' for list columns."""
    if isinstance(table, np.ndarray):
        a = table.reshape(table.shape[0], -1)
        return a.astype(np.float64), [f"x{i}" for i in range(a.shape[1])]

    from pandas.api.types import is_numeric_dtype

    cols = list(spec.columns) if spec.columns else list(table.columns)
    missing = [c for c in cols if c not in table.columns]
    if missing:
        raise ConvertError(f"columns not in source: {missing}")
    cols = [c for c in cols if c not in set(spec.exclude)]
    blocks: list[np.ndarray] = []
    names: list[str] = []
    for c in cols:
        s = table[c]
        first = s.iloc[0] if len(s) else None
        if isinstance(first, (list, tuple, np.ndarray)):
            if spec.list_len is None:
                raise ConvertError(f"column {c!r} holds variable-length lists; set list_len to pad or truncate them")
            blocks.append(_flatten_list_column(s, spec.list_len, spec.pad_value))
            names += [f"{c}[{j}]" for j in range(spec.list_len)]
        elif is_numeric_dtype(s.dtype):  # includes bool
            blocks.append(s.to_numpy(dtype=np.float64).reshape(-1, 1))
            names.append(c)
        elif spec.columns:  # explicitly requested but not numeric
            raise ConvertError(f"column {c!r} is not numeric (dtype {s.dtype})")
        # otherwise: silently skip non-numeric columns when columns were not requested (recorded in the report)
    if not blocks:
        raise ConvertError("no numeric feature columns left after selection")
    return np.hstack(blocks), names


def _load_side(spec: ConvertSpec, path: Path, fmt: str):
    """One source file -> (float64 matrix, feature names, energy or None, rows dropped for being non-finite)."""
    X, names = table_to_matrix(_read(replace(spec, source=str(path)), fmt), spec)
    E = None
    if spec.energy_key is not None:
        if fmt != "hdf5":
            raise ConvertError("energy_key needs an hdf5 source")
        E = _read_energy(path, spec.energy_key, X.shape[0])
    finite = np.isfinite(X).all(axis=1)
    if E is not None:
        finite &= np.isfinite(E)
    dropped = int((~finite).sum())
    if dropped:
        X = X[finite]
        E = E[finite] if E is not None else None
    return X, names, E, dropped


def convert(spec: ConvertSpec) -> dict[str, Any]:
    """Run the conversion and return a report (also stored as the `report` attribute of the output file)."""
    import h5py

    src = Path(spec.source)
    if not src.is_file():
        raise ConvertError(f"source not found: {src}")
    ev_src = Path(spec.eval_source) if spec.eval_source else None
    if ev_src is None and not 0.0 < spec.test_fraction < 1.0:
        raise ConvertError("test_fraction must be in (0, 1)")
    if ev_src is not None and not ev_src.is_file():
        raise ConvertError(f"eval source not found: {ev_src}")
    fmt = spec.fmt or infer_format(src)

    X, names, E, dropped = _load_side(spec, src, fmt)
    rep: dict[str, Any] = {
        "source": src.name,
        "format": fmt,
        "rows_in": int(X.shape[0] + dropped),
        "d": int(X.shape[1]),
    }
    rep["rows_dropped_non_finite"] = dropped

    if ev_src is not None:
        # pre-split source: the eval file is the test side, untouched and in file order; nothing is shuffled
        if spec.max_rows is not None and spec.max_rows < X.shape[0]:
            rng = np.random.default_rng(spec.seed)
            keep = np.sort(rng.choice(X.shape[0], size=spec.max_rows, replace=False))
            X, E = X[keep], (E[keep] if E is not None else None)
        Xt, names_t, Et, dropped_t = _load_side(spec, ev_src, spec.fmt or infer_format(ev_src))
        if names_t != names:
            raise ConvertError("train and eval sources have different feature columns")
        rep["rows_used"] = int(X.shape[0])
        rep.update(
            n_train=int(X.shape[0]),
            n_test=int(Xt.shape[0]),
            seed=spec.seed,
            features=names,
            eval_source=ev_src.name,
            eval_rows_in=int(Xt.shape[0] + dropped_t),
            eval_rows_dropped_non_finite=dropped_t,
            test_fraction_ignored=True,
        )
        train, test = X.astype(np.float32), Xt.astype(np.float32)
        train_e = E.astype(np.float32) if E is not None else None
        test_e = Et.astype(np.float32) if Et is not None else None
    else:
        rng = np.random.default_rng(spec.seed)
        if spec.max_rows is not None and spec.max_rows < X.shape[0]:
            keep = np.sort(rng.choice(X.shape[0], size=spec.max_rows, replace=False))
            X, E = X[keep], (E[keep] if E is not None else None)
        rep["rows_used"] = int(X.shape[0])

        perm = rng.permutation(X.shape[0])
        n_test = int(round(X.shape[0] * spec.test_fraction))
        if n_test < 1 or n_test >= X.shape[0]:
            raise ConvertError(f"split leaves an empty side: {X.shape[0]} rows, test_fraction {spec.test_fraction}")
        test_idx, train_idx = np.sort(perm[:n_test]), np.sort(perm[n_test:])
        train, test = X[train_idx].astype(np.float32), X[test_idx].astype(np.float32)
        train_e = E[train_idx].astype(np.float32) if E is not None else None
        test_e = E[test_idx].astype(np.float32) if E is not None else None
        rep.update(
            n_train=int(train.shape[0]),
            n_test=int(test.shape[0]),
            seed=spec.seed,
            test_fraction=spec.test_fraction,
            features=names,
        )
    if spec.energy_key is not None:
        rep["energy_key"] = spec.energy_key

    out = Path(spec.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    part = out.with_suffix(out.suffix + ".part")
    with h5py.File(part, "w") as f:
        f.create_dataset("train", data=train)
        f.create_dataset("test", data=test)
        if train_e is not None:
            f.create_dataset("train_energy", data=train_e)
            f.create_dataset("test_energy", data=test_e)
        # path-independent, so the same source and arguments give byte-identical files wherever they run
        portable = {**asdict(spec), "source": Path(spec.source).name}
        portable.pop("out")
        # keys added after the first release are written only when used, so older conversions rebuild byte-identically
        for opt in ("eval_source", "energy_key"):
            if portable.get(opt) is None:
                portable.pop(opt, None)
        if spec.eval_source:
            portable["eval_source"] = Path(spec.eval_source).name
        f.attrs["spec"] = json.dumps(portable, default=list)
        f.attrs["report"] = json.dumps(rep)
    part.replace(out)
    return rep

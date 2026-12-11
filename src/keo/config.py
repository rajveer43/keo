"""Dataset configuration loader (YAML -> validated dataclasses).

Adding a dataset = adding a YAML file under configs/datasets/ (no code change).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from keo.paths import configs_dir


class ConfigError(ValueError):
    pass


@dataclass(frozen=True)
class SourceConfig:
    type: str
    url: str  # empty for type == "local"
    filename: str
    format: str
    train_key: str
    eval_key: str
    sha256: str = ""
    expected_bytes: int | None = None
    train_energy_key: str = (
        ""  # optional per-row label vectors stored next to the features (CaloChallenge incident energy)
    )
    eval_energy_key: str = ""
    data_dir: str = (
        ""  # share another dataset's folder under data/ (preprocessing variants of one file); default: own name
    )
    side_arrays: tuple[
        str, ...
    ] = ()  # per-row extras stored as <train_key>_<name> / <eval_key>_<name>, never features (A66)


@dataclass(frozen=True)
class SplitConfig:
    val_fraction: float = 0.5
    seed: int = 0


@dataclass(frozen=True)
class DatasetConfig:
    name: str
    description: str
    source: SourceConfig
    d: int
    n_train: int
    n_eval: int
    normalize: bool = True
    standardize: bool = False  # per-feature z-score, fitted on train only (tabular / jet features, A37)
    split: SplitConfig = field(default_factory=SplitConfig)
    k_grid: tuple[int, ...] = ()
    n_subset_grid: tuple[int | None, ...] = ()
    min_points_per_cluster: int = 8
    dedup_keep_all_zero: bool = False  # all-zero eval rows are observations, not duplicates (A62)
    transform: str = "none"  # elementwise / rowwise map of the raw features, float64, before standardise (A63)


TRANSFORMS = ("none", "log1p", "fraction")


def _require(d: dict[str, Any], key: str, where: str) -> Any:
    if key not in d:
        raise ConfigError(f"missing required key '{key}' in {where}")
    return d[key]


def parse_dataset_config(raw: dict[str, Any], where: str = "<dict>") -> DatasetConfig:
    src_raw = _require(raw, "source", where)
    src_type = src_raw.get("type")
    if src_type not in {"url", "local"}:
        raise ConfigError(f"{where}: source.type must be 'url' or 'local', got {src_type!r}")
    if src_raw.get("format") != "hdf5":
        raise ConfigError(f"{where}: only source.format == 'hdf5' is supported, got {src_raw.get('format')!r}")
    source = SourceConfig(
        type=src_raw["type"],
        url=_require(src_raw, "url", where) if src_type == "url" else str(src_raw.get("url") or ""),
        filename=_require(src_raw, "filename", where),
        format=src_raw["format"],
        train_key=_require(src_raw, "train_key", where),
        eval_key=_require(src_raw, "eval_key", where),
        sha256=str(src_raw.get("sha256") or ""),
        expected_bytes=src_raw.get("expected_bytes"),
        train_energy_key=str(src_raw.get("train_energy_key") or ""),
        eval_energy_key=str(src_raw.get("eval_energy_key") or ""),
        data_dir=str(src_raw.get("data_dir") or ""),
        side_arrays=tuple(str(x) for x in (src_raw.get("side_arrays") or ())),
    )
    if bool(source.train_energy_key) != bool(source.eval_energy_key):
        raise ConfigError(f"{where}: set both source.train_energy_key and source.eval_energy_key, or neither")
    split_raw = raw.get("split", {}) or {}
    split = SplitConfig(
        val_fraction=float(split_raw.get("val_fraction", 0.5)),
        seed=int(split_raw.get("seed", 0)),
    )
    if not 0.0 < split.val_fraction < 1.0:
        raise ConfigError(f"{where}: split.val_fraction must be in (0,1)")
    normalize = bool(raw.get("normalize", True))
    standardize = bool(raw.get("standardize", False))
    if normalize and standardize:
        raise ConfigError(f"{where}: normalize and standardize are mutually exclusive; set normalize: false")
    transform = str(raw.get("transform", "none"))
    if transform not in TRANSFORMS:
        raise ConfigError(f"{where}: transform must be one of {TRANSFORMS}, got {transform!r}")
    if normalize and transform != "none":
        raise ConfigError(f"{where}: normalize cannot be combined with transform {transform!r}; set normalize: false")
    return DatasetConfig(
        name=_require(raw, "name", where),
        description=str(raw.get("description", "")),
        source=source,
        d=int(_require(raw, "d", where)),
        n_train=int(_require(raw, "n_train", where)),
        n_eval=int(_require(raw, "n_eval", where)),
        normalize=normalize,
        standardize=standardize,
        split=split,
        k_grid=tuple(int(k) for k in raw.get("k_grid", [])),
        n_subset_grid=tuple(None if n is None else int(n) for n in raw.get("n_subset_grid", [])),
        min_points_per_cluster=int(raw.get("min_points_per_cluster", 8)),
        transform=transform,
        dedup_keep_all_zero=bool(raw.get("dedup_keep_all_zero", False)),
    )


def load_dataset_config(name_or_path: str | Path) -> DatasetConfig:
    """Load by registry name (configs/datasets/<name>.yaml) or by explicit YAML path."""
    p = Path(name_or_path)
    if p.suffix not in {".yaml", ".yml"}:
        p = configs_dir() / "datasets" / f"{name_or_path}.yaml"
    if not p.is_file():
        raise ConfigError(f"dataset config not found: {p}")
    with p.open() as f:
        raw = yaml.safe_load(f)
    if not isinstance(raw, dict):
        raise ConfigError(f"{p}: expected a mapping at top level")
    return parse_dataset_config(raw, where=str(p))


def list_dataset_configs() -> list[str]:
    d = configs_dir() / "datasets"
    return sorted(p.stem for p in d.glob("*.yaml")) if d.is_dir() else []

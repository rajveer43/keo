#!/usr/bin/env python3
"""Convert a CSV / Parquet / HDF5-array dataset into KEO's `train` / `test` HDF5 layout.

Example (HIGGS, label in column 0):
    python scripts/convert_physics_dataset.py data/raw/HIGGS.csv.gz --out data/higgs28/higgs28.hdf5 \
        --exclude 0 --test-fraction 0.01 --seed 0

Pre-split source (CaloChallenge Dataset 1: train file and eval file already separate, with the incident energy):
    python scripts/convert_physics_dataset.py dataset_1_photons_1.hdf5 --eval-source dataset_1_photons_2.hdf5 \
        --key showers --energy-key incident_energies --out data/calo1photons368/calo1photons368.hdf5

CSV files without a header get integer column names; pass --no-header for them. The pinned SHA-256 of the output
goes in configs/datasets/<name>.yaml (source.type: local). Standardisation is a config option, not done here.
"""

from __future__ import annotations

import argparse
import json
import sys

from keo.data.convert import ConvertError, ConvertSpec, convert


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("source")
    p.add_argument("--out", required=True, help="output .hdf5 path (conventionally data/<name>/<name>.hdf5)")
    p.add_argument("--format", choices=["csv", "parquet", "hdf5"], dest="fmt", help="default: from the suffix")
    p.add_argument("--key", help="HDF5 dataset name (hdf5 source)")
    p.add_argument("--columns", nargs="+", help="keep only these columns")
    p.add_argument("--exclude", nargs="*", default=[], help="drop these columns (labels, ids, weights)")
    p.add_argument("--list-len", type=int, help="pad/truncate list-valued columns to this length")
    p.add_argument("--pad-value", type=float, default=0.0)
    p.add_argument("--test-fraction", type=float, default=0.1)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--max-rows", type=int, help="seeded random subset taken before the split")
    p.add_argument(
        "--eval-source", help="an already held-out file: becomes `test` as it is (--test-fraction is ignored)"
    )
    p.add_argument(
        "--energy-key", help="HDF5 key of a per-row label (e.g. incident_energies), saved as train_energy/test_energy"
    )
    p.add_argument("--no-header", action="store_true", help="CSV has no header row")
    a = p.parse_args(argv)

    spec = ConvertSpec(
        source=a.source,
        out=a.out,
        fmt=a.fmt,
        key=a.key,
        columns=a.columns,
        exclude=tuple(a.exclude),
        list_len=a.list_len,
        pad_value=a.pad_value,
        test_fraction=a.test_fraction,
        seed=a.seed,
        max_rows=a.max_rows,
        header=not a.no_header,
        eval_source=a.eval_source,
        energy_key=a.energy_key,
    )
    try:
        rep = convert(spec)
    except ConvertError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    rep = {k: v for k, v in rep.items() if k != "features"}
    print(json.dumps(rep, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

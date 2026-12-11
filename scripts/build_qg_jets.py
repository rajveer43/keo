#!/usr/bin/env python3
"""Build the Quark-Gluon jet datasets (issue #8) from the 20 Zenodo 3164691 files without charm and bottom jets.

Fetch the files first (about 2.1 GB), for example:
    for f in QG_jets.npz QG_jets_{1..19}.npz; do
      curl -L -C - -o data/qgjets/raw/$f https://zenodo.org/api/records/3164691/files/$f/content
    done

Then:
    python scripts/build_qg_jets.py                       # all five datasets of docs/ASSUMPTIONS.md A67
    python scripts/build_qg_jets.py --variant qgjets150   # only one

Each md5 is checked against the Zenodo record before anything is built. The SHA-256 printed for every output goes in
configs/datasets/<name>.yaml.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

from keo.data.download import sha256_file
from keo.data.jets import VARIANTS, JetError, build
from keo.paths import data_dir

MD5 = {
    "QG_jets.npz": "f5d052f10a79c6e8b9382637aca0ef52",
    "QG_jets_1.npz": "f6a1081c76a47386bc11abcf0e499552",
    "QG_jets_2.npz": "2628367c57ba598f4473c870d1381041",
    "QG_jets_3.npz": "dd3ad998b0a1bd9acea2ecf029a8a921",
    "QG_jets_4.npz": "a56d6bb98361b55382aa8c06225e05d8",
    "QG_jets_5.npz": "266c688e9e6ff1cd20840692d45eaaf8",
    "QG_jets_6.npz": "95a9f7e555fb7b1073967056b9030b11",
    "QG_jets_7.npz": "4ae72aaabe121bd489532c99a6bdde95",
    "QG_jets_8.npz": "a2b80bd4199468fde4f302d346a8c9d8",
    "QG_jets_9.npz": "1157cbace488c70c9dcfc250f3345b06",
    "QG_jets_10.npz": "4b424b553e1e7f852e47ea9904bc2dcf",
    "QG_jets_11.npz": "ccd29c9d1abb34dd7cfb48cfc57a9695",
    "QG_jets_12.npz": "1ed1f6f19fb8439c9811dced41d5127d",
    "QG_jets_13.npz": "af45818c361e11ca9b3adaba30db06ad",
    "QG_jets_14.npz": "488ced3ea409d7e2b196da67f7d182ec",
    "QG_jets_15.npz": "c5e083019de6cd6a0ef12bcec1ea566b",
    "QG_jets_16.npz": "48605d55edff665f0c7d2f800b5a622e",
    "QG_jets_17.npz": "8fd47760957b5fd9adec9048b50cd1a9",
    "QG_jets_18.npz": "d43d611484b55391e891ba31c605f792",
    "QG_jets_19.npz": "6753508e34014cc69714a01fca20ec38",
}


def md5_file(path: Path) -> str:
    h = hashlib.md5()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 22), b""):
            h.update(block)
    return h.hexdigest()


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--raw", help="folder with the .npz files (default data/qgjets/raw)")
    p.add_argument("--variant", nargs="+", choices=sorted(VARIANTS), default=list(VARIANTS))
    p.add_argument("--test-n", type=int, default=100_000)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args(argv)

    raw = Path(a.raw) if a.raw else data_dir() / "qgjets" / "raw"
    files = [raw / name for name in MD5]  # fixed order: it decides which jets are held out
    for f in files:
        if not f.is_file():
            print(f"error: missing {f}", file=sys.stderr)
            return 1
        if md5_file(f) != MD5[f.name]:
            print(f"error: md5 mismatch for {f}", file=sys.stderr)
            return 1
    print(f"{len(files)} source files verified", flush=True)

    for name in a.variant:
        out = data_dir() / name / f"{name}.hdf5"
        try:
            rep = build(files, out, VARIANTS[name], test_n=a.test_n, seed=a.seed)
        except JetError as e:
            print(f"error: {e}", file=sys.stderr)
            return 1
        print(json.dumps({"dataset": name, "sha256": sha256_file(out), "bytes": out.stat().st_size, **rep}), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

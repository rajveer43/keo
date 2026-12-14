#!/usr/bin/env python3
"""Build the Top Quark Tagging datasets (issue #7) from Zenodo record 2603256.

Fetch the two files first (1.4 GB; the plain download is slow, this script uses parallel range requests):
    python scripts/fetch_top_tagging.py

Then (needs `hdf5plugin`, the source files are blosc compressed):
    python scripts/build_top_jets.py                      # the three datasets of docs/ASSUMPTIONS.md A73
    python scripts/build_top_jets.py --variant topfeat7   # only one

Each md5 is checked against the Zenodo record before anything is built. The SHA-256 printed for every output goes in
configs/datasets/<name>.yaml.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from keo.data.download import sha256_file
from keo.data.jets import JetError
from keo.data.topjets import VARIANTS, build
from keo.paths import data_dir

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fetch_top_tagging import MD5  # noqa: E402
from build_qg_jets import md5_file  # noqa: E402


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--raw", help="folder with train.h5 and test.h5 (default data/toptag/raw)")
    p.add_argument("--variant", nargs="+", choices=sorted(VARIANTS), default=list(VARIANTS))
    a = p.parse_args(argv)

    raw = Path(a.raw) if a.raw else data_dir() / "toptag" / "raw"
    files = {s: raw / f"{s}.h5" for s in ("train", "test")}
    for s, f in files.items():
        if not f.is_file():
            print(f"error: missing {f}", file=sys.stderr)
            return 1
        if md5_file(f) != MD5[s]:
            print(f"error: md5 mismatch for {f}", file=sys.stderr)
            return 1
    print("2 source files verified", flush=True)

    for name in a.variant:
        out = data_dir() / name / f"{name}.hdf5"
        try:
            rep = build(files["train"], files["test"], out, VARIANTS[name])
        except JetError as e:
            print(f"error: {e}", file=sys.stderr)
            return 1
        print(json.dumps({"dataset": name, "sha256": sha256_file(out), "bytes": out.stat().st_size, **rep}), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

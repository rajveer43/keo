#!/usr/bin/env python3
"""Download the Top Quark Tagging Reference Dataset (Zenodo 2603256, issue #7) with parallel range requests.

Zenodo serves one connection at roughly 0.1-0.4 MB/s, so the files are fetched in 8 MiB chunks over several
connections. A part file records finished chunks, so an interrupted run resumes. The md5 of the Zenodo record is
checked at the end; the file only appears under its final name when it matches.

    python scripts/fetch_top_tagging.py                 # train.h5 and test.h5 into data/toptag/raw
    python scripts/fetch_top_tagging.py --files train test val --workers 24
"""

from __future__ import annotations

import argparse
import hashlib
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from keo.paths import data_dir

URL = "https://zenodo.org/api/records/2603256/files/{}.h5/content"
SIZE = {"train": 1038496555, "val": 347378076, "test": 347849376}
MD5 = {
    "train": "45663819f47c13724f67eb0fd80bfa5c",
    "val": "dca4b7248027618f041f9baa86d360fc",
    "test": "13163479dee30a5fe546e4536cc3d04d",
}
CHUNK = 8 << 20


def _fetch(name: str, lo: int, hi: int, part: Path, tries: int = 8) -> int:
    for attempt in range(tries):
        try:
            req = urllib.request.Request(URL.format(name), headers={"Range": f"bytes={lo}-{hi}"})
            with urllib.request.urlopen(req, timeout=60) as r:
                data = r.read()
            if len(data) != hi - lo + 1:
                raise IOError(f"short read {len(data)} of {hi - lo + 1}")
            with open(part, "r+b") as f:
                f.seek(lo)
                f.write(data)
            (part.parent / f"{part.name}.done").open("a").write(f"{lo}\n")
            return len(data)
        except Exception:
            time.sleep(1 + attempt)
    raise IOError(f"chunk {lo} of {name} failed")


def download(name: str, out_dir: Path, workers: int) -> Path:
    final = out_dir / f"{name}.h5"
    size = SIZE[name]
    if final.is_file() and final.stat().st_size == size:
        return final
    part = out_dir / f"{name}.h5.part"
    done_file = out_dir / f"{name}.h5.part.done"
    done = set(int(x) for x in done_file.read_text().split()) if done_file.exists() else set()
    if not part.exists():
        with open(part, "wb") as f:
            f.truncate(size)
    todo = [lo for lo in range(0, size, CHUNK) if lo not in done]
    got = len(done) * CHUNK
    t0 = time.time()
    with ThreadPoolExecutor(workers) as ex:
        futs = [ex.submit(_fetch, name, lo, min(lo + CHUNK, size) - 1, part) for lo in todo]
        for fu in futs:
            got += fu.result()
            print(
                f"{name}: {min(got, size) / 1e6:.0f}/{size / 1e6:.0f} MB, {got / 1e6 / max(time.time() - t0, 1):.1f} MB/s",
                flush=True,
            )
    h = hashlib.md5()
    with open(part, "rb") as f:
        for block in iter(lambda: f.read(1 << 22), b""):
            h.update(block)
    if h.hexdigest() != MD5[name]:
        raise SystemExit(f"error: md5 mismatch for {name}.h5; delete {part} and {done_file} and retry")
    part.replace(final)
    done_file.unlink(missing_ok=True)
    return final


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--files", nargs="+", choices=sorted(SIZE), default=["train", "test"])
    p.add_argument("--workers", type=int, default=16)
    p.add_argument("--out", help="folder (default data/toptag/raw)")
    a = p.parse_args(argv)
    out = Path(a.out) if a.out else data_dir() / "toptag" / "raw"
    out.mkdir(parents=True, exist_ok=True)
    for name in a.files:
        print(download(name, out, a.workers), "ok (md5 verified)", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())

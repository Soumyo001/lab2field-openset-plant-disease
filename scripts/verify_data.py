#!/usr/bin/env python3
"""
Check that the datasets on your disk are byte-for-byte the files every result was computed on.

reports/data/checksums.csv.gz lists every image file found by Step 2 (75,426 files: path, size,
SHA-1). This script hashes the same paths on your disk and reports, per dataset, how many files are
OK / missing / different. Exit code 0 = all identical; 1 = something differs, so the published
numbers may not reproduce exactly (the script tells you which dataset to re-download).

Usage (from the project root):
  python scripts/verify_data.py            # full check: SHA-1 of every file (~3 min, 6 workers)
  python scripts/verify_data.py --quick    # sizes only (seconds); catches missing / truncated files
  python scripts/verify_data.py --make     # maintainers: rebuild the checksum file from
                                           #   results/step2/manifest_raw.csv (Step 2 output)
"""
import argparse
import csv
import gzip
import hashlib
import io
import os
import sys
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

CHECKSUMS = Path("reports/data/checksums.csv.gz")


def make(manifest):
    with open(manifest, newline="") as f:
        rows = [r for r in csv.DictReader(f) if r["sha1"]]
    root = Path.cwd().resolve()                 # Step 2 stores absolute paths; Step 3 onward uses
    for r in rows:                              # project-relative ones (taxonomy.py): do the same here
        r["path"] = os.path.relpath(r["path"], root)
        if r["path"].startswith(".."):
            raise SystemExit(f"{r['path']} is outside the project: run from the project root")
    rows.sort(key=lambda r: r["path"])
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(["dataset", "path", "bytes", "sha1"])
    w.writerows([r["dataset"], r["path"], r["bytes"], r["sha1"]] for r in rows)
    CHECKSUMS.parent.mkdir(parents=True, exist_ok=True)
    with open(CHECKSUMS, "wb") as raw, gzip.GzipFile(fileobj=raw, mode="wb", mtime=0) as gz:
        gz.write(buf.getvalue().encode())   # mtime=0: same input -> byte-identical file (clean git diffs)
    print(f"{len(rows)} files -> {CHECKSUMS} ({CHECKSUMS.stat().st_size / 1e6:.1f} MB)")


def check(job):
    path, size, sha1, quick = job
    p = Path(path)
    if not p.is_file():
        return "missing"
    if p.stat().st_size != int(size):
        return "different"
    if quick:
        return "ok"
    return "ok" if hashlib.sha1(p.read_bytes()).hexdigest() == sha1 else "different"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="compare file sizes only")
    ap.add_argument("--make", action="store_true", help="rebuild the checksum file (maintainers)")
    ap.add_argument("--manifest", default="results/step2/manifest_raw.csv")
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()
    if args.make:
        return make(args.manifest)
    if not CHECKSUMS.is_file():
        raise SystemExit(f"{CHECKSUMS} not found: run from the project root of a full clone")
    with gzip.open(CHECKSUMS, "rt", newline="") as f:
        rows = list(csv.DictReader(f))
    jobs = [(r["path"], r["bytes"], r["sha1"], args.quick) for r in rows]
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        status = list(ex.map(check, jobs, chunksize=256))

    per = defaultdict(Counter)
    bad = []
    for r, s in zip(rows, status):
        per[r["dataset"]][s] += 1
        if s != "ok":
            bad.append((s, r["path"]))
    print(f"{'dataset':14s} {'files':>7s} {'ok':>7s} {'missing':>8s} {'different':>10s}"
          f"   ({'sizes only' if args.quick else 'SHA-1'})")
    for d in sorted(per):
        c = per[d]
        print(f"{d:14s} {sum(c.values()):7d} {c['ok']:7d} {c['missing']:8d} {c['different']:10d}")
    for s, p in bad[:15]:
        print(f"  {s:9s} {p}")
    if len(bad) > 15:
        print(f"  ... {len(bad) - 15} more")
    if bad:
        print("RESULT: DIFFERENT — re-download the dataset(s) listed above (see README, 'Get the data').")
        sys.exit(1)
    print("RESULT: all files identical to the ones used for the published results.")


if __name__ == "__main__":
    main()
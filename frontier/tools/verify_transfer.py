#!/usr/bin/env python
"""Check a transferred tree against checksums_phase1.tsv (made on Perlmutter by build_manifest.py).

    python frontier/tools/verify_transfer.py --checksums $AOED_TRANSFER/checksums_phase1.tsv --root $AOED_DATA_ROOT [--sizes-only]

Every file: present and of the recorded size; files with a sha256 entry (all files below 2 GB): the hash
too, unless --sizes-only.  Exit code 0 = everything matches.  Globus itself verifies checksums during the
transfer (--verify-checksum is its default); this is the independent end-to-end check.
"""
import argparse
import hashlib
import os
import sys


def sha256(p, bs=1 << 24):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(bs), b""):
            h.update(b)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checksums", required=True)
    ap.add_argument("--root", required=True)
    ap.add_argument("--sizes-only", action="store_true")
    a = ap.parse_args()
    bad, n, nb = [], 0, 0
    for line in open(a.checksums):
        if line.startswith("kind\t") or not line.strip():
            continue
        kind, val, size, rel = line.rstrip("\n").split("\t")
        p = os.path.join(a.root, rel)
        n += 1
        try:
            st = os.stat(p)
        except OSError:
            bad.append(("missing", rel))
            continue
        nb += st.st_size
        if st.st_size != int(size):
            bad.append(("size", rel))
        elif kind == "sha256" and not a.sizes_only and sha256(p) != val:
            bad.append(("sha256", rel))
    for why, rel in bad:
        print(f"{why:8s} {rel}")
    print(f"{n} files, {nb / 1e12:.4f} TB present; {len(bad)} problems")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())

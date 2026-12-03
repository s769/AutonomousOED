#!/usr/bin/env python
"""File lists for mixed_obs/param_error.py: the branch files that hold at least one design without a
parameter error yet, split into chunks of at most --max-designs designs and (if given) at most --max-vectors
right-hand sides (one param_error.py run each, since that script writes its output only at the end of its pass
over the adjoint tree; its host memory grows with the right-hand sides, the columns of y: 2 for the standard
runs, n_draws + 1 (+1) for a noise ensemble).

    python frontier/tools/perr_chunks.py --done 'DIR/param_errors*.json' --out-prefix LISTS/param_errors_f123 \\
        [--max-designs 1500] [--max-vectors V] 'RUNS/*/y/*.json' ...

A branch file whose designs alone exceed a limit forms a chunk of its own.
Writes <out-prefix>_<i>.list (one branch .json per line) and prints the list paths; prints nothing if every
design has an error.  Design names are those of param_error.load_configs.
"""
import argparse
import glob
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "mixed_obs"))
import param_error as pe  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("branches", nargs="+")
ap.add_argument("--done", nargs="*", default=[], help="existing param_errors json files (globs)")
ap.add_argument("--out-prefix", required=True)
ap.add_argument("--max-designs", type=int, default=1500)
ap.add_argument("--max-vectors", type=int, default=None, help="right-hand sides per chunk (default: no limit)")
args = ap.parse_args()

done = set()
for f in sorted(set(sum([glob.glob(g) for g in args.done], []))):
    done.update(json.load(open(f))["errors"])
paths = sorted(set(sum([glob.glob(g) for g in args.branches], [])))
paths = [p for p in paths if os.path.exists(p[:-5] + ".npz")]
per_file, skipped = {}, 0
for p in paths:
    try:  # one file at a time: the forced prefix of a group is then listed with every branch of the group
        cf = pe.load_configs([p], names_only=True)
    except Exception as e:  # not a branch file
        print(f"skip {p}: {e!r}", file=sys.stderr)
        skipped += 1
        continue
    if any(c["name"] not in done for c in cf):
        per_file[p] = (len(cf), sum(c["nrhs"] for c in cf))
chunks, cur, n, nv = [], [], 0, 0
for p, (k, v) in per_file.items():
    if cur and (n + k > args.max_designs or (args.max_vectors is not None and nv + v > args.max_vectors)):
        chunks.append(cur)
        cur, n, nv = [], 0, 0
    cur.append(p)
    n += k
    nv += v
if cur:
    chunks.append(cur)
print(f"{len(paths)} branch files, {len(done)} designs with errors, {len(per_file)} files "
      f"({sum(k for k, _ in per_file.values())} designs, {sum(v for _, v in per_file.values())} vectors) to do in "
      f"{len(chunks)} chunks, {skipped} skipped", file=sys.stderr)
os.makedirs(os.path.dirname(args.out_prefix) or ".", exist_ok=True)
for i, c in enumerate(chunks):
    f = f"{args.out_prefix}_{i:03d}.list"
    with open(f, "w") as fh:
        fh.write("\n".join(c) + "\n")
    print(f)

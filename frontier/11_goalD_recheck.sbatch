#!/bin/bash
#SBATCH -J aoed11_goalD
#SBATCH -A geo165
#SBATCH -p batch
#SBATCH -N 10
#SBATCH -t 01:00:00
#SBATCH -o %x-%j.out
# Round 2: goal D (qoi) of the study-4 designs re-evaluated in the 4 pressure-only setups at every k = 1..175,
# with the goal-oriented solve E0 = Lt^-1 (s Bt) in fp64 arithmetic (lagrangian/cross_eval_gpu.py --e0-double;
# select_velocity AOED_SV_E0_F64).  In round 1 (frontier/04_xeval.sbatch) this solve ran in fp32 arithmetic, which
# is the less accurate part of the pressure-only goal-D values; the factor and Bt stay fp32-stored as before.
#   sbatch frontier/11_goalD_recheck.sbatch                 run (restartable; resubmit until no rank logs new values)
#   sbatch -N 10 --export=ALL,XTAGS="eul_nt256 lag_nt256" frontier/11_goalD_recheck.sbatch     some setups only
#   bash frontier/11_goalD_recheck.sbatch collect           (login node, after all passes): merge the part files,
#                                                           write goalD_fp64.csv, check.txt and README.md
# Designs: exactly the designs of the round-1 table $AOED_RESULTS/xeval_a0.0154/xeval_<tag>_qoi.json (same names;
# uniform175 = the ad hoc 175, full size only), found as in 04_xeval.sbatch.
# Output: $AOED_RESULTS/xeval_goalD_fp64/ (new; round-1 directories are only read):
#   xeval_<tag>_qoi.json (cross_eval_gpu format), goalD_fp64.csv (design, setup, k, qoi_fp64), check.txt, README.md
set -uo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}" && source frontier/env.sh
STAGE=${1:-run}
O=$AOED_DATA_ROOT/files/lagr_oed
NN=${SLURM_NNODES:-1}
X=$AOED_RESULTS/xeval_goalD_fp64
R1=$AOED_RESULTS/xeval_a0.0154
mkdir -p "$X/logs" "$AOED_RESULTS/logs"
exec > >(tee -a "$AOED_RESULTS/logs/11_goalD_${STAGE}_${SLURM_JOB_ID:-login}.log") 2>&1
TAGS="eul_nt420 lag_nt420 eul_nt256 lag_nt256"
[ "$STAGE" = run ] && TAGS=${XTAGS:-$TAGS}
# the design files, found as in 04_xeval.sbatch
EXTRA=()
for f in "$O"/designs/*_VP_vnr*.txt; do EXTRA+=(--design "$(basename "$f" .txt)=$f"); done
for f in "$O"/alpha0154/designs/*_VP.txt; do EXTRA+=(--design "a0154_$(basename "$f" .txt)=$f"); done
for f in "$AOED_RESULTS"/disp_goal/designs/*.txt; do
  [ -s "$f" ] && [ "$(grep -vc '^#' "$f")" -ge 175 ] && EXTRA+=(--design "$(basename "$f" .txt)=$f")
done
for f in "$AOED_RESULTS"/fp64_reselect/compare/*_fp64.txt; do
  [ -s "$f" ] && EXTRA+=(--design "f64_$(basename "$f" _fp64.txt)=$f")
done
# ... restricted to the names of the round-1 goal-D table
ONLY=$(python -c "import json,sys; print(' '.join(sorted(json.load(open(sys.argv[1]))['values'])))" \
       "$R1/xeval_eul_nt420_qoi.json") || { echo "cannot read the round-1 table"; exit 1; }
KS=$(seq -s ' ' 1 175)
args=(--designs-dir "$O/designs" --out-dir "$X" --ks $KS --tags $TAGS --objectives qoi --e0-double
      --only $ONLY "${EXTRA[@]}")

if [ "$STAGE" = collect ]; then
  AOED_NO_MPI_PREIMPORT=1 python -u lagrangian/cross_eval_gpu.py "${args[@]}" --merge || exit 1
  python - "$X" "$R1" "$AOED_RESULTS" "$(git -C "$AOED_REPO" rev-parse --short HEAD 2>/dev/null)" <<'EOF'
import csv, json, os, sys
X, R1, RES, rev = sys.argv[1:5]
tags = ["eul_nt420", "lag_nt420", "eul_nt256", "lag_nt256"]
rows, lines, missing = [], [], 0
ref = {}  # fp64 engine (mixed_obs/eval_sets.py), study 2: error_vs_k.csv, column qoi (designs of the own setup)
f = f"{RES}/sweeps_a0.0154/error_vs_k.csv"
if os.path.exists(f):
    for r in csv.DictReader(open(f)):
        if r["source"] == "design" and r["qoi"] and not r["tag"].endswith("_VP"):
            ref[(f"{r['objective']}_{r['tag']}", r["tag"], int(r["k"]))] = float(r["qoi"])
for tag in tags:
    new = json.load(open(f"{X}/xeval_{tag}_qoi.json"))["values"]
    old = json.load(open(f"{R1}/xeval_{tag}_qoi.json"))["values"]
    e_old = e_new = d_r1 = 0.0
    n_ref = 0
    for d in sorted(old):
        for k in sorted(old[d], key=int):
            if k not in new.get(d, {}):
                missing += 1
                continue
            v = new[d][k]
            rows.append((d, tag, int(k), v))
            d_r1 = max(d_r1, abs(old[d][k] - v) / abs(v))
            r = ref.get((d, tag, int(k)))
            if r is not None:
                n_ref += 1
                e_new = max(e_new, abs(v - r) / abs(r))
                e_old = max(e_old, abs(old[d][k] - r) / abs(r))
    lines.append(f"{tag}: {sum(len(x) for x in new.values())} values; max rel. difference to the round-1 table "
                 f"{d_r1:.2e}; against the fp64 engine ({n_ref} values): round 1 {e_old:.2e}, this run {e_new:.2e}")
with open(f"{X}/goalD_fp64.csv.tmp", "w", newline="") as fh:
    w = csv.writer(fh)
    w.writerow(["design", "setup", "k", "qoi_fp64"])
    w.writerows((d, t, k, repr(v)) for d, t, k, v in rows)
os.replace(f"{X}/goalD_fp64.csv.tmp", f"{X}/goalD_fp64.csv")
lines.append(f"missing (design, setup, k) of the round-1 table: {missing}")
open(f"{X}/check.txt", "w").write("\n".join(lines) + "\n")
print("\n".join(lines))
readme = f"""# Goal D of the study-4 designs in the pressure-only setups, fp64 E0 solve (round 2)

What was run: `frontier/11_goalD_recheck.sbatch` (repository revision {rev or 'unknown'}), i.e.
`lagrangian/cross_eval_gpu.py --objectives qoi --e0-double --ks 1..175 --tags {' '.join(tags)}` on the designs of the
round-1 table `xeval_a0.0154/xeval_<tag>_qoi.json` (same design and setup names; `uniform175` = the ad hoc 175, full
size only).  Pressure-only setups do not depend on the velocity noise weight alpha.

Difference to round 1 (`frontier/04_xeval.sbatch`): the per-step solve E0 = Lt^-1 (s Bt) of the goal objectives is
done in fp64 arithmetic on the fp32-stored factor Lt and Bt (select_velocity.py, `e0_double` / AOED_SV_E0_F64)
instead of fp32 arithmetic; Gamma_q,post and its log-determinant come from the fp64 E0.  Storage and everything else
are unchanged.  The fp32 solve on ROCm accumulates the long left-looking panel products in fp32 and biased goal D
upward in the pressure-only setups.

Files: `goalD_fp64.csv` (design, setup, k, qoi_fp64; join on design, setup, k with the round-1 tables),
`xeval_<tag>_qoi.json` (cross_eval_gpu format), `check.txt` (comparison with round 1 and with the fp64 engine
values of `sweeps_a0.0154/error_vs_k.csv`, column qoi, for the designs that are in it):

""" + "\n".join("    " + l for l in lines) + "\n"
open(f"{X}/README.md", "w").write(readme)
sys.exit(1 if missing else 0)
EOF
  rc=$?
  [ $rc = 0 ] && aoed_done goalD_recheck
  exit $rc
fi
# fold the part files of the previous pass first: a --shard designs pass rewrites part<rank>.json from scratch
AOED_NO_MPI_PREIMPORT=1 python -u lagrangian/cross_eval_gpu.py "${args[@]}" --merge >> "$X/logs/merge.log" 2>&1
aoed_log "goal D recheck (--e0-double), $NN nodes, tags $TAGS"
aoed_srun "$NN" $AOED_PY lagrangian/cross_eval_gpu.py "${args[@]}" --shard designs >> "$X/logs/xeval_${SLURM_JOB_ID}.log" 2>&1
aoed_log "exit $? (resubmit until no rank logs new values; then: bash frontier/11_goalD_recheck.sbatch collect)"

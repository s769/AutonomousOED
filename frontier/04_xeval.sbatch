#!/bin/bash
#SBATCH -J aoed04_xeval
#SBATCH -A geo165
#SBATCH -p batch
#SBATCH -N 8
#SBATCH -t 02:00:00
#SBATCH -o %x-%j.out
# Study 4: cross-evaluation at EVERY k = 1..175 of every design under every setup and every objective
# (D, goal D, goal A, standard A, final-displacement A, displacement-history A), at alpha = 0.0154 and 1
# (frontier/README.md, study 4).  lagrangian/cross_eval_gpu.py, one design per GCD (--shard designs).
#   sbatch frontier/04_xeval.sbatch                                  ALPHA=0.0154: all 8 setups (the pressure-only
#                                                                    setups do not depend on alpha: done once here)
#   sbatch --export=ALL,ALPHA=1 frontier/04_xeval.sbatch             the 4 velocity setups at alpha = 1
#   sbatch -N 10 --export=ALL,XTAGS=lag_nt420_VP frontier/04_xeval.sbatch   one setup only (one job per setup)
#   bash frontier/04_xeval.sbatch merge                              (login node, after all passes): fold the
#                                                                    per-rank part files (--merge)
# Designs: lagr_oed/designs/<obj>_<tag>.txt (the 48 greedy designs, adisp/ahist ones), uniform175 (ad hoc 175,
# full size only), the adisp/ahist _VP_vnr0.0154 designs, and the alpha = 0.0154 re-selections
# (alpha0154/designs, prefixed a0154_).  Restartable: values are written after every k and skipped on restart.
# Output: $AOED_RESULTS/xeval_a<alpha>/xeval_<tag>_<objective>.json (format of lagr_oed/xeval).
set -uo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}" && source frontier/env.sh
STAGE=${1:-run}
ALPHA=${ALPHA:-0.0154}
O=$AOED_DATA_ROOT/files/lagr_oed
NN=${SLURM_NNODES:-1}
X=$AOED_RESULTS/xeval_a$ALPHA
mkdir -p "$X/logs" "$AOED_RESULTS/logs"
exec > >(tee -a "$AOED_RESULTS/logs/04_xeval_a${ALPHA}_${STAGE}_${SLURM_JOB_ID:-login}.log") 2>&1
TAGS="eul_nt420_VP lag_nt420_VP eul_nt256_VP lag_nt256_VP"
[ "$ALPHA" = 0.0154 ] && TAGS="eul_nt420 lag_nt420 eul_nt256 lag_nt256 $TAGS"
# XTAGS restricts a pass to some setups, so that the setups can run as separate jobs side by side (the output and
# part files are per setup; never run two jobs on the same setup and alpha at once).  The merge stage takes all.
[ "$STAGE" != merge ] && TAGS=${XTAGS:-$TAGS}
OBJS="doptimal qoi aqoi aoptimal adisp ahist"
EXTRA=()
for f in "$O"/designs/*_VP_vnr*.txt; do EXTRA+=(--design "$(basename "$f" .txt)=$f"); done
for f in "$O"/alpha0154/designs/*_VP.txt; do EXTRA+=(--design "a0154_$(basename "$f" .txt)=$f"); done
# designs selected on Frontier: the finished study 6 selections and the fp64 re-selections of study 1 (f64_ prefix)
for f in "$AOED_RESULTS"/disp_goal/designs/*.txt; do
  [ -s "$f" ] && [ "$(grep -vc '^#' "$f")" -ge 175 ] && EXTRA+=(--design "$(basename "$f" .txt)=$f")
done
for f in "$AOED_RESULTS"/fp64_reselect/compare/*_fp64.txt; do
  [ -s "$f" ] && EXTRA+=(--design "f64_$(basename "$f" _fp64.txt)=$f")
done
KS=$(seq -s ' ' 1 175)
args=(--designs-dir "$O/designs" --out-dir "$X" --ks $KS --tags $TAGS --objectives $OBJS --vel-noise-ratio "$ALPHA"
      "${EXTRA[@]}")
if [ "$STAGE" = merge ]; then
  AOED_NO_MPI_PREIMPORT=1 python -u lagrangian/cross_eval_gpu.py "${args[@]}" --merge
  exit $?
fi
# fold the part files of the previous pass first: a --shard designs pass rewrites part<rank>.json from scratch
AOED_NO_MPI_PREIMPORT=1 python -u lagrangian/cross_eval_gpu.py "${args[@]}" --merge >> "$X/logs/merge.log" 2>&1
aoed_log "cross_eval_gpu alpha=$ALPHA, $NN nodes, tags $TAGS"
aoed_srun "$NN" $AOED_PY lagrangian/cross_eval_gpu.py "${args[@]}" --shard designs >> "$X/logs/xeval_${SLURM_JOB_ID}.log" 2>&1
aoed_log "exit $? (resubmit until no rank logs new values; then: bash frontier/04_xeval.sbatch merge)"

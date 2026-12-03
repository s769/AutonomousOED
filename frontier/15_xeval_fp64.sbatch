#!/bin/bash
#SBATCH -J aoed15_xeval64
#SBATCH -A geo165
#SBATCH -p batch
#SBATCH -N 8
#SBATCH -t 02:00:00
#SBATCH -o %x-%j.out
# Round 2 of study 4: cross-evaluation at EVERY k = 1..175 of the NEW fp64 designs of the manifest under every
# setup and every objective, with the options of round 1 (frontier/04_xeval.sbatch): lagrangian/cross_eval_gpu.py
# --ks 1..175 --shard designs, objectives D, goal D, goal A, standard A, adisp, ahist; the 8 setups at
# alpha = 0.0154 and the 4 velocity setups at alpha = 1.  A manifest design is skipped when round 1 already
# cross-evaluated it (same name, same sensor order, every k in xeval_a<alpha>/); everything else is evaluated here.
#   sbatch frontier/15_xeval_fp64.sbatch                              ALPHA=0.0154 (all 8 setups)
#   sbatch --export=ALL,ALPHA=1 frontier/15_xeval_fp64.sbatch         the 4 velocity setups at alpha = 1
#   sbatch --export=ALL,XTAGS=lag_nt420_VP frontier/15_xeval_fp64.sbatch   one setup only (one job per setup; never
#                                                                     two jobs on the same setup and alpha at once)
#   bash frontier/15_xeval_fp64.sbatch merge                          (login node, after all passes; ALPHA as above):
#                                                                     fold the part files, write README.md
# XOBJS / XONLY (names) restrict a pass (tests).  Restartable: values are written after every k and skipped.
# Manifest: AOED_FP64_MANIFEST (default $AOED_RESULTS/fp64_reselect2/manifest.json); a grown manifest adds only the
# new designs.  Output: $OUT2/xeval2_a<alpha>/xeval_<tag>_<objective>.json (format of round 1) and designs/ (the
# design files as evaluated), OUT2=$AOED_RESULTS (tests: a scratch folder).
set -uo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}" && source frontier/env.sh
STAGE=${1:-${STAGE:-run}}
ALPHA=${ALPHA:-0.0154}
NN=${SLURM_NNODES:-1}
MAN=${AOED_FP64_MANIFEST:-$AOED_RESULTS/fp64_reselect2/manifest.json}
OUT2=${OUT2:-$AOED_RESULTS}
X=$OUT2/xeval2_a$ALPHA
X1=$AOED_RESULTS/xeval_a$ALPHA
mkdir -p "$X/logs" "$AOED_RESULTS/logs"
exec > >(tee -a "$AOED_RESULTS/logs/15_xeval_fp64_a${ALPHA}_${STAGE}_${SLURM_JOB_ID:-login}.log") 2>&1
NOMPI="env AOED_NO_MPI_PREIMPORT=1 python -u"

# ======== EXTRA ENVIRONMENT / OPTIONS FOR cross_eval_gpu.py ==================================================
# Place for the precision switches of lagrangian/cross_eval_gpu.py (agent E's investigation of goal D in the
# pressure-only setups).  Environment variables: export them here, e.g.
#   export AOED_SOMETHING=1
# Command-line options: XEVAL_EXTRA_ARGS.  Default --e0-double (goal-objective solve in fp64 arithmetic on the fp32
# storage, agent E's fix for goal D in the pressure-only setups); XEVAL_EXTRA_ARGS=" " runs as round 1 did.
# Whatever is set is recorded in $X/run_env_<job>.txt.  Round 1 (xeval_a<alpha>/) ran WITHOUT --e0-double.
XEVAL_EXTRA_ARGS=${XEVAL_EXTRA_ARGS:---e0-double}
# ==============================================================================================================

TAGS="eul_nt420_VP lag_nt420_VP eul_nt256_VP lag_nt256_VP"
[ "$ALPHA" = 0.0154 ] && TAGS="eul_nt420 lag_nt420 eul_nt256 lag_nt256 $TAGS"
[ "$STAGE" != merge ] && TAGS=${XTAGS:-$TAGS}
OBJS=${XOBJS:-"doptimal qoi aqoi aoptimal adisp ahist"}
[ -s "$MAN" ] || { aoed_log "no manifest $MAN"; exit 1; }
# new designs (copied to $X/designs, frozen there; a changed manifest file for a started design is refused)
plan=$($NOMPI frontier/tools/fp64_round2.py xeval-plan --manifest "$MAN" --alpha "$ALPHA" --xeval1 "$X1" \
       --out-dir "$X" ${XONLY:+--only $XONLY}) || { aoed_log "xeval-plan failed"; exit 1; }
EXTRA=(); ONLY=()
for d in $plan; do EXTRA+=(--design "$d"); ONLY+=("${d%%=*}"); done
KS=$(seq -s ' ' 1 175)
args=(--designs-dir "$X/designs" --out-dir "$X" --ks $KS --tags $TAGS --objectives $OBJS --vel-noise-ratio "$ALPHA"
      "${EXTRA[@]}" $XEVAL_EXTRA_ARGS)
if [ "$STAGE" = merge ]; then
  [ ${#ONLY[@]} -gt 0 ] && $NOMPI lagrangian/cross_eval_gpu.py "${args[@]}" --only "${ONLY[@]}" --merge
  $NOMPI frontier/tools/fp64_round2.py readme-xeval --manifest "$MAN" --alpha "$ALPHA" --xeval1 "$X1" --dir "$X"
  exit $?
fi
if [ ${#ONLY[@]} -eq 0 ]; then aoed_log "alpha=$ALPHA: no new designs"; exit 0; fi
{ echo "job ${SLURM_JOB_ID:-login} $(date -Is) nodes $NN"; echo "XEVAL_EXTRA_ARGS=$XEVAL_EXTRA_ARGS";
  env | grep -E '^(AOED_|PYTORCH_|HIP_|ROCBLAS_|HIPBLAS|TORCH_|CUBLAS_)' | sort; } > "$X/run_env_${SLURM_JOB_ID:-login}.txt"
# fold the part files of the previous pass first: a --shard designs pass rewrites part<rank>.json from scratch
$NOMPI lagrangian/cross_eval_gpu.py "${args[@]}" --only "${ONLY[@]}" --merge >> "$X/logs/merge.log" 2>&1
aoed_log "cross_eval_gpu alpha=$ALPHA, $NN nodes, tags $TAGS, objectives $OBJS, designs ${ONLY[*]}"
aoed_srun "$NN" $AOED_PY lagrangian/cross_eval_gpu.py "${args[@]}" --only "${ONLY[@]}" --shard designs \
  >> "$X/logs/xeval_${SLURM_JOB_ID}.log" 2>&1
aoed_log "exit $? (resubmit until no rank logs new values; then: bash frontier/15_xeval_fp64.sbatch merge)"

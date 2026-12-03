#!/bin/bash
#SBATCH -J aoed13_mixed64
#SBATCH -A geo165
#SBATCH -p batch
#SBATCH -N 8
#SBATCH -t 02:00:00
#SBATCH -o %x-%j.out
# Round 2 of study 3: the mixed pressure / velocity groups on the fp64 re-selections of the stored greedy bases
# (ADDED to round 1, which stays in mixed_obs_a<alpha>/ untouched).  For every manifest entry with "differs" true
# whose stored design is a round-1 base, the groups A_<name> / B_<name> (name = f64_<stored name>) with the branch
# set of the stored counterpart (mixed_obs/make_specs.py --fp64-manifest --fp64-only).
#   bash   frontier/13_mixed_fp64.sbatch prep      (login node): specs per alpha and setup; refuses when a finished
#                                                  branch was run on another base order (manifest changed)
#   sbatch frontier/13_mixed_fp64.sbatch           STAGE=bases: every new group (repeat until the log says done)
#   sbatch --export=ALL,ALPHAS=1,SETUPS=eul_nt420,GSEL=A frontier/13_mixed_fp64.sbatch   one alpha, setup and the
#                                                  A_* (GSEL=A) or B_* (GSEL=B) groups only: separate jobs side by side
#   sbatch --export=ALL,...,BRSEL=gV_qoi:first ... only these branches (run_study.py --branches); BRSEL lists of jobs
#                                                  running at the same time on the same groups MUST be disjoint
#   sbatch -N 16 --export=ALL,STAGE=perr frontier/13_mixed_fp64.sbatch   time-integrated parameter errors of the new
#                                                  branches (mixed_obs/param_error.py through frontier/tools/perr_chunks.py,
#                                                  as frontier/07_param_error.sbatch does for round 1)
#   bash   frontier/13_mixed_fp64.sbatch collect   (login node): round-1 rows + new rows with a precision column,
#                                                  summary.md, README.md
# Switches of prep (default off, so the fp64 part can run first; prep again with them later only adds groups):
#   DISP=1   the stored displacement designs adisp_<tag>, ahist_<tag> (pressure only) and the paired ones selected at
#            this alpha (adisp/ahist_<tag>_VP from results/disp_goal at alpha 1, _VP_vnr0.0154 at 0.0154) as A/B bases,
#            same branch set, plus their fp64 re-selections from the manifest (make_specs.py --disp-bases)
#   VONLY=1  group V_full600, velocity channels only (no pressure), Eulerian setups only (make_specs.py
#            --velocity-only); run it with GSEL=V
# GSEL=A | B | V, or GREGEX=<python regex on group names>, restricts the bases stage.
# Manifest: AOED_FP64_MANIFEST (default $AOED_RESULTS/fp64_reselect2/manifest.json).  After the manifest grows, prep
# and bases again compute only the new groups (run_study.py skips finished branches).
# Output: $OUT2/mixed_obs2_a<alpha>/{specs,runs,logs,param_errors_f*.json,mixed_obs_results.csv,summary.md,README.md}
# with OUT2=$AOED_RESULTS (tests: OUT2=$AOED_RESULTS/scratch/<letter>).  Round-1 inputs are only read.
set -uo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}" && source frontier/env.sh
STAGE=${1:-${STAGE:-bases}}
export AOED_CHOL_LOOP=${AOED_CHOL_LOOP:-1}   # batched fp64 Cholesky crash on ROCm (frontier/03_mixed.sbatch)
NN=${SLURM_NNODES:-1}
ALPHAS=${ALPHAS:-"0.0154 1"}
SETUPS=${SETUPS:-"eul_nt420 lag_nt420 eul_nt256 lag_nt256"}
MAN=${AOED_FP64_MANIFEST:-$AOED_RESULTS/fp64_reselect2/manifest.json}
OUT2=${OUT2:-$AOED_RESULTS}
MAXD=${MAXD:-1500}
O=$AOED_DATA_ROOT/files/lagr_oed
mkdir -p "$AOED_RESULTS/logs"
exec > >(tee -a "$AOED_RESULTS/logs/13_mixed_fp64_${STAGE}_${SLURM_JOB_ID:-login}.log") 2>&1
NOMPI="env AOED_NO_MPI_PREIMPORT=1 python -u"

if [ "$STAGE" = prep ]; then
  [ -s "$MAN" ] || { aoed_log "no manifest $MAN"; exit 1; }
  for a in $ALPHAS; do
    M2=$OUT2/mixed_obs2_a$a; mkdir -p "$M2/specs" "$M2/runs" "$M2/logs"
    cp -p "$MAN" "$M2/manifest_used.json.tmp" && mv "$M2/manifest_used.json.tmp" "$M2/manifest_used.json"
    for t in $SETUPS; do
      # the round-1 options (frontier/03_mixed.sbatch prep): same base objectives and branch rules
      ext=()
      [ "${DISP:-0}" = 1 ] && ext+=(--disp-bases $a --disp-dirs "$O/designs,$AOED_RESULTS/disp_goal/designs")
      [ "${VONLY:-0}" = 1 ] && [ "${t#eul_}" != "$t" ] && ext+=(--velocity-only)
      $NOMPI mixed_obs/make_specs.py $t --out "$M2/specs/study_$t.json" --with-a600 --b600-budget 600 \
        --n-random-600 3 --suffix-600 _n600 --base-objs doptimal,aqoi,qoi,aoptimal --goal-d-all \
        --fp64-manifest "$MAN" --fp64-only "${ext[@]}" || exit 1
      $NOMPI frontier/tools/fp64_round2.py check-mixed --spec "$M2/specs/study_$t.json" --runs "$M2/runs/$t" || exit 1
    done
  done
  aoed_log "STAGE prep complete"; exit 0
fi

rs() {  # rs ALPHA SETUP NODES GROUPS
  local a=$1 t=$2 nn=$3 groups=$4 M2=$OUT2/mixed_obs2_a$1
  mkdir -p "$M2/logs"
  aoed_log "run_study alpha=$a $t on $nn nodes, groups $groups${BRSEL:+, branches $BRSEL}"
  aoed_srun "$nn" $AOED_PY mixed_obs/run_study.py --setup $t --spec "$M2/specs/study_$t.json" --out "$M2/runs/$t" \
    --vel-noise-ratio $a ${groups:+--groups $groups} ${BRSEL:+--branches ${BRSEL//:/,}} \
    >> "$M2/logs/study_${t}_${SLURM_JOB_ID}.log" 2>&1
  aoed_log "  exit $?"
}

if [ "$STAGE" = bases ]; then
  case ${GSEL:-all} in A) gsel='^A_';; B) gsel='^B_';; V) gsel='^V_';; *) gsel='.';; esac
  gsel=${GREGEX:-$gsel}   # e.g. GREGEX='^A_(f64_)?(adisp|ahist)_' for the displacement bases only
  for a in $ALPHAS; do
    for t in $SETUPS; do
      sp=$OUT2/mixed_obs2_a$a/specs/study_$t.json
      [ -e "$sp" ] || { aoed_log "no spec $sp: run prep first"; continue; }
      g=$(python -c "import json,re,sys; print(','.join(x['name'] for x in json.load(open(sys.argv[1]))['groups'] if re.search(sys.argv[2], x['name'])))" \
          "$sp" "$gsel")
      if [ -n "$g" ]; then rs $a $t "$NN" "$g"; else aoed_log "alpha=$a $t: no fp64 groups"; fi
    done
  done
fi

if [ "$STAGE" = perr ]; then
  aoed_is_done param_error_check || { echo "run frontier/00b_param_error_check.sbatch first"; exit 1; }
  for a in $ALPHAS; do
    D=$OUT2/mixed_obs2_a$a; L=$D/logs/perr; mkdir -p "$L"
    lists=$($NOMPI frontier/tools/perr_chunks.py --done "$D/param_errors*.json" --max-designs "$MAXD" \
            --out-prefix "$L/param_errors_f${SLURM_JOB_ID:-x}" "$D/runs/*/*.json") || { aoed_log "chunk lists failed ($a)"; continue; }
    for l in $lists; do
      out=$D/$(basename "${l%.list}").json
      aoed_log "param_error mixed2 alpha=$a: $(wc -l < "$l") branch files -> $out"
      aoed_srun "$NN" $AOED_PY mixed_obs/param_error.py --threads ${PE_THREADS:-7} --out "$out" $(cat "$l") \
        > "${l%.list}.log" 2>&1
      aoed_log "  exit $? $(tail -1 "${l%.list}.log")"
    done
  done
fi

if [ "$STAGE" = collect ]; then
  for a in $ALPHAS; do
    M1=$AOED_RESULTS/mixed_obs_a$a; M2=$OUT2/mixed_obs2_a$a
    [ -d "$M2/runs" ] || continue
    errs1=$(ls "$M1"/param_errors*.json 2>/dev/null); errs2=$(ls "$M2"/param_errors*.json 2>/dev/null)
    $NOMPI mixed_obs/collect.py --runs "$M1/runs" "$M2/runs" --errors $errs1 $errs2 --manifest "$MAN" --out "$M2" && \
      $NOMPI mixed_obs/summarize.py "$M2/mixed_obs_results.csv" --out "$M2/summary.md" && \
      $NOMPI frontier/tools/fp64_round2.py readme-mixed --manifest "$MAN" --alpha $a --dir "$M2"
  done
fi
aoed_log "STAGE $STAGE finished"

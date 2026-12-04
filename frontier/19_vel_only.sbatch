#!/bin/bash
#SBATCH -J aoed19_velonly
#SBATCH -A geo165
#SBATCH -p batch
#SBATCH -N 2
#SBATCH -t 02:00:00
#SBATCH -o %x-%j.out
# Velocity-only designs (no pressure channel): mixed_obs/run_study.py with the group V_full600 of
# mixed_obs/make_specs.py --velocity-only (candidates = the 600 velocity channels, nothing forced; greedy doptimal,
# aqoi, qoi to 175 channels; geographic and 3 random orders), Eulerian setups, 256 s and 420 s, alpha 1 and 0.0154.
# Without pressure, K = (I + s Gamma_red) (x) I_nt does not depend on the pressure type (checked: validate stage).
#   bash   frontier/19_vel_only.sbatch prep        (login node): specs (production and validation)
#   sbatch frontier/19_vel_only.sbatch             STAGE=validate: (1) forced velocity at the ad hoc 175 sites and at
#                                                  all 600 (eul_nt256), compared with round-1 B_adhoc175 / B0;
#                                                  (2) the Lagrangian setup for one branch (lag_nt256 gV_doptimal);
#                                                  parameter errors of the validation runs
#   bash   frontier/19_vel_only.sbatch check       (login node): validation numbers -> vel_only_a<alpha>/validation/
#   sbatch --export=ALL,STAGE=run[,ALPHAS=1][,SETUPS=eul_nt420][,BRSEL=gV_qoi:geo] frontier/19_vel_only.sbatch
#                                                  production branches (restartable; BRSEL lists of jobs running at
#                                                  the same time on one setup must be disjoint)
#   sbatch --export=ALL,STAGE=perr frontier/19_vel_only.sbatch   time-integrated parameter errors (param_error.py)
#   bash   frontier/19_vel_only.sbatch collect     (login node): design files, per-k table, curves, README.md
# Output: $OUT2/vel_only_a<alpha>/{specs,runs,logs,validation,param_errors_f*.json,designs,vel_only_results.csv,
#         mixed_format/,README.md}, OUT2=$AOED_RESULTS.
set -uo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}" && source frontier/env.sh
STAGE=${1:-${STAGE:-validate}}
export AOED_CHOL_LOOP=${AOED_CHOL_LOOP:-1}   # batched fp64 Cholesky crash on ROCm (frontier/03_mixed.sbatch)
NN=${SLURM_NNODES:-1}
ALPHAS=${ALPHAS:-"1 0.0154"}
SETUPS=${SETUPS:-"eul_nt256 eul_nt420"}
OUT2=${OUT2:-$AOED_RESULTS}
mkdir -p "$AOED_RESULTS/logs"
exec > >(tee -a "$AOED_RESULTS/logs/19_vel_only_${STAGE}_${SLURM_JOB_ID:-login}.log") 2>&1
NOMPI="env AOED_NO_MPI_PREIMPORT=1 python -u"

if [ "$STAGE" = prep ]; then
  for a in $ALPHAS; do
    D=$OUT2/vel_only_a$a; mkdir -p "$D/specs" "$D/runs" "$D/logs" "$D/validation/specs" "$D/validation/runs"
    for t in eul_nt256 eul_nt420 lag_nt256; do
      sd=$D/specs; [ $t = lag_nt256 ] && sd=$D/validation/specs   # Lagrangian: validation only
      $NOMPI mixed_obs/make_specs.py $t --velocity-only --groups V_full600 --out "$sd/study_$t.json" || exit 1
    done
    $NOMPI frontier/tools/vel_only.py check-spec --out "$D/validation/specs/check_eul_nt256.json" --setup eul_nt256 || exit 1
  done
  aoed_log "STAGE prep complete"; exit 0
fi

rs() {  # rs SPEC OUTDIR SETUP ALPHA LOG [BRANCHES]
  aoed_log "run_study alpha=$4 $3 on $NN nodes: $1 ${6:+branches $6}"
  aoed_srun "$NN" $AOED_PY mixed_obs/run_study.py --setup $3 --spec "$1" --out "$2/$3" --vel-noise-ratio $4 \
    ${6:+--branches $6} >> "$5" 2>&1
  aoed_log "  exit $?"
}

perr() {  # perr DIR GLOB...
  local D=$1; shift
  local L=$D/logs/perr; mkdir -p "$L"
  lists=$($NOMPI frontier/tools/perr_chunks.py --done "$D/param_errors*.json" --max-designs 1500 \
          --out-prefix "$L/param_errors_f${SLURM_JOB_ID:-x}" "$@") || { aoed_log "chunk lists failed ($D)"; return; }
  for l in $lists; do
    out=$D/$(basename "${l%.list}").json
    aoed_log "param_error: $(wc -l < "$l") branch files -> $out"
    aoed_srun "$NN" $AOED_PY mixed_obs/param_error.py --threads ${PE_THREADS:-7} --out "$out" $(cat "$l") \
      > "${l%.list}.log" 2>&1
    aoed_log "  exit $? $(tail -1 "${l%.list}.log")"
  done
}

if [ "$STAGE" = validate ]; then
  for a in $ALPHAS; do
    V=$OUT2/vel_only_a$a/validation; mkdir -p "$V/logs"
    rs "$V/specs/check_eul_nt256.json" "$V/runs" eul_nt256 $a "$V/logs/check_${SLURM_JOB_ID}.log"
    rs "$V/specs/study_lag_nt256.json" "$V/runs" lag_nt256 $a "$V/logs/lag_${SLURM_JOB_ID}.log" gV_doptimal
  done
  aoed_is_done param_error_check && for a in $ALPHAS; do
    V=$OUT2/vel_only_a$a/validation; perr "$V" "$V/runs/eul_nt256/*.json"
  done
fi

if [ "$STAGE" = run ]; then
  for a in $ALPHAS; do
    D=$OUT2/vel_only_a$a
    for t in $SETUPS; do rs "$D/specs/study_$t.json" "$D/runs" $t $a "$D/logs/study_${t}_${SLURM_JOB_ID}.log" "${BRSEL:+${BRSEL//:/,}}"; done
  done
fi

if [ "$STAGE" = perr ]; then
  aoed_is_done param_error_check || { echo "run frontier/00b_param_error_check.sbatch first"; exit 1; }
  for a in $ALPHAS; do D=$OUT2/vel_only_a$a; perr "$D" "$D/runs/*/*.json"; done
fi

if [ "$STAGE" = check ]; then
  for a in $ALPHAS; do
    $NOMPI frontier/tools/vel_only.py check --dir "$OUT2/vel_only_a$a" --alpha $a --round1 "$AOED_RESULTS/mixed_obs_a$a"
  done
fi

if [ "$STAGE" = collect ]; then
  for a in $ALPHAS; do
    D=$OUT2/vel_only_a$a
    $NOMPI mixed_obs/collect.py --runs "$D/runs" --errors $(ls "$D"/param_errors*.json 2>/dev/null) --out "$D/mixed_format" && \
      $NOMPI frontier/tools/vel_only.py collect --dir "$D" --alpha $a
  done
fi
aoed_log "STAGE $STAGE finished"

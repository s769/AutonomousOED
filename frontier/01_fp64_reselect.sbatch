#!/bin/bash
#SBATCH -J aoed01_fp64
#SBATCH -A geo165
#SBATCH -p batch
#SBATCH -N 2
#SBATCH -t 02:00:00
#SBATCH -o %x-%j.out
# Study 1: double-precision greedy re-selection (frontier/README.md, study 1).  Submit from the repo root:
#   sbatch frontier/01_fp64_reselect.sbatch                                  STAGE=greedy (default): fp64 block greedy
#                                                                            of 8 pressure-only designs, then compare
#   sbatch --export=ALL,STAGE=vp frontier/01_fp64_reselect.sbatch            fp64 select_velocity spot checks of
#                                                                            velocity designs (256 s, both alpha)
#   sbatch -N 8 --export=ALL,STAGE=sv420 frontier/01_fp64_reselect.sbatch   OPTIONAL: select_velocity --precision
#                                                                            double, goal D, Eulerian 420 s (needs
#                                                                            ~67 GB per GCD by the oed_run.py memory
#                                                                            model: expected to run out of memory)
# Restartable: finished branches / complete design files are skipped; resubmit until "STAGE ... complete".
# Output: $AOED_RESULTS/fp64_reselect/{specs,runs/<setup>,vp,compare}.
set -uo pipefail
cd "$SLURM_SUBMIT_DIR" && source frontier/env.sh
aoed_is_done validate || { echo "run frontier/00_validate.sbatch first (no $AOED_RESULTS/.done/validate)"; exit 1; }
STAGE=${STAGE:-greedy}
R=$AOED_RESULTS/fp64_reselect
F=$AOED_DATA_ROOT/files
O=$F/lagr_oed
NN=$SLURM_NNODES
mkdir -p "$R/logs" "$R/vp" "$R/compare" "$AOED_RESULTS/logs"
exec > >(tee -a "$AOED_RESULTS/logs/01_fp64_${STAGE}_${SLURM_JOB_ID}.log") 2>&1

if [ "$STAGE" = greedy ]; then
  AOED_NO_MPI_PREIMPORT=1 python -u frontier/tools/fp64_reselect.py spec --out "$R/specs"
  for s in eul_nt256 lag_nt256 eul_nt420 lag_nt420; do
    aoed_log "fp64 block greedy $s on $NN nodes"
    aoed_srun "$NN" $AOED_PY mixed_obs/run_study.py --setup $s --spec "$R/specs/fp64_$s.json" --out "$R/runs/$s" \
      >> "$R/logs/greedy_$s.log" 2>&1
    aoed_log "  exit $? ($(ls "$R/runs/$s"/*.json 2>/dev/null | wc -l) branches done)"
  done
  AOED_NO_MPI_PREIMPORT=1 python -u frontier/tools/fp64_reselect.py compare --runs "$R/runs" --out "$R/compare" \
    --vp "$R/vp" > "$R/compare/summary.txt" 2>&1 || true
  n=$(ls "$R"/runs/*/F64_*__g_*.json 2>/dev/null | wc -l)
  [ "$n" -ge 8 ] && aoed_done fp64_greedy && aoed_log "STAGE greedy complete" || aoed_log "STAGE greedy: $n/8 designs, resubmit"
fi

# select_velocity (2-D operators): paired velocity designs in fp64.  NOTE: K_<eul|lag>_nt256_2d.h5 are stored in fp32,
# so these are fp64 arithmetic on fp32-rounded covariances (the 420 s Eulerian file is the only fp64 2-D K).
sv_run() {  # sv_run NAME K B LAGFLAG ALPHA EXTRA...
  local name=$1 k=$2 b=$3 lag=$4 al=$5; shift 5
  local ck="$R/vp/${name}_fp64.txt" extra=""
  if [ -s "$ck" ] && [ "$(grep -vc '^#' "$ck")" -ge 175 ]; then aoed_log "$name: complete"; return 0; fi
  [ -s "$ck" ] && extra="--restart_from $ck"
  aoed_log "$name (alpha $al) on $NN nodes $extra"
  aoed_srun "$NN" $AOED_PY select_velocity.py "$k" 175 --r_sq 10000.0 --precision double --objective qoi \
    --checkpoint_file "$ck" --verbose $lag --h5_store_B "$b" --gamma_q "$F/Kq_prior_4.h5" --vel_noise_ratio "$al" \
    "$@" $extra >> "$R/logs/sv_$name.log" 2>&1
  aoed_log "  exit $?"
}
if [ "$STAGE" = vp ]; then
  for al in 1 0.0154; do
    sfx=""; [ "$al" = 1 ] || sfx="_vnr$al"
    sv_run "qoi_eul_nt256_VP$sfx" "$O/K_eul_nt256_2d.h5" "$O/B_eul_nt256.h5" "" $al --velocity paired
    sv_run "qoi_lag_nt256_VP$sfx" "$O/K_lag_nt256_2d.h5" "$O/B_lag_nt256.h5" --lagrangian $al --velocity paired
  done
  AOED_NO_MPI_PREIMPORT=1 python -u frontier/tools/fp64_reselect.py compare --runs "$R/runs" --out "$R/compare" \
    --vp "$R/vp" > "$R/compare/summary.txt" 2>&1 || true
fi
if [ "$STAGE" = sv420 ]; then
  sv_run qoi_eul_nt420_sv "$F/K_prior_4_2d_rebuilt.h5" "$F/GFqs_prior_4_2d.h5" "" 1 --velocity none
fi
aoed_log "STAGE $STAGE finished"

#!/bin/bash
#SBATCH -J aoed06_disp
#SBATCH -A geo165
#SBATCH -p batch
#SBATCH -N 4
#SBATCH -t 02:00:00
#SBATCH -o %x-%j.out
# Study 6: displacement-targeted design SELECTIONS (frontier/README.md, study 6; math in lagrangian/DISP_GOAL.md).
# Their inversions / UQ need the AutonomousInversion CUDA code and stay on Perlmutter: only design files here.
# Cross-evaluation of every design under adisp / ahist (with velocity, both alpha) is part of study 4.
#   sbatch frontier/06_disp_goal.sbatch        each pass works through the list below (2 nodes per selection,
#                                              two lanes in parallel on 4 nodes); resubmit until all are complete
# Designs (as on Perlmutter, select_velocity.py, fp32 storage / fp64 arithmetic, --kt_host for paired):
#   ahist_lag_nt420                          (pressure only; the missing one of the four)
#   ahist_<tag>_VP and ahist_<tag>_VP_vnr0.0154   tag = eul|lag x nt420|nt256 (alpha = 1 and 0.0154)
#   adisp_<tag>_VP                           alpha = 1 (the alpha = 0.0154 ones exist)
# NOT prepared: the trapezoid-weight variant of ahist (needs a new time weight in select_velocity.TimeWeight and
# its M files, ~1.4 TB, built from M_<tag>_2d.h5 by lagrangian/build_m_weighted.py): see README.
# Output: $AOED_RESULTS/disp_goal/designs/<name>.txt (+ .timing.json), logs in $AOED_RESULTS/disp_goal/logs.
set -uo pipefail
cd "$SLURM_SUBMIT_DIR" && source frontier/env.sh
aoed_is_done validate || { echo "run frontier/00_validate.sbatch first"; exit 1; }
F=$AOED_DATA_ROOT/files
O=$F/lagr_oed
R=$AOED_RESULTS/disp_goal
mkdir -p "$R/designs" "$R/logs" "$AOED_RESULTS/logs"
exec > >(tee -a "$AOED_RESULTS/logs/06_disp_${SLURM_JOB_ID}.log") 2>&1

kfile() { case $1 in eul_nt420) echo "$F/K_prior_4_2d_rebuilt.h5";; *) echo "$O/K_$1_2d.h5";; esac; }
sel() {  # sel OBJ TAG VELOCITY ALPHA NODES
  local obj=$1 tag=$2 vel=$3 al=$4 nn=$5 w name lag="" extra=""
  w=$([ "$obj" = ahist ] && echo hist || echo disp)
  name=${obj}_${tag}; [ "$vel" = paired ] && name=${name}_VP; [ "$al" != 1 ] && name=${name}_vnr$al
  local ck=$R/designs/$name.txt
  if [ -s "$ck" ] && [ "$(grep -vc '^#' "$ck")" -ge 175 ]; then aoed_log "$name complete"; return 0; fi
  [ -s "$ck" ] && extra="--restart_from $ck"
  case $tag in lag_*) lag=--lagrangian;; esac
  local kt=""; [ "$vel" = paired ] && kt=--kt_host
  aoed_log "select $name on $nn nodes $extra"
  aoed_srun "$nn" $AOED_PY select_velocity.py "$(kfile $tag)" 175 --r_sq 10000.0 --precision single --objective $obj \
    --checkpoint_file "$ck" --verbose --velocity $vel $lag --vel_noise_ratio $al --h5_store_M "$O/M_${w}_${tag}_2d.h5" \
    $kt $extra >> "$R/logs/select_$name.log" 2>&1
  aoed_log "  $name exit $? rows=$(grep -vc '^#' "$ck" 2>/dev/null)"
}
lane() { for job in "$@"; do sel $job 2; done; }
# two lanes of 2 nodes (srun steps share the allocation; --exact keeps them apart)
export SLURM_EXACT=1
lane "ahist lag_nt420 none 1" "ahist eul_nt420 paired 1" "ahist lag_nt420 paired 1" "ahist eul_nt256 paired 0.0154" \
     "ahist lag_nt256 paired 0.0154" "adisp eul_nt420 paired 1" "adisp eul_nt256 paired 1" &
p1=$!
lane "ahist eul_nt420 paired 0.0154" "ahist lag_nt420 paired 0.0154" "ahist eul_nt256 paired 1" \
     "ahist lag_nt256 paired 1" "adisp lag_nt420 paired 1" "adisp lag_nt256 paired 1" &
p2=$!
# wait for the two lanes only: a bare `wait` also waits for the tee of the exec redirection above and never returns
wait $p1 $p2
n=$(for f in "$R"/designs/*.txt; do [ "$(grep -vc '^#' "$f")" -ge 175 ] && echo x; done | wc -l)
aoed_log "$n / 13 designs complete"
[ "$n" -ge 13 ] && aoed_done disp_goal

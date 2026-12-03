#!/bin/bash
#SBATCH -J aoed16_fp32bias
#SBATCH -A geo165
#SBATCH -p batch
#SBATCH -N 8
#SBATCH -t 02:00:00
#SBATCH -o %x-%j.out
# Round 2: does fp32 arithmetic explain the stored fp32 (select_sensors.py) designs that differ from their fp64
# re-selection (fp64_reselect/compare)?  Output: $AOED_RESULTS/fp32_selection_bias/{diag,sel,logs}, tables.md.
#   sbatch -N 1 -t 01:00:00 frontier/16_fp32_selection_bias.sbatch diag
#        gains of the stored pick and of the fp64 pick at the first differing step of each of the 7 designs, in
#        fp32 as selected and with single operations switched to fp64 (frontier/tools/fp32_goal_bias.py)
#   sbatch --export=ALL,SEL=goal64 frontier/16_fp32_selection_bias.sbatch sel     (8 nodes; resubmit until 175)
#   sbatch --export=ALL,SEL=asis   frontier/16_fp32_selection_bias.sbatch sel
#        full re-selection of DESIGN (default qoi_eul_nt420; any qoi_/aqoi_ pressure-only tag) with select_sensors.py
#        --precision single as on Perlmutter (oed_run.py inputs: eul_nt420 K_prior_4_2d_rebuilt.h5 + GFqs_prior_4_2d.h5,
#        others lagr_oed/K_<tag>_2d.h5 + B_<tag>.h5; Kq_inv_prior4_1e4_2d.h5), with
#        SEL=goal64: AOED_SS_GOAL_F64=1 (goal D term in fp64 arithmetic on fp32 storage; no effect for aqoi);
#        asis: no switch.
#        Every step's candidate scores are dumped (AOED_SS_DUMP_SCORES).  A resubmission restarts from the
#        checkpoint (select_sensors rebuilds the factor by a full fp32 Cholesky there: noted in tables.md)
#   bash frontier/16_fp32_selection_bias.sbatch collect                           (login node) -> tables.md
set -uo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}" && source frontier/env.sh
STAGE=${1:-diag}
R=$AOED_RESULTS/fp32_selection_bias
F=$AOED_DATA_ROOT/files
mkdir -p "$R/diag" "$R/sel" "$R/logs" "$AOED_RESULTS/logs"
exec > >(tee -a "$AOED_RESULTS/logs/16_fp32bias_${STAGE}_${SLURM_JOB_ID:-login}.log") 2>&1
# select_sensors.py imports tqdm, which the Frontier environment does not have: a do-nothing stand-in
export PYTHONPATH=$PYTHONPATH:$AOED_REPO/frontier/tools/tqdm_stub
export SLURM_EXACT=1

if [ "$STAGE" = diag ]; then
  # design, prefix length k (the scored step is k + 1), stored pick, fp64 pick (fp64_reselect/compare)
  CASES=("qoi_eul_nt420 13 106 414" "qoi_lag_nt420 17 229 114" "qoi_eul_nt256 29 56 179" "qoi_lag_nt256 43 432 308"
         "aqoi_eul_nt420 36 145 391" "aqoi_lag_nt420 40 224 288" "doptimal_eul_nt420 69 307 160")
  pids=()
  for c in "${CASES[@]}"; do
    set -- $c
    out=$R/diag/$1_k$2.json
    [ -s "$out" ] && { aoed_log "$1 k=$2 done"; continue; }
    aoed_srun_n 1 1 $AOED_PY frontier/tools/fp32_goal_bias.py --design $1 --k $2 --cands $3 $4 --out "$out" \
      --verbose > "$R/logs/diag_$1_k$2.log" 2>&1 &
    pids+=($!)
  done
  [ ${#pids[@]} -gt 0 ] && wait "${pids[@]}"
  aoed_log "diag: $(ls "$R"/diag/*.json 2>/dev/null | wc -l) / 7"
fi

if [ "$STAGE" = sel ]; then
  SEL=${SEL:-goal64}
  DESIGN=${DESIGN:-qoi_eul_nt420}   # qoi_<tag> or aqoi_<tag> (pressure-only)
  NN=${SLURM_NNODES:-1}
  obj=${DESIGN%%_*}; tag=${DESIGN#*_}
  if [ "$tag" = eul_nt420 ]; then K=$F/K_prior_4_2d_rebuilt.h5; B=$F/GFqs_prior_4_2d.h5
  else K=$F/lagr_oed/K_${tag}_2d.h5; B=$F/lagr_oed/B_${tag}.h5; fi
  qargs=(--h5_store_B "$B"); [ "$obj" = qoi ] && qargs+=(--h5_store_A_inv "$F/Kq_inv_prior4_1e4_2d.h5")
  name=${DESIGN}_$SEL
  ck=$R/sel/$name.txt
  env_sel=""; [ "$SEL" = goal64 ] && env_sel="AOED_SS_GOAL_F64=1"
  if [ -s "$ck" ] && [ "$(grep -vc '^#' "$ck")" -ge 175 ]; then aoed_log "$name complete"; exit 0; fi
  extra=(); [ -s "$ck" ] && extra=(--restart_from "$ck") && cp "$ck" "$ck.restart$(grep -vc '^#' "$ck")"
  aoed_log "$name on $NN nodes ${extra[*]:-}"
  aoed_srun "$NN" env $env_sel AOED_SS_DUMP_SCORES="$R/sel/dump_$name" $AOED_PY select_sensors.py "$K" 175 \
    --r_sq 10000.0 --precision single --objective "$obj" "${qargs[@]}" --checkpoint_file "$ck" --verbose \
    "${extra[@]}" >> "$R/logs/sel_$name.log" 2>&1
  aoed_log "exit $? rows=$(grep -vc '^#' "$ck" 2>/dev/null) (resubmit until 175)"
fi

if [ "$STAGE" = collect ]; then
  python frontier/tools/fp32_bias_collect.py --dir "$R"
fi

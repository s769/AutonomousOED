#!/bin/bash
#SBATCH -J aoed02_sweeps
#SBATCH -A geo165
#SBATCH -p batch
#SBATCH -N 8
#SBATCH -t 02:00:00
#SBATCH -o %x-%j.out
# Study 2: the full sweeps (frontier/README.md, study 2), at alpha = 0.0154 (seeded with the Perlmutter results,
# so only the missing designs run) and alpha = 1 (every velocity design recomputed; pressure-only rows seeded).
#   bash   frontier/02_sweeps.sbatch prep           (login node, CPU, minutes): specs, seeding, paired-noise data
#   sbatch frontier/02_sweeps.sbatch                (STAGE=eval: windows, error vs k, random N=200, loss 20 draws,
#                                                    extra bases qoi/aoptimal, leave-one-out of the ad hoc set)
#   bash   frontier/02_sweeps.sbatch loo2           (login node, after eval: ad hoc top-r specs from the LOO ranking;
#                                                    then sbatch again: STAGE=eval picks them up)
#   sbatch --export=ALL,STAGE=stdA   frontier/02_sweeps.sbatch   standard A of the random designs (cross_eval_gpu)
#   sbatch --export=ALL,STAGE=paired frontier/02_sweeps.sbatch   paired-noise run (same noise for Eul / Lag)
#   bash   frontier/02_sweeps.sbatch collect        (login node): tables per alpha (sweep_collect.py)
# Every stage is restartable: resubmit until its log says "complete".
# Output: $AOED_RESULTS/sweeps_a0.0154/, sweeps_a1/, sweeps_paired_noise_a<alpha>/ (layout of lagr_oed/sweeps).
# Not here: m_int (time-integrated parameter error) needs the adjoint tree (phase 2); the y files written by
# eval_sets ("solve") are kept so that param_error.py can be run later (Frontier phase 2 or back on Perlmutter).
set -uo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}" && source frontier/env.sh
STAGE=${1:-${STAGE:-eval}}
O=$AOED_DATA_ROOT/files/lagr_oed
NN=${SLURM_NNODES:-1}
ALPHAS=${ALPHAS:-"0.0154 1"}
OBJS=aqoi,doptimal,qoi,aoptimal
mkdir -p "$AOED_RESULTS/logs"
exec > >(tee -a "$AOED_RESULTS/logs/02_sweeps_${STAGE}_${SLURM_JOB_ID:-login}.log") 2>&1
NOMPI="env AOED_NO_MPI_PREIMPORT=1 python -u"

if [ "$STAGE" = prep ]; then
  for a in $ALPHAS; do
    S=$AOED_RESULTS/sweeps_a$a
    $NOMPI mixed_obs/sweep_specs.py --out "$S" --objs $OBJS --loo
    # the index files must equal the Perlmutter ones (same seeds): refuse to continue otherwise
    cmp -s "$S/index/random_subsets.txt" "$O/sweeps/index/random_subsets.txt" && \
      cmp -s "$S/index/loss_draws.txt" "$O/sweeps/index/loss_draws.txt" || { echo "index files differ from Perlmutter"; exit 1; }
    if [ "$a" = 0.0154 ]; then $NOMPI frontier/tools/seed_results.py sweeps "$O/sweeps" "$S"
    else $NOMPI frontier/tools/seed_results.py sweeps "$O/sweeps" "$S" --pressure-only; fi
  done
  $NOMPI frontier/tools/make_paired_noise.py --out "$AOED_RESULTS/paired_noise/data"
  aoed_log "STAGE prep complete"; exit 0
fi

ev() {  # ev ALPHA OUT GROUPSIZE NODES SPEC...
  local a=$1 out=$2 g=$3 nn=$4; shift 4
  aoed_log "eval_sets alpha=$a g=$g on $nn nodes -> $out: $(basename -a "$@" | tr '\n' ' ')"
  aoed_srun "$nn" $AOED_PY mixed_obs/eval_sets.py --out "$out" --group-size "$g" --vel-noise-ratio "$a" --spec "$@"
  aoed_log "  exit $?"
}

if [ "$STAGE" = eval ]; then
  for a in $ALPHAS; do
    S=$AOED_RESULTS/sweeps_a$a; SP=$S/specs; L=$S/logs; mkdir -p "$L"
    {
      ev $a "$S/runs/window" 2 "$NN" "$SP"/window_eul_T*.json "$SP"/window_lag_T*.json
      ev $a "$S/runs/k" 2 "$NN" "$SP"/k_eul_nt420.json "$SP"/k_lag_nt420.json "$SP"/k_eul_nt256.json "$SP"/k_lag_nt256.json
      ev $a "$S/runs/k" 4 "$NN" "$SP"/k_eul_nt256_VP.json "$SP"/k_lag_nt256_VP.json
      ev $a "$S/runs/k" 8 "$NN" "$SP"/k_eul_nt420_VP.json "$SP"/k_lag_nt420_VP.json
      ev $a "$S/runs/random" 2 "$NN" "$SP"/random_*.json
      ev $a "$S/runs/loss" 2 "$NN" "$SP"/loss_*.json "$SP"/loss2_*.json
      ev $a "$S/runs/loo" 2 "$NN" "$SP"/loo_*.json
      [ "$NN" -ge 4 ] && ev $a "$S/runs/window" 32 "$NN" "$SP"/window_eul_all600.json "$SP"/window_lag_all600.json
    } >> "$L/eval_${SLURM_JOB_ID}.log" 2>&1
  done
  aoed_log "STAGE eval pass finished (resubmit until every eval_sets line reports '0 to do')"
fi

if [ "$STAGE" = loo2 ]; then
  for a in $ALPHAS; do
    S=$AOED_RESULTS/sweeps_a$a
    $NOMPI mixed_obs/sweep_specs.py --out "$S" --objs $OBJS --loo --loo-results "$S/runs/loo" || exit 1
  done
  aoed_log "STAGE loo2 complete: the loss specs now hold the ad hoc top-r removals; sbatch STAGE=eval again"
fi

if [ "$STAGE" = stdA ]; then
  # standard A (tr K^-1 M, select_velocity evaluator, 2-D files) of the 200 random designs: pressure-only tags once
  # (alpha-independent, in sweeps_a0.0154), velocity tags at every alpha
  for a in $ALPHAS; do
    S=$AOED_RESULTS/sweeps_a$a; RD=$S/random_designs; mkdir -p "$S/logs"
    $NOMPI frontier/tools/random_design_files.py "$S/index/random_subsets.txt" "$RD" > "$RD.args"
    tags="eul_nt420_VP lag_nt420_VP eul_nt256_VP lag_nt256_VP"
    [ "$a" = 0.0154 ] && tags="$tags eul_nt420 lag_nt420 eul_nt256 lag_nt256"
    mrg() { AOED_NO_MPI_PREIMPORT=1 python -u lagrangian/cross_eval_gpu.py --designs-dir "$RD" --out-dir "$S/stdA_random" \
      --ks 175 --tags $tags --objectives aoptimal --vel-noise-ratio $a --merge $(cat "$RD.args") >> "$S/logs/stdA_merge.log" 2>&1; }
    mrg  # a --shard designs pass rewrites part<rank>.json: fold the previous pass first
    aoed_log "standard A of the random designs, alpha=$a, tags $tags"
    aoed_srun "$NN" $AOED_PY lagrangian/cross_eval_gpu.py --designs-dir "$RD" --out-dir "$S/stdA_random" --ks 175 \
      --tags $tags --objectives aoptimal --vel-noise-ratio $a --shard designs $(cat "$RD.args") \
      >> "$S/logs/stdA_${SLURM_JOB_ID}.log" 2>&1
    mrg
  done
fi

if [ "$STAGE" = paired ]; then
  # Lagrangian runs with the Eulerian noise vector (pressure) and the Eulerian velocity noise file; Eulerian runs
  # are unchanged (their rows are in sweeps_a<alpha>/runs/k).  Designs: the 32 greedy designs at every k.
  PN=$AOED_RESULTS/paired_noise/data/Fm_true_lagrangian_600_sensors_noisy_eulnoise.h5
  for a in $ALPHAS; do
    S=$AOED_RESULTS/sweeps_a$a; P=$AOED_RESULTS/sweeps_paired_noise_a$a; mkdir -p "$P/logs"
    if [ "$a" = 1 ]; then VN=$AOED_DATA_ROOT/files/acoustic-elastic-coupled-mw/aug_obs_vec_noisy.h5
    else VN=$O/vel_noise/data/aug_obs_vec_noisy_eul_a$a.h5; fi
    for spec in k_lag_nt420 k_lag_nt256 k_lag_nt420_VP k_lag_nt256_VP; do
      g=2; case $spec in *nt256_VP) g=4;; *nt420_VP) g=8;; esac
      aoed_log "paired noise $spec alpha=$a"
      aoed_srun "$NN" $AOED_PY mixed_obs/eval_sets.py --out "$P/runs/k" --group-size $g --vel-noise-ratio $a \
        --p-noisy "$PN" --v-noisy "$VN" --spec "$S/specs/$spec.json" >> "$P/logs/eval_${SLURM_JOB_ID:-x}.log" 2>&1
    done
  done
fi

if [ "$STAGE" = collect ]; then
  for a in $ALPHAS; do
    $NOMPI mixed_obs/sweep_collect.py --dir "$AOED_RESULTS/sweeps_a$a" --alpha "$a" || aoed_log "collect alpha=$a failed"
  done
fi
aoed_log "STAGE $STAGE finished"

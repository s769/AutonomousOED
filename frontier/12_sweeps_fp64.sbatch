#!/bin/bash
#SBATCH -J aoed12_sweeps_fp64
#SBATCH -A geo165
#SBATCH -p batch
#SBATCH -N 8
#SBATCH -t 02:00:00
#SBATCH -o %x-%j.out
# Round 2, R3 part 1: the sweeps of study 2 with the fp64 re-selections ADDED (not replacing the stored designs).
# Every manifest entry with "differs" true whose stored design is a sweep design becomes one more window network,
# error-vs-k design and sensor-loss base (mixed_obs/sweep_specs.py --fp64-manifest); the random designs are not
# re-run, the collector compares them with both designs.  Round-1 runs (sweeps_a<alpha>/) are read, never written.
#   bash   frontier/12_sweeps_fp64.sbatch prep      (login node, seconds): specs of the additions only, per alpha
#                                                   (pressure-only additions only at alpha = 0.0154: they do not
#                                                   depend on alpha and are seeded into the other alphas)
#   sbatch frontier/12_sweeps_fp64.sbatch           STAGE=eval: eval_sets.py over the new specs (fp64 engine)
#   sbatch -N 16 --export=ALL,STAGE=perr frontier/12_sweeps_fp64.sbatch
#                                                   m_int (param_error.py) of the new y files, through
#                                                   frontier/tools/perr_chunks.py + mixed_obs/param_error.py
#                                                   (needs the 00b_param_error_check marker, as 07)
#   bash   frontier/12_sweeps_fp64.sbatch collect   (login node): seeds the pressure-only rows / errors of
#                                                   sweeps2_a0.0154 into the other alphas, then tables per alpha:
#                                                   round-1 rows + fp64 rows (column precision) and README.md
# Every stage is restartable (eval_sets skips finished designs, param errors are chunked); resubmit until the eval
# log lines say "0 to do" and the perr stage lists no chunk.  When the manifest grows: prep, eval, perr, collect
# again; only the new designs are computed.  Do not run prep while an eval job of the same directory is running.
# Manifest: AOED_FP64_MANIFEST (default $AOED_RESULTS/fp64_reselect2/manifest.json).  Output directory:
# AOED_SWEEPS2_PREFIX (default $AOED_RESULTS/sweeps2_a): <prefix><alpha>/{specs,index,runs/<kind>,logs}.
# Round-1 directory: AOED_SWEEPS1_PREFIX (default $AOED_RESULTS/sweeps_a).
set -uo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}" && source frontier/env.sh
STAGE=${1:-${STAGE:-eval}}
O=$AOED_DATA_ROOT/files/lagr_oed
NN=${SLURM_NNODES:-1}
ALPHAS=${ALPHAS:-"0.0154 1"}
OBJS=aqoi,doptimal,qoi,aoptimal   # as frontier/02_sweeps.sbatch
MANIFEST=${AOED_FP64_MANIFEST:-$AOED_RESULTS/fp64_reselect2/manifest.json}
S2P=${AOED_SWEEPS2_PREFIX:-$AOED_RESULTS/sweeps2_a}
S1P=${AOED_SWEEPS1_PREFIX:-$AOED_RESULTS/sweeps_a}
PALPHA=0.0154   # the directory that evaluates the pressure-only additions
mkdir -p "$AOED_RESULTS/logs"
exec > >(tee -a "$AOED_RESULTS/logs/12_sweeps_fp64_${STAGE}_${SLURM_JOB_ID:-login}.log") 2>&1
NOMPI="env AOED_NO_MPI_PREIMPORT=1 python -u"
shopt -s nullglob

if [ "$STAGE" = prep ]; then
  [ -s "$MANIFEST" ] || { aoed_log "no manifest $MANIFEST"; exit 1; }
  for a in $ALPHAS; do
    S=$S2P$a; mkdir -p "$S/logs"
    vo=(); [ "$a" = "$PALPHA" ] || vo=(--fp64-velocity-only)
    $NOMPI mixed_obs/sweep_specs.py --out "$S" --objs $OBJS --fp64-manifest "$MANIFEST" "${vo[@]}" || exit 1
    # same random subsets and loss draws as round 1 (and Perlmutter)
    cmp -s "$S/index/random_subsets.txt" "$O/sweeps/index/random_subsets.txt" && \
      cmp -s "$S/index/loss_draws.txt" "$O/sweeps/index/loss_draws.txt" || { echo "index files differ from Perlmutter"; exit 1; }
  done
  aoed_log "STAGE prep complete"; exit 0
fi

ev() {  # ev ALPHA OUT GROUPSIZE NODES SPEC...   (nothing to do without spec files)
  local a=$1 out=$2 g=$3 nn=$4 f specs=(); shift 4
  for f in "$@"; do [ -f "$f" ] && specs+=("$f"); done   # only the setups with additions have spec files
  set -- "${specs[@]}"
  [ $# -gt 0 ] || return 0
  aoed_log "eval_sets alpha=$a g=$g on $nn nodes -> $out: $(basename -a "$@" | tr '\n' ' ')"
  aoed_srun "$nn" $AOED_PY mixed_obs/eval_sets.py --out "$out" --group-size "$g" --vel-noise-ratio "$a" --spec "$@"
  aoed_log "  exit $?"
}

if [ "$STAGE" = eval ]; then
  for a in $ALPHAS; do
    S=$S2P$a; SP=$S/specs; L=$S/logs; mkdir -p "$L"
    [ -d "$SP" ] || { aoed_log "no specs in $SP: run prep"; continue; }
    {
      ev $a "$S/runs/k" 2 "$NN" "$SP"/k_eul_nt420.json "$SP"/k_lag_nt420.json "$SP"/k_eul_nt256.json "$SP"/k_lag_nt256.json
      ev $a "$S/runs/k" 4 "$NN" "$SP"/k_eul_nt256_VP.json "$SP"/k_lag_nt256_VP.json
      ev $a "$S/runs/k" 8 "$NN" "$SP"/k_eul_nt420_VP.json "$SP"/k_lag_nt420_VP.json
      ev $a "$S/runs/window" 2 "$NN" "$SP"/window_eul_T*.json "$SP"/window_lag_T*.json
      ev $a "$S/runs/loss" 2 "$NN" "$SP"/loss_*.json "$SP"/loss2_*.json
    } >> "$L/eval_${SLURM_JOB_ID:-x}.log" 2>&1
  done
  aoed_log "STAGE eval pass finished (resubmit until every eval_sets line reports '0 to do')"
fi

if [ "$STAGE" = perr ]; then
  # as frontier/07_param_error.sbatch (WHAT=sweeps), on the sweeps2 directories; only its command-line interfaces
  aoed_is_done param_error_check || { echo "run frontier/00b_param_error_check.sbatch first"; exit 1; }
  MAXD=${MAXD:-1500}
  for a in $ALPHAS; do
    D=$S2P$a/runs; L=$S2P$a/logs/perr; mkdir -p "$L"
    [ -d "$D" ] || continue
    lists=$($NOMPI frontier/tools/perr_chunks.py --done "$D/param_errors*.json" --max-designs "$MAXD" \
            --out-prefix "$L/param_errors_f${SLURM_JOB_ID:-x}" "$D/*/y/*.json") || { aoed_log "chunk lists failed ($a)"; continue; }
    for l in $lists; do
      out=$D/$(basename "${l%.list}").json
      aoed_log "param_error sweeps2 alpha=$a: $(wc -l < "$l") branch files -> $out"
      aoed_srun "$NN" $AOED_PY mixed_obs/param_error.py --threads ${PE_THREADS:-7} --out "$out" $(cat "$l") \
        > "${l%.list}.log" 2>&1
      aoed_log "  exit $? $(tail -1 "${l%.list}.log")"
    done
  done
  aoed_log "STAGE perr finished (resubmit until no chunk is left; then collect)"
fi

if [ "$STAGE" = collect ]; then
  for a in $ALPHAS; do
    S=$S2P$a
    [ -d "$S/specs" ] || { aoed_log "no $S/specs: run prep"; continue; }
    if [ "$a" != "$PALPHA" ]; then  # pressure-only rows and their m_int from the alpha = 0.0154 directory
      $NOMPI frontier/tools/seed_results.py sweeps "$S2P$PALPHA" "$S" --pressure-only --suffix "_a$PALPHA" --refresh
    fi
    $NOMPI mixed_obs/sweep_collect.py --dir "$S" --base-dir "$S1P$a" || aoed_log "collect alpha=$a failed"
  done
fi
aoed_log "STAGE $STAGE finished"

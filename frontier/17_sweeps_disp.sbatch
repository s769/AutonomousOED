#!/bin/bash
#SBATCH -J aoed17_sweeps_disp
#SBATCH -A geo165
#SBATCH -p batch
#SBATCH -N 4
#SBATCH -t 02:00:00
#SBATCH -o %x-%j.out
# Round 2: error versus k of the displacement-goal designs (adisp_* / ahist_*, pressure only and p+v), as the
# error-vs-k part of study 2 (record every k, y solved at the round-1 k values, then the time-integrated parameter
# errors).  Designs: lagr_oed/designs/{adisp,ahist}_* (incl. _VP_vnr0.0154), the round-1 Frontier selections
# $AOED_RESULTS/disp_goal/designs/, and the adisp / ahist fp64 re-selections of the manifest (not superseded; an
# order identical to the stored design's is an alias: rows copied, not recomputed).  Each design in its own setup;
# p+v designs under both alphas (column selected_alpha); pressure-only designs evaluated once (alpha = 0.0154) and
# seeded into the other alpha.
#   bash   frontier/17_sweeps_disp.sbatch prep      (login node, seconds): specs per alpha (mixed_obs/sweep_specs.py --disp)
#   sbatch frontier/17_sweeps_disp.sbatch           STAGE=eval: eval_sets.py over the specs (fp64 engine)
#   sbatch -N 16 -t 00:30:00 --export=ALL,STAGE=perr frontier/17_sweeps_disp.sbatch
#                                                   m_int of the y files (perr_chunks.py + param_error.py)
#   bash   frontier/17_sweeps_disp.sbatch collect   (login node): seeds the pressure-only rows / errors of
#                                                   sweeps_disp_a0.0154 into the other alphas, then error_vs_k.csv
#                                                   and README.md per alpha
# Restartable (eval_sets skips finished designs, param errors are chunked): resubmit until the eval log lines say
# "0 to do" and perr lists no chunk.  When the manifest grows: prep, eval, perr, collect again (only new designs run).
# Manifest: AOED_FP64_MANIFEST (default $AOED_RESULTS/fp64_reselect2/manifest.json; absent = stored designs only).
# Output: AOED_SWEEPSD_PREFIX (default $AOED_RESULTS/sweeps_disp_a)<alpha>/{specs,runs/k,logs}.
set -uo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}" && source frontier/env.sh
STAGE=${1:-${STAGE:-eval}}
O=$AOED_DATA_ROOT/files/lagr_oed
NN=${SLURM_NNODES:-1}
ALPHAS=${ALPHAS:-"0.0154 1"}
MANIFEST=${AOED_FP64_MANIFEST:-$AOED_RESULTS/fp64_reselect2/manifest.json}
SDP=${AOED_SWEEPSD_PREFIX:-$AOED_RESULTS/sweeps_disp_a}
DDIRS=${AOED_DISP_DIRS:-"$O/designs $AOED_RESULTS/disp_goal/designs"}
PALPHA=0.0154   # the directory that evaluates the pressure-only designs
mkdir -p "$AOED_RESULTS/logs"
exec > >(tee -a "$AOED_RESULTS/logs/17_sweeps_disp_${STAGE}_${SLURM_JOB_ID:-login}.log") 2>&1
NOMPI="env AOED_NO_MPI_PREIMPORT=1 python -u"

if [ "$STAGE" = prep ]; then
  man=(); [ -s "$MANIFEST" ] && man=(--fp64-manifest "$MANIFEST") || aoed_log "no manifest $MANIFEST: stored designs only"
  for a in $ALPHAS; do
    S=$SDP$a; mkdir -p "$S/logs"
    vo=(); [ "$a" = "$PALPHA" ] || vo=(--fp64-velocity-only)
    $NOMPI mixed_obs/sweep_specs.py --out "$S" --disp $DDIRS "${man[@]}" "${vo[@]}" || exit 1
  done
  aoed_log "STAGE prep complete"; exit 0
fi

ev() {  # ev ALPHA OUT GROUPSIZE NODES SPEC...   (only the spec files that exist)
  local a=$1 out=$2 g=$3 nn=$4 f specs=(); shift 4
  for f in "$@"; do [ -f "$f" ] && specs+=("$f"); done
  set -- "${specs[@]}"
  [ $# -gt 0 ] || return 0
  aoed_log "eval_sets alpha=$a g=$g on $nn nodes -> $out: $(basename -a "$@" | tr '\n' ' ')"
  aoed_srun "$nn" $AOED_PY mixed_obs/eval_sets.py --out "$out" --group-size "$g" --vel-noise-ratio "$a" --spec "$@"
  aoed_log "  exit $?"
}

if [ "$STAGE" = eval ]; then
  for a in $ALPHAS; do
    S=$SDP$a; SP=$S/specs; L=$S/logs; mkdir -p "$L"
    [ -d "$SP" ] || { aoed_log "no specs in $SP: run prep"; continue; }
    {  # group sizes as the round-1 error-vs-k evaluations (frontier/02_sweeps.sbatch)
      ev $a "$S/runs/k" 2 "$NN" "$SP"/k_eul_nt420.json "$SP"/k_lag_nt420.json "$SP"/k_eul_nt256.json "$SP"/k_lag_nt256.json
      ev $a "$S/runs/k" 4 "$NN" "$SP"/k_eul_nt256_VP.json "$SP"/k_lag_nt256_VP.json
      ev $a "$S/runs/k" 8 "$NN" "$SP"/k_eul_nt420_VP.json "$SP"/k_lag_nt420_VP.json
    } >> "$L/eval_${SLURM_JOB_ID:-x}.log" 2>&1
  done
  aoed_log "STAGE eval pass finished (resubmit until every eval_sets line reports '0 to do')"
fi

if [ "$STAGE" = perr ]; then
  aoed_is_done param_error_check || { echo "run frontier/00b_param_error_check.sbatch first"; exit 1; }
  MAXD=${MAXD:-1500}
  for a in $ALPHAS; do
    D=$SDP$a/runs; L=$SDP$a/logs/perr; mkdir -p "$L"
    [ -d "$D" ] || continue
    lists=$($NOMPI frontier/tools/perr_chunks.py --done "$D/param_errors*.json" --max-designs "$MAXD" \
            --out-prefix "$L/param_errors_f${SLURM_JOB_ID:-x}" "$D/*/y/*.json") || { aoed_log "chunk lists failed ($a)"; continue; }
    for l in $lists; do
      out=$D/$(basename "${l%.list}").json
      aoed_log "param_error sweeps_disp alpha=$a: $(wc -l < "$l") branch files -> $out"
      aoed_srun "$NN" $AOED_PY mixed_obs/param_error.py --threads ${PE_THREADS:-7} --out "$out" $(cat "$l") \
        > "${l%.list}.log" 2>&1
      aoed_log "  exit $? $(tail -1 "${l%.list}.log")"
    done
  done
  aoed_log "STAGE perr finished (resubmit until no chunk is left; then collect)"
fi

if [ "$STAGE" = collect ]; then
  for a in $ALPHAS; do
    S=$SDP$a
    [ -d "$S/specs" ] || { aoed_log "no $S/specs: run prep"; continue; }
    if [ "$a" != "$PALPHA" ]; then
      $NOMPI frontier/tools/seed_results.py sweeps "$SDP$PALPHA" "$S" --pressure-only --suffix "_a$PALPHA" --refresh
    fi
    $NOMPI mixed_obs/sweep_collect.py --dir "$S" --disp --alpha "$a" || aoed_log "collect alpha=$a failed"
  done
fi
aoed_log "STAGE $STAGE finished"

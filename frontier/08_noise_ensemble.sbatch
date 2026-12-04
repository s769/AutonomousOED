#!/bin/bash
#SBATCH -J aoed08_noise_ens
#SBATCH -A geo165
#SBATCH -p batch
#SBATCH -N 8
#SBATCH -t 02:00:00
#SBATCH -o %x-%j.out
# Study R1 (round 2): noise-realisation ensemble.  Every 175-sensor design in every setup with NDRAWS independent
# noise realisations of the data (plus the clean data and the round-1 noisy files, column "orig"), one
# factorization per design (eval_sets.py --noise-draws), at k = 25, 50, 100, 175; m_int / m_rel per draw
# (param_error.py); tables per alpha (tools/ensemble_collect.py).
#   bash   frontier/08_noise_ensemble.sbatch prep      (login node, CPU, ~1 min): noise draws (once) and specs; rerun it
#                                                      when designs are added (fp64_reselect2/manifest.json): only the
#                                                      new designs are then computed by eval / perr
#   sbatch frontier/08_noise_ensemble.sbatch           STAGE=eval: WHAT="P VP" (default; "all600" adds the all-600
#                                                      baselines, needs >= 4 nodes), ALPHAS="1 0.0154"
#   sbatch -N 16 --export=ALL,STAGE=perr frontier/08_noise_ensemble.sbatch   m_int of every y file without one, in
#                                                      chunks of at most MAXV right-hand sides (one tree pass each)
#   bash   frontier/08_noise_ensemble.sbatch prepvo    (login node): only the velocity-only specs (ensemble_specs.py
#                                                      --only velonly; nothing else is rewritten)
#   sbatch -N 1 --export=ALL,WHAT=VO frontier/08_noise_ensemble.sbatch   the velocity-only designs (vel_only_a<alpha>/
#                                                      designs: gV_doptimal, gV_aqoi, gV_qoi, geo; no pressure channel)
#                                                      under the alpha they were selected at -> noise_ensemble_a<alpha>/velonly
#   sbatch -N 1 --export=ALL,STAGE=perr,PERR_WHAT=VO frontier/08_noise_ensemble.sbatch   their m_int only
#                                                      (PERR_WHAT: any of P VP VO, default all three)
#   bash   frontier/08_noise_ensemble.sbatch checkvo   (login node): 'orig' / 'clean' columns of the velocity-only
#                                                      designs against vel_only_a<alpha>/vel_only_results.csv
#   bash   frontier/08_noise_ensemble.sbatch collect   (login node): csv tables + README.md per alpha
#   sbatch -N 1 --export=ALL,STAGE=check frontier/08_noise_ensemble.sbatch   one draw (CHECK_DRAW) the two-column way
#                                                      (--p-noisy/--v-noisy) for two designs per alpha, compared with
#                                                      the ensemble column (run after eval; the perr comparison after perr)
# Output: $AOED_RESULTS/noise_ensemble/{draws,designs.json,pressure_only/{specs,runs,param_errors_*.json}},
#         $AOED_RESULTS/noise_ensemble_a<alpha>/{specs,runs,param_errors_*.json,*.csv,README.md},
#         $AOED_RESULTS/noise_ensemble_a<alpha>/velonly/{designs.json,runs,param_errors_*.json} (velocity-only designs;
#         specs in ../specs/ens_velonly_nt<T>.json).
# The pressure-only setups do not depend on alpha: computed once (pressure_only), joined into both alpha tables.
# Restartable: finished designs (results_g*.jsonl) and parameter errors are skipped; resubmit until the log says
# "0 to do" for every eval_sets line and perr finds no chunk.
set -uo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}" && source frontier/env.sh
STAGE=${1:-${STAGE:-eval}}
WHAT=${WHAT:-"P VP"}
PERR_WHAT=${PERR_WHAT:-"P VP VO"}
ALPHAS=${ALPHAS:-"1 0.0154"}
NDRAWS=${NDRAWS:-200}
MAXV=${MAXV:-50000}   # right-hand sides per param_error pass: ~25 GB host per rank (measured 18 GB at 34k)
NN=${SLURM_NNODES:-1}
E=$AOED_RESULTS/noise_ensemble
PO=$E/pressure_only
mkdir -p "$AOED_RESULTS/logs" "$E/logs"
exec > >(tee -a "$AOED_RESULTS/logs/08_noise_ensemble_${STAGE}_${SLURM_JOB_ID:-login}.log") 2>&1
NOMPI="env AOED_NO_MPI_PREIMPORT=1 python -u"
ENS=(--noise-draws "$E/draws" --n-draws "$NDRAWS" --orig)

if [ "$STAGE" = prep ]; then
  $NOMPI frontier/tools/make_noise_draws.py --out "$E/draws" --n "$NDRAWS" || exit 1
  $NOMPI frontier/tools/ensemble_specs.py --root "$AOED_RESULTS" --alphas "$(echo $ALPHAS | tr ' ' ,)" || exit 1
  aoed_log "STAGE prep complete"; exit 0
fi
if [ "$STAGE" = prepvo ]; then
  $NOMPI frontier/tools/ensemble_specs.py --root "$AOED_RESULTS" --alphas "$(echo $ALPHAS | tr ' ' ,)" --only velonly || exit 1
  aoed_log "STAGE prepvo complete"; exit 0
fi
if [ "$STAGE" = checkvo ]; then
  for a in $ALPHAS; do
    $NOMPI frontier/tools/ensemble_check.py velonly --ens "$AOED_RESULTS/noise_ensemble_a$a/velonly" \
      --vel-only "$AOED_RESULTS/vel_only_a$a"
  done
  aoed_log "STAGE checkvo finished"; exit 0
fi

ev() {  # ev ALPHA OUT GROUPSIZE NODES SPEC...
  local a=$1 out=$2 g=$3 nn=$4; shift 4
  aoed_log "eval_sets alpha=$a g=$g on $nn nodes -> $out: $(basename -a "$@" | tr '\n' ' ')"
  aoed_srun "$nn" $AOED_PY mixed_obs/eval_sets.py --out "$out" --group-size "$g" --vel-noise-ratio "$a" "${ENS[@]}" \
    --spec "$@"
  aoed_log "  exit $?"
}

if [ "$STAGE" = eval ]; then
  [ -e "$E/draws/draws.json" ] || { echo "run: bash frontier/08_noise_ensemble.sbatch prep"; exit 1; }
  for w in $WHAT; do
    case $w in
      P)  # alpha-independent: once, in the common directory (--vel-noise-ratio has no effect without velocity rows)
          ev 1 "$PO/runs" 2 "$NN" "$PO"/specs/ens_eul_nt420.json "$PO"/specs/ens_lag_nt420.json \
            "$PO"/specs/ens_eul_nt256.json "$PO"/specs/ens_lag_nt256.json >> "$PO/eval_${SLURM_JOB_ID:-x}.log" 2>&1;;
      VP) for a in $ALPHAS; do
            A=$AOED_RESULTS/noise_ensemble_a$a
            { ev "$a" "$A/runs" 4 "$NN" "$A"/specs/ens_eul_nt256_VP.json "$A"/specs/ens_lag_nt256_VP.json
              ev "$a" "$A/runs" 8 "$NN" "$A"/specs/ens_eul_nt420_VP.json "$A"/specs/ens_lag_nt420_VP.json
            } >> "$A/eval_${SLURM_JOB_ID:-x}.log" 2>&1
          done;;
      VO) # velocity-only designs, each under the alpha it was selected at (no pressure channel: Eulerian setup names)
          for a in $ALPHAS; do
            A=$AOED_RESULTS/noise_ensemble_a$a; mkdir -p "$A/velonly"
            ev "$a" "$A/velonly/runs" 2 "$NN" "$A"/specs/ens_velonly_nt256.json "$A"/specs/ens_velonly_nt420.json \
              >> "$A/velonly/eval_${SLURM_JOB_ID:-x}.log" 2>&1
          done;;
      all600)
          [ "$NN" -ge 4 ] || { aoed_log "all600 needs >= 4 nodes (groups of 32)"; continue; }
          ev 1 "$PO/runs" 32 "$NN" "$PO"/specs/ens_all600.json >> "$PO/eval_${SLURM_JOB_ID:-x}.log" 2>&1
          for a in $ALPHAS; do
            A=$AOED_RESULTS/noise_ensemble_a$a
            ev "$a" "$A/runs" 32 "$NN" "$A"/specs/ens_all600_VP.json >> "$A/eval_${SLURM_JOB_ID:-x}.log" 2>&1
          done;;
      *) echo "WHAT: P | VP | VO | all600"; exit 1;;
    esac
  done
  aoed_log "STAGE eval pass finished (resubmit until every eval_sets line reports '0 to do')"
fi

if [ "$STAGE" = perr ]; then
  aoed_is_done param_error_check || { echo "run frontier/00b_param_error_check.sbatch first"; exit 1; }
  dirs=()
  for w in $PERR_WHAT; do
    case $w in
      P)  dirs+=("$PO");;
      VP) for a in $ALPHAS; do dirs+=("$AOED_RESULTS/noise_ensemble_a$a"); done;;
      VO) for a in $ALPHAS; do [ -d "$AOED_RESULTS/noise_ensemble_a$a/velonly/runs/y" ] && dirs+=("$AOED_RESULTS/noise_ensemble_a$a/velonly"); done;;
      *) echo "PERR_WHAT: P | VP | VO"; exit 1;;
    esac
  done
  for D in "${dirs[@]}"; do
    L=$D/logs/perr; mkdir -p "$L"
    lists=$($NOMPI frontier/tools/perr_chunks.py --done "$D/param_errors*.json" --max-vectors "$MAXV" \
            --max-designs 1000000 --out-prefix "$L/param_errors_f${SLURM_JOB_ID:-x}" "$D/runs/y/*.json") || \
      { aoed_log "chunk lists failed ($D)"; continue; }
    for l in $lists; do
      out=$D/$(basename "${l%.list}").json
      aoed_log "param_error $D: $(wc -l < "$l") branch files -> $out"
      aoed_srun "$NN" $AOED_PY mixed_obs/param_error.py --threads ${PE_THREADS:-7} --out "$out" $(cat "$l") \
        > "${l%.list}.log" 2>&1
      aoed_log "  exit $? $(tail -1 "${l%.list}.log")"
    done
  done
  aoed_log "STAGE perr finished (resubmit until no chunk is left)"
fi

if [ "$STAGE" = check ]; then
  # draw CHECK_DRAW written as noisy files and evaluated the two-column way for two designs per alpha
  i=${CHECK_DRAW:-7}; X=$E/check; XD=$X/draw$i
  $NOMPI frontier/tools/make_noise_draws.py --out "$E/draws" --export "$i" --export-dir "$XD" || exit 1
  for a in $ALPHAS; do
    for spec in ens_lag_nt256 ens_lag_nt256_VP; do
      case $spec in *_VP) src=$AOED_RESULTS/noise_ensemble_a$a; g=4;; *) src=$PO; g=2;; esac
      sp=$X/specs/${spec}_a$a.json; mkdir -p "$X/specs"
      $NOMPI - "$src/specs/$spec.json" "$sp" <<'PY'
import json, sys
js = json.load(open(sys.argv[1]))
keep = [d for d in js["designs"] if d["meta"]["design"] in ("qoi_lag_nt256", "qoi_lag_nt256_VP")]
json.dump(dict(js, designs=keep), open(sys.argv[2], "w"))
PY
      aoed_srun_n 1 "$g" $AOED_PY mixed_obs/eval_sets.py --out "$XD/a$a/runs" --group-size "$g" --vel-noise-ratio "$a" \
        --p-noisy "$XD/p_noisy_draw$(printf %03d "$i")_{p}.h5" --v-noisy "$XD/v_noisy_draw$(printf %03d "$i").h5" \
        --spec "$sp" >> "$X/check_${SLURM_JOB_ID:-x}.log" 2>&1
      $NOMPI frontier/tools/ensemble_check.py draw --ens "$src" --old "$XD/a$a" --draw "$i"
    done
  done
  for a in $ALPHAS; do
    $NOMPI frontier/tools/ensemble_check.py orig --ens "$PO" --sweeps "$AOED_RESULTS/sweeps_a$a"
    $NOMPI frontier/tools/ensemble_check.py orig --ens "$AOED_RESULTS/noise_ensemble_a$a" --sweeps "$AOED_RESULTS/sweeps_a$a"
    [ -d "$AOED_RESULTS/noise_ensemble_a$a/velonly/runs" ] && $NOMPI frontier/tools/ensemble_check.py velonly \
      --ens "$AOED_RESULTS/noise_ensemble_a$a/velonly" --vel-only "$AOED_RESULTS/vel_only_a$a"
  done
fi

if [ "$STAGE" = collect ]; then
  $NOMPI frontier/tools/ensemble_collect.py --root "$AOED_RESULTS" --alphas "$(echo $ALPHAS | tr ' ' ,)"
fi
aoed_log "STAGE $STAGE finished"

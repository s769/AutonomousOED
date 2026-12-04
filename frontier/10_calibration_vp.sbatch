#!/bin/bash
#SBATCH -J aoed10_calvp
#SBATCH -A geo165
#SBATCH -p batch
#SBATCH -N 4
#SBATCH -t 02:00:00
#SBATCH -o %x-%j.out
# Round 2, R4: prior-draw calibration (check 1 method, unchanged) of the greedy pressure + velocity designs.
# frontier/tools/calib_vp_draws.py, one case per node at a time, CPU fp64 (OpenBLAS LAPACK on the node's 56 cores;
# the dense C_aug is 64 GB at 256 s and 173 GB at 420 s, held in the 512 GB host memory).  Each case: 200 prior
# draws (seed 11), inverted with alpha = 1 and alpha = 0.0154 (the draws carry velocity noise at 0.0154, so
# alpha = 1 is deliberately mis-weighted).
#   bash   frontier/10_calibration_vp.sbatch list          (login node): case table (CGROUPS / NTS filter)
#   sbatch -N <n> frontier/10_calibration_vp.sbatch        STAGE=run: every case of CGROUPS (default "repro main")
#                                                          and NTS (default "256 420") without an output yet,
#                                                          spread over the job's nodes; or CASES="name ..."
#   bash   frontier/10_calibration_vp.sbatch readme        (login node): $OUT/README.md from out/*.json
# Groups: repro = ad hoc 175 (reproduces the Perlmutter vp_draws_uniform175_*), main = aqoi, qoi (designs/ and
# alpha0154/designs/), extra = doptimal, aoptimal, velonly = the greedy velocity-only designs (vel_only_a<alpha>/designs,
# gV_aqoi, gV_qoi, gV_doptimal, both windows, selected at alpha 1 and 0.0154): velocity at the design sensors and no
# pressure channel (row / column selection of the p+v matrices; out/vp_draws_velonly_*.json), e.g.
#   sbatch -N 4 -t 01:00:00 --export=ALL,CGROUPS=velonly frontier/10_calibration_vp.sbatch
# Restartable: a case writes work/<case>/draws.npz and work/<case>/alpha_<a>.json as it goes (stage = one dense
# fp64 factorisation plus solves) and out/vp_draws_<case>.json at the end; finished stages/cases are skipped, an
# interrupted stage is redone.  Resubmit until the log says "complete".
# Output: $AOED_RESULTS/calibration_vp/{out,logs,work,README.md}.  Logs also in $AOED_RESULTS/logs/.
set -uo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}" && source frontier/env.sh
STAGE=${1:-${STAGE:-run}}
CGROUPS=${CGROUPS:-"repro main"}
NTS=${NTS:-"256 420"}
CASES=${CASES:-}
OUT=${CALVP_OUT:-$AOED_RESULTS/calibration_vp}
THREADS=${CALVP_THREADS:-56}
NDRAWS=${CALVP_NDRAWS:-200}
# draw-factor jitters, space- or comma-separated (driver default "1e-8 1e-6 1e-4"; 1e-8 = Perlmutter).  Use spaces
# with sbatch --export (it splits on commas): --export=ALL,CALVP_JITTERS="1e-6 1e-4"
CALVP_JITTERS=${CALVP_JITTERS:-}
# LAPACK for the dense factorisations: mkl = Intel MKL inside torch's CPU library, openblas = numpy's OpenBLAS.
# Default per case: openblas at 256 s (reproduces Perlmutter to ~1e-13), mkl at 420 s (numpy's OpenBLAS dpotrf
# returns a spurious failure on the 147,000^2 matrices; MKL factors them and matches Perlmutter).
CALVP_LAPACK=${CALVP_LAPACK:-}
lapack_of() { if [ -n "$CALVP_LAPACK" ]; then echo "$CALVP_LAPACK"; elif [[ $1 == *nt420* ]]; then echo mkl; else echo openblas; fi; }
ALPHAS_ARG=${CALVP_ALPHAS:+--alphas $CALVP_ALPHAS}   # tests only: "1" or "data" (default both)
JIT=${CALVP_JITTERS:+--jitters $(echo $CALVP_JITTERS | tr ' ' ',')}
DRV=frontier/tools/calib_vp_draws.py
mkdir -p "$AOED_RESULTS/logs" "$OUT/logs"
exec > >(tee -a "$AOED_RESULTS/logs/10_calibration_vp_${STAGE}_${SLURM_JOB_ID:-login}.log") 2>&1
NOMPI="env AOED_NO_MPI_PREIMPORT=1 python -u"

case_list() {
  if [ -n "$CASES" ]; then echo $CASES; return; fi
  local t
  for t in $NTS; do $NOMPI $DRV list --group $CGROUPS --nt "$t" | awk '{print $1}'; done
}

if [ "$STAGE" = list ]; then
  for t in $NTS; do $NOMPI $DRV list --group $CGROUPS --nt "$t"; done
  exit 0
fi
if [ "$STAGE" = readme ]; then
  $NOMPI $DRV readme --out "$OUT"; exit $?
fi
[ "$STAGE" = run ] || { echo "STAGE: list | run | readme"; exit 1; }

todo=()
for c in $(case_list); do [ -s "$OUT/out/vp_draws_$c.json" ] || todo+=("$c"); done
if [ ${#todo[@]} -eq 0 ]; then aoed_log "STAGE run complete (nothing left)"; exit 0; fi
mapfile -t HOSTS < <(scontrol show hostnames "${SLURM_JOB_NODELIST:-$(hostname)}")
NH=${#HOSTS[@]}
aoed_log "${#todo[@]} cases on $NH nodes: ${todo[*]}"

node_worker() {  # node_worker HOST CASE...   (sequential on one node)
  local h=$1 c rc; shift
  for c in "$@"; do
    [ -s "$OUT/out/vp_draws_$c.json" ] && continue
    aoed_log "[$h] start $c"
    echo "=== job ${SLURM_JOB_ID:-x} host $h $(date -Is)" >> "$OUT/logs/$c.log"
    srun -u -N 1 -n 1 -c "$THREADS" --nodelist="$h" --cpu-bind=none --mem=0 \
      --export=ALL,OPENBLAS_NUM_THREADS=$THREADS,OMP_NUM_THREADS=$THREADS,MKL_NUM_THREADS=$THREADS,AOED_LAPACK=$(lapack_of "$c"),AOED_NO_MPI_PREIMPORT=1 \
      python -u $DRV run --case "$c" --out "$OUT" --n-draws "$NDRAWS" $JIT $ALPHAS_ARG --workers 16 >> "$OUT/logs/$c.log" 2>&1 </dev/null
    rc=$?
    aoed_log "[$h] $c exit $rc: $(tail -1 "$OUT/logs/$c.log")"
  done
}

pids=()
for ((n = 0; n < NH; n++)); do
  mine=()
  for ((i = n; i < ${#todo[@]}; i += NH)); do mine+=("${todo[$i]}"); done
  [ ${#mine[@]} -gt 0 ] || continue
  node_worker "${HOSTS[$n]}" "${mine[@]}" &
  pids+=($!)
done
wait "${pids[@]}"
left=0
for c in "${todo[@]}"; do [ -s "$OUT/out/vp_draws_$c.json" ] || left=$((left + 1)); done
if [ $left -eq 0 ]; then
  $NOMPI $DRV readme --out "$OUT"
  aoed_log "STAGE run complete for this case list"
else
  aoed_log "STAGE run: $left cases unfinished (resubmit)"
fi

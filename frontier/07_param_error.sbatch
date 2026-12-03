#!/bin/bash
#SBATCH -J aoed07_perr
#SBATCH -A geo165
#SBATCH -p batch
#SBATCH -N 16
#SBATCH -t 02:00:00
#SBATCH -o %x-%j.out
# Time-integrated parameter errors (m_int_rel_err, mixed_obs/param_error.py) of the K^-1 d solutions of studies
# 2 and 3.  Needs the adjoint tree (phase 2 of the transfer: files/p2o_prior_4_reindex, m_true_reindex.h5,
# gamma_rstar_600_sensors.h5) and a passed frontier/00b_param_error_check.sbatch.  The solution ("y") files stay.
#   bash   frontier/07_param_error.sbatch seed   (login node): the Perlmutter values of the seeded designs
#                                                (mixed study: all; sweeps at alpha = 1: pressure-only designs,
#                                                which do not depend on alpha.  sweeps at 0.0154: seeded by 02 prep)
#   sbatch frontier/07_param_error.sbatch        every design without an error yet, in chunks of MAXD designs:
#                                                sweeps_a<alpha>/runs/param_errors_f<job>_<i>.json and
#                                                mixed_obs_a<alpha>/param_errors_f<job>_<i>.json
#                                                (WHAT="sweeps paired mixed", ALPHAS="0.0154 1" restrict it;
#                                                paired = the paired-noise runs, sweeps_paired_noise_a<alpha>)
# Restartable: a chunk interrupted by the time limit leaves no output and is redone by the next job.  One pass over
# the tree (4.9 TB) per chunk.  Afterwards: the collect stages of 02_sweeps and 03_mixed.
set -uo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}" && source frontier/env.sh
STAGE=${1:-${STAGE:-run}}
WHAT=${WHAT:-"sweeps paired mixed"}
ALPHAS=${ALPHAS:-"0.0154 1"}
MAXD=${MAXD:-1500}
O=$AOED_DATA_ROOT/files/lagr_oed
NN=${SLURM_NNODES:-1}
mkdir -p "$AOED_RESULTS/logs"
exec > >(tee -a "$AOED_RESULTS/logs/07_param_error_${STAGE}_${SLURM_JOB_ID:-login}.log") 2>&1
NOMPI="env AOED_NO_MPI_PREIMPORT=1 python -u"

if [ "$STAGE" = seed ]; then
  for a in $ALPHAS; do
    M=$AOED_RESULTS/mixed_obs_a$a
    [ "$a" = 1 ] && src=$O/mixed_obs || src=$O/mixed_obs_a0154
    for f in "$src"/param_errors*.json; do
      [ -e "$f" ] && [ ! -e "$M/param_errors_pm_$(basename "$f")" ] && cp -p "$f" "$M/param_errors_pm_$(basename "$f")" && \
        aoed_log "seeded $M/param_errors_pm_$(basename "$f")"
    done
  done
  for a in $ALPHAS; do
    [ "$a" = 0.0154 ] && continue
    $NOMPI - "$O/sweeps/runs" "$AOED_RESULTS/sweeps_a$a/runs/param_errors_pm_pressure_only.json" <<'PY'
import glob, json, os, sys
src, out = sys.argv[1:3]
errs = {}
for f in sorted(glob.glob(f"{src}/param_errors_*.json")):
    errs.update({k: v for k, v in json.load(open(f))["errors"].items() if "_VP" not in k and "_PV_" not in k})
meta = {"note": "pressure-only designs (independent of the velocity noise ratio) from the Perlmutter sweeps", "source": src}
with open(out + ".tmp", "w") as fh:
    json.dump({"meta": meta, "errors": errs}, fh, indent=1)
os.replace(out + ".tmp", out)
print(f"{len(errs)} pressure-only designs -> {out}")
PY
  done
  aoed_log "STAGE seed complete"; exit 0
fi

aoed_is_done param_error_check || { echo "run frontier/00b_param_error_check.sbatch first"; exit 1; }
for w in $WHAT; do
  for a in $ALPHAS; do
    case $w in
      sweeps) D=$AOED_RESULTS/sweeps_a$a/runs; L=$AOED_RESULTS/sweeps_a$a/logs/perr; G=("$D/*/y/*.json");;
      mixed)  D=$AOED_RESULTS/mixed_obs_a$a;   L=$D/logs/perr;                      G=("$D/runs/*/*.json");;
      paired) D=$AOED_RESULTS/sweeps_paired_noise_a$a/runs; L=$AOED_RESULTS/sweeps_paired_noise_a$a/logs/perr
              G=("$D/*/y/*.json"); [ -d "$D" ] || continue;;
      *) echo "WHAT: sweeps | mixed | paired"; exit 1;;
    esac
    mkdir -p "$L"
    lists=$($NOMPI frontier/tools/perr_chunks.py --done "$D/param_errors*.json" --max-designs "$MAXD" \
            --out-prefix "$L/param_errors_f${SLURM_JOB_ID:-x}" "${G[@]}") || { aoed_log "chunk lists failed ($w, $a)"; continue; }
    for l in $lists; do
      out=$D/$(basename "${l%.list}").json
      aoed_log "param_error $w alpha=$a: $(wc -l < "$l") branch files -> $out"
      aoed_srun "$NN" $AOED_PY mixed_obs/param_error.py --threads ${PE_THREADS:-7} --out "$out" $(cat "$l") \
        > "${l%.list}.log" 2>&1
      aoed_log "  exit $? $(tail -1 "${l%.list}.log")"
    done
  done
done
aoed_log "STAGE $STAGE finished (resubmit until no chunk is left; then the collect stages of 02 and 03)"

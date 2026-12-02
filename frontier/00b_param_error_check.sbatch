#!/bin/bash
#SBATCH -J aoed00b_perr
#SBATCH -A geo165
#SBATCH -p batch
#SBATCH -q debug
#SBATCH -N 2
#SBATCH -t 00:45:00
#SBATCH -o %x-%j.out
# One-time check of mixed_obs/param_error.py on this site (needs the adjoint tree files/p2o_prior_4_reindex,
# m_true_reindex.h5 and gamma_rstar_600_sensors.h5): recompute the time-integrated parameter errors of two
# stored branches of the Perlmutter mixed study at alpha = 0.0154 (Eulerian 256 s, Lagrangian 420 s with
# velocity) and compare with lagr_oed/mixed_obs_a0154/param_errors.json (agreement about 1e-5 relative: fp32 FFT; limit 3e-5).
# One pass over the tree (4.9 TB): I/O bound.  Submit from the repository root.
set -uo pipefail
cd "$SLURM_SUBMIT_DIR" && source frontier/env.sh
V=$AOED_RESULTS/validate
M=$AOED_DATA_ROOT/files/lagr_oed/mixed_obs_a0154
mkdir -p "$V" "$AOED_RESULTS/logs"
exec > >(tee -a "$AOED_RESULTS/logs/00b_param_error_${SLURM_JOB_ID}.log") 2>&1
aoed_log "param_error.py on $SLURM_NNODES nodes"
aoed_srun "$SLURM_NNODES" $AOED_PY mixed_obs/param_error.py --threads ${PE_THREADS:-14} --out "$V/param_errors_check.json" \
  "$M/runs/eul_nt256/A_adhoc175__first.json" "$M/runs/lag_nt420/A_adhoc175__gV_aqoi.json" > "$V/param_error_check.log" 2>&1
aoed_log "  exit $?"; tail -4 "$V/param_error_check.log"
AOED_NO_MPI_PREIMPORT=1 python -u frontier/tools/check_param_error.py --new "$V/param_errors_check.json" \
  --ref "$M/param_errors.json" --rtol 3e-5 | tee "$V/param_error_check.txt"
rc=${PIPESTATUS[0]}
[ $rc -eq 0 ] && aoed_done param_error_check
aoed_log "exit $rc"
exit $rc

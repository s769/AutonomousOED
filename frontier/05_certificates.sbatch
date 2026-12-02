#!/bin/bash
#SBATCH -J aoed05_cert
#SBATCH -A geo165
#SBATCH -p batch
#SBATCH -N 2
#SBATCH -t 02:00:00
#SBATCH -o %x-%j.out
# Study 5: optimality certificates (frontier/README.md, study 5; math in lagrangian/CERTIFICATES.md).
#   sbatch frontier/05_certificates.sbatch                         STAGE=prefix: the standard-D submodular bound
#                                                                  U(S) at EVERY prefix (stride 1) of the 420 s D
#                                                                  designs, pressure-only and _VP at alpha = 1, and
#                                                                  the alpha = 0.0154 _VP re-selections at 0.0154
#   sbatch --export=ALL,STAGE=tighten frontier/05_certificates.sbatch   alpha = 0.0154: relaxation lower bounds
#                                                                  (certify_relax_lower.py) and the off-path local
#                                                                  search for U(S) (certify_udescent.py), both now
#                                                                  with --vel-noise-ratio
# Restartable: certify_designs.py skips finished designs (use a fresh --out-dir per alpha), relax_lower skips
# finished (design, m), udescent rewrites its JSON after every step.
# Output: $AOED_RESULTS/certificates_a<alpha>/{runs_stride1,relax_lower,udescent} (layout of lagr_oed/certificates).
set -uo pipefail
cd "$SLURM_SUBMIT_DIR" && source frontier/env.sh
aoed_is_done validate || { echo "run frontier/00_validate.sbatch first"; exit 1; }
STAGE=${STAGE:-prefix}
O=$AOED_DATA_ROOT/files/lagr_oed
NN=$SLURM_NNODES
mkdir -p "$AOED_RESULTS/logs"
exec > >(tee -a "$AOED_RESULTS/logs/05_cert_${STAGE}_${SLURM_JOB_ID}.log") 2>&1
C1=$AOED_RESULTS/certificates_a1
C2=$AOED_RESULTS/certificates_a0.0154
mkdir -p "$C1/logs" "$C2/logs"

if [ "$STAGE" = prefix ]; then
  for d in doptimal_eul_nt420 doptimal_lag_nt420 doptimal_eul_nt420_VP doptimal_lag_nt420_VP; do
    aoed_log "U(S) at every prefix: $d (alpha 1)"
    aoed_srun "$NN" $AOED_PY lagrangian/certify_designs.py --design $d --designs-dir "$O/designs" \
      --out-dir "$C1/runs_stride1" --stride 1 --full-stride 25 >> "$C1/logs/prefix_$d.log" 2>&1
  done
  for d in doptimal_eul_nt420_VP doptimal_lag_nt420_VP; do
    aoed_log "U(S) at every prefix: $d (alpha 0.0154 re-selection)"
    aoed_srun "$NN" $AOED_PY lagrangian/certify_designs.py --design $d --designs-dir "$O/alpha0154/designs" \
      --out-dir "$C2/runs_stride1" --stride 1 --full-stride 25 --vel-noise-ratio 0.0154 >> "$C2/logs/prefix_$d.log" 2>&1
  done
fi

if [ "$STAGE" = tighten ]; then
  VP="doptimal_eul_nt256_VP doptimal_lag_nt256_VP doptimal_eul_nt420_VP doptimal_lag_nt420_VP"
  GOAL="aqoi_eul_nt256_VP aqoi_lag_nt256_VP qoi_eul_nt256_VP qoi_lag_nt256_VP aqoi_eul_nt420_VP aqoi_lag_nt420_VP qoi_eul_nt420_VP qoi_lag_nt420_VP"
  aoed_log "relaxation lower bounds at alpha 0.0154"
  aoed_srun "$NN" $AOED_PY lagrangian/certify_relax_lower.py --designs $VP $GOAL --designs-dir "$O/alpha0154/designs" \
    --runs-dir "$O/alpha0154/certificates/runs" --out-dir "$C2/relax_lower" --vel-noise-ratio 0.0154 \
    >> "$C2/logs/relax_lower.log" 2>&1
  for d in $VP; do
    aoed_log "U(S) local search $d at alpha 0.0154"
    aoed_srun "$NN" $AOED_PY lagrangian/certify_udescent.py --design $d --designs-dir "$O/alpha0154/designs" \
      --runs-dir "$O/alpha0154/certificates/runs" --out-dir "$C2/udescent" --vel-noise-ratio 0.0154 \
      >> "$C2/logs/udescent_$d.log" 2>&1
  done
fi
aoed_log "STAGE $STAGE finished"

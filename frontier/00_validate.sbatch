#!/bin/bash
#SBATCH -J aoed00_validate
#SBATCH -A geo165
#SBATCH -p batch
#SBATCH -q debug
#SBATCH -N 1
#SBATCH -t 01:00:00
#SBATCH -o %x-%j.out
# Gate for everything else: nothing from studies 01-06 is trusted until this prints "VALIDATION PASS" and
# $AOED_RESULTS/validate/PASS exists.  Submit from the repository root:  sbatch frontier/00_validate.sbatch
#   0. transferred files: present with the recorded sizes (sha256 of the small ones)
#   1. synthetic GPU self-test (no data): fp64 linear algebra GPU vs CPU, both greedy engines vs brute force
#   2. eval_sets (fp64 block greedy, flat operators) on 3 stored designs at alpha = 1 and 0.0154: D, goal A,
#      goal D and the realised QoI errors at k = 175 against the Perlmutter values
#   3. cross_eval_gpu (2-D operators) on 2 designs at alpha = 1 and one at alpha = 0.0154: D and goal A at k = 175
# Restartable (finished pieces are skipped); cost about 0.5 node-hours (estimate).
set -uo pipefail
cd "$SLURM_SUBMIT_DIR" && source frontier/env.sh
V=$AOED_RESULTS/validate
O=$AOED_DATA_ROOT/files/lagr_oed
REF=$AOED_TRANSFER/validation_reference.json
mkdir -p "$V" "$AOED_RESULTS/logs"
exec > >(tee -a "$AOED_RESULTS/logs/00_validate_${SLURM_JOB_ID}.log") 2>&1
aoed_log "repo $AOED_REPO ($(git -C "$AOED_REPO" rev-parse --short HEAD 2>/dev/null)), data $AOED_DATA_ROOT"

aoed_log "0. transfer check"
AOED_NO_MPI_PREIMPORT=1 python -u frontier/tools/verify_transfer.py --checksums "$AOED_TRANSFER/checksums_phase1.tsv" \
  --root "$AOED_DATA_ROOT" > "$V/transfer_check.txt" 2>&1
tail -3 "$V/transfer_check.txt"

aoed_log "1. synthetic self-test on one GCD"
[ "$(cat "$V/selftest.status" 2>/dev/null)" = PASS ] || \
  aoed_srun_n 1 1 $AOED_PY frontier/validate.py selftest --status "$V/selftest.status" > "$V/selftest.log" 2>&1
tail -2 "$V/selftest.log"

aoed_log "1b. GPU binding: one device per rank, distinct devices on a node"
aoed_srun 1 $AOED_PY frontier/tools/gpu_binding_check.py --status "$V/binding.status" > "$V/binding.log" 2>&1
cat "$V/binding.log"

aoed_log "2. eval_sets at alpha = 1 and 0.0154"
AOED_NO_MPI_PREIMPORT=1 python -u frontier/validate.py specs --ref "$REF" --out "$V"
for a in 1 0.0154; do
  aoed_srun 1 $AOED_PY mixed_obs/eval_sets.py --spec "$V/spec_eval.json" --out "$V/eval_a$a" --group-size 2 \
    --vel-noise-ratio $a --tag "" > "$V/eval_a$a.log" 2>&1
  tail -1 "$V/eval_a$a.log"
done

aoed_log "3. cross_eval_gpu (2-D operators)"
aoed_srun_n 1 4 $AOED_PY lagrangian/cross_eval_gpu.py --designs-dir "$O/designs" --out-dir "$V/xeval_a1" --ks 175 \
  --tags lag_nt256 eul_nt256_VP --objectives doptimal aqoi --only aqoi_lag_nt256 aqoi_eul_nt256_VP \
  > "$V/xeval_a1.log" 2>&1
aoed_srun_n 1 2 $AOED_PY lagrangian/cross_eval_gpu.py --designs-dir "$O/alpha0154/designs" --out-dir "$V/xeval_a0.0154" \
  --ks 175 --tags eul_nt256_VP --objectives doptimal aqoi --only aqoi_eul_nt256_VP --vel-noise-ratio 0.0154 \
  > "$V/xeval_a0.0154.log" 2>&1

aoed_log "4. compare with the Perlmutter references"
AOED_NO_MPI_PREIMPORT=1 python -u frontier/validate.py compare --ref "$REF" --dir "$V"
rc=$?
grep -q "0 problems" "$V/transfer_check.txt" || { aoed_log "transfer check FAILED (see $V/transfer_check.txt)"; rc=1; }
[ "$(cat "$V/binding.status" 2>/dev/null)" = PASS ] || { aoed_log "GPU binding check FAILED (see $V/binding.log)"; rc=1; }
[ $rc -eq 0 ] && aoed_done validate
aoed_log "exit $rc"
exit $rc

#!/bin/bash
#SBATCH -J aoed14_cert64
#SBATCH -A geo165
#SBATCH -p batch
#SBATCH -N 2
#SBATCH -t 02:00:00
#SBATCH -o %x-%j.out
# Round 2 of study 5: the certificates round 1 computed for a stored design (frontier/05_certificates.sbatch), for
# its fp64 re-selection (manifest entries with "differs" true), same drivers and options.  Which design gets which
# (frontier/tools/fp64_round2.py cert-plan; math in lagrangian/CERTIFICATES.md):
#   prefix   standard-D submodular bound U(S) at EVERY prefix (certify_designs.py --stride 1 --full-stride 25):
#            fp64 counterparts of doptimal_{eul,lag}_nt420[_VP] (alpha 1) and of the alpha = 0.0154 re-selections
#            doptimal_{eul,lag}_nt420_VP (at 0.0154)
#   stride5  certify_designs.py --stride 5 at 0.0154 (the input that round 1 took from the Perlmutter runs) for
#   relax    certify_relax_lower.py, {doptimal,aqoi,qoi}_*_VP re-selections at 0.0154, and
#   udescent certify_udescent.py, doptimal_*_VP re-selections at 0.0154
#   sbatch frontier/14_certificates_fp64.sbatch                          STAGE=prefix
#   sbatch --export=ALL,STAGE=tighten frontier/14_certificates_fp64.sbatch   stride5, relax, udescent (alpha 0.0154)
#   bash   frontier/14_certificates_fp64.sbatch summary                  (login node): fp64_vs_stored.csv, README.md
# Inside certificates2_a<alpha>/ the files carry the STORED names (the drivers parse objective and setup from the
# name); designs/<stored name>.txt is the fp64 design (copied from the manifest).  Restartable: certify_designs.py
# and certify_relax_lower.py skip finished work, udescent is skipped after a completed run (marker file).
# Manifest: AOED_FP64_MANIFEST (default $AOED_RESULTS/fp64_reselect2/manifest.json).
# Output: $OUT2/certificates2_a<alpha>/{designs,runs_stride1,runs,relax_lower,udescent,logs}, OUT2=$AOED_RESULTS.
set -uo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}" && source frontier/env.sh
STAGE=${1:-${STAGE:-prefix}}
NN=${SLURM_NNODES:-1}
MAN=${AOED_FP64_MANIFEST:-$AOED_RESULTS/fp64_reselect2/manifest.json}
OUT2=${OUT2:-$AOED_RESULTS}
mkdir -p "$AOED_RESULTS/logs"
exec > >(tee -a "$AOED_RESULTS/logs/14_cert_fp64_${STAGE}_${SLURM_JOB_ID:-login}.log") 2>&1
NOMPI="env AOED_NO_MPI_PREIMPORT=1 python -u"
[ -s "$MAN" ] || { aoed_log "no manifest $MAN"; exit 1; }
if [ "$STAGE" = summary ]; then
  $NOMPI frontier/tools/fp64_round2.py readme-cert --manifest "$MAN" --root "$OUT2"
  exit $?
fi
aoed_is_done validate || { echo "run frontier/00_validate.sbatch first"; exit 1; }
plan=$($NOMPI frontier/tools/fp64_round2.py cert-plan --manifest "$MAN" --root "$OUT2") || { aoed_log "cert-plan failed"; exit 1; }
tasks() { echo "$plan" | awk -v t="$1" '$1 == t {print $2, $3}'; }   # tasks TASK -> "alpha design" lines
vnr() { [ "$1" = 1 ] || echo "--vel-noise-ratio $1"; }                # round 1 passed no ratio at alpha 1

if [ "$STAGE" = prefix ]; then
  while read -r a d; do
    [ -n "$d" ] || continue
    C=$OUT2/certificates2_a$a; mkdir -p "$C/logs"
    aoed_log "U(S) at every prefix: fp64 $d (alpha $a)"
    aoed_srun "$NN" $AOED_PY lagrangian/certify_designs.py --design $d --designs-dir "$C/designs" \
      --out-dir "$C/runs_stride1" --stride 1 --full-stride 25 $(vnr $a) >> "$C/logs/prefix_$d.log" 2>&1
    aoed_log "  exit $?"
  done <<< "$(tasks prefix)"
fi

if [ "$STAGE" = tighten ]; then
  while read -r a d; do
    [ -n "$d" ] || continue
    C=$OUT2/certificates2_a$a; mkdir -p "$C/logs"
    aoed_log "stride-5 certificate run (input of relax / udescent): fp64 $d (alpha $a)"
    aoed_srun "$NN" $AOED_PY lagrangian/certify_designs.py --design $d --designs-dir "$C/designs" \
      --out-dir "$C/runs" $(vnr $a) >> "$C/logs/stride5_$d.log" 2>&1
    aoed_log "  exit $?"
  done <<< "$(tasks stride5)"
  for a in 0.0154; do
    C=$OUT2/certificates2_a$a
    R=$(tasks relax | awk -v a=$a '$1 == a {print $2}' | tr '\n' ' ')
    if [ -n "${R// /}" ]; then
      aoed_log "relaxation lower bounds at alpha $a: $R"
      aoed_srun "$NN" $AOED_PY lagrangian/certify_relax_lower.py --designs $R --designs-dir "$C/designs" \
        --runs-dir "$C/runs" --out-dir "$C/relax_lower" $(vnr $a) >> "$C/logs/relax_lower.log" 2>&1
      aoed_log "  exit $?"
    fi
  done
  while read -r a d; do
    [ -n "$d" ] || continue
    C=$OUT2/certificates2_a$a
    [ -e "$C/udescent/.done_$d" ] && continue
    aoed_log "U(S) local search fp64 $d at alpha $a"
    aoed_srun "$NN" $AOED_PY lagrangian/certify_udescent.py --design $d --designs-dir "$C/designs" \
      --runs-dir "$C/runs" --out-dir "$C/udescent" $(vnr $a) >> "$C/logs/udescent_$d.log" 2>&1
    rc=$?; aoed_log "  exit $rc"
    [ $rc = 0 ] && touch "$C/udescent/.done_$d"
  done <<< "$(tasks udescent)"
fi
aoed_log "STAGE $STAGE finished"

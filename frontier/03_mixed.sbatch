#!/bin/bash
#SBATCH -J aoed03_mixed
#SBATCH -A geo165
#SBATCH -p batch
#SBATCH -N 8
#SBATCH -t 02:00:00
#SBATCH -o %x-%j.out
# Study 3: mixed pressure / velocity designs at alpha = 1 and 0.0154 (frontier/README.md, study 3).
#   bash   frontier/03_mixed.sbatch prep        (login node): extended specs per setup and seeding with the
#                                               Perlmutter runs (lagr_oed/mixed_obs = alpha 1, mixed_obs_a0154)
#   sbatch frontier/03_mixed.sbatch             STAGE=bases: 175-sensor bases (adhoc, doptimal, aqoi, + qoi,
#                                               aoptimal designs; goal-D rule for every base) and B_full600
#                                               (velocity at all 600, pressure subset to n = 600, 3 random orders)
#   sbatch --export=ALL,ALPHAS=1,SETUPS=lag_nt420,GSEL=A frontier/03_mixed.sbatch   one alpha, setup and part of the
#                                               bases only (GSEL=A | B | B600): separate jobs side by side
#   sbatch -N 16 --export=ALL,STAGE=a600 frontier/03_mixed.sbatch   A_full600 (pressure at all 600, velocity
#                                               subset to n = 600): W is (1200 x 420)^2 x 8 B = 2.0 TB at the end,
#                                               ~16 GB per GCD on 16 nodes
#   sbatch -N 1 --export=ALL,STAGE=b0 frontier/03_mixed.sbatch      velocity only at all 600 (CPU, both alpha)
#   bash   frontier/03_mixed.sbatch collect     (login node): mixed_obs_results.csv, curves, summary per alpha
# Restartable (run_study.py skips finished branches).  Output: $AOED_RESULTS/mixed_obs_a<alpha>/{specs,runs,...}.
set -uo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}" && source frontier/env.sh
STAGE=${1:-${STAGE:-bases}}
# The batched fp64 Cholesky of the candidate blocks (block_greedy.scores) ends in "HIP error: illegal memory
# access" at a fixed pick of A_full600 at alpha = 0.0154, 420 s (reproducible; the non-batched routine is fine):
# rocm_compat.py then factorises the batch one matrix at a time.
export AOED_CHOL_LOOP=${AOED_CHOL_LOOP:-1}
O=$AOED_DATA_ROOT/files/lagr_oed
NN=${SLURM_NNODES:-1}
ALPHAS=${ALPHAS:-"0.0154 1"}
SETUPS=${SETUPS:-"eul_nt420 lag_nt420 eul_nt256 lag_nt256"}
mkdir -p "$AOED_RESULTS/logs"
exec > >(tee -a "$AOED_RESULTS/logs/03_mixed_${STAGE}_${SLURM_JOB_ID:-login}.log") 2>&1
NOMPI="env AOED_NO_MPI_PREIMPORT=1 python -u"
src_of() { [ "$1" = 1 ] && echo "$O/mixed_obs/runs" || echo "$O/mixed_obs_a0154/runs"; }

if [ "$STAGE" = prep ]; then
  for a in $ALPHAS; do
    M=$AOED_RESULTS/mixed_obs_a$a; mkdir -p "$M/specs"
    for t in $SETUPS; do
      # suffix _n600: the full-600 branches to 600 channels never collide with the 300-channel Perlmutter ones
      $NOMPI mixed_obs/make_specs.py $t --out "$M/specs/study_$t.json" --with-a600 --b600-budget 600 \
        --n-random-600 3 --suffix-600 _n600 --base-objs doptimal,aqoi,qoi,aoptimal --goal-d-all
    done
    $NOMPI frontier/tools/seed_results.py mixed "$(src_of $a)" "$M/runs"
  done
  aoed_log "STAGE prep complete"; exit 0
fi

rs() {  # rs ALPHA SETUP NODES GROUPS
  local a=$1 t=$2 nn=$3 groups=$4 M=$AOED_RESULTS/mixed_obs_a$1
  mkdir -p "$M/logs"
  aoed_log "run_study alpha=$a $t on $nn nodes, groups $groups"
  aoed_srun "$nn" $AOED_PY mixed_obs/run_study.py --setup $t --spec "$M/specs/study_$t.json" --out "$M/runs/$t" \
    --vel-noise-ratio $a ${groups:+--groups $groups} ${BRSEL:+--branches ${BRSEL//:/,}} \
    >> "$M/logs/study_${t}_${SLURM_JOB_ID}.log" 2>&1
  aoed_log "  exit $?"
}

if [ "$STAGE" = bases ]; then
  # GSEL=A | B | B600 restricts the pass to the A_* groups, the B_* groups without B_full600, or B_full600, so that
  # one setup can run as three jobs side by side (the branch files are per group; never two jobs on the same part)
  case ${GSEL:-all} in A) gsel='^A_';; B) gsel='^B_(?!full600)';; B600) gsel='^B_full600';; *) gsel='.';; esac
  for a in $ALPHAS; do
    for t in $SETUPS; do
      g=$(python -c "import json,re,sys; print(','.join(x['name'] for x in json.load(open(sys.argv[1]))['groups'] if x['name'] != 'A_full600' and re.search(sys.argv[2], x['name'])))" \
          "$AOED_RESULTS/mixed_obs_a$a/specs/study_$t.json" "$gsel")
      [ -n "$g" ] && rs $a $t "$NN" "$g"
    done
  done
fi

# BRSEL=name:name restricts a pass to these branches (run_study.py --branches), e.g. to run the seven A_full600
# branches of one setup as several jobs at once; every job rebuilds the forced phase.
if [ "$STAGE" = a600 ]; then
  for a in $ALPHAS; do for t in $SETUPS; do rs $a $t "$NN" A_full600; done; done
fi

if [ "$STAGE" = b0 ]; then
  for a in $ALPHAS; do
    for t in $SETUPS; do
      M=$AOED_RESULTS/mixed_obs_a$a
      [ -e "$M/runs/$t/B0__all600V.json" ] && continue
      nt=${t#*_nt}
      srun -u -N 1 -n 1 -c 56 $NOMPI mixed_obs/velocity_all600.py --nt $nt --out "$M/runs/$t" --setup $t \
        --vel-noise-ratio $a >> "$M/logs/b0.log" 2>&1
    done
  done
fi

if [ "$STAGE" = collect ]; then
  for a in $ALPHAS; do
    M=$AOED_RESULTS/mixed_obs_a$a
    errs=$(ls "$M"/param_errors*.json 2>/dev/null)
    $NOMPI mixed_obs/collect.py --runs "$M/runs" --errors $errs --out "$M" && \
      $NOMPI mixed_obs/summarize.py "$M/mixed_obs_results.csv" --out "$M/summary.md"
  done
fi
aoed_log "STAGE $STAGE finished"

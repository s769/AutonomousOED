#!/bin/bash
# Collect every study's tables and write the return-transfer batch (Frontier -> Perlmutter).  Login node, CPU:
#
#     bash frontier/99_collect_and_return.sh
#
# Runs the collect steps (01 compare, 02 / 03 collect, 04 merge), then writes $AOED_RESULTS/return_transfer.batch:
# one recursive line per study directory, destination lagr_oed/frontier_results/<study>/ on Perlmutter scratch.
# Studies whose directory does not exist are left out.  Then (see README, "Return transfer"):
#     globus transfer "$OLCF" "$NERSC" --batch $AOED_RESULTS/return_transfer.batch --sync-level checksum \
#         --label "cascadia frontier results" --notify on
set -uo pipefail
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
cd "$here/.." && source frontier/env.sh
DEST_PM=${DEST_PM:-/pscratch/sd/s/skw/CDS_SHARED/mw-mesh-420s/files/lagr_oed/frontier_results}
NOMPI="env AOED_NO_MPI_PREIMPORT=1 python -u"
R=$AOED_RESULTS

[ -d "$R/fp64_reselect/runs" ] && mkdir -p "$R/fp64_reselect/compare" && $NOMPI frontier/tools/fp64_reselect.py compare --runs "$R/fp64_reselect/runs" \
  --out "$R/fp64_reselect/compare" --vp "$R/fp64_reselect/vp" > "$R/fp64_reselect/compare/summary.txt" 2>&1
ls -d "$R"/sweeps_a* >/dev/null 2>&1 && bash frontier/02_sweeps.sbatch collect
ls -d "$R"/mixed_obs_a* >/dev/null 2>&1 && bash frontier/03_mixed.sbatch collect
for a in 0.0154 1; do [ -d "$R/xeval_a$a" ] && ALPHA=$a bash frontier/04_xeval.sbatch merge; done

out=$R/return_transfer.batch
DIRS=(validate fp64_reselect sweeps_a0.0154 sweeps_a1 sweeps_paired_noise_a0.0154 sweeps_paired_noise_a1 paired_noise
      mixed_obs_a0.0154 mixed_obs_a1 xeval_a0.0154 xeval_a1 certificates_a1 certificates_a0.0154 disp_goal logs)
{
  echo "# globus transfer --batch input: Frontier results -> Perlmutter $DEST_PM (made $(date -Is))"
  echo "# git $(git -C "$AOED_REPO" rev-parse HEAD 2>/dev/null)"
  for d in "${DIRS[@]}"; do
    [ -d "$R/$d" ] && echo "--recursive \"$R/$d/\" \"$DEST_PM/$d/\""
  done
} > "$out"
# sizes, so that the Perlmutter side can check the space before starting
for d in "${DIRS[@]}"; do [ -d "$R/$d" ] && du -sh "$R/$d"; done > "$R/return_transfer.sizes" 2>/dev/null
cat "$out"
echo "sizes: $R/return_transfer.sizes"

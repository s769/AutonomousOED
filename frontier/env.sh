# Environment for the Cascadia OED studies on OLCF Frontier.  Source it (every frontier/*.sbatch does):
#
#     source frontier/env.sh
#
# Everything can be overridden by exporting the variable before sourcing.  Items marked UNVERIFIED were taken
# from the OLCF documentation (frontier/README.md, "OLCF facts") but have not been run on Frontier by us.

# --- project and locations --------------------------------------------------------------------------------
export AOED_PROJECT=${AOED_PROJECT:-geo165}
# data root = the destination of the Globus transfer; aoed_paths.py redirects every hard-coded Perlmutter
# path to $AOED_DATA_ROOT/{files,files/lagr_oed,mesh_generation}
export AOED_DATA_ROOT=${AOED_DATA_ROOT:-/lustre/orion/${AOED_PROJECT}/proj-shared/cascadia_oed}
export AOED_RESULTS=${AOED_RESULTS:-$AOED_DATA_ROOT/results}          # results/<study>/ (layout as on Perlmutter)
export AOED_TRANSFER=${AOED_TRANSFER:-$AOED_DATA_ROOT/frontier_transfer}  # validation_reference.json, checksums
export AOED_REPO=${AOED_REPO:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}
# conda environment (frontier/setup_env.sh builds it).  /ccs/proj is not purged (Orion purges after 90 days);
# OLCF notes that environments on NFS start more slowly than on Orion (UNVERIFIED how much it matters here).
export AOED_ENV=${AOED_ENV:-/ccs/proj/${AOED_PROJECT}/${USER}/envs/aoed-frontier}

# --- modules (UNVERIFIED combination: OLCF PyTorch guide uses PrgEnv-gnu/8.7.0 + cpe/26.03 + rocm/7.1.1;
#     its mpi4py / h5py guide uses PrgEnv-gnu/8.6.0).  Set AOED_MODULES to replace the whole list.
: "${AOED_MODULES:=PrgEnv-gnu/8.7.0 cpe/26.03 miniforge3/23.11.0-0 rocm/7.1.1 craype-accel-amd-gfx90a}"
if command -v module >/dev/null 2>&1; then
  module load $AOED_MODULES >/dev/null 2>&1 || echo "env.sh: WARNING: module load $AOED_MODULES failed" >&2
fi
export LD_LIBRARY_PATH=${CRAY_LD_LIBRARY_PATH:-}:${LD_LIBRARY_PATH:-}

# --- python -----------------------------------------------------------------------------------------------
if [ -d "$AOED_ENV" ]; then
  # conda activate inside batch jobs: OLCF notes the environment is deactivated at job start
  if command -v conda >/dev/null 2>&1; then
    eval "$(conda shell.bash hook)" 2>/dev/null && conda activate "$AOED_ENV" 2>/dev/null
  fi
  export PATH=$AOED_ENV/bin:$PATH
fi
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 HDF5_USE_FILE_LOCKING=FALSE
export PYTHONPATH=$AOED_REPO${PYTHONPATH:+:$PYTHONPATH}

# --- GPU / runtime ----------------------------------------------------------------------------------------
# allocator: the code sets PYTORCH_CUDA_ALLOC_CONF with expandable_segments when it is unset.  ROCm does not
# support expandable segments (torch 2.10.0+rocm7.1 on MI250X: "expandable_segments not supported on this
# platform", one warning per rank), so both variables are set here without it.
export PYTORCH_HIP_ALLOC_CONF=${PYTORCH_HIP_ALLOC_CONF:-garbage_collection_threshold:0.5}
export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-$PYTORCH_HIP_ALLOC_CONF}
# MIOpen disk cache on node-local /tmp (OLCF PyTorch guide; MIOpen is not used by this code, harmless)
export MIOPEN_USER_DB_PATH=${MIOPEN_USER_DB_PATH:-/tmp/miopen-$USER-${SLURM_JOB_ID:-0}}
export MIOPEN_CUSTOM_CACHE_DIR=$MIOPEN_USER_DB_PATH
mkdir -p "$MIOPEN_USER_DB_PATH" 2>/dev/null || true
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-7}
# no core files: jobs run from the repository (home directory, small quota); a GPU fault writes several GB
ulimit -c 0 2>/dev/null || true
export AOED_IO_THREADS=${AOED_IO_THREADS:-16}   # preads in flight per rank on the flat K (Perlmutter: 48 at 32 cores/rank)
# Orion keeps large files on its disk tier: the scattered small preads of mixed_obs/channel_ops.py stall under
# Lustre readahead (measured: 2 to 15 s per block row; 0.2 s with these two settings)
export AOED_FADV_RANDOM=${AOED_FADV_RANDOM:-1}     # no kernel readahead on the flat K / B descriptors
export AOED_MAX_GAP=${AOED_MAX_GAP:-16}            # sensors closer than this share one pread (code default 4)
# select_velocity.py (also cross_eval_gpu / certificates through it): walk the fp32 triangles in column panels, the
# GEMM operand layout rocBLAS runs fast in fp64 (MI210, ahist nt=420, k = 100: score 0.41 -> 0.26 s per candidate;
# same products, only the fp64 summation order changes; the stored factor is unchanged)
export AOED_SV_COL_PANELS=${AOED_SV_COL_PANELS:-1}
# AOED_SV_E0_F64=1 (not set here; cross_eval_gpu --e0-double does the same for one run): goal-objective solve
# E0 = Lt^-1 (s Bt) in fp64 arithmetic on the fp32 storage.  The fp32 solve is the less accurate part of goal D in
# the pressure-only setups (frontier/11_goalD_recheck.sbatch); off by default so that selections are unchanged.
# The default Orion layout keeps the first 128 GiB of a large file on ONE disk OST (8 beyond): 64 ranks reading
# the flat K operators saturate it.  work_striped/ holds 64-stripe copies (frontier/tools/make_striped_copies.sh, compared
# byte for byte with the inputs; VERIFIED is written only then).  The inputs themselves are never modified.
if [ -z "${AOED_KFLAT_DIR:-}" ] && [ -f "$AOED_DATA_ROOT/work_striped/VERIFIED" ]; then
  export AOED_KFLAT_DIR=$AOED_DATA_ROOT/work_striped
fi
export PMI_MMAP_SYNC_WAIT_TIME=${PMI_MMAP_SYNC_WAIT_TIME:-900}

# --- launch helpers ---------------------------------------------------------------------------------------
# One rank per GCD, 7 cores each (core 0 of every L3 region is reserved by low-noise mode), the GCD closest to
# the cores; each rank sees one device, numbered 0 (OLCF Frontier user guide).
aoed_srun() {  # aoed_srun NODES PROGRAM ARGS...   (8 ranks per node)
  local nn=$1; shift
  srun -u -N "$nn" -n $((8 * nn)) -c 7 --gpus-per-task=1 --gpu-bind=closest --export=ALL "$@" </dev/null
}
aoed_srun_n() {  # aoed_srun_n NODES RANKS PROGRAM ARGS...   (fewer ranks, still one GCD each)
  local nn=$1 nr=$2; shift 2
  srun -u -N "$nn" -n "$nr" -c 7 --gpus-per-task=1 --gpu-bind=closest --export=ALL "$@" </dev/null
}
aoed_log() { echo "[$(date -Is)] $*"; }
# every python entry point goes through launch.py (mpi4py imported before torch; see launch.py)
export AOED_PY="python -u $AOED_REPO/frontier/launch.py"
# done markers: aoed_done NAME / aoed_is_done NAME (per results directory)
aoed_done() { mkdir -p "$AOED_RESULTS/.done"; date -Is > "$AOED_RESULTS/.done/$1"; }
aoed_is_done() { [ -e "$AOED_RESULTS/.done/$1" ]; }

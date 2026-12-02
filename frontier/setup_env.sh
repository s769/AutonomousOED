#!/bin/bash
# One-time build of the Python environment on a Frontier LOGIN node (needs internet; compute nodes have none).
#
#     bash frontier/setup_env.sh            # builds $AOED_ENV (default /ccs/proj/geo165/$USER/envs/aoed-frontier)
#
# Recipe from the OLCF documentation (PyTorch on Frontier; mpi4py / h5py pages).  UNVERIFIED as a combination:
# the PyTorch page pins PrgEnv-gnu/8.7.0, cpe/26.03, rocm/7.1.1, torch 2.10.0 (ROCm 7.1 wheels); the mpi4py page
# uses PrgEnv-gnu/8.6.0.  If a module version is gone, take the current ones from `module avail` and the OLCF
# PyTorch page, keeping torch's ROCm wheel version equal to the loaded rocm module.
# Parallel HDF5 is NOT needed: no script opens HDF5 with driver="mpio" (every rank reads with plain h5py or
# os.pread), so the serial h5py wheel is used.
set -euo pipefail
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
: "${AOED_PROJECT:=geo165}"
: "${AOED_ENV:=/ccs/proj/${AOED_PROJECT}/${USER}/envs/aoed-frontier}"
: "${TORCH_VERSION:=2.10.0}"
: "${TORCH_INDEX:=https://download.pytorch.org/whl/rocm7.1}"
: "${PYVER:=3.12}"

module load PrgEnv-gnu/8.7.0 cpe/26.03 miniforge3/23.11.0-0
export LD_LIBRARY_PATH=${CRAY_LD_LIBRARY_PATH:-}:${LD_LIBRARY_PATH:-}
mkdir -p "$(dirname "$AOED_ENV")"
if [ ! -x "$AOED_ENV/bin/python" ]; then
  conda create -y -p "$AOED_ENV" "python=$PYVER" -c conda-forge
fi
eval "$(conda shell.bash hook)"
conda activate "$AOED_ENV"
export PYTHONNOUSERSITE=1

# mpi4py against cray-mpich: build with the Cray compiler wrapper, ROCm NOT loaded (OLCF mpi4py page)
module unload rocm 2>/dev/null || true
MPICC="cc -shared" pip install --no-cache-dir --no-binary=mpi4py "mpi4py>=4.0"

# torch for ROCm (OLCF PyTorch page); then the rest
module load rocm/7.1.1 craype-accel-amd-gfx90a
pip install --no-cache-dir "torch==${TORCH_VERSION}" --index-url "$TORCH_INDEX"
pip install --no-cache-dir "numpy>=1.26,<3" "h5py>=3.10" pyyaml pytest pandas matplotlib

python - <<'EOF'
from mpi4py import MPI  # before torch (OLCF PyTorch page)
import torch, numpy, h5py
print("mpi4py", MPI.Get_library_version().splitlines()[0])
print("torch", torch.__version__, "hip", torch.version.hip, "gpu visible here:", torch.cuda.is_available())
print("numpy", numpy.__version__, "h5py", h5py.__version__)
EOF
echo "environment ready: $AOED_ENV  (next: sbatch frontier/00_validate.sbatch)"

#!/usr/bin/env python
"""Run a repository script with mpi4py imported before torch:  python frontier/launch.py SCRIPT.py ARGS...

The OLCF PyTorch guide reports that importing mpi4py after torch fails with recent PyTorch builds on Frontier
("try importing mpi4py before torch"); the scripts here import torch first and mpi4py inside main().  This
wrapper initialises MPI first (also for scripts that do not use MPI: harmless under srun), then runs SCRIPT as
__main__ with its own directory first on sys.path, as `python SCRIPT.py` would.
Set AOED_NO_MPI_PREIMPORT=1 to skip the pre-import (e.g. on a login node without srun).
After that it installs rocm_compat (replacements for GPU linear algebra that fails with the ROCm torch wheel;
a no-op on CUDA builds; AOED_ROCM_COMPAT=0 disables it).
"""
import os
import runpy
import sys

if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    if not os.environ.get("AOED_NO_MPI_PREIMPORT"):
        from mpi4py import MPI  # noqa: F401
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    if root not in sys.path:
        sys.path.append(root)
    if os.environ.get("AOED_ROCM_COMPAT", "1") != "0":
        import rocm_compat

        rocm_compat.install()
    script = os.path.abspath(sys.argv[1])
    sys.argv = sys.argv[1:]
    sys.path.insert(0, os.path.dirname(script))
    runpy.run_path(script, run_name="__main__")

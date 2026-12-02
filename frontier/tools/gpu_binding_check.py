#!/usr/bin/env python
"""Check the srun GPU binding used by frontier/env.sh (aoed_srun): every MPI rank must see exactly one device
(cuda:0), and the ranks of one node must hold different physical devices.

    aoed_srun N $AOED_PY frontier/tools/gpu_binding_check.py [--status FILE]

Prints one line per rank (host, local id, visible-device variables, device count, device uuid / name, cores)
and "BINDING PASS" or "BINDING FAIL"; exit code 0 = pass.
"""
import argparse
import os
import socket
import sys

from mpi4py import MPI
import torch


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--status", default=None)
    a = ap.parse_args()
    comm = MPI.COMM_WORLD
    n = torch.cuda.device_count() if torch.cuda.is_available() else 0
    info = {"rank": comm.Get_rank(), "host": socket.gethostname(), "localid": os.environ.get("SLURM_LOCALID"),
            "count": n, "cores": sorted(os.sched_getaffinity(0))}
    for k in ("ROCR_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES", "SLURM_STEP_GPUS", "SLURM_JOB_GPUS"):
        info[k] = os.environ.get(k)
    if n:
        p = torch.cuda.get_device_properties(0)
        info["name"] = p.name
        info["uuid"] = str(getattr(p, "uuid", ""))
        info["total_GB"] = round(p.total_memory / 1e9, 2)
        x = torch.ones(1 << 20, dtype=torch.float64, device="cuda:0")
        info["sum_ok"] = float(x.sum()) == float(1 << 20)
    allinfo = comm.gather(info, root=0)
    if comm.Get_rank() != 0:
        return 0
    fails = []
    byhost = {}
    for i in sorted(allinfo, key=lambda z: z["rank"]):
        print(f"rank {i['rank']:3d} {i['host']} local {i['localid']} count {i['count']} ROCR={i['ROCR_VISIBLE_DEVICES']} "
              f"HIP={i['HIP_VISIBLE_DEVICES']} CUDA={i['CUDA_VISIBLE_DEVICES']} STEP_GPUS={i['SLURM_STEP_GPUS']} "
              f"uuid={i.get('uuid')} {i.get('name')} {i.get('total_GB')} GB cores {i['cores'][0]}-{i['cores'][-1]} "
              f"({len(i['cores'])})")
        if i["count"] != 1:
            fails.append(f"rank {i['rank']}: {i['count']} devices visible")
        if not i.get("sum_ok"):
            fails.append(f"rank {i['rank']}: device unusable")
        key = i.get("uuid") or i["ROCR_VISIBLE_DEVICES"] or i["SLURM_STEP_GPUS"]
        byhost.setdefault(i["host"], []).append(key)
    for h, keys in byhost.items():
        if None in keys or len(set(keys)) != len(keys):
            fails.append(f"{h}: ranks do not hold distinct devices: {keys}")
    res = "BINDING PASS" if not fails else "BINDING FAIL: " + "; ".join(fails)
    print(res)
    if a.status:
        open(a.status, "w").write(res.split(":")[0].split()[-1] + "\n")
    return 0 if not fails else 1


if __name__ == "__main__":
    sys.exit(main())

#!/usr/bin/env python
"""Validation for a new site (frontier/00_validate.sbatch).

    python frontier/validate.py selftest [--device cuda]            synthetic, no data: GPU linear algebra in
                                                                    fp64 against the CPU, and both greedy engines
                                                                    against dense brute force on the GPU
    python frontier/validate.py specs --ref REF.json --out DIR      eval_sets spec of the reference designs
    python frontier/validate.py compare --ref REF.json --dir DIR    compare DIR/eval_a<alpha>/ and DIR/xeval_a<alpha>/
                                                                    with REF.json; writes DIR/validate_report.json,
                                                                    touches DIR/PASS or DIR/FAIL, exit code 0 = pass

REF.json (frontier_transfer/validation_reference.json, made on Perlmutter by tools/make_references.py) holds
values computed there; it is kept out of the repository.  Tolerances come from REF.json ("tolerance").
"""
import argparse
import glob
import json
import os
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "mixed_obs"))
sys.path.insert(0, os.path.join(ROOT, "tests"))


def rel(a, b):
    return abs(a - b) / max(abs(b), 1e-300)


# ---------------------------------------------------------------------------------------------
def selftest(device):
    import torch

    if device == "cuda" and not torch.cuda.is_available():
        print("FAIL: no GPU visible to torch (torch.cuda.is_available() is False)")
        return 1
    dev = torch.device(device)
    info = {"torch": torch.__version__, "hip": getattr(torch.version, "hip", None), "cuda": torch.version.cuda,
            "device": str(dev)}
    if dev.type == "cuda":
        p = torch.cuda.get_device_properties(dev)
        info.update(name=p.name, total_GB=round(p.total_memory / 1e9, 2), count=torch.cuda.device_count())
        for k in ("ROCR_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES", "SLURM_LOCALID"):
            info[k] = os.environ.get(k)
    print(json.dumps(info))
    fails = []

    def check(name, err, tol):
        ok = bool(np.isfinite(err) and err <= tol)
        print(f"  {'ok  ' if ok else 'FAIL'} {name}: {err:.2e} (tol {tol:.0e})", flush=True)
        if not ok:
            fails.append(name)

    # 1. fp64 linear algebra used by the greedy engines, on the GPU versus the CPU (sizes of one block row)
    g = torch.Generator().manual_seed(0)
    f64 = torch.float64
    nt, nb, nq = 420, 24, 2000
    A = torch.randn(nb, nt, nt, generator=g, dtype=f64)
    A = A @ A.transpose(-1, -2) + nt * torch.eye(nt, dtype=f64)
    R = torch.randn(nb, nt, nq, generator=g, dtype=f64)
    t0 = time.time()
    Lc = torch.linalg.cholesky(A)
    Lg, info_g = torch.linalg.cholesky_ex(A.to(dev))
    check("batched cholesky", float((Lg.cpu() - Lc).abs().max() / Lc.abs().max()), 1e-12)
    check("cholesky_ex info", float(info_g.abs().max().cpu()), 0)
    Xc = torch.linalg.solve_triangular(Lc, R, upper=False)
    Xg = torch.linalg.solve_triangular(Lg, R.to(dev), upper=False)
    check("solve_triangular (batched, many rhs)", float((Xg.cpu() - Xc).abs().max() / Xc.abs().max()), 1e-11)
    sc, lc = torch.linalg.slogdet(A)
    sg, lg = torch.linalg.slogdet(A.to(dev))
    check("slogdet", float(((lg.cpu() - lc).abs() / lc.abs()).max()), 1e-12)
    M = torch.randn(1500, 1500, generator=g, dtype=f64)
    M = M @ M.T
    check("eigvalsh", float((torch.linalg.eigvalsh(M.to(dev)).cpu() - torch.linalg.eigvalsh(M)).abs().max()
                            / torch.linalg.eigvalsh(M).abs().max()), 1e-11)
    LU, piv = torch.linalg.lu_factor(M.to(dev) + 1500 * torch.eye(1500, dtype=f64, device=dev))
    b = torch.randn(1500, 7, generator=g, dtype=f64)
    x = torch.linalg.lu_solve(LU, piv, b.to(dev)).cpu()
    check("lu_factor / lu_solve", float(((M + 1500 * torch.eye(1500, dtype=f64)) @ x - b).abs().max() / b.abs().max()), 1e-11)
    y = torch.cholesky_solve(R[0].to(dev), Lg[0]).cpu()
    check("cholesky_solve", float((A[0] @ y - R[0]).abs().max() / R[0].abs().max()), 1e-10)
    v = torch.randn(64, 840, generator=g, dtype=f64)
    check("rfft / irfft", float((torch.fft.irfft(torch.fft.rfft(v.to(dev)) * torch.fft.rfft(v.to(dev)), n=840).cpu()
                                 - torch.fft.irfft(torch.fft.rfft(v) * torch.fft.rfft(v), n=840)).abs().max()), 1e-9)
    G = torch.randn(4000, 3000, generator=g, dtype=f64)
    check("fp64 GEMM", float(((G.to(dev) @ G.to(dev).T).cpu() - G @ G.T).abs().max() / (G @ G.T).abs().max()), 1e-13)
    G32 = G.float()
    e32 = float(((G32.to(dev) @ G32.to(dev).T).double().cpu() - G @ G.T).abs().max() / (G @ G.T).abs().max())
    check("fp32 GEMM is IEEE fp32 (no reduced-precision matmul mode)", e32, 1e-5)
    if dev.type == "cuda":
        torch.cuda.synchronize()
        hb = torch.empty(1 << 20, dtype=f64).pin_memory()
        hb.copy_(torch.arange(1 << 20, dtype=f64))
        check("pinned host copy", float((hb.to(dev, non_blocking=True).cpu() - hb).abs().max()), 0)
    print(f"  linear algebra checks {time.time() - t0:.1f}s", flush=True)

    # 2. greedy engines on the GPU against dense brute force (the synthetic problems of the unit tests)
    import select_velocity as sv
    import block_greedy as bg
    from test_select_velocity import VARIANTS, Synth
    from test_block_greedy import Mixed, N

    for variant, (ntv, rg) in VARIANTS.items():
        sy = Synth(ntv, rg)
        for velocity in ("none", "paired"):
            for obj in ("doptimal", "qoi", "aqoi", "aoptimal"):
                prob = sv.DenseProblem(sy.C, sy.nt, sy.s, B=sy.B, Gq=sy.Gq, M=sy.M, device=dev, a=sy.a, gamma=sy.gamma,
                                       aq=sy.aq, a2=sy.a2, gamma2=sy.gamma2, lagrangian=rg != 0.0, rho_g=rg)
                S, vals = sv.greedy(sv.GreedyState(prob, obj, velocity, torch.float64), 4)
                S_ref, vals_ref = sy.brute_greedy(obj, velocity, 4)
                check(f"select_velocity {variant} {velocity} {obj}: same picks", 0 if S == S_ref else 1, 0)
                check(f"select_velocity {variant} {velocity} {obj}: values",
                      max(rel(a, b) for a, b in zip(vals, vals_ref)), 1e-9)
        mx = Mixed(sy)
        ALL = list(range(2 * N))
        for obj in ("doptimal", "aqoi", "qoi"):
            import channel_ops as co

            ops = co.DenseOps(sy.C, sy.B, n=N, nt=sy.nt, s=sy.s, a=sy.a - sy.rg * sy.gamma[:, :, None], gamma=sy.gamma,
                              aq=sy.aq, Gq=sy.Gq, data_p=mx.dp, data_v=mx.dv, q_true=mx.q_true, device=dev)
            st = bg.BlockGreedy(ops, ALL, kmax=6, device=dev)
            recs = bg.run_sequence(st, objective=obj, candidates=ALL, budget=6)
            got = [r["channel"] for r in recs]
            want = mx.brute_greedy(obj, ALL, 6)
            check(f"block_greedy {variant} {obj}: same picks", 0 if got == want else 1, 0)
            ref = mx.brute(got)
            check(f"block_greedy {variant} {obj}: value", rel(recs[-1][obj], ref[obj]), 1e-9)
            check(f"block_greedy {variant} {obj}: realised QoI error", abs(recs[-1]["qerr_noisy"] - ref["qerr"][0]), 1e-9)
    print("SELFTEST", "PASS" if not fails else f"FAIL ({len(fails)}): {fails}")
    return 0 if not fails else 1


# ---------------------------------------------------------------------------------------------
def make_specs(ref_path, out):
    import aoed_paths

    ref = json.load(open(ref_path))
    os.makedirs(out, exist_ok=True)
    designs, seen = [], set()
    for e in ref["eval_sets"]:
        if e["design"] in seen:
            continue
        seen.add(e["design"])
        S = [int(x) for x in np.loadtxt(f"{aoed_paths.OUT}/{e['designs_dir']}/{e['design']}.txt", ndmin=2)[:, 0]][: e["k"]]
        pv = e["tag"].endswith("_VP")
        setup = e["tag"][:-3] if pv else e["tag"]
        d = {"name": f"v_{e['design']}", "group": "validate", "setup": setup, "seq": S, "record": "last",
             "meta": {"design": e["design"], "tag": e["tag"]}}
        if pv:
            d["vcond"] = sorted(S)
        designs.append(d)
    json.dump({"setup": None, "s": 1e4, "designs": designs}, open(f"{out}/spec_eval.json", "w"))
    print(f"{out}/spec_eval.json: {[d['name'] for d in designs]}")


def compare(ref_path, d):
    ref = json.load(open(ref_path))
    tol = ref["tolerance"]
    report, fails = [], 0
    for e in ref["eval_sets"]:
        rows = []
        for f in sorted(glob.glob(f"{d}/eval_a{e['alpha']:g}/results_g*.jsonl")):
            rows += [json.loads(x) for x in open(f) if x.strip()]
        r = [x for x in rows if x["name"] == f"v_{e['design']}"]
        item = {"check": "eval_sets", "design": e["design"], "alpha": e["alpha"], "source": e["source"]}
        if not r:
            item.update(status="FAIL", why="no result")
        else:
            got = r[0]["records"][-1]
            errs = {}
            for k, v in e["values"].items():
                errs[k] = abs(got[k] - v) if k.startswith("qerr") else rel(got[k], v)
            lim = {k: (tol["eval_sets_qerr_abs"] if k.startswith("qerr") else tol["eval_sets_expected_rel"]) for k in errs}
            bad = [k for k in errs if not errs[k] <= lim[k]]
            item.update(status="PASS" if not bad else "FAIL", errors=errs, tolerance=lim,
                        got={k: got[k] for k in e["values"]}, ref=e["values"], failed=bad)
        fails += item["status"] != "PASS"
        report.append(item)
    for e in ref["xeval"]:
        item = {"check": "cross_eval_gpu", "design": e["design"], "alpha": e["alpha"], "source": e["source"]}
        errs, got = {}, {}
        for obj, v in e["values"].items():
            f = f"{d}/xeval_a{e['alpha']:g}/xeval_{e['tag']}_{obj}.json"
            try:
                got[obj] = float(json.load(open(f))["values"][e["design"]][str(e["k"])])
                errs[obj] = rel(got[obj], v)
            except (OSError, KeyError, ValueError):
                errs[obj] = float("inf")
        bad = [k for k in errs if not errs[k] <= tol["xeval_rel"]]
        item.update(status="PASS" if not bad else "FAIL", errors=errs, got=got, ref=e["values"], tolerance=tol["xeval_rel"])
        fails += item["status"] != "PASS"
        report.append(item)
    st = f"{d}/selftest.status"
    selft = open(st).read().strip() if os.path.exists(st) else "missing"
    if selft != "PASS":
        fails += 1
    out = {"selftest": selft, "checks": report, "result": "PASS" if not fails else "FAIL"}
    json.dump(out, open(f"{d}/validate_report.json", "w"), indent=1)
    for it in report:
        e = ", ".join(f"{k} {v:.1e}" for k, v in it.get("errors", {}).items())
        print(f"{it['status']}  {it['check']:15s} {it['design']:20s} alpha={it['alpha']:<7g} {e} {it.get('why', '')}")
    print(f"selftest: {selft}")
    print("VALIDATION", out["result"])
    for x in ("PASS", "FAIL"):
        if os.path.exists(f"{d}/{x}"):
            os.remove(f"{d}/{x}")
    open(f"{d}/{out['result']}", "w").write(time.strftime("%Y-%m-%dT%H:%M:%S\n"))
    return 0 if not fails else 1


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("selftest")
    s.add_argument("--device", default="cuda")
    s.add_argument("--status", default=None, help="write PASS / FAIL to this file")
    s = sub.add_parser("specs")
    s.add_argument("--ref", required=True)
    s.add_argument("--out", required=True)
    s = sub.add_parser("compare")
    s.add_argument("--ref", required=True)
    s.add_argument("--dir", required=True)
    a = ap.parse_args()
    if a.cmd == "selftest":
        rc = selftest(a.device)
        if a.status:
            open(a.status, "w").write("PASS\n" if rc == 0 else "FAIL\n")
        return rc
    if a.cmd == "specs":
        return make_specs(a.ref, a.out) or 0
    return compare(a.ref, a.dir)


if __name__ == "__main__":
    sys.exit(main())

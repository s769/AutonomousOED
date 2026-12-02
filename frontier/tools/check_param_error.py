#!/usr/bin/env python
"""Compare a param_error.py output with stored reference values (same keys):

    python frontier/tools/check_param_error.py --new NEW.json --ref REF.json [--rtol 3e-5]

Every design of NEW must be in REF; all four errors (m_int_rel_err_{noisy,clean}: time-integrated,
m_rel_err_{noisy,clean}: space-time) are compared in relative terms.  Exit code 0 = all within --rtol.
param_error.py correlates in fp32 (complex64 FFT) and the cumulative time integral amplifies that rounding:
between sites (cuFFT / rocFFT, different rank counts) the time-integrated errors agree to about 1e-5
relative, the space-time ones to about 1e-7.
"""
import argparse
import json
import sys


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--new", required=True)
    ap.add_argument("--ref", required=True)
    ap.add_argument("--rtol", type=float, default=3e-5)
    a = ap.parse_args()
    new, ref = json.load(open(a.new))["errors"], json.load(open(a.ref))["errors"]
    worst, miss, n = {}, [], 0
    for name, v in new.items():
        if name not in ref:
            miss.append(name)
            continue
        n += 1
        for k, x in v.items():
            r = abs(x - ref[name][k]) / abs(ref[name][k])
            if r > worst.get(k, (-1, None))[0]:
                worst[k] = (r, name)
    for k, (r, name) in worst.items():
        print(f"  {k:22s} max rel diff {r:.2e} ({name})")
    ok = n > 0 and not miss and all(r <= a.rtol for r, _ in worst.values())
    print(f"{n} designs compared, {len(miss)} without reference; rtol {a.rtol:g}")
    print("PARAM_ERROR CHECK", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())

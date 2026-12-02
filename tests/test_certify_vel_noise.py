"""certify_designs.py --vel-noise-ratio: option exists and rejects non-positive ratios before any work."""
import os, subprocess, sys

SCRIPT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "lagrangian", "certify_designs.py")


def run(*a):
    return subprocess.run([sys.executable, SCRIPT, *a], capture_output=True, text=True, timeout=300)


def test_help_lists_ratio():
    r = run("--help")
    assert r.returncode == 0 and "--vel-noise-ratio" in r.stdout


def test_rejects_nonpositive_ratio():
    for bad in ("0", "-1"):
        r = run("--design", "aqoi_lag_nt420_VP", "--vel-noise-ratio", bad)
        assert r.returncode == 2 and "must be positive" in r.stderr

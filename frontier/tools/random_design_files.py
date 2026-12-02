#!/usr/bin/env python
"""Write the sweeps' random 175-subsets as design files for lagrangian/cross_eval_gpu.py (standard A of the
random designs) and print the matching --design arguments.

    python frontier/tools/random_design_files.py INDEX_FILE OUT_DIR > OUT_DIR/design_args.txt

INDEX_FILE = sweeps/index/random_subsets.txt (one sorted 175-subset per row).  Designs are named r_<i:03d>,
the index of the row, as the eval_sets designs r_<tag>_<i:03d> of the random study.
"""
import os
import sys

import numpy as np

if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    idx, out = sys.argv[1], sys.argv[2]
    os.makedirs(out, exist_ok=True)
    subsets = np.loadtxt(idx, dtype=np.int64, ndmin=2)
    for i, S in enumerate(subsets):
        p = f"{out}/r_{i:03d}.txt"
        if not os.path.exists(p):
            np.savetxt(p, S[:, None], fmt="%d")
        print(f"--design r_{i:03d}={p}")

#!/usr/bin/env python3
"""Copy talk-only display assets into a portable folder (no K matrix).

  python scripts/demo_package_portable.py
  python /pscratch/sd/s/srvenkat/oed_demo/portable_sc26/serve.py
"""

import argparse
import os
import shutil

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


def copy(src, dst):
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    shutil.copy2(src, dst)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--data", default="/pscratch/sd/s/srvenkat/oed_demo/data"
    )
    ap.add_argument(
        "--out", default="/pscratch/sd/s/srvenkat/oed_demo/portable_sc26"
    )
    args = ap.parse_args()

    if os.path.exists(args.out):
        shutil.rmtree(args.out)

    web_src = os.path.join(REPO, "demo", "web")
    web_dst = os.path.join(args.out, "web")
    shutil.copytree(web_src, web_dst)

    data_dst = os.path.join(args.out, "data")
    names = [
        "manifest.json",
        "presentation.json",
        "sensors.json",
        "reference.json",
        "frames_meta.json",
        "basemap.png",
        "objectives_verified.json",
    ]
    for n in names:
        copy(os.path.join(args.data, n), os.path.join(data_dst, n))
    for sc in ("branch_north", "branch_south"):
        copy(
            os.path.join(args.data, "scenarios", f"{sc}.json"),
            os.path.join(data_dst, "scenarios", f"{sc}.json"),
        )
        copy(
            os.path.join(args.data, "repairs", f"{sc}.json"),
            os.path.join(data_dst, "repairs", f"{sc}.json"),
        )
    frames = os.path.join(args.data, "frames")
    for fn in os.listdir(frames):
        if fn.endswith(".png"):
            copy(os.path.join(frames, fn), os.path.join(data_dst, "frames", fn))

    serve_src = os.path.join(REPO, "demo", "serve_demo.py")
    serve_dst = os.path.join(args.out, "serve.py")
    text = open(serve_src).read()
    text = text.replace(
        'default=os.path.join(os.path.dirname(__file__), "web")',
        'default=os.path.join(os.path.dirname(__file__), "web")',
    )
    text = text.replace(
        'default="/pscratch/sd/s/srvenkat/oed_demo/data"',
        'default=os.path.join(os.path.dirname(__file__), "data")',
    )
    open(serve_dst, "w").write(text)
    os.chmod(serve_dst, 0o755)

    for doc in ("README.md", "PRESENTER.md", "MISSING.md"):
        src = os.path.join(REPO, "demo", doc)
        if os.path.isfile(src):
            copy(src, os.path.join(args.out, doc))
    readme = os.path.join(args.out, "README.txt")
    open(readme, "w").write(
        "Cascadia OED portable talk package (no Perlmutter, no K matrix).\n\n"
        "  python3 serve.py --port 8765\n"
        "  open http://127.0.0.1:8765/\n\n"
        "Works offline: Leaflet and the basemap are local. Do not copy K_*.h5 here.\n"
        "See PRESENTER.md for the two-minute talk script and MISSING.md for gaps.\n"
    )
    print("Wrote", args.out)


if __name__ == "__main__":
    main()

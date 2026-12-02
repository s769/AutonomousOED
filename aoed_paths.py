"""Locations of the Cascadia input data, overridable for another site (e.g. OLCF Frontier).

With nothing set, every value is the Perlmutter path the code has always used, so behaviour there is
unchanged.  To move the whole data set, set one variable:

    export AOED_DATA_ROOT=/lustre/orion/geo165/proj-shared/cascadia_oed

which expects the layout of the transfer manifest (frontier/README.md):

    <root>/files/...                  = /pscratch/sd/s/skw/CDS_SHARED/mw-mesh-420s/files/...
    <root>/files/lagr_oed/...         = .../files/lagr_oed/...
    <root>/mesh_generation/...        = the sensor/QoI index and coordinate files (owner's home)

and gives FILES = <root>/files, OUT = <root>/files/lagr_oed, CFS = <root>/files (no separate backup
copy: CFS fallbacks read the same files) and MESH = <root>/mesh_generation.

Finer control (each takes precedence over AOED_DATA_ROOT): AOED_FILES, AOED_OUT, AOED_CFS, AOED_MESH.
AOED_PATHS_FILE may name a JSON file with any of the keys "data_root", "files", "out", "cfs", "mesh";
environment variables override it.
"""
import json
import os

PERLMUTTER = {
    "files": "/pscratch/sd/s/skw/CDS_SHARED/mw-mesh-420s/files",
    "cfs": "/global/cfs/cdirs/m5080/cascadia/mw-mesh-420s/files",
    "mesh": "/global/homes/s/srvenkat/mesh_generation",
}


def resolve(environ=None):
    """Return dict(files, out, cfs, mesh) from AOED_PATHS_FILE / AOED_* variables (Perlmutter defaults)."""
    env = os.environ if environ is None else environ
    cfg = {}
    if env.get("AOED_PATHS_FILE"):
        with open(env["AOED_PATHS_FILE"]) as f:
            cfg = {k: v for k, v in json.load(f).items() if v}
    for key in ("data_root", "files", "out", "cfs", "mesh"):
        v = env.get("AOED_" + key.upper())
        if v:
            cfg[key] = v
    root = (cfg.get("data_root") or "").rstrip("/") or None
    files = cfg.get("files") or (root + "/files" if root else PERLMUTTER["files"])
    out = cfg.get("out") or files + "/lagr_oed"
    cfs = cfg.get("cfs") or (files if (root or "files" in cfg) else PERLMUTTER["cfs"])
    mesh = cfg.get("mesh") or (root + "/mesh_generation" if root else PERLMUTTER["mesh"])
    return {"files": files.rstrip("/"), "out": out.rstrip("/"), "cfs": cfs.rstrip("/"), "mesh": mesh.rstrip("/")}


_P = resolve()
FILES = _P["files"]
OUT = _P["out"]
CFS = _P["cfs"]
MESH = _P["mesh"]

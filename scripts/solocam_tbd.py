#!/usr/bin/env python3
"""
solocam_tbd.py - Camera (SoloCam) status for one glider deployment, read straight from the glider's
science-computer files: sci_solocam_image_files and sci_solocam_free_disk_space.

These two sensors are in the .tbd/.tcd files the glider sends home but are not in the
deployment YAML that esdglider uses, so they never reach the NetCDF files (or ERDDAP). This script
reads them with dbdreader, which handles both plain (.tbd/.ebd) and compressed (.tcd/.ecd) files,
and compressed (.ccc) or plain (.cac) cache files.

    python scripts/solocam_tbd.py SCI_FOLDER DEPLOYMENT [--cache-dir DIR] [--out-dir camera]
    python scripts/solocam_tbd.py --all          # every deployment listed in camera.json

    python scripts/solocam_tbd.py "C:\\gliders\\amlr08-20261119\\from-glider" amlr08-20261119

camera.json (repository root) maps deployment names to their science-file folders, for --all:
    {"amlr08-20261119": "C:\\gliders\\amlr08-20261119\\from-glider", ...}
or, to give a cache folder and the card size (used for "% used"):
    {"amlr08-20261119": {"folder": "...", "cache_dir": "...", "disk_gb": 512}}

The folder is searched recursively for *.tbd, *.tcd, *.ebd and *.ecd. Overlapping real-time and
delayed copies of the same values are merged (one value per time stamp). Values before the day
before the deployment's start date (from its name, e.g. amlr08-20261119) are dropped, so files
left from bench tests or an earlier mission do not count.

Writes camera/<DEPLOYMENT>_camera.nc with
  img_time, image_files           (number of image files the camera reports)
  disk_time, free_disk_space      (in the units the glider's file header gives)
build_site.py / glider_curtain.py pick it up and show a Camera panel on the deployment's curtain.

Requirements: pip install dbdreader numpy netCDF4
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
from pathlib import Path

import numpy as np

try:
    import netCDF4
except ImportError:  # pragma: no cover
    sys.exit("netCDF4 is required:  pip install netCDF4 numpy dbdreader")

ROOT = Path(__file__).resolve().parent.parent
IMG = "sci_solocam_image_files"
DISK = "sci_solocam_free_disk_space"
SCI_SUFFIXES = {".tbd", ".tcd", ".ebd", ".ecd"}


class Skip(Exception):
    """Nothing to write for this deployment (reported, not an error)."""


def sci_files(folder):
    return sorted(p for p in Path(folder).rglob("*") if p.is_file() and p.suffix.lower() in SCI_SUFFIXES)


def find_cache(folder, files, given=None):
    """Cache folder: the one given, else the first of <folder>/cache, <folder>/../cache, a folder
    holding .cac/.ccc files under <folder>, or <folder> itself."""
    if given:
        return Path(given)
    folder = Path(folder)
    for c in (folder / "cache", folder.parent / "cache"):
        if c.is_dir():
            return c
    for p in folder.rglob("*"):
        if p.suffix.lower() in (".cac", ".ccc"):
            return p.parent
    return folder


def read_solocam(files, cache_dir):
    """{name: (times, values)} and {name: units} for the two solocam sensors."""
    try:
        import dbdreader
    except ImportError:
        sys.exit("dbdreader is required:  pip install dbdreader")
    out, units = {}, {}
    try:
        dbd = dbdreader.MultiDBD(filenames=[str(f) for f in files], cacheDir=str(cache_dir))
    except dbdreader.DbdError as e:
        raise SystemExit(f"dbdreader could not open the files ({e}). If it names a missing cache file, "
                         f"copy the glider's .cac/.ccc files into {cache_dir} or pass --cache-dir.")
    sci = set(dbd.parameterNames.get("sci", []))
    have = [p for p in (IMG, DISK) if p in sci]
    if not have:
        dbd.close()
        raise Skip(f"neither {IMG} nor {DISK} is in these files (check the glider's tbdlist.dat)")
    for p in have:
        try:
            t, v = dbd.get(p, continue_on_reading_error=True)
        except TypeError:                                   # dbdreader older than 0.5.9
            t, v = dbd.get(p)
        out[p] = (np.asarray(t, float), np.asarray(v, float))
    units = {p: dbd.parameterUnits.get(p, "") for p in have}
    dbd.close()
    return out, units


def merge(t, v, start=None):
    """Sorted by time, one value per time stamp (real-time and delayed copies overlap), finite only,
    nothing before start."""
    ok = np.isfinite(t) & np.isfinite(v) & (t > 0)
    if start is not None:
        ok &= t >= start
    t, v = t[ok], v[ok]
    order = np.argsort(t, kind="stable")
    t, v = t[order], v[order]
    keep = np.ones(t.size, bool)
    keep[1:] = np.diff(t) > 0.5
    return t[keep], v[keep]


def write_camera(path, deployment, series, units, nfiles, disk_gb=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    ds = netCDF4.Dataset(tmp, "w")
    ds.deployment_name = deployment
    ds.instrument = "SoloCam camera (glider science computer sensors)"
    ds.source = f"{IMG} and {DISK} from {nfiles} science files (.tbd/.tcd/.ebd/.ecd), read with dbdreader"
    if disk_gb:
        ds.disk_capacity_gb = float(disk_gb)
    for name, dim, var, long in (
            (IMG, "img", "image_files", "Number of image files reported by the camera"),
            (DISK, "disk", "free_disk_space", "Free space on the camera's storage")):
        t, v = series.get(name, (np.array([]), np.array([])))
        ds.createDimension(dim, t.size)
        x = ds.createVariable(f"{dim}_time", "f8", (dim,)); x[:] = t
        x.units = "seconds since 1970-01-01T00:00:00Z"
        x = ds.createVariable(var, "f8", (dim,), zlib=True); x[:] = v
        x.units = units.get(name, ""); x.long_name = long; x.source_sensor = name
    ds.close()
    tmp.replace(path)


def deployment_start(name):
    try:
        return dt.datetime.strptime(name.rsplit("-", 1)[1][:8], "%Y%m%d").replace(
            tzinfo=dt.timezone.utc).timestamp() - 86400
    except (IndexError, ValueError):
        return None


def build_one(folder, deployment, out_dir, cache_dir=None, disk_gb=None):
    files = sci_files(folder)
    if not files:
        raise Skip(f"no .tbd/.tcd/.ebd/.ecd files in {folder}")
    cache = find_cache(folder, files, cache_dir)
    raw, units = read_solocam(files, cache)
    start = deployment_start(deployment)
    series = {k: merge(t, v, start) for k, (t, v) in raw.items()}
    if not any(t.size for t, _ in series.values()):
        raise Skip("the solocam sensors hold no values since the deployment started")
    out = Path(out_dir) / f"{deployment}_camera.nc"
    before = out.read_bytes() if out.exists() else None
    write_camera(out, deployment, series, units, len(files), disk_gb)
    state = "unchanged" if before == out.read_bytes() else ("new" if before is None else "updated")
    print(f"{deployment}: {len(files)} science files (cache {cache})")
    for name, (t, v) in series.items():
        if t.size:
            t1 = dt.datetime.fromtimestamp(t[-1], dt.timezone.utc)
            print(f"  {name}: {t.size} values, last {v[-1]:g} {units.get(name, '')} at {t1:%Y-%m-%d %H:%M} UTC")
    print(f"  -> {out} ({state})")


def load_config(path):
    cfg = json.loads(Path(path).read_text(encoding="utf-8"))
    jobs = []
    for name, val in cfg.items():
        if isinstance(val, str):
            val = {"folder": val}
        jobs.append((name, val["folder"], val.get("cache_dir"), val.get("disk_gb")))
    return jobs


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("folder", nargs="?", help="folder with the deployment's .tbd/.tcd files (searched recursively)")
    ap.add_argument("deployment", nargs="?", help="deployment name as on the site, e.g. amlr08-20261119")
    ap.add_argument("--all", action="store_true", help="every deployment in camera.json (repository root)")
    ap.add_argument("--config", default=str(ROOT / "camera.json"), help="default: %(default)s")
    ap.add_argument("--cache-dir", help="folder with the .cac/.ccc cache files (default: found automatically)")
    ap.add_argument("--disk-gb", type=float, help="camera storage capacity in GB, for %% used")
    ap.add_argument("--out-dir", default=str(ROOT / "camera"), help="default: <repo>/camera")
    a = ap.parse_args(argv)

    if a.all:
        jobs = load_config(a.config)
    elif a.folder and a.deployment:
        jobs = [(a.deployment, a.folder, a.cache_dir, a.disk_gb)]
    else:
        ap.error("give SCI_FOLDER DEPLOYMENT, or --all")
    for name, folder, cache, gb in jobs:
        try:
            build_one(folder, name, a.out_dir, cache, gb)
        except Skip as e:
            print(f"{name}: skipped - {e}")


if __name__ == "__main__":
    main()

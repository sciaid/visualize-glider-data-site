#!/usr/bin/env python3
"""
solocam_tbd.py - Camera (SoloCam) status for one glider deployment, read straight from the glider's
science-computer files: sci_solocam_image_files and sci_solocam_free_disk_space.

These two sensors are in the .tbd/.tcd files the glider sends home but are not in the
deployment YAML that esdglider uses, so they never reach the NetCDF files (or ERDDAP). This script
reads them with dbdreader, which handles both plain (.tbd/.ebd) and compressed (.tcd/.ecd) files.
Cache files are kept in <repo>/cache; any that are missing are downloaded from
https://github.com/SWFSC/standard-glider-files (Cache folder).

Free disk space is taken as MB (FREE_UNITS below): the glider labels it "gbytes", but the values
only make sense as MB.

    python scripts/solocam_tbd.py SCI_FOLDER DEPLOYMENT [--cache-dir DIR] [--out-dir camera]
    python scripts/solocam_tbd.py --all          # every deployment folder in the active-gliders folder

    python scripts/solocam_tbd.py "C:\\gliders\\amlr08-20261119\\from-glider" amlr08-20261119

--all: every deployment folder under the active-gliders folder set in gliders.json (see
active_gliders.py): one folder per deployment, named as on the site, holding everything the glider
sends. Optional settings per deployment go in gliders.json under "camera":
    {"camera": {"chovy-20261203": {"disk_gb": 2000, "free_units": "mbytes"}}}
"disk_gb" (card size) adds "% used". A deployment with no solocam data is reported and skipped.

The folder is searched recursively for *.tbd, *.tcd, *.ebd and *.ecd. Overlapping real-time and
delayed copies of the same values are merged (one value per time stamp). Values before the day
before the deployment's start date (from its name, e.g. amlr08-20261119) are dropped, so files
left from bench tests or an earlier mission do not count.

Writes camera/<DEPLOYMENT>_camera.nc with
  img_time, image_files           (number of image files the camera reports)
  disk_time, free_disk_space      (in the units the glider's file header gives)
glider_health.py / build_site.py show it in the glider health table on the real-time page.

Requirements: pip install dbdreader numpy netCDF4
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import logging
import sys
from pathlib import Path

import numpy as np

try:
    import netCDF4
except ImportError:  # pragma: no cover
    sys.exit("netCDF4 is required:  pip install netCDF4 numpy dbdreader")

# dbdreader logs "Requested parameters not found: X." once per file whose sensor list lacks X (older
# files, or a sensor removed mid-deployment). Those files simply hold no X, so keep the log quiet.
for _name in ("dbdreader", "dbdreader.py", "dbdreader.dbdreader"):
    logging.getLogger(_name).setLevel(logging.ERROR)

ROOT = Path(__file__).resolve().parent.parent
IMG = "sci_solocam_image_files"
DISK = "sci_solocam_free_disk_space"
SCI_SUFFIXES = {".tbd", ".tcd", ".ebd", ".ecd"}
# The glider's sensor list labels sci_solocam_free_disk_space "gbytes", but the values are MB: read as
# MB they give 0.6-2.1 MB per image and 0.4-1.6 TB free (Dec 2026 amlr06, calanus, chovy); read as GB
# they would be petabytes. Override per deployment with "free_units" in gliders.json or --free-units.
FREE_UNITS = "mbytes"
CACHE_DIR = ROOT / "cache"          # .cac/.ccc files; missing ones are downloaded from CACHE_URL
CACHE_URL = "https://raw.githubusercontent.com/SWFSC/standard-glider-files/main/Cache/"


TIME_MIN = 946684800.0            # 2000-01-01: earlier time stamps are glider-clock garbage


def time_max():
    """Latest believable time stamp: now + 2 days (later ones are garbage, e.g. a damaged file)."""
    import time
    return time.time() + 2 * 86400


def good_times(t):
    return np.isfinite(t) & (t >= TIME_MIN) & (t <= time_max())


class _QuietStderr:
    """Silence C-level stderr (dbdreader prints 'Reading from ... returned an error' for each read
    of a damaged file) while checking files; restores it afterwards."""
    def __enter__(self):
        import os
        try:
            sys.stderr.flush()
            self.fd = os.dup(2); self.null = os.open(os.devnull, os.O_WRONLY); os.dup2(self.null, 2)
        except OSError:
            self.fd = None
        return self

    def __exit__(self, *exc):
        import os
        if self.fd is not None:
            os.dup2(self.fd, 2); os.close(self.fd); os.close(self.null)


class Skip(Exception):
    """Nothing to write for this deployment (reported, not an error)."""


def sci_files(folder):
    return sorted(p for p in Path(folder).rglob("*") if p.is_file() and p.suffix.lower() in SCI_SUFFIXES)


def ensure_cache(files, cache_dir):
    """Every cache file these glider files need, in cache_dir: missing ones are downloaded from
    SWFSC/standard-glider-files (the sensor lists put on every glider before deployment)."""
    import urllib.request
    try:
        import dbdreader
    except ImportError:
        sys.exit("dbdreader is required:  pip install dbdreader")
    cache_dir = Path(cache_dir); cache_dir.mkdir(parents=True, exist_ok=True)
    missing = {}
    for f in files:
        try:
            dbdreader.DBD(str(f), cacheDir=str(cache_dir)).close()
        except dbdreader.DbdError as e:
            ids = getattr(getattr(e, "data", None), "missing_cache_files", None)
            if not ids:
                print(f"  note ({Path(f).parent.name}): {Path(f).name} could not be read ({e}); skipped")
                continue
            for cid in ids:
                missing.setdefault(cid, []).append(f)
    for cid in missing:
        for ext in (".cac", ".ccc"):
            try:
                data = urllib.request.urlopen(CACHE_URL + cid + ext, timeout=60).read()
                (cache_dir / (cid + ext)).write_bytes(data)
                print(f"  cache {cid}{ext} downloaded from standard-glider-files")
                break
            except Exception:
                continue
        else:
            print(f"  !! cache {cid} not found in standard-glider-files; {len(missing[cid])} files skipped")
    ok, bad = [], []
    with _QuietStderr():                       # read each file once; damaged ones are skipped here
        for f in files:
            try:
                d = dbdreader.DBD(str(f), cacheDir=str(cache_dir))
            except dbdreader.DbdError:
                continue                           # (reported above)
            try:
                names = d.parameterNames
                key = next((n for n in ("m_present_time", "sci_m_present_time") if n in names), None)
                if key:
                    d.get(key)
                ok.append(f)
            except dbdreader.DbdError:
                bad.append(Path(f).name)
            finally:
                d.close()
    if bad:
        where = Path(files[0]).parent.name if files else ""
        print(f"  note ({where}): {len(bad)} damaged or incomplete file(s) skipped: {', '.join(bad)}")
    return ok


def read_solocam(files, cache_dir):
    """{name: (times, values)} and {name: units} for the two solocam sensors."""
    try:
        import dbdreader
    except ImportError:
        sys.exit("dbdreader is required:  pip install dbdreader")
    out = {}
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
    ok = good_times(t) & np.isfinite(v)
    if start is not None:
        ok &= t >= start
    t, v = t[ok], v[ok]
    order = np.argsort(t, kind="stable")
    t, v = t[order], v[order]
    keep = np.ones(t.size, bool)
    keep[1:] = np.diff(t) > 0.5
    return t[keep], v[keep]


def drop_placeholders(series):
    """Drop records the camera sends as 0 images and 0 MB free at the same time stamp (seen on amlr06,
    2026-12-22, out of time order): a camera cannot be full while holding no images. Also drops a
    lone 0 free-space value between two non-zero ones."""
    ti, im = series.get(IMG, (np.array([]), np.array([])))
    td, fr = series.get(DISK, (np.array([]), np.array([])))
    bad_i = np.zeros(ti.size, bool); bad_d = np.zeros(td.size, bool)
    if ti.size and td.size:
        zi, zd = ti[im == 0], td[fr == 0]
        if zi.size and zd.size:
            bad_i = (im == 0) & np.isin(np.round(ti), np.round(zd))
            bad_d = (fr == 0) & np.isin(np.round(td), np.round(zi))
    if fr.size > 2:
        lone = np.zeros(fr.size, bool)
        lone[1:-1] = (fr[1:-1] == 0) & (fr[:-2] > 0) & (fr[2:] > 0)
        bad_d |= lone
    out = dict(series)
    if IMG in series:
        out[IMG] = (ti[~bad_i], im[~bad_i])
    if DISK in series:
        out[DISK] = (td[~bad_d], fr[~bad_d])
    return out, int(bad_i.sum() + bad_d.sum())


def write_camera(path, deployment, series, units, nfiles, disk_gb=None, file_units=None):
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
        if file_units and name in file_units and file_units[name] != units.get(name):
            x.units_in_glider_file = file_units[name]
    ds.close()
    tmp.replace(path)


def deployment_start(name):
    try:
        return dt.datetime.strptime(name.rsplit("-", 1)[1][:8], "%Y%m%d").replace(
            tzinfo=dt.timezone.utc).timestamp() - 86400
    except (IndexError, ValueError):
        return None


def build_one(folder, deployment, out_dir, cache_dir=None, disk_gb=None, free_units=FREE_UNITS):
    files = sci_files(folder)
    if not files:
        raise Skip(f"no .tbd/.tcd/.ebd/.ecd files in {folder}")
    cache = Path(cache_dir or CACHE_DIR)
    files = ensure_cache(files, cache)
    if not files:
        raise Skip("no readable science files (cache files missing)")
    raw, file_units = read_solocam(files, cache)
    units = dict(file_units)
    if free_units and DISK in units:
        units[DISK] = free_units
    start = deployment_start(deployment)
    series = {k: merge(t, v, start) for k, (t, v) in raw.items()}
    series, dropped = drop_placeholders(series)
    if not any(t.size for t, _ in series.values()):
        raise Skip("the solocam sensors hold no values since the deployment started")
    out = Path(out_dir) / f"{deployment}_camera.nc"
    before = out.read_bytes() if out.exists() else None
    write_camera(out, deployment, series, units, len(files), disk_gb, file_units)
    state = "unchanged" if before == out.read_bytes() else ("new" if before is None else "updated")
    print(f"{deployment}: {len(files)} science files (cache {cache})")
    if dropped:
        print(f"  note: dropped {dropped} placeholder value(s) (0 images and 0 MB free reported together)")
    for name, (t, v) in series.items():
        if t.size:
            t1 = dt.datetime.fromtimestamp(t[-1], dt.timezone.utc)
            print(f"  {name}: {t.size} values, last {v[-1]:g} {units.get(name, '')} at {t1:%Y-%m-%d %H:%M} UTC")
    print(f"  -> {out} ({state})")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("folder", nargs="?", help="folder with the deployment's .tbd/.tcd files (searched recursively)")
    ap.add_argument("deployment", nargs="?", help="deployment name as on the site, e.g. amlr08-20261119")
    ap.add_argument("--all", action="store_true", help="every deployment folder in the active-gliders folder (gliders.json)")
    ap.add_argument("--root", help="active-gliders folder (default: \"active_folder\" in gliders.json)")
    ap.add_argument("--cache-dir", help="folder for .cac/.ccc cache files (default: <repo>/cache; missing ones "
                                        "are downloaded from SWFSC/standard-glider-files)")
    ap.add_argument("--free-units", default=FREE_UNITS, help="units of free disk space (default: %(default)s)")
    ap.add_argument("--disk-gb", type=float, help="camera storage capacity in GB, for %% used")
    ap.add_argument("--out-dir", default=str(ROOT / "camera"), help="default: <repo>/camera")
    a = ap.parse_args(argv)

    if a.all:
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        import active_gliders
        cfg = active_gliders.load_config()
        jobs = []
        for name, folder in active_gliders.deployments(a.root, cfg):
            o = cfg.get("camera", {}).get(name, {})
            jobs.append((name, str(folder), o.get("cache_dir"), o.get("disk_gb"), o.get("free_units", FREE_UNITS)))
    elif a.folder and a.deployment:
        jobs = [(a.deployment, a.folder, a.cache_dir, a.disk_gb, a.free_units)]
    else:
        ap.error("give SCI_FOLDER DEPLOYMENT, or --all")
    for name, folder, cache, gb, fu in jobs:
        try:
            build_one(folder, name, a.out_dir, cache, gb, fu)
        except Skip as e:
            print(f"{name}: skipped - {e}")
        except SystemExit as e:              # one bad deployment does not stop the others
            if not a.all:
                raise
            print(f"{name}: FAILED - {e}")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""
realtime_tbd.py - Real-time curtain data straight from the files the glider sends, so a deployment's
curtain is current without waiting for the real-time upload to the IOOS Glider DAC.

    python scripts/realtime_tbd.py --all            # every deployment folder in the active-gliders folder
    python scripts/realtime_tbd.py FOLDER DEPLOYMENT

Reads the science files (.tbd/.tcd, and .ebd/.ecd) and the flight files (.sbd/.scd, .dbd/.dcd) with
dbdreader and writes realtime/<DEPLOYMENT>_glider-realtime-5m.nc: the same 5 m depth x profile grid,
with the individual samples, as fetch_erddap.py writes for ERDDAP real-time data (its gridding code is
reused), so build_site.py and the curtain treat both alike.

Processing (raw values, no corrections):
  depth        from sci_water_pressure (bar -> dbar) and latitude, gsw.z_from_p
  temperature  sci_water_temp
  salinity     PSS-78 from sci_water_cond (S/m), temperature and pressure, gsw.SP_from_C
  potential density and temperature   TEOS-10 (gsw sigma0 + 1000, pt0_from_t)
               depth, salinity, density and potential temperature are computed as in
               pyglider.utils (get_glider_depth, get_derived_eos_raw), which esdglider uses;
               checked on chovy-20261203: identical depth and salinity
  chlorophyll, cdom, backscatter_700   sci_flbbcd_chlor_units, _cdom_units, _bb_units, as sent
               (no dark-count or other corrections, unlike the processed data)
  oxygen_concentration   sci_oxy4_oxygen, as sent
  position     m_lat/m_lon (dead-reckoned between GPS fixes) from the flight files, interpolated
               in time; profiles split at each turn between dive and climb (and at gaps > 10 min)
  depth-averaged current   m_water_vx/m_water_vy, the value in effect during each profile

build_site.py uses this grid for a real-time deployment when its data are newer than the ERDDAP
real-time grid; delayed-mode data always replace both.

Requirements: pip install dbdreader gsw numpy netCDF4
"""
from __future__ import annotations

import argparse
import datetime as dt
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from solocam_tbd import CACHE_DIR, Skip, deployment_start, ensure_cache, sci_files  # noqa: E402
import fetch_erddap  # noqa: E402

try:
    import netCDF4
except ImportError:  # pragma: no cover
    sys.exit("netCDF4 is required:  pip install netCDF4 numpy dbdreader gsw")

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "realtime"
FLIGHT_SUFFIXES = {".sbd", ".scd", ".dbd", ".dcd"}
# site variable: (glider sensor, units written)
SCI = {
    "temperature": ("sci_water_temp", "degree_Celsius"),
    "chlorophyll": ("sci_flbbcd_chlor_units", "ug L-1"),
    "cdom": ("sci_flbbcd_cdom_units", "ppb"),
    "backscatter_700": ("sci_flbbcd_bb_units", "m-1 sr-1"),
    "oxygen_concentration": ("sci_oxy4_oxygen", "umol L-1"),
}
TURN_M = 3.0         # a dive/climb turn must reverse by at least this many metres
GAP_S = 600          # or a gap in the pressure record this long starts a new profile
NOTE = ("Real-time data built from the files the glider sends (.sbd/.tbd): raw values with no "
        "corrections or quality control (for example no dark-count correction of chlorophyll and "
        "CDOM). Replaced by delayed-mode data once published.")


def _get(dbd, p):
    try:
        t, v = dbd.get(p, continue_on_reading_error=True)
    except TypeError:
        t, v = dbd.get(p)
    t, v = np.asarray(t, float), np.asarray(v, float)
    ok = np.isfinite(t) & np.isfinite(v)
    o = np.argsort(t[ok], kind="stable")
    return t[ok][o], v[ok][o]


def split_profiles(t, depth, turn=TURN_M, gap=GAP_S):
    """Profile number for each sample (time-sorted): a new profile at each turn between descending
    and ascending (hysteresis `turn` m) and after a gap of `gap` s."""
    pid = np.zeros(t.size, "i8")
    if not t.size:
        return pid
    p, direction, ext = 0, 0, depth[0]        # direction +1 down, -1 up; ext = extreme so far
    for i in range(1, t.size):
        if t[i] - t[i - 1] > gap:
            p += 1; direction = 0; ext = depth[i]
        elif direction >= 0 and depth[i] > ext:
            ext = depth[i]; direction = direction or (1 if depth[i] - depth[0] > turn else 0)
        elif direction <= 0 and depth[i] < ext:
            ext = depth[i]
        if direction == 1 and ext - depth[i] > turn:          # was descending, now climbing
            p += 1; direction = -1; ext = depth[i]
        elif direction == -1 and depth[i] - ext > turn:       # was climbing, now descending
            p += 1; direction = 1; ext = depth[i]
        elif direction == 0 and abs(depth[i] - ext) > turn:
            direction = 1 if depth[i] > ext else -1
        pid[i] = p
    return pid


def step_interp(tq, t, v):
    """Value in effect at times tq (last value at or before), NaN before the first."""
    if not t.size:
        return np.full(tq.size, np.nan)
    k = np.searchsorted(t, tq, side="right") - 1
    return np.where(k >= 0, v[np.clip(k, 0, None)], np.nan)


def build_one(folder, deployment, out_dir=OUT_DIR, cache_dir=None):
    try:
        import dbdreader
        import gsw
    except ImportError as e:
        sys.exit(f"{e.name} is required:  pip install dbdreader gsw")
    cache = Path(cache_dir or CACHE_DIR)
    sci = ensure_cache(sci_files(folder), cache)
    if not sci:
        raise Skip(f"no readable .tbd/.tcd files in {folder}")
    flight = ensure_cache(sorted(p for p in Path(folder).rglob("*")
                                 if p.is_file() and p.suffix.lower() in FLIGHT_SUFFIXES), cache)
    start = deployment_start(deployment) or 0

    s = dbdreader.MultiDBD(filenames=[str(f) for f in sci], cacheDir=str(cache))
    names = set(s.parameterNames.get("sci", []))
    if "sci_water_pressure" not in names:
        s.close()
        raise Skip("no sci_water_pressure in the science files")
    tp, pr = _get(s, "sci_water_pressure")
    keep = tp >= start
    tp, pr = tp[keep], pr[keep] * 10.0                              # bar -> dbar
    raw = {}
    for var, (sensor, _) in SCI.items():
        if sensor in names:
            t, v = _get(s, sensor)
            k = t >= start
            raw[var] = (t[k], v[k])
    cond = _get(s, "sci_water_cond") if "sci_water_cond" in names else None
    s.close()
    if tp.size < 10:
        raise Skip("too few pressure values since the deployment started")

    # position (dead-reckoned) and depth-averaged current from the flight files
    lat = lon = np.full(tp.size, np.nan)
    u = v = None
    if flight:
        f = dbdreader.MultiDBD(filenames=[str(x) for x in flight], cacheDir=str(cache))
        eng = set(f.parameterNames.get("eng", []))
        for la_n, lo_n in (("m_lat", "m_lon"), ("m_gps_lat", "m_gps_lon")):
            if la_n in eng and lo_n in eng:
                ta, la = _get(f, la_n); to, lo = _get(f, lo_n)
                ok_a, ok_o = np.abs(la) <= 90, np.abs(lo) <= 180
                if ok_a.sum() > 1 and ok_o.sum() > 1:
                    lat = np.interp(tp, ta[ok_a], la[ok_a], left=np.nan, right=np.nan)
                    lon = np.interp(tp, to[ok_o], lo[ok_o], left=np.nan, right=np.nan)
                    # hold the end values a little past the ends of the flight record (1 h)
                    for arr, tt, vv in ((lat, ta[ok_a], la[ok_a]), (lon, to[ok_o], lo[ok_o])):
                        arr[(tp > tt[-1]) & (tp <= tt[-1] + 3600)] = vv[-1]
                        arr[(tp < tt[0]) & (tp >= tt[0] - 3600)] = vv[0]
                    break
        if "m_water_vx" in eng and "m_water_vy" in eng:
            u, v = _get(f, "m_water_vx"), _get(f, "m_water_vy")
        f.close()
    lat_for_depth = np.where(np.isfinite(lat), lat, np.nanmedian(lat) if np.isfinite(lat).any() else 0.0)
    depth = -gsw.z_from_p(pr, lat_for_depth)
    pid = split_profiles(tp, depth)

    # every variable onto the pressure time base (sensors sample together on the science computer;
    # nearest sample within 5 s, otherwise missing)
    cols = {"profile_id": pid.astype(float), "time": tp, "latitude": lat, "longitude": lon, "depth": depth}
    for var, (t, val) in raw.items():
        k = np.clip(np.searchsorted(t, tp), 1, max(t.size - 1, 1))
        if t.size < 2:
            continue
        near = np.where(np.abs(t[k - 1] - tp) <= np.abs(t[k] - tp), k - 1, k)
        cols[var] = np.where(np.abs(t[near] - tp) <= 5, val[near], np.nan)
    if cond is not None and "temperature" in cols:
        t, c = cond
        k = np.clip(np.searchsorted(t, tp), 1, max(t.size - 1, 1))
        near = np.where(np.abs(t[k - 1] - tp) <= np.abs(t[k] - tp), k - 1, k)
        cc = np.where(np.abs(t[near] - tp) <= 5, c[near], np.nan)
        sal = gsw.SP_from_C(cc * 10.0, cols["temperature"], pr)          # S/m -> mS/cm
        cols["salinity"] = np.where((cc > 0.1) & (sal > 2) & (sal < 42), sal, np.nan)
        # as pyglider.utils.get_derived_eos_raw (TEOS-10), so these match the processed/ERDDAP data
        lon_f = np.where(np.isfinite(lon), lon, np.nanmean(lon) if np.isfinite(lon).any() else 0.0)
        sa = gsw.SA_from_SP(cols["salinity"], pr, lon_f, lat_for_depth)
        ct = gsw.CT_from_t(sa, cols["temperature"], pr)
        cols["potential_density"] = 1000 + gsw.sigma0(sa, ct)
        cols["potential_temperature"] = gsw.pt0_from_t(cols["salinity"], cols["temperature"], pr)
    if u is not None:
        cols["u"] = step_interp(tp, *u); cols["v"] = step_interp(tp, *v)

    # reuse fetch_erddap's gridding: write the samples like a DAC download, grid, write
    variables = [n for n in fetch_erddap.SAMPLE_VARS if n in cols]
    with tempfile.TemporaryDirectory() as tmp:
        rawp = Path(tmp) / "raw.nc"
        ds = netCDF4.Dataset(rawp, "w")
        ds.createDimension("obs", tp.size)
        for name, arr in cols.items():
            x = ds.createVariable(name, "f8", ("obs",)); x[:] = arr
        ds.close()
        g = fetch_erddap.grid_dac(rawp, variables)
    fetch_erddap.fill_density(g)
    units = {var: unit for var, (_, unit) in SCI.items()}
    units.update(salinity="1", u="m s-1", v="m s-1", potential_density="kg m-3",
                 potential_temperature="degree_Celsius")
    glider = deployment.rsplit("-", 1)[0]
    info = {"globals": {"glider_name": glider}, "units": units}
    row = {"deployment": deployment, "mode": "realtime", "datasetID": ""}
    out = Path(out_dir) / f"{deployment}_glider-realtime-5m.nc"
    out.parent.mkdir(parents=True, exist_ok=True)
    before = out.read_bytes() if out.exists() else None
    tmp_out = out.with_suffix(".tmp")
    fetch_erddap.write_grid(g, info, row, "glider files", tmp_out, samples=True)
    with netCDF4.Dataset(tmp_out, "a") as ds:                 # not an ERDDAP dataset
        for a in ("source_dataset", "source_url"):
            if a in ds.ncattrs():
                ds.delncattr(a)
        ds.data_source = "glider files"
        ds.comment = NOTE
        ds.history = (f"realtime_tbd.py: {len(sci)} science and {len(flight)} flight files, gridded to "
                      f"{fetch_erddap.DZ:g} m bins (bin means per profile)")
        ds.time_coverage_end = dt.datetime.fromtimestamp(float(np.nanmax(tp)), dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    tmp_out.replace(out)
    state = "unchanged" if before == out.read_bytes() else ("new" if before is None else "updated")
    t1 = dt.datetime.fromtimestamp(float(np.nanmax(tp)), dt.timezone.utc)
    print(f"{deployment}: {len(sci)} science and {len(flight)} flight files -> {g['profile'].size} profiles, "
          f"{', '.join(variables)}; data through {t1:%Y-%m-%d %H:%M} UTC")
    print(f"  -> {out} ({state})")


def grid_times(path):
    with netCDF4.Dataset(path) as d:
        t = np.ma.filled(d["time"][:].astype("f8"), np.nan)
    return float(np.nanmin(t)), float(np.nanmax(t))


def merge_grids(erddap_path, glider_path, out_path):
    """One real-time grid from an ERDDAP real-time grid and a glider-file grid of the same deployment:
    the ERDDAP profiles from before the first glider-file profile, then every glider-file profile.
    Variables, depth bins and individual samples are combined (missing where a source lacks them)."""
    A, B = netCDF4.Dataset(erddap_path), netCDF4.Dataset(glider_path)
    f = lambda d, n: np.ma.filled(d[n][:].astype("f8"), np.nan)
    tb0 = float(np.nanmin(f(B, "time")))
    ka = np.where(f(A, "time") < tb0)[0]
    na, nb = ka.size, B.dimensions["time"].size
    da, db = f(A, "depth"), f(B, "depth")
    depth = da if da.size >= db.size else db
    out = netCDF4.Dataset(out_path, "w")
    for k in B.ncattrs():
        out.setncattr(k, B.getncattr(k))
    for k in ("source_dataset", "source_url", "project", "institution", "title", "summary", "date_modified"):
        if k in A.ncattrs():
            out.setncattr(k, A.getncattr(k))
    out.data_source = "ERDDAP + glider files"
    out.comment = (f"ERDDAP real-time profiles up to {dt.datetime.fromtimestamp(tb0, dt.timezone.utc):%Y-%m-%d %H:%M} UTC, "
                   "then profiles built from the files the glider sends. " + NOTE)
    out.createDimension("depth", depth.size); out.createDimension("time", na + nb)
    x = out.createVariable("depth", "f4", ("depth",)); x[:] = depth; x.units = "m"; x.positive = "down"
    for name in ("time", "latitude", "longitude", "profile") + tuple("dac_" + n for n in fetch_erddap.DAC_VARS):
        if name in A.variables or name in B.variables:
            a = f(A, name)[ka] if name in A.variables else np.full(na, np.nan)
            b = f(B, name) if name in B.variables else np.full(nb, np.nan)
            src = A if name in A.variables else B
            x = out.createVariable(name, "i4" if name == "profile" else "f8", ("time",),
                                   **({} if name == "profile" else {"fill_value": np.nan}))
            x[:] = np.nan_to_num(np.r_[a, b], nan=-1).astype("i4") if name == "profile" else np.r_[a, b]
            for att in ("units", "standard_name", "comment"):
                if att in src[name].ncattrs():
                    x.setncattr(att, src[name].getncattr(att))
    grids = [n for n in fetch_erddap.SAMPLE_VARS if (n in A.variables and A[n].dimensions == ("depth", "time"))
             or (n in B.variables and B[n].dimensions == ("depth", "time"))]
    for name in grids:
        g = np.full((depth.size, na + nb), np.nan)
        if name in A.variables:
            g[:da.size, :na] = f(A, name)[:, ka]
        if name in B.variables:
            g[:db.size, na:] = f(B, name)
        x = out.createVariable(name, "f4", ("depth", "time"), fill_value=np.float32(np.nan), zlib=True)
        x[:] = g.astype("f4")
        x.units = (B if name in B.variables else A)[name].getncattr("units") if "units" in (B if name in B.variables else A)[name].ncattrs() else ""
    if "sample" in A.dimensions and "sample" in B.dimensions:
        ta = f(A, "sample_time"); sa = np.where(np.isin(f(A, "sample_profile"), ka) & (ta < tb0))[0]
        remap = np.full(A.dimensions["time"].size, -1); remap[ka] = np.arange(na)
        nsa, nsb = sa.size, B.dimensions["sample"].size
        out.createDimension("sample", nsa + nsb)
        for name in [n for n in B.variables if n.startswith("sample_")] + \
                    [n for n in A.variables if n.startswith("sample_") and n not in B.variables]:
            a = f(A, name)[sa] if name in A.variables else np.full(nsa, np.nan)
            b = f(B, name) if name in B.variables else np.full(nsb, np.nan)
            if name == "sample_profile":
                a = remap[f(A, name)[sa].astype(int)]; b = f(B, name) + na
            dtype = "i4" if name == "sample_profile" else ("f8" if name in ("sample_time", "sample_latitude", "sample_longitude") else "f4")
            x = out.createVariable(name, dtype, ("sample",), zlib=True,
                                   **({"fill_value": np.float32(np.nan)} if dtype == "f4" else {}))
            x[:] = np.r_[a, b].astype(dtype)
            src = B if name in B.variables else A
            if "units" in src[name].ncattrs():
                x.units = src[name].getncattr("units")
    A.close(); B.close(); out.close()
    return na, nb


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("folder", nargs="?", help="deployment folder (searched recursively)")
    ap.add_argument("deployment", nargs="?", help="deployment name as on the site, e.g. chovy-20261203")
    ap.add_argument("--all", action="store_true", help="every deployment folder in the active-gliders folder (gliders.json)")
    ap.add_argument("--root", help="active-gliders folder (default: \"active_folder\" in gliders.json)")
    ap.add_argument("--cache-dir", help="folder for .cac/.ccc cache files (default: <repo>/cache)")
    ap.add_argument("--out-dir", default=str(OUT_DIR), help="default: <repo>/realtime")
    a = ap.parse_args(argv)
    import active_gliders
    if a.all:
        jobs = [(name, str(folder)) for name, folder in active_gliders.deployments(a.root)]
    elif a.folder and a.deployment:
        jobs = [(a.deployment, a.folder)]
    else:
        ap.error("give FOLDER DEPLOYMENT, or --all")
    for name, folder in jobs:
        try:
            build_one(folder, name, a.out_dir, a.cache_dir)
        except Skip as e:
            print(f"{name}: skipped - {e}")
        except SystemExit as e:
            if not a.all:
                raise
            print(f"{name}: FAILED - {e}")


if __name__ == "__main__":
    main()

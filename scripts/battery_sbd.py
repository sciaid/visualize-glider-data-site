#!/usr/bin/env python3
"""
battery_sbd.py - Battery and hull status for one glider deployment, read from the glider's
flight-computer files (.sbd/.scd, and .dbd/.dcd when recovered):

  m_coulomb_amphr_total   charge used (Ah) - the basis of the "% remaining" estimate
  m_coulomb_current       present draw (A)
  m_battery               battery voltage (V)
  m_vacuum                hull vacuum (inHg)
  m_leakdetect_voltage, m_leakdetect_voltage_forward, m_leakdetect_voltage_science (V)

    python scripts/battery_sbd.py FOLDER DEPLOYMENT [--capacity-ah 300] [--out-dir battery]
    python scripts/battery_sbd.py --all          # every deployment folder in the active-gliders folder

% remaining = 100 x (1 - m_coulomb_amphr_total / capacity). The glider's own
m_lithium_battery_relative_charge (surface dialog only, not in the .sbd files) uses the battery
capacity set in its autoexec.mi (f_coulomb_battery_capacity). Capacities and the recovery reserve
are in gliders.json:

    "battery": {"reserve_pct": 15,
                "capacity_ah": {"calanus": 300, "chovy": 300, "amlr06": 800, "amlr08": 800},
                "deployments": {"chovy-20261203": {"capacity_ah": 300}}}   # per-deployment override

capacity_ah is by glider name; a deployment entry overrides it (capacity can change between
deployments). Writes battery/<DEPLOYMENT>_battery.nc; glider_curtain.py shows it as the Battery panel.

Requirements: pip install dbdreader numpy netCDF4
"""
from __future__ import annotations

import argparse
import datetime as dt
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from solocam_tbd import CACHE_DIR, Skip, deployment_start, ensure_cache, merge  # noqa: E402

try:
    import netCDF4
except ImportError:  # pragma: no cover
    sys.exit("netCDF4 is required:  pip install netCDF4 numpy dbdreader")

ROOT = Path(__file__).resolve().parent.parent
FLIGHT_SUFFIXES = {".sbd", ".scd", ".dbd", ".dcd"}
SENSORS = {   # sensor -> (variable written, long name)
    "m_coulomb_amphr_total": ("amphr_total", "Charge used since the coulomb counter was reset"),
    "m_coulomb_current": ("current", "Battery current draw"),
    "m_battery": ("voltage", "Battery voltage"),
    "m_vacuum": ("vacuum", "Hull vacuum"),
    "m_leakdetect_voltage": ("leak_aft", "Leak detect voltage (aft)"),
    "m_leakdetect_voltage_forward": ("leak_forward", "Leak detect voltage (forward)"),
    "m_leakdetect_voltage_science": ("leak_science", "Leak detect voltage (science bay)"),
}


def flight_files(folder):
    return sorted(p for p in Path(folder).rglob("*") if p.is_file() and p.suffix.lower() in FLIGHT_SUFFIXES)


def read_flight(files, cache_dir):
    try:
        import dbdreader
    except ImportError:
        sys.exit("dbdreader is required:  pip install dbdreader")
    dbd = dbdreader.MultiDBD(filenames=[str(f) for f in files], cacheDir=str(cache_dir))
    eng = set(dbd.parameterNames.get("eng", []))
    have = [p for p in SENSORS if p in eng]
    if "m_coulomb_amphr_total" not in have and "m_battery" not in have:
        dbd.close()
        raise Skip("no m_coulomb_amphr_total or m_battery in these files (check the glider's sbdlist.dat)")
    out = {}
    for p in have:
        try:
            t, v = dbd.get(p, continue_on_reading_error=True)
        except TypeError:
            t, v = dbd.get(p)
        out[p] = (np.asarray(t, float), np.asarray(v, float))
    units = {p: dbd.parameterUnits.get(p, "") for p in have}
    dbd.close()
    return out, units


def write_battery(path, deployment, series, units, nfiles, capacity, reserve):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    ds = netCDF4.Dataset(tmp, "w")
    ds.deployment_name = deployment
    ds.source = f"{', '.join(series)} from {nfiles} flight files (.sbd/.scd/.dbd/.dcd), read with dbdreader"
    if capacity:
        ds.battery_capacity_ah = float(capacity)
    ds.recovery_reserve_pct = float(reserve)
    for sensor, (t, v) in series.items():
        name, long = SENSORS[sensor]
        ds.createDimension(name, t.size)
        x = ds.createVariable(f"{name}_time", "f8", (name,)); x[:] = t
        x.units = "seconds since 1970-01-01T00:00:00Z"
        x = ds.createVariable(name, "f8", (name,), zlib=True); x[:] = v
        x.units = units.get(sensor, ""); x.long_name = long; x.source_sensor = sensor
    ds.close()
    tmp.replace(path)


def build_one(folder, deployment, out_dir, capacity=None, reserve=15.0, cache_dir=None):
    files = flight_files(folder)
    if not files:
        raise Skip(f"no .sbd/.scd/.dbd/.dcd files in {folder}")
    cache = Path(cache_dir or CACHE_DIR)
    files = ensure_cache(files, cache)
    if not files:
        raise Skip("no readable flight files (cache files missing)")
    raw, units = read_flight(files, cache)
    start = deployment_start(deployment)
    series = {k: merge(t, v, start) for k, (t, v) in raw.items()}
    series = {k: tv for k, tv in series.items() if tv[0].size}
    if not series:
        raise Skip("no battery values since the deployment started")
    out = Path(out_dir) / f"{deployment}_battery.nc"
    before = out.read_bytes() if out.exists() else None
    write_battery(out, deployment, series, units, len(files), capacity, reserve)
    state = "unchanged" if before == out.read_bytes() else ("new" if before is None else "updated")
    print(f"{deployment}: {len(files)} flight files")
    if "m_coulomb_amphr_total" in series:
        t, v = series["m_coulomb_amphr_total"]
        t1 = dt.datetime.fromtimestamp(t[-1], dt.timezone.utc)
        msg = f"  {v[-1]:.1f} Ah used at {t1:%Y-%m-%d %H:%M} UTC"
        if capacity:
            msg += f" of {capacity:g} Ah: {100 * (1 - v[-1] / capacity):.1f}% remaining"
        else:
            msg += " (no battery capacity in gliders.json: % remaining not shown)"
        print(msg)
    print(f"  -> {out} ({state})")


def capacity_for(cfg, deployment):
    b = cfg.get("battery", {})
    dep = b.get("deployments", {}).get(deployment, {})
    glider = deployment.rsplit("-", 1)[0]
    return dep.get("capacity_ah", b.get("capacity_ah", {}).get(glider)), float(b.get("reserve_pct", 15))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("folder", nargs="?", help="folder with the deployment's .sbd/.scd files (searched recursively)")
    ap.add_argument("deployment", nargs="?", help="deployment name as on the site, e.g. chovy-20261203")
    ap.add_argument("--all", action="store_true", help="every deployment folder in the active-gliders folder (gliders.json)")
    ap.add_argument("--root", help="active-gliders folder (default: \"active_folder\" in gliders.json)")
    ap.add_argument("--capacity-ah", type=float, help="battery capacity (default: from gliders.json)")
    ap.add_argument("--cache-dir", help="folder for .cac/.ccc cache files (default: <repo>/cache)")
    ap.add_argument("--out-dir", default=str(ROOT / "battery"), help="default: <repo>/battery")
    a = ap.parse_args(argv)

    import active_gliders
    cfg = active_gliders.load_config()
    if a.all:
        jobs = [(name, str(folder)) for name, folder in active_gliders.deployments(a.root, cfg)]
    elif a.folder and a.deployment:
        jobs = [(a.deployment, a.folder)]
    else:
        ap.error("give FOLDER DEPLOYMENT, or --all")
    for name, folder in jobs:
        cap, reserve = capacity_for(cfg, name)
        if a.capacity_ah and not a.all:
            cap = a.capacity_ah
        try:
            build_one(folder, name, a.out_dir, cap, reserve, a.cache_dir)
        except Skip as e:
            print(f"{name}: skipped - {e}")
        except SystemExit as e:
            if not a.all:
                raise
            print(f"{name}: FAILED - {e}")


if __name__ == "__main__":
    main()

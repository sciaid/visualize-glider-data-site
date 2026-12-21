#!/usr/bin/env python3
"""
glider_curtain.py - Interactive 3D "curtain" viewer for one gridded glider deployment.

Builds a self-contained HTML page from a PyGlider-style gridded NetCDF file
(dimensions depth x time, 1-D time/latitude/longitude per profile), e.g.
amlr04-20221205_grid-delayed-5m.nc.

    python glider_curtain.py FILE.nc [FILE2.nc ...] [-o OUT_DIR] [options]

One page per file: <deployment>_curtain.html. Open it in a web browser.

The page shows
  * a 3D curtain hanging below the glider track (km east/north x depth),
  * a 2D time-depth section of the same variable,
  * buttons to switch variable (default: temperature, salinity, chlorophyll, oxygen),
  * colour map, colour range, log scale (default on for chlorophyll),
  * vertical exaggeration and a date-window slider (repeat transects overlap
    in 3D, so narrow the window to see one pass at a time),
  * a readout of time / position / depth / all variables under the cursor.

Requirements: pip install netCDF4 numpy
Optional:     pip install plotly   -> the plotting library is embedded in the
              page, so it works offline. Without it the page loads plotly.js
              from the internet.

Notes
  * Gridded QC variables (*_qc) are bin-averaged flags in these files and are
    not used for masking; values are shown as stored.
"""

from __future__ import annotations

import argparse
import base64
import datetime as dt
import json
import sys
from pathlib import Path

import numpy as np

try:
    import netCDF4
except ImportError:  # pragma: no cover
    sys.exit("netCDF4 is required:  pip install netCDF4 numpy")

PLOTLY_CDN = "https://cdn.plot.ly/plotly-2.35.2.min.js"
ECHO_DIR = Path(__file__).resolve().parent.parent / "echo"     # <deployment>_echo.nc from echo_ad2.py
CAMERA_DIR = Path(__file__).resolve().parent.parent / "camera"  # <deployment>_camera.nc from solocam_tbd.py
BATTERY_DIR = Path(__file__).resolve().parent.parent / "battery"  # <deployment>_battery.nc from battery_sbd.py
LEAK_WARN_V = 2.0       # leak-detect voltage below this (dry ~2.5 V) -> warning
# Echosounder layer: variables shown (calibrated Sv), with their labels
ECHO_VARS = {"sv_70khz": "Sv 70 kHz", "sv_120khz": "Sv 120 kHz"}

# Display defaults per variable: (label, colour map, log scale)
VAR_DEFAULTS = {
    "temperature": ("Temperature", "thermal", False),
    "potential_temperature": ("Potential temperature", "thermal", False),
    "salinity": ("Salinity", "haline", False),
    "chlorophyll": ("Chlorophyll", "algae", True),
    "oxygen_concentration": ("Oxygen", "deep", False),
    "oxygen_saturation": ("Oxygen saturation", "deep", False),
    "density": ("Density", "dense", False),
    "potential_density": ("Potential density", "dense", False),
    "backscatter_700": ("Backscatter 700 nm", "turbid", True),
    "cdom": ("CDOM", "matter", False),
}
# Variables shown by default. A deployment shows whichever of these its file has data for; the rest
# are listed as "not measured" (gliders carry different sensor packages).
DEFAULT_VARS = "temperature,salinity,chlorophyll,oxygen_concentration,cdom,backscatter_700"
UNIT_TEXT = {"m-1 sr-1": "m⁻¹ sr⁻¹"}

# cmocean colour maps sampled at 11 stops (Thyng et al. 2016, doi:10.5670/oceanog.2016.66)
CMAPS = {
    "thermal": ["#042333", "#0f326a", "#40349f", "#674396", "#8b538d", "#b15f82", "#d66c6c", "#f3824d", "#fca63c", "#f7d045", "#e8fa5b"],
    "haline": ["#2a186c", "#2927a2", "#0d4e96", "#18668c", "#2b7b88", "#3a9087", "#4aa584", "#62ba7b", "#89cd6d", "#bfdc6c", "#fdef9a"],
    "algae": ["#d7f9d0", "#b2e3a5", "#8ecf7c", "#66bb58", "#3ba83f", "#17923b", "#0d7a3f", "#11633b", "#134d33", "#11372a", "#0b2219"],
    "oxy": ["#400505", "#6f0c0b", "#930d0d", "#606060", "#7c7c7b", "#999998", "#b8b7b6", "#d8d7d5", "#ebe952", "#dbbf23", "#dcaf00"],
    "deep": ["#fdfecc", "#c3eaa9", "#8cd5a1", "#62bba2", "#4ea0a0", "#43859d", "#3e6a98", "#424f8d", "#3e3b6a", "#2f2a47", "#281a2c"],
    "dense": ["#e6f1f1", "#bbd8e0", "#93bfd8", "#749fd5", "#6f7dcf", "#7059b8", "#6c3a96", "#5f2171", "#4a1550", "#300e31", "#360e24"],
    "matter": ["#feedb0", "#faca90", "#f5a773", "#ee855e", "#e26253", "#ce4356", "#b32e5f", "#932063", "#721a60", "#4f1652", "#2f0f3e"],
    "turbid": ["#e9f6ab", "#dbd987", "#cfbc66", "#c4a14d", "#b58740", "#a1703b", "#8a5e3a", "#704d37", "#563e30", "#3b2f27", "#221f1b"],
    "tempo": ["#fff6f4", "#d8ddcb", "#b1c6a6", "#87b08d", "#5d9b7f", "#348378", "#1c6b6f", "#185263", "#183b52", "#162540", "#151d44"],
    "viridis": ["#440154", "#482878", "#3e4989", "#31688e", "#26828e", "#1f9e89", "#35b779", "#6ece58", "#b5de2b", "#fde725", "#fde725"],
    # one-hue blue ramp, light -> dark, for echosounder Sv (stronger backscatter = darker)
    "blues": ["#cde2fb", "#b7d3f6", "#9ec5f4", "#86b6ef", "#6da7ec", "#5598e7", "#3987e5", "#2a78d6", "#1c5cab", "#104281", "#0d366b"],
    # jet-style rainbow, offered because many glider portals default to it; not perceptually uniform
    "rainbow": ["#00007f", "#0000ff", "#0063ff", "#00d4ff", "#4effa9", "#a9ff4e", "#ffe600", "#ff7a00", "#ff1400", "#b20000", "#7f0000"],
}


def _f(var):
    a = var[:]
    return np.ma.filled(a.astype("f8"), np.nan) if np.ma.isMaskedArray(a) else np.asarray(a, "f8")


def _b64(a):
    return base64.b64encode(np.ascontiguousarray(a, dtype="<f4").tobytes()).decode("ascii")


def load(path, var_names, profile_step, bathy=None, echo_dir=None):
    ds = netCDF4.Dataset(path)
    for need in ("time", "latitude", "longitude", "depth"):
        if need not in ds.variables:
            sys.exit(f"{path}: missing variable '{need}' - expected a gridded (depth x time) glider file")
    t = _f(ds["time"]); lat = _f(ds["latitude"]); lon = _f(ds["longitude"]); depth = _f(ds["depth"])
    units = getattr(ds["time"], "units", "")
    if units and not units.lower().startswith("seconds since 1970-01-01"):
        dates = netCDF4.num2date(t, units, only_use_cftime_datetimes=False, only_use_python_datetimes=True)
        t = netCDF4.date2num(dates, "seconds since 1970-01-01", calendar="standard")

    good = np.isfinite(t) & np.isfinite(lat) & np.isfinite(lon)
    idx = np.where(good)[0][::max(1, profile_step)]
    idx = idx[np.argsort(t[idx], kind="stable")]

    variables, absent = [], []
    deepest = 0
    for name in var_names:
        if name not in ds.variables:
            print(f"  note: {name} not in file, skipped")
            absent.append({"name": name, "label": VAR_DEFAULTS.get(name, (name,))[0]})
            continue
        v = ds[name]
        a = _f(v)
        if a.shape != (depth.size, t.size):
            if a.shape == (t.size, depth.size):
                a = a.T
            else:
                print(f"  note: {name} has shape {a.shape}, expected (depth, time); skipped")
                continue
        a = a[:, idx]
        rows = np.where(np.isfinite(a).any(axis=1))[0]
        if rows.size == 0:
            print(f"  note: {name} is all missing, skipped")
            absent.append({"name": name, "label": VAR_DEFAULTS.get(name, (name,))[0]})
            continue
        deepest = max(deepest, rows.max())
        label, cmap, log = VAR_DEFAULTS.get(name, (getattr(v, "long_name", name), "viridis", False))
        units = getattr(v, "units", "")
        units = UNIT_TEXT.get(units.strip(), units)
        if name == "salinity" and units.strip() in ("1e-3", "0.001", "1", "PSU", "psu", "PSS-78"):
            units = "PSU"
        variables.append({"name": name, "label": label, "units": units,
                          "cmap": cmap, "log": log, "arr": a})
    if not variables:
        sys.exit(f"{path}: none of {var_names} found")

    nd = deepest + 1
    lat0, lon0 = float(np.nanmean(lat[idx])), float(np.nanmean(lon[idx]))
    kx = 111.32 * np.cos(np.radians(lat0))
    x = (lon[idx] - lon0) * kx
    y = (lat[idx] - lat0) * 110.57

    meta = {a: str(getattr(ds, a)) for a in ("deployment_name", "glider_name", "institution", "data_mode",
                                              "time_coverage_start", "time_coverage_end") if hasattr(ds, a)}
    name = meta.get("deployment_name") or Path(path).stem
    data = {
        "name": name, "file": Path(path).name, "meta": meta,
        "nProf": int(idx.size), "nDepth": int(nd),
        "depth": [round(float(d), 2) for d in depth[:nd]],
        "time": [int(round(float(s))) for s in t[idx]],
        "lat": [round(float(s), 5) for s in lat[idx]],
        "lon": [round(float(s), 5) for s in lon[idx]],
        "x": _b64(x), "y": _b64(y),
        "vars": [], "absent": absent,
    }
    data["aux"] = derived_block(ds, idx, depth, nd, t[idx], lat[idx], lon[idx])
    echo = echo_block(name, echo_dir, t[idx], lat[idx], lon[idx], lat0, lon0, kx)
    if echo:
        data["echo"] = echo
    mem = echo_memory(name, echo_dir)
    if mem:
        data["echoMemory"] = mem
    cam = camera_block(name)
    if cam:
        data["camera"] = cam
    bat = battery_block(name)
    if bat:
        data["battery"] = bat
    grids = bathy if isinstance(bathy, (list, tuple)) else ([bathy] if bathy is not None else [])
    grid = pick_bathy(grids, lat[idx], lon[idx]) if grids else None
    if grid is not None:
        data["bathy"] = bathy_block(grid, lat[idx], lon[idx], lat0, lon0, kx)
    elif grids:
        print("  note: no bathymetry grid covers this deployment; built without seafloor")
    for v in variables:
        arr = v["arr"][:nd]
        fin = arr[np.isfinite(arr)]
        lo, hi = np.percentile(fin, [1, 99])
        pos = fin[fin > 0]
        llo, lhi = (np.percentile(pos, [1, 99]) if pos.size else (lo, hi))
        cover = float(np.isfinite(arr).any(axis=0).mean())          # share of profiles with data
        data["vars"].append({
            "name": v["name"], "label": v["label"], "units": v["units"], "coverage": round(cover, 3),
            "cmap": v["cmap"], "log": v["log"],
            "range": [float(f"{lo:.4g}"), float(f"{hi:.4g}")],
            "logRange": [float(f"{llo:.4g}"), float(f"{lhi:.4g}")],
            "data": _b64(arr),  # row-major: depth x profile
        })
    if "sample" in ds.dimensions and "sample_time" in ds.variables:
        smp = samples_block(ds, idx, t, lat0, lon0, kx, [v["name"] for v in data["vars"]])
        if smp:
            data["samples"] = smp
    ds.close()
    return data


def echo_file(name, echo_dir=None):
    p = Path(echo_dir or ECHO_DIR) / f"{name}_echo.nc"
    return p if p.exists() else None


def echo_memory(name, echo_dir=None):
    """Storage used on the echosounder (mem_* in echo/<name>_echo.nc), also for instruments that
    send no processed echo profiles. Shown in the Echosounder panel as a "still recording" check."""
    p = echo_file(name, echo_dir)
    if p is None:
        return None
    with netCDF4.Dataset(p) as e:
        if "mem_used" not in e.variables:
            return None
        mt, mu, mtot = _f(e["mem_time"]), _f(e["mem_used"]), _f(e["mem_total"])
        est = _f(e["mem_time_estimated"]) if "mem_time_estimated" in e.variables else np.zeros(mt.size)
        meta = {k: str(getattr(e, k)) for k in ("instrument", "instrument_serial_number") if hasattr(e, k)}
    ok = np.isfinite(mt) & np.isfinite(mu)
    if not ok.any():
        return None
    return {"time": [int(x) for x in mt[ok]], "usedGB": [round(float(x) / 1e9, 4) for x in mu[ok]],
            "totalGB": round(float(np.nanmax(mtot)) / 1e9, 2), "estimated": [int(x) for x in est[ok]], "meta": meta}


def camera_file(name, camera_dir=None):
    p = Path(camera_dir or CAMERA_DIR) / f"{name}_camera.nc"
    return p if p.exists() else None


_BYTES_PER = {"b": 1, "byte": 1, "bytes": 1, "kb": 1e3, "kbyte": 1e3, "kbytes": 1e3, "mb": 1e6, "mbyte": 1e6,
              "mbytes": 1e6, "gb": 1e9, "gbyte": 1e9, "gbytes": 1e9, "kib": 1024, "mib": 1024 ** 2, "gib": 1024 ** 3}


def camera_stats(img_t, img, disk_t, free_gb, window_h=72.0, stall_h=12.0):
    """Rates and the out-of-space estimate for the Camera panel.

    Rates use the reports of the last `window_h` hours (the whole record if that holds fewer than 3
    reports or under 12 h), so a change of sampling plan shows up within a few days:
      * free-space rate: least-squares slope of free space against time (GB/day);
      * images per day: images added in the window / its length. A drop in the image count is taken
        as a reset (camera restart or new folder): the count after it is all new images;
      * days left = free space now / free-space rate, counted from the last report.
    """
    out = {}
    def window(t):
        if t.size < 2:
            return np.arange(t.size)
        w = np.where(t >= t[-1] - window_h * 3600)[0]
        if w.size < 3 or (t[-1] - t[w[0]]) < 12 * 3600:
            w = np.arange(t.size)
        return w
    if img.size:
        d = np.diff(img)
        inc = np.where(d < 0, img[1:], d)                 # drop = reset
        out["imagesTaken"] = int(round(float(inc.sum()))) if inc.size else 0
        out["resets"] = int((d < 0).sum())
        w = window(img_t)
        span = (img_t[w[-1]] - img_t[w[0]]) / 86400
        if w.size >= 2 and span > 0:
            out["imgPerDay"] = round(float(inc[w[0]:w[-1]].sum()) / span, 1)
            out["imgWindowH"] = round(span * 24)
        ref = np.where(img_t <= img_t[-1] - stall_h * 3600)[0]
        if ref.size:
            r = ref[-1]
            out["imgRecent"] = int(round(float(inc[r:].sum())))
            out["imgRecentH"] = round((img_t[-1] - img_t[r]) / 3600)
    if free_gb.size:
        w = window(disk_t)
        if w.size >= 2 and disk_t[w[-1]] > disk_t[w[0]]:
            days = (disk_t[w] - disk_t[w[0]]) / 86400
            slope = float(np.polyfit(days, free_gb[w], 1)[0])          # GB/day (negative while filling)
            out["freePerDay"] = round(slope, 4)
            out["fitT"] = [int(disk_t[w[0]]), int(disk_t[w[-1]])]
            b = float(np.mean(free_gb[w]) - slope * np.mean(days))
            out["fitV"] = [round(b, 4), round(b + slope * days[-1], 4)]
            if slope < 0:
                left = float(free_gb[-1]) / -slope
                out["daysLeft"] = round(left, 1)
                out["fullTime"] = int(disk_t[-1] + left * 86400)
                if out.get("imgPerDay"):
                    out["mbPerImage"] = round(-slope * 1000 / out["imgPerDay"], 2)
    return out


def camera_block(name, camera_dir=None):
    """Camera (SoloCam) status from camera/<name>_camera.nc (solocam_tbd.py): image count and free
    disk space over time, with rates and an out-of-space estimate. Shown as the Camera panel."""
    p = camera_file(name, camera_dir)
    if p is None:
        return None
    with netCDF4.Dataset(p) as c:
        it, im = _f(c["img_time"]), _f(c["image_files"])
        dt_, fr = _f(c["disk_time"]), _f(c["free_disk_space"])
        unit = str(getattr(c["free_disk_space"], "units", "")).strip()
        cap = float(getattr(c, "disk_capacity_gb", np.nan))
        inst = str(getattr(c, "instrument", ""))
    k = _BYTES_PER.get(unit.lower().replace(" ", ""))
    if k is not None:                                    # convert to GB
        fr, unit_out = fr * k / 1e9, "GB"
    else:
        unit_out = unit or "(units not given)"
    a, b = np.isfinite(it) & np.isfinite(im), np.isfinite(dt_) & np.isfinite(fr)
    it, im, dt_, fr = it[a], im[a], dt_[b], fr[b]
    if not (it.size or dt_.size):
        return None
    out = {"imgTime": [int(x) for x in it], "images": [int(round(x)) for x in im],
           "diskTime": [int(x) for x in dt_], "free": [round(float(x), 4) for x in fr],
           "freeUnits": unit_out, "rawUnits": unit, "instrument": inst,
           "stats": camera_stats(it, im, dt_, fr)}
    if unit_out != "GB":
        out["stats"].pop("mbPerImage", None)
    if np.isfinite(cap):
        out["capacityGB"] = cap
    s = out["stats"]
    print(f"  camera: {it.size} image-count and {dt_.size} free-space reports"
          + (f"; {s['daysLeft']} days of space left at the current rate" if "daysLeft" in s else ""))
    return out


def battery_file(name, battery_dir=None):
    p = Path(battery_dir or BATTERY_DIR) / f"{name}_battery.nc"
    return p if p.exists() else None


def battery_block(name, battery_dir=None, window_h=72.0):
    """Battery panel from battery/<name>_battery.nc (battery_sbd.py): % remaining from charge used
    (m_coulomb_amphr_total) and the battery capacity, the use rate over the last `window_h` hours
    (least-squares slope of Ah used), the date the recovery reserve is reached at that rate, battery
    voltage, and hull vacuum / leak-detect voltages as a health check."""
    p = battery_file(name, battery_dir)
    if p is None:
        return None
    out = {"series": {}}
    with netCDF4.Dataset(p) as b:
        cap = float(getattr(b, "battery_capacity_ah", np.nan))
        out["reservePct"] = float(getattr(b, "recovery_reserve_pct", 15.0))
        for var in ("amphr_total", "current", "voltage", "vacuum", "leak_aft", "leak_forward", "leak_science"):
            if var in b.variables:
                t, v = _f(b[f"{var}_time"]), _f(b[var])
                ok = np.isfinite(t) & np.isfinite(v)
                if ok.any():
                    out["series"][var] = {"t": [int(x) for x in t[ok]], "v": [round(float(x), 4) for x in v[ok]]}
    S = out["series"]
    if not S:
        return None
    if np.isfinite(cap):
        out["capacityAh"] = cap
    st = {}
    if "amphr_total" in S:
        t, a = np.array(S["amphr_total"]["t"], float), np.array(S["amphr_total"]["v"], float)
        w = np.where(t >= t[-1] - window_h * 3600)[0]
        if w.size < 3 or t[-1] - t[w[0]] < 12 * 3600:
            w = np.arange(t.size)
        if w.size >= 2 and t[w[-1]] > t[w[0]]:
            days = (t[w] - t[w[0]]) / 86400
            rate = float(np.polyfit(days, a[w], 1)[0])               # Ah/day
            st["ahPerDay"] = round(rate, 2); st["rateWindowH"] = round((t[w[-1]] - t[w[0]]) / 3600)
            if np.isfinite(cap):
                st["pctPerDay"] = round(100 * rate / cap, 3)
        if np.isfinite(cap):
            st["pct"] = round(100 * (1 - a[-1] / cap), 1)
            reserve_ah = cap * (1 - out["reservePct"] / 100)
            if st.get("ahPerDay", 0) > 0:
                left = (reserve_ah - a[-1]) / st["ahPerDay"]
                st["daysToReserve"] = round(float(left), 1)
                st["reserveTime"] = int(t[-1] + left * 86400)
    if "vacuum" in S:
        t, v = np.array(S["vacuum"]["t"], float), np.array(S["vacuum"]["v"], float)
        r = np.where(t >= t[-1] - window_h * 3600)[0]
        st["vacuum"] = round(float(v[-1]), 2); st["vacuumChange"] = round(float(v[-1] - v[r[0]]), 2)
    leaks = {k: S[k]["v"][-1] for k in ("leak_aft", "leak_forward", "leak_science") if k in S}
    if leaks:
        st["leakMin"] = round(min(leaks.values()), 3)
        st["leakLow"] = [k.split("_")[1] for k, v in leaks.items() if v < LEAK_WARN_V]
    out["stats"] = st
    out["leakWarnV"] = LEAK_WARN_V
    print(f"  battery: {st.get('pct', '?')}% remaining"
          + (f", reserve ({out['reservePct']:g}%) in {st['daysToReserve']} days" if "daysToReserve" in st else ""))
    return out


def echo_block(name, echo_dir, t, lat, lon, lat0, lon0, kx, max_gap=6 * 3600):
    """Echosounder layer from echo/<name>_echo.nc (echo_ad2.py): its own profile axis, placed by
    interpolating in time along this deployment's track (the same positions as the curtain)."""
    p = echo_file(name, echo_dir)
    if p is None:
        return None
    e = netCDF4.Dataset(p)
    if "time" not in e.variables or e.dimensions["time"].size == 0:     # memory reports only
        e.close()
        return None
    te = _f(e["time"]); ze = _f(e["depth"])
    keep = np.isfinite(te) & (te >= t[0] - max_gap) & (te <= t[-1] + max_gap)
    if not keep.any():
        print(f"  note: {p.name} has no profiles within this deployment's track; echo layer skipped")
        e.close()
        return None
    te = te[keep]
    o = np.argsort(te, kind="stable"); te = te[o]
    la = np.interp(te, t, lat); lo = np.interp(te, t, lon)
    arrs = {}
    for v, label in ECHO_VARS.items():
        if v in e.variables:
            a = _f(e[v])
            a = (a.T if a.shape == (keep.size, ze.size) else a)[:, keep][:, o]
            if np.isfinite(a).any():
                arrs[v] = (label, a, e[v])
    if not arrs:
        e.close()
        return None
    rows = np.where(np.any([np.isfinite(a).any(axis=1) for _, a, _ in arrs.values()], axis=0))[0]
    nd = int(rows.max()) + 1
    pooled = np.concatenate([a[:nd][np.isfinite(a[:nd])] for _, a, _ in arrs.values()])
    lo1, hi1 = np.percentile(pooled, [1, 99])                     # one colour range for both frequencies
    rng = [float(f"{lo1:.4g}"), float(f"{hi1:.4g}")]
    out = {
        "nProf": int(te.size), "nDepth": nd,
        "depth": [round(float(d), 2) for d in ze[:nd]],
        "time": [int(round(float(s))) for s in te],
        "lat": [round(float(s), 5) for s in la], "lon": [round(float(s), 5) for s in lo],
        "x": _b64((lo - lon0) * kx), "y": _b64((la - lat0) * 110.57),
        "meta": {k: str(getattr(e, k)) for k in ("instrument", "instrument_serial_number", "calibration_date",
                                                  "calibration_source", "processing") if hasattr(e, k)},
        "file": p.name,
        "vars": [],
    }
    for v, (label, a, var) in arrs.items():
        out["vars"].append({"name": v, "label": label, "units": "dB", "cmap": "blues", "log": False,
                            "range": rng, "logRange": rng, "data": _b64(a[:nd]),
                            "freq": float(getattr(var, "frequency_khz", np.nan))})
    e.close()
    print(f"  echo layer: {te.size} profiles from {p.name} ({', '.join(out['vars'][i]['label'] for i in range(len(out['vars'])))})")
    return out


def samples_block(ds, idx, t, lat0, lon0, kx, var_names):
    """Individual samples kept by fetch_erddap.py for real-time data: time (s after the first
    profile), depth, km east/north, profile column (in the viewer's profile order) and one array per
    displayed variable (null where the file has none)."""
    col = np.full(t.size, -1, int)
    col[idx] = np.arange(idx.size)                       # file profile index -> viewer column
    sp = np.asarray(ds["sample_profile"][:], int)
    ok = (sp >= 0) & (sp < t.size)
    prof = np.where(ok, col[np.clip(sp, 0, t.size - 1)], -1)
    st = _f(ds["sample_time"]); sd = _f(ds["sample_depth"])
    sla = _f(ds["sample_latitude"]); slo = _f(ds["sample_longitude"])
    keep = (prof >= 0) & np.isfinite(st) & np.isfinite(sd)
    if not keep.any():
        return None
    prof, st, sd, sla, slo = prof[keep], st[keep], sd[keep], sla[keep], slo[keep]
    # position: the sample's own, else its profile's
    lat_p, lon_p = _f(ds["latitude"])[idx][prof], _f(ds["longitude"])[idx][prof]
    sla = np.where(np.isfinite(sla), sla, lat_p); slo = np.where(np.isfinite(slo), slo, lon_p)
    t0 = float(t[idx][0])
    out = {"n": int(prof.size), "t0": t0,
           "t": _b64(st - t0), "depth": _b64(sd),
           "x": _b64((slo - lon0) * kx), "y": _b64((sla - lat0) * 110.57),
           "prof": _b64(prof.astype("f4")), "vars": []}
    for name in var_names:
        key = f"sample_{name}"
        out["vars"].append(_b64(_f(ds[key])[keep]) if key in ds.variables else None)
    return out


# --------------------------------------------------------------------------- #
# Derived quantities
# --------------------------------------------------------------------------- #
def sigma0_eos80(S, theta):
    """Potential density anomaly (kg m-3) at p=0, UNESCO EOS-80 (Millero & Poisson 1981).
    Used only for background isopycnals on the T-S diagram."""
    T = theta * 1.00024  # ITS-90 -> IPTS-68
    rw = (999.842594 + 6.793952e-2 * T - 9.095290e-3 * T**2 + 1.001685e-4 * T**3
          - 1.120083e-6 * T**4 + 6.536332e-9 * T**5)
    A = 8.24493e-1 - 4.0899e-3 * T + 7.6438e-5 * T**2 - 8.2467e-7 * T**3 + 5.3875e-9 * T**4
    B = -5.72466e-3 + 1.0227e-4 * T - 1.6546e-6 * T**2
    return rw + A * S + B * np.abs(S) ** 1.5 + 4.8314e-4 * S**2 - 1000.0


def sun_elevation(t_epoch, lat, lon):
    """Solar elevation angle (deg, no refraction), NOAA/Astronomical Almanac low-precision
    formulae; accurate to ~0.01 deg, ample for day/night classification."""
    n = t_epoch / 86400.0 + 2440587.5 - 2451545.0
    L = np.radians((280.460 + 0.9856474 * n) % 360)
    g = np.radians((357.528 + 0.9856003 * n) % 360)
    lam = L + np.radians(1.915) * np.sin(g) + np.radians(0.020) * np.sin(2 * g)
    eps = np.radians(23.439 - 4e-7 * n)
    ra = np.arctan2(np.cos(eps) * np.sin(lam), np.cos(lam))
    dec = np.arcsin(np.sin(eps) * np.sin(lam))
    gmst = np.radians((280.46061837 + 360.98564736629 * n) % 360)
    ha = gmst + np.radians(lon) - ra
    la = np.radians(lat)
    return np.degrees(np.arcsin(np.sin(la) * np.sin(dec) + np.cos(la) * np.cos(dec) * np.cos(ha)))


# --------------------------------------------------------------------------- #
# Mixed-layer depth: several definitions, shown side by side in the viewer
# --------------------------------------------------------------------------- #
# Threshold reference depth. The usual 10 m (de Boyer Montegut et al. 2004) cannot see mixed layers
# shallower than 10 m, which are common in the California upwelling system, so those regions use 5 m.
MLD_REF_DEFAULT = 10.0
MLD_REF_BY_REGION = {"Northern California": 5.0, "Southern California": 5.0}
MLD_MAX_DEPTH = 500.0      # profiles are searched in the upper 500 m only
PE_ENERGY = 10.0           # J m-2, potential-energy method (Reichl et al. 2022 use 10 J m-2)
GRAV = 9.81
# Bump when the derived quantities change: build_site.py rebuilds deployments made with an older version.
PROCESSING_VERSION = 2
# key, label, citation. Order = order in the viewer.
MLD_METHODS = [
    ("dsig", "Δσθ = 0.03 kg m⁻³", "density threshold; de Boyer Montégut et al. 2004"),
    ("dt", "|ΔT| = 0.2 °C (isothermal layer)", "temperature threshold; de Boyer Montégut et al. 2004"),
    ("dsigv", "Δσθ equivalent to 0.2 °C", "variable density threshold; de Boyer Montégut et al. 2004"),
    ("ht", "Holte & Talley 2009 (density)", "hybrid algorithm; Holte & Talley 2009"),
    ("pe", f"Potential energy {PE_ENERGY:g} J m⁻²", "energy method; Reichl et al. 2022"),
]


def _threshold_depth(d, v, ref, delta, absolute=False):
    """Shallowest depth below `ref` where v differs from its value at `ref` by more than `delta`
    (v - vref, or |v - vref| with absolute=True), interpolated between samples. NaN where the
    profile has no data within ref + 5 m or never crosses the threshold."""
    if d.size < 3 or d[0] > ref + 5:
        return np.nan
    vref = np.interp(ref, d, v) if d[0] <= ref else v[0]
    x = np.abs(v - vref) if absolute else v - vref
    k = np.where((d > ref) & (x > delta))[0]
    if k.size == 0:
        return np.nan
    k = k[0]
    if k == 0 or d[k - 1] < ref:          # crossing between ref and the first sample below it
        d0, x0 = ref, 0.0
    else:
        d0, x0 = d[k - 1], x[k - 1]
    d1, x1 = d[k], x[k]
    return float(d0 + (delta - x0) * (d1 - d0) / (x1 - x0)) if x1 != x0 else float(d1)


def _pe_depth(d, sig, energy=PE_ENERGY, dz=0.5):
    """Potential-energy MLD (Reichl et al. 2022): the depth h at which mixing the layer 0..h to its
    mean density would take `energy` J m-2, i.e. phi(h) = g * integral_0^h z (rho(z) - mean_h) dz,
    z positive down. sigma-theta is interpolated to 0.5 m; above the first sample it is taken as
    the first sample's value. NaN where the profile starts below 10 m or phi never reaches `energy`."""
    if d.size < 3 or d[0] > 10:
        return np.nan
    z = np.arange(dz / 2, d[-1], dz)
    if z.size < 2:
        return np.nan
    rho = np.interp(z, d, sig)
    h = np.arange(1, z.size + 1) * dz
    phi = GRAV * (np.cumsum(z * rho) * dz - np.cumsum(rho) * dz / h * np.cumsum(z) * dz)
    k = np.where(phi >= energy)[0]
    if k.size == 0:
        return np.nan
    k = k[0]
    if k == 0:
        return float(h[0])
    return float(h[k - 1] + (energy - phi[k - 1]) * dz / (phi[k] - phi[k - 1]))


def _ht_class():
    """HolteAndTalley from the copy of the `holteandtalley` package in scripts/holteandtalley (MIT
    licence, G. Finucane; fixed to run with numpy >= 2, see its README). None if it cannot be loaded."""
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    try:
        from holteandtalley import HolteAndTalley
    except ImportError:
        return None
    return HolteAndTalley


def _ht_depth(d, T, S, sig):
    """Holte & Talley (2009) density-algorithm MLD, via the Python port of the authors' MATLAB code in
    scripts/holteandtalley (depth in m is used for pressure in dbar, < 1 % different in the upper
    500 m). NaN when the algorithm fails on the profile (e.g. too few samples)."""
    HolteAndTalley = _ht_class()
    if not HolteAndTalley:
        return np.nan
    if d.size < 8 or d[0] > 15:
        return np.nan
    import warnings
    try:
        with warnings.catch_warnings(), np.errstate(all="ignore"):
            warnings.simplefilter("ignore")
            m = float(HolteAndTalley(d.tolist(), T.tolist(), S.tolist(), sig.tolist()).densityMLD)
    except Exception:
        return np.nan
    return m if np.isfinite(m) and d[0] <= m <= d[-1] else np.nan


def profile_mlds(d, T, S, sig, ref):
    """All MLD definitions for one profile. d: depth (m, increasing); T: (potential) temperature;
    S: salinity; sig: sigma-theta (kg m-3); any of T/S/sig may hold NaN. Returns {key: depth or NaN}."""
    out = {k: np.nan for k, _, _ in MLD_METHODS}
    keep = d <= MLD_MAX_DEPTH
    d, T, S, sig = d[keep], T[keep], S[keep], sig[keep]
    fs, ft = np.isfinite(sig), np.isfinite(T)
    if fs.sum() >= 3:
        out["dsig"] = _threshold_depth(d[fs], sig[fs], ref, 0.03)
        out["pe"] = _pe_depth(d[fs], sig[fs])
    if ft.sum() >= 3:
        out["dt"] = _threshold_depth(d[ft], T[ft], ref, 0.2, absolute=True)
    fa = fs & ft & np.isfinite(S)
    if fa.sum() >= 3:
        da, Ta, Sa, ga = d[fa], T[fa], S[fa], sig[fa]
        if da[0] <= ref + 5:
            Tr = np.interp(ref, da, Ta) if da[0] <= ref else Ta[0]
            Sr = np.interp(ref, da, Sa) if da[0] <= ref else Sa[0]
            dsv = float(sigma0_eos80(Sr, Tr - 0.2) - sigma0_eos80(Sr, Tr))   # density step of a 0.2 °C cooling
            if dsv > 0:
                out["dsigv"] = _threshold_depth(da, ga, ref, dsv)
        out["ht"] = _ht_depth(da, Ta, Sa, ga)
    return out


def _sorted_unique(d, *vals):
    """Sort a profile by depth and average samples at identical depths."""
    o = np.argsort(d, kind="stable")
    d = d[o]; vals = [v[o] for v in vals]
    u, inv = np.unique(d, return_inverse=True)
    if u.size == d.size:
        return (d, *vals)
    out = []
    for v in vals:
        f = np.isfinite(v)
        s = np.bincount(inv[f], weights=v[f], minlength=u.size); n = np.bincount(inv[f], minlength=u.size)
        out.append(np.where(n > 0, s / np.maximum(n, 1), np.nan))
    return (u, *out)


def sample_profiles(ds, idx):
    """Per viewer column, the profile's individual samples (depth, temperature, salinity), for files
    that keep them (real-time grids from fetch_erddap.py). None where unavailable."""
    v = ds.variables
    if not all(k in v for k in ("sample_profile", "sample_depth", "sample_temperature", "sample_salinity")):
        return None
    nt = ds.dimensions["time"].size if "time" in ds.dimensions else int(np.max(idx)) + 1
    col = np.full(max(nt, int(np.max(idx)) + 1), -1, int)
    col[idx] = np.arange(idx.size)
    sp = np.asarray(v["sample_profile"][:], int)
    ok = (sp >= 0) & (sp < col.size)
    c = np.where(ok, col[np.clip(sp, 0, col.size - 1)], -1)
    sd, sT, sS = _f(v["sample_depth"]), _f(v["sample_temperature"]), _f(v["sample_salinity"])
    keep = (c >= 0) & np.isfinite(sd)
    c, sd, sT, sS = c[keep], sd[keep], sT[keep], sS[keep]
    o = np.argsort(c, kind="stable"); c, sd, sT, sS = c[o], sd[o], sT[o], sS[o]
    bounds = np.searchsorted(c, np.arange(idx.size + 1))
    out = [None] * idx.size
    for j in range(idx.size):
        a, b = bounds[j], bounds[j + 1]
        if b - a >= 3:
            out[j] = _sorted_unique(sd[a:b], sT[a:b], sS[a:b])
    return out


def mld_block(depth, theta, sal, sig, ref, samples=None):
    """MLDs for every profile with every method. Uses the profile's individual samples when the file
    has them (sigma-theta from in-situ temperature and salinity, EOS-80; the potential-temperature
    correction is < 0.05 °C in the upper 500 m), else the 5 m bins."""
    n = sig.shape[1]
    res = {k: np.full(n, np.nan) for k, _, _ in MLD_METHODS}
    nan = np.full(depth.size, np.nan)
    used = 0
    for i in range(n):
        smp = samples[i] if samples else None
        if smp is not None:
            d, T, S = smp
            g = sigma0_eos80(S, T); used += 1
        else:
            d = depth
            T = theta[:, i] if theta is not None else nan
            S = sal[:, i] if sal is not None else nan
            g = sig[:, i]
        for k, v in profile_mlds(d, T, S, g, ref).items():
            res[k][i] = v
    methods = []
    for k, label, cite in MLD_METHODS:
        vals = res[k]
        if k == "ht" and not _ht_class():
            print("  note: scripts/holteandtalley not found; Holte & Talley MLD skipped")
            continue
        methods.append({"key": k, "label": label, "cite": cite,
                        "values": [None if not np.isfinite(x) else round(float(x), 1) for x in vals]})
    return {"ref": ref, "energy": PE_ENERGY, "source": "samples" if used else "grid",
            "samplesUsed": used, "methods": methods}


def mld_reference(lat, lon):
    """Threshold reference depth for the deployment's region (regions.json next to the site)."""
    try:
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        import glider_tracks
        regions = glider_tracks.load_regions(Path(__file__).resolve().parent.parent / "regions.json")
        region = glider_tracks.assign_region(lat, lon, regions) if regions else ""
    except Exception:
        region = ""
    return MLD_REF_BY_REGION.get(region, MLD_REF_DEFAULT), region


def chl_max_depth(chl, depth, max_depth=300.0, top=20.0, min_bins=8):
    """Depth of the (3-bin smoothed) chlorophyll maximum in the upper `max_depth` m.
    Requires data starting within `top` m. Returns (depth, value)."""
    keep = depth <= max_depth
    dz, c = depth[keep], chl[keep]
    dep = np.full(chl.shape[1], np.nan); val = np.full(chl.shape[1], np.nan)
    for i in range(c.shape[1]):
        x = c[:, i]; f = np.isfinite(x)
        if f.sum() < min_bins or dz[f][0] > top:
            continue
        xs = x.copy()
        num = np.convolve(np.where(f, x, 0), np.ones(3), "same"); den = np.convolve(f.astype(float), np.ones(3), "same")
        xs[f] = (num / np.maximum(den, 1))[f]
        k = int(np.nanargmax(np.where(f, xs, -np.inf)))
        dep[i], val[i] = dz[k], x[k] if np.isfinite(x[k]) else xs[k]
    return dep, val


def sigma_contour_lines(sig, dz, t, start, end, step, smooth=5):
    """Pre-compute sigma-theta contour lines on the (profile, depth) grid so the page does not
    have to contour on every redraw. Lightly smoothed along time (display only)."""
    try:
        import contourpy
    except ImportError:
        return None
    f = np.isfinite(sig).astype(float)
    k = np.ones(smooth)
    num = np.apply_along_axis(lambda r: np.convolve(r, k, "same"), 1, np.where(f > 0, sig, 0.0))
    den = np.apply_along_axis(lambda r: np.convolve(r, k, "same"), 1, f)
    sm = np.ma.masked_where(f == 0, num / np.maximum(den, 1))
    xi = np.arange(sig.shape[1], dtype=float)
    gen = contourpy.contour_generator(xi, dz, sm)
    tt, dd, labels = [], [], []
    for lev in np.arange(start, end + step / 2, step):
        best = None
        for ln in gen.lines(float(lev)):
            if len(ln) < 4:
                continue
            ln = ln[:: max(1, len(ln) // 400)] if len(ln) > 800 else ln
            tt.extend(np.round(np.interp(ln[:, 0], xi, t)).astype(int).tolist() + [None])
            dd.extend(np.round(ln[:, 1], 1).tolist() + [None])
            if best is None or len(ln) > len(best):
                best = ln
        if best is not None:
            m = best[len(best) // 2]
            labels.append({"t": int(round(float(np.interp(m[0], xi, t)))), "d": round(float(m[1]), 1),
                           "txt": f"{lev:.2f}".rstrip("0").rstrip(".")})
    return {"t": tt, "d": dd, "labels": labels} if tt else None


def _nice_step(span, n=8):
    for s in (0.01, 0.02, 0.05, 0.1, 0.2, 0.25, 0.5, 1.0, 2.0):
        if span / s <= n:
            return s
    return 5.0


def derived_block(ds, idx, depth, nd, t, lat, lon):
    v = ds.variables
    grab = lambda name: (_f(v[name])[:, idx][:nd] if name in v and v[name].ndim == 2 else None)
    theta = grab("potential_temperature")
    if theta is None:
        theta = grab("temperature")
    sal = grab("salinity")
    sig = grab("potential_density")
    if sig is not None and np.nanmedian(sig) > 500:
        sig = sig - 1000.0
    if sig is None and theta is not None and sal is not None:
        sig = sigma0_eos80(sal, theta)
    chl = grab("chlorophyll")
    out = {"sun": [round(float(x), 2) for x in sun_elevation(t, lat, lon)]}
    dz = depth[:nd]
    if sig is not None:
        out["sigma"] = _b64(sig)
        lo, hi = np.nanpercentile(sig, [2, 98])
        step = _nice_step(hi - lo)
        out["sigStep"] = step
        out["sigStart"] = float(np.floor(np.nanmin(sig) / step) * step)
        out["sigEnd"] = float(np.ceil(np.nanmax(sig) / step) * step)
        lines = sigma_contour_lines(sig, dz, t, out["sigStart"], out["sigEnd"], step)
        if lines:
            out["sigLines"] = lines
        ref, region = mld_reference(lat, lon)
        out["mlds"] = mld_block(dz, theta, sal, sig, ref, sample_profiles(ds, idx))
        m = out["mlds"]
        print(f"  mixed layer: {len(m['methods'])} methods, {ref:g} m reference ({region or 'default'}), "
              f"from {'samples' if m['samplesUsed'] else '5 m bins'}"
              + (f" ({m['samplesUsed']} of {sig.shape[1]} profiles)" if m["samplesUsed"] else ""))
    if chl is not None:
        cd, cv = chl_max_depth(chl, dz)
        out["chlmax"] = [None if not np.isfinite(x) else round(float(x), 1) for x in cd]
        out["chlmaxVal"] = [None if not np.isfinite(x) else float(f"{x:.3g}") for x in cv]
    if theta is not None and sal is not None:
        out["theta"] = _b64(theta); out["sal"] = _b64(sal)
        f = np.isfinite(theta) & np.isfinite(sal)
        s0, s1 = np.percentile(sal[f], [0.2, 99.8]); t0, t1 = np.percentile(theta[f], [0.2, 99.8])
        ps, pt = 0.08 * (s1 - s0) + 0.01, 0.08 * (t1 - t0) + 0.05
        sg = np.linspace(s0 - ps, s1 + ps, 90); tg = np.linspace(t0 - pt, t1 + pt, 90)
        SS, TT = np.meshgrid(sg, tg)
        z = sigma0_eos80(SS, TT)
        zl, zh = np.nanmin(z), np.nanmax(z); st = _nice_step(zh - zl, 10)
        out["ts"] = {"s": [round(float(x), 4) for x in sg], "t": [round(float(x), 4) for x in tg],
                     "z": [[round(float(x), 4) for x in row] for row in z],
                     "step": st, "start": float(np.ceil(zl / st) * st), "end": float(np.floor(zh / st) * st),
                     "srange": [float(sg[0]), float(sg[-1])], "trange": [float(tg[0]), float(tg[-1])],
                     "tname": "θ" if "potential_temperature" in v else "T"}
    return out


# --------------------------------------------------------------------------- #
# Bathymetry / topography (GEBCO or ETOPO NetCDF grid)
# --------------------------------------------------------------------------- #
class Bathy:
    """Lazy wrapper around a lat/lon elevation grid (GEBCO 'elevation', ETOPO 'z')."""
    def __init__(self, path):
        self.path = Path(path)
        self.ds = netCDF4.Dataset(path)
        v = self.ds.variables
        self.lat = _f(v[next(k for k in ("lat", "latitude", "y") if k in v)])
        self.lon = _f(v[next(k for k in ("lon", "longitude", "x") if k in v)])
        self.zname = next((k for k in ("elevation", "z", "Band1", "altitude", "height") if k in v), None)
        if self.zname is None:
            sys.exit(f"{path}: no elevation variable (expected 'elevation' or 'z')")
        g = self.ds
        self.source = str(getattr(g, "title", self.path.name)).split(" - ")[0].replace("The ", "", 1)
        self.doi = next((str(getattr(g, k)).replace("DOI: ", "doi:") for k in
                         ("identifier_product_doi", "doi", "DOI", "references") if hasattr(g, k)), "")
        self.z = None   # full grid loaded on first use
        self.lat_lim = (float(np.nanmin(self.lat)), float(np.nanmax(self.lat)))
        self.lon_lim = (float(np.nanmin(self.lon)), float(np.nanmax(self.lon)))
        self.area = (self.lat_lim[1] - self.lat_lim[0]) * (self.lon_lim[1] - self.lon_lim[0])

    def covers(self, lat, lon):
        return ((lat >= self.lat_lim[0]) & (lat <= self.lat_lim[1]) &
                (lon >= self.lon_lim[0]) & (lon <= self.lon_lim[1]))

    def _grid(self):
        if self.z is None:
            self.z = _f(self.ds[self.zname])
        return self.z

    def subset(self, la0, la1, lo0, lo1):
        i = np.where((self.lat >= la0) & (self.lat <= la1))[0]
        j = np.where((self.lon >= lo0) & (self.lon <= lo1))[0]
        if i.size < 2 or j.size < 2:
            return None
        z = self._grid()[i.min():i.max() + 1, j.min():j.max() + 1]
        return self.lat[i.min():i.max() + 1], self.lon[j.min():j.max() + 1], z

    def sample(self, lat, lon):
        """Nearest-cell elevation at points (full resolution)."""
        def nearest(grid, vals):
            k = np.clip(np.searchsorted(grid, vals), 1, grid.size - 1)
            return np.where(np.abs(vals - grid[k - 1]) <= np.abs(vals - grid[k]), k - 1, k)
        asc_lat = self.lat[0] < self.lat[-1]
        glat = self.lat if asc_lat else self.lat[::-1]
        ii = nearest(glat, lat); ii = ii if asc_lat else self.lat.size - 1 - ii
        jj = nearest(self.lon, lon)
        return self._grid()[ii, jj].astype(float)


def find_bathy(paths):
    """Auto-detect GEBCO/ETOPO grids (file names containing gebco/etopo/bathy) in the folders
    holding the glider files and one level below. Several grids = several regions."""
    found = []
    for d in sorted({Path(p).resolve().parent for p in paths}):
        for q in sorted(list(d.glob("*.nc")) + list(d.glob("*/*.nc"))):
            if any(k in q.name.lower() for k in ("gebco", "etopo", "bathy")) and q not in found:
                found.append(q)
    return found


def pick_bathy(grids, lat, lon, min_frac=0.95):
    """The grid covering the most of this deployment's positions (at least min_frac), smallest first
    on ties so a detailed regional grid beats a coarse wide one."""
    best, best_frac = None, 0.0
    for g in sorted(grids, key=lambda g: g.area):
        frac = float(np.mean(g.covers(lat, lon)))
        if frac > best_frac + 1e-9:
            best, best_frac = g, frac
    return best if best is not None and best_frac >= min_frac else None


def bathy_block(bathy, lat, lon, lat0, lon0, kx, max_cells=220):
    la0, la1, lo0, lo1 = np.nanmin(lat), np.nanmax(lat), np.nanmin(lon), np.nanmax(lon)
    mla = max(0.12, 0.12 * (la1 - la0)); mlo = max(0.25, 0.12 * (lo1 - lo0))
    sub = bathy.subset(la0 - mla, la1 + mla, lo0 - mlo, lo1 + mlo)
    if sub is None:
        print("  note: bathymetry grid does not cover this deployment; skipped")
        return None
    blat, blon, z = sub
    if blat[0] > blat[-1]:
        blat, z = blat[::-1], z[::-1]
    coast = _coastline(blat, blon, z, lat0, lon0, kx)
    sy = max(1, int(np.ceil(blat.size / max_cells))); sx = max(1, int(np.ceil(blon.size / max_cells)))
    zb = z[::sy, ::sx]; blat_s = blat[::sy]; blon_s = blon[::sx]
    bottom = -bathy.sample(lat, lon)                                   # positive depth (m)
    sea = zb[zb < 0]; land = zb[zb > 0]
    return {
        "nx": int(blon_s.size), "ny": int(blat_s.size),
        "x": [round(float(v), 3) for v in (blon_s - lon0) * kx],
        "y": [round(float(v), 3) for v in (blat_s - lat0) * 110.57],
        "z": _b64(zb),
        "maxDepth": float(-sea.min()) if sea.size else 0.0,
        "maxLand": float(land.max()) if land.size else 0.0,
        "bottom": _b64(bottom),
        "coast": coast,
        "source": bathy.source, "doi": bathy.doi,
        "res": f"{abs(float(blat[1] - blat[0])) * 3600:.0f} arc-sec grid, shown every {max(sx, sy)} cells",
    }


def _coastline(blat, blon, z, lat0, lon0, kx):
    try:
        import contourpy
    except ImportError:
        return None
    gen = contourpy.contour_generator(blon, blat, np.nan_to_num(z, nan=-1.0))
    xs, ys = [], []
    for line in gen.lines(0.0):
        if len(line) < 3:
            continue
        xs.extend(((line[:, 0] - lon0) * kx).tolist() + [None])
        ys.extend(((line[:, 1] - lat0) * 110.57).tolist() + [None])
    return {"x": [None if v is None else round(v, 3) for v in xs],
            "y": [None if v is None else round(v, 3) for v in ys]}


def track_distance_km(lat, lon):
    """Estimated track length: sum of great-circle (haversine) distances between consecutive
    profile positions, in time order. Gridded files hold one position per profile, not the GPS
    surface fixes; positions of profiles between surfacings are dead-reckoned or interpolated, and
    the total depends on how finely the track is sampled. An estimate only (see the methods page)."""
    la, lo = np.radians(np.asarray(lat, float)), np.radians(np.asarray(lon, float))
    a = (np.sin(np.diff(la) / 2) ** 2
         + np.cos(la[:-1]) * np.cos(la[1:]) * np.sin(np.diff(lo) / 2) ** 2)
    return float(np.nansum(6371.0088 * 2 * np.arcsin(np.sqrt(a))))


def plotly_tag(mode):
    if mode != "cdn":
        try:
            import plotly  # noqa
            js = Path(plotly.__file__).parent / "package_data" / "plotly.min.js"
            if js.exists():
                return "<script>" + js.read_text(encoding="utf-8") + "</script>"
        except ImportError:
            pass
        if mode == "inline":
            sys.exit("--plotly inline needs the plotly Python package:  pip install plotly")
    return f'<script src="{PLOTLY_CDN}"></script>'


def build_site(a, files, bathy):
    site = Path(a.site); (site / "data").mkdir(parents=True, exist_ok=True)
    try:
        import plotly  # noqa
        js = Path(plotly.__file__).parent / "package_data" / "plotly.min.js"
        (site / "plotly.min.js").write_bytes(js.read_bytes())
        tag = '<script src="plotly.min.js"></script>'
    except ImportError:
        tag = f'<script src="{PLOTLY_CDN}"></script>'
    (site / "index.html").write_text(HTML.replace("__PLOTLY__", tag).replace("__CMAPS__", json.dumps(CMAPS))
                                     .replace("__TITLE__", "Glider curtain viewer").replace("__DATA__", "null"),
                                     encoding="utf-8")
    index = []
    idx_path = site / "data" / "index.json"
    if idx_path.exists():                       # keep deployments built earlier
        index = [e for e in json.loads(idx_path.read_text()) if (site / "data" / f"{e['name']}.json").exists()]
    for f in ([] if getattr(a, "viewer_only", False) else files):
        print(f)
        d = load(f, [s.strip() for s in a.vars.split(",") if s.strip()], a.profile_step, bathy, a.echo_dir)
        (site / "data" / f"{d['name']}.json").write_text(json.dumps(d, separators=(",", ":")), encoding="utf-8")
        start = dt.datetime.fromtimestamp(d["time"][0], dt.timezone.utc)
        end = dt.datetime.fromtimestamp(d["time"][-1], dt.timezone.utc)
        entry = {"name": d["name"], "file": Path(f).name, "start": start.strftime("%Y-%m-%d"), "end": end.strftime("%Y-%m-%d"),
                 "profiles": d["nProf"], "maxDepth": d["depth"][-1], "vars": [v["name"] for v in d["vars"]],
                 "varLabels": [v["label"] for v in d["vars"]], "coverage": [v["coverage"] for v in d["vars"]],
                 "absent": [x["label"] for x in d.get("absent", [])],
                 "glider": d["meta"].get("glider_name", ""),
                 "latRange": [min(d["lat"]), max(d["lat"])], "lonRange": [min(d["lon"]), max(d["lon"])],
                 "bathy": bool(d.get("bathy")), "processing": PROCESSING_VERSION,
                 "echo": bool(d.get("echo")), "echoProfiles": (d.get("echo") or {}).get("nProf", 0),
                 "camera": bool(d.get("camera")), "battery": bool(d.get("battery")),
                 "distanceKm": round(track_distance_km(d["lat"], d["lon"]), 1),
                 "days": round((d["time"][-1] - d["time"][0]) / 86400, 2)}
        index = [e for e in index if e["name"] != d["name"]] + [entry]
        print(f"  {d['nProf']} profiles -> {site / 'data' / (d['name'] + '.json')}")
    index.sort(key=lambda e: e["start"])
    idx_path.write_text(json.dumps(index, indent=1), encoding="utf-8")
    print(f"Viewer: {site / 'index.html'}  ({len(index)} deployments in data/index.json)")


def main(argv=None):
    ap = argparse.ArgumentParser(description="3D curtain viewer for gridded glider NetCDF files")
    ap.add_argument("files", nargs="+")
    ap.add_argument("-o", "--out-dir", default="glider_output")
    ap.add_argument("--vars", default=DEFAULT_VARS,
                    help="comma-separated variable names (default: %(default)s)")
    ap.add_argument("--profile-step", type=int, default=1,
                    help="keep every Nth profile (default 1 = all)")
    ap.add_argument("--plotly", choices=["auto", "inline", "cdn"], default="auto",
                    help="auto: embed plotly.js if the plotly package is installed, else CDN")
    ap.add_argument("--site", metavar="DIR",
                    help="write a shared viewer (DIR/index.html + plotly.min.js) and one data file per "
                         "deployment (DIR/data/<name>.json) for a website, instead of standalone pages")
    ap.add_argument("--viewer-only", action="store_true",
                    help="with --site: only rewrite the shared viewer page, no data files")
    ap.add_argument("--echo-dir", default=str(ECHO_DIR),
                    help="folder with <deployment>_echo.nc files from echo_ad2.py (default: %(default)s)")
    ap.add_argument("--bathy", default="auto",
                    help="GEBCO/ETOPO NetCDF grid(s) for seafloor + land, comma-separated; 'auto' finds every "
                         "*gebco*/*etopo*/*bathy*.nc next to the glider files or one folder down and uses "
                         "whichever covers each deployment; 'none' to skip")
    a = ap.parse_args(argv)

    files = [f for f in a.files if not any(k in Path(f).name.lower() for k in ("gebco", "etopo", "bathy"))]
    out = Path(a.out_dir); out.mkdir(parents=True, exist_ok=True)
    tag = plotly_tag(a.plotly)
    if a.bathy == "none":
        bpaths = []
    elif a.bathy == "auto":
        bpaths = find_bathy(files)
    else:
        bpaths = [Path(x) for x in a.bathy.split(",")]
    bathy = [Bathy(b) for b in bpaths]
    print("Bathymetry grids: " + (", ".join(str(b) for b in bpaths) if bpaths else "none"))
    if a.site:
        return build_site(a, files, bathy)
    for f in files:
        print(f"{f}")
        data = load(f, [s.strip() for s in a.vars.split(",") if s.strip()], a.profile_step, bathy, a.echo_dir)
        html = (HTML.replace("__PLOTLY__", tag)
                .replace("__CMAPS__", json.dumps(CMAPS))
                .replace("__TITLE__", data["name"])
                .replace("__DATA__", json.dumps(data, separators=(",", ":"))))
        p = out / f"{data['name']}_curtain.html"
        p.write_text(html, encoding="utf-8")
        print(f"  {data['nProf']} profiles x {data['nDepth']} depth bins, "
              f"{', '.join(v['name'] for v in data['vars'])} -> {p}")


HTML = r"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>__TITLE__ - curtain</title>
__PLOTLY__
<style>
  :root { --surface:#fcfcfb; --surface-2:#f3f2ef; --border:#e2e0db; --ink:#0b0b0b; --ink-2:#52514e; --muted:#7a7873; --accent:#2a78d6; }
  * { box-sizing:border-box; }
  html,body { margin:0; height:100%; font:13px/1.4 system-ui,-apple-system,"Segoe UI",sans-serif; color:var(--ink); background:var(--surface); }
  #app { display:grid; grid-template-columns:300px 1fr; height:100%; }
  aside { border-right:1px solid var(--border); overflow:auto; padding:14px 16px; }
  h1 { font-size:16px; margin:0 0 2px; }
  .muted { color:var(--muted); font-size:12px; }
  h2 { font-size:11px; text-transform:uppercase; letter-spacing:.05em; color:var(--ink-2); margin:16px 0 6px; font-weight:600; }
  .seg { display:flex; flex-direction:column; gap:4px; }
  .seg button { text-align:left; padding:6px 10px; border:1px solid var(--border); border-radius:6px; background:var(--surface); cursor:pointer; font:inherit; color:var(--ink); }
  .seg button.on { border-color:var(--accent); background:#eaf2fc; font-weight:600; }
  .seg button .u { color:var(--muted); font-weight:400; }
  label.line { display:flex; align-items:center; gap:8px; margin:4px 0; }
  select, input[type=number] { font:inherit; padding:3px 6px; border:1px solid var(--border); border-radius:5px; background:var(--surface); color:var(--ink); }
  input[type=number] { width:84px; }
  input[type=range] { width:100%; }
  .row2 { display:flex; gap:6px; align-items:center; }
  .mldrow { display:flex; align-items:flex-start; gap:6px; margin:3px 0; }
  .mldrow svg { flex:none; margin-top:3px; }
  .mldrow .c { color:var(--muted); font-size:11px; display:block; }
  .link { background:none; border:0; color:var(--accent); cursor:pointer; padding:0; font:inherit; font-size:12px; }
  #readout { margin-top:6px; background:var(--surface-2); border-radius:6px; padding:8px 10px; min-height:96px; font-variant-numeric:tabular-nums; }
  #readout table { border-collapse:collapse; width:100%; }
  #readout td { padding:1px 0; } #readout td:first-child { color:var(--ink-2); padding-right:8px; white-space:nowrap; }
  main { display:grid; grid-template-columns:minmax(0,1fr) minmax(0,32%); grid-template-rows:minmax(0,56fr) minmax(0,44fr); min-width:0; }
  #c3d, #c2d, #ts { min-height:0; min-width:0; }
  #c3d { grid-column:1; grid-row:1; }
  #ts { grid-column:2; grid-row:1; border-left:1px solid var(--border); }
  #c2d { grid-column:1 / 3; grid-row:2; border-top:1px solid var(--border); }
</style></head>
<body><div id="app">
<aside>
  <a id="backLink" href="../index.html" style="display:none;font-size:12px;color:var(--accent);text-decoration:none">← Back to site</a>
  <div id="depRow" style="display:none;margin:6px 0 8px"><select id="dep" style="width:100%"></select></div>
  <h1 id="title"></h1>
  <div class="muted" id="sub"></div>

  <h2>Variable</h2>
  <div class="seg" id="vars"></div>
  <div class="muted" id="absent" style="margin-top:4px"></div>
  <div id="echoCtl" style="display:none">
    <h2>Echosounder</h2>
    <div class="seg" id="evars"></div>
    <div class="muted" id="echoNote" style="margin-top:4px"></div>
    <div id="echoMem" style="display:none;margin-top:6px">
      <div id="echoMemText" style="font-size:12px"></div>
      <div id="echoMemPlot" style="height:110px"></div>
    </div>
  </div>
  <div id="batCtl" style="display:none">
    <h2>Battery</h2>
    <div id="batText" style="font-size:12px"></div>
    <div id="batPlot" style="height:110px"></div>
    <div class="muted" id="batNote" style="font-size:11px"></div>
  </div>
  <div id="camCtl" style="display:none">
    <h2>Camera</h2>
    <div id="camText" style="font-size:12px"></div>
    <div id="camImgPlot" style="height:100px"></div>
    <div id="camFreePlot" style="height:100px"></div>
    <div class="muted" id="camNote" style="font-size:11px"></div>
  </div>

  <h2>Colour</h2>
  <label class="line">Map <select id="cmap"></select></label>
  <label class="line"><input type="checkbox" id="log"> Log scale</label>
  <div class="row2"><input type="number" id="cmin" step="any"> to <input type="number" id="cmax" step="any"></div>
  <button class="link" id="auto">Reset to 1st–99th percentile</button>

  <h2>Date window</h2>
  <div class="muted" id="winLabel"></div>
  <input type="range" id="w0" min="0" value="0">
  <input type="range" id="w1" min="0">
  <button class="link" id="winAll">Whole deployment</button>

  <h2>Vertical exaggeration <span id="exLabel" class="muted"></span></h2>
  <input type="range" id="ex" min="0" max="100" value="50">
  <label class="line">Curtain <select id="style"><option value="surface">surface</option><option value="points">points (one per 5 m bin)</option></select></label>
  <div class="muted" id="styleNote"></div>
  <label class="line"><input type="checkbox" id="track" checked> Show surface track</label>
  <div id="bathyCtl">
    <label class="line"><input type="checkbox" id="bathy" checked> Seafloor &amp; land</label>
    <label class="line"><input type="checkbox" id="clip"> Limit depth axis to glider data</label>
    <div class="muted" id="bathyNote"></div>
  </div>

  <h2>Overlays</h2>
  <label class="line">Section depth <select id="secDepth"><option value="0">all</option><option value="500">0–500 m</option><option value="300">0–300 m</option><option value="150">0–150 m</option></select></label>
  <label class="line"><input type="checkbox" id="ovNight"> Shade night on section</label>
  <label class="line"><input type="checkbox" id="ovSig" checked> Density contours (σθ)</label>
  <label class="line"><input type="checkbox" id="ovChl" checked> Chlorophyll-max depth</label>
  <div class="muted">The chlorophyll-max line is a 7-profile running median; the readout gives each profile's own value.</div>
  <div id="mldCtl" style="display:none">
    <h2>Mixed-layer depth</h2>
    <div id="mldList"></div>
    <label class="line" id="mldBltRow"><input type="checkbox" id="mldBlt"> Shade barrier layer</label>
    <label class="line"><input type="checkbox" id="mldSpread"> Shade spread of ticked methods</label>
    <label class="line"><input type="checkbox" id="mldSmooth"> Smooth lines (7-profile running median)</label>
    <label class="line">On 3D curtain <select id="mld3d"></select></label>
    <div class="muted" id="mldNote"></div>
  </div>
  <div class="muted">Sun strip above the section: <span style="color:#c9a227">■</span> day · <span style="color:#8f9aa6">■</span> civil twilight · <span style="color:#4a5868">■</span> nautical · <span style="color:#1d2733">■</span> night</div>

  <h2>T–S diagram</h2>
  <label class="line">Colour by <select id="tsBy"></select></label>
  <div class="muted">Points from the date window. Grey lines: σθ (EOS-80).</div>

  <h2>Under cursor</h2>
  <div id="readout" class="muted">Hover over the curtain or the section.</div>
</aside>
<main><div id="c3d"></div><div id="ts"></div><div id="c2d"></div></main>
</div>
<script id="data" type="application/json">__DATA__</script>
<script>
(async function () {
  let D, SATM = null;      // SATM: daily satellite vs glider match-ups (data/<name>.sat.json), if any
  const emb = document.getElementById('data').textContent.trim();
  if (emb && emb !== 'null') {
    D = JSON.parse(emb);
  } else {                                   // site mode: shared viewer + data/<name>.json
    document.getElementById('title').textContent = 'Loading…';
    const idx = await fetch('data/index.json').then(r => r.json());
    const want = new URLSearchParams(location.search).get('d');
    const name = idx.some(e => e.name === want) ? want : idx[0].name;
    const sel = document.getElementById('dep');
    const groups = {};
    idx.forEach(e => (groups[e.region || ''] = groups[e.region || ''] || []).push(e));
    Object.keys(groups).forEach(g => {
      const parent = g && Object.keys(groups).length > 1 ? sel.appendChild(Object.assign(document.createElement('optgroup'), { label: g })) : sel;
      groups[g].forEach(e => parent.appendChild(new Option(`${e.name}  (${e.start} → ${e.end})`, e.name, false, e.name === name)));
    });
    // Picker: shown when opened on its own, or embedded with ?picker=1 (the site's Curtain viewer page).
    // Hidden on deployment pages, where the page fixes the deployment.
    const params = new URLSearchParams(location.search);
    const topLevel = window.self === window.top;
    sel.onchange = () => { params.set('d', sel.value); if (window.__curVar) params.set('v', window.__curVar()); location.search = '?' + params.toString(); };
    if (topLevel || params.get('picker') === '1') document.getElementById('depRow').style.display = '';
    if (topLevel) document.getElementById('backLink').style.display = '';   // full-screen: way back to the site
    D = await fetch(`data/${encodeURIComponent(name)}.json`).then(r => r.json());
    SATM = await fetch(`data/${encodeURIComponent(name)}.sat.json`).then(r => r.ok ? r.json() : null).catch(() => null);
  }
  const CMAPS = __CMAPS__;
  const f32 = b64 => { const s = atob(b64), u = new Uint8Array(s.length); for (let i = 0; i < s.length; i++) u[i] = s.charCodeAt(i); return new Float32Array(u.buffer); };
  const NP = D.nProf, ND = D.nDepth, X = f32(D.x), Y = f32(D.y);
  D.vars.forEach(v => { v.arr = f32(v.data); delete v.data; v.cmin = null; v.cmax = null; });
  // Echosounder layer: its own profiles (time, position, depth bins), drawn on the same track.
  const E = D.echo ? { np: D.echo.nProf, nd: D.echo.nDepth, depth: D.echo.depth, time: D.echo.time,
                       lat: D.echo.lat, lon: D.echo.lon, X: f32(D.echo.x), Y: f32(D.echo.y),
                       timesISO: D.echo.time.map(s => new Date(s * 1000).toISOString()), meta: D.echo.meta || {},
                       vars: D.echo.vars.map(v => Object.assign(v, { arr: f32(v.data), data: undefined, cmin: null, cmax: null, echo: true })) } : null;
  const ALLV = E ? D.vars.concat(E.vars) : D.vars;     // st.v indexes this list
  // Real-time deployments carry their individual samples (as transmitted): the points style plots those.
  const S = D.samples ? { n: D.samples.n, t0: D.samples.t0, t: f32(D.samples.t), d: f32(D.samples.depth),
                          x: f32(D.samples.x), y: f32(D.samples.y), p: f32(D.samples.prof),
                          v: D.samples.vars.map(b => b ? f32(b) : null) } : null;
  const sTime = q => S.t0 + S.t[q];
  const fmtT = s => new Date(s * 1000).toISOString().replace('T', ' ').slice(0, 16) + ' UTC';
  const fmtD = s => new Date(s * 1000).toISOString().slice(0, 10);
  const timesISO = D.time.map(s => new Date(s * 1000).toISOString());

  document.getElementById('title').textContent = D.name;
  document.getElementById('sub').textContent = `${fmtD(D.time[0])} → ${fmtD(D.time[NP - 1])} · ${NP.toLocaleString()} profiles · ${D.depth[ND - 1]} m max`
    + (E ? ` · echosounder: ${E.np} profiles` : '');

  const st = { v: 0, i0: 0, i1: NP - 1, ex: 0, track: true, bathy: !!D.bathy, clip: false };
  const B = D.bathy || null;
  let BZ = null, BOTTOM = null, LAND_SCALE = 1;
  if (B) {
    BZ = f32(B.z); BOTTOM = f32(B.bottom);
    const dataMax = D.depth[ND - 1], span = Math.max(dataMax, B.maxDepth);
    LAND_SCALE = B.maxLand > 0 ? Math.min(1, 0.12 * span / B.maxLand) : 1;
    document.getElementById('bathyNote').innerHTML =
      `Seafloor to ${Math.round(B.maxDepth)} m in view` +
      (B.maxLand > 0 ? ` · land heights ×${LAND_SCALE < 1 ? LAND_SCALE.toFixed(2) : 1} (peak ${Math.round(B.maxLand)} m)` : '') +
      `<br>${B.source}${B.doi ? ' · ' + B.doi : ''}<br>${B.res}`;
  } else {
    document.getElementById('bathyCtl').innerHTML = '<div class="muted">No bathymetry grid found. Put a GEBCO/ETOPO .nc next to the glider files and rerun.</div>';
  }
  const dataMax = () => (window.__echoOn && window.__echoOn()) ? D.echo.depth[D.echo.nDepth - 1] + 2.5 : D.depth[ND - 1];
  const zBottom = () => -(B && st.bathy && !st.clip ? Math.max(dataMax(), B.maxDepth) : dataMax()) * 1.02;
  const zTop = () => (B && st.bathy && !st.clip && B.maxLand > 0) ? B.maxLand * LAND_SCALE * 1.05 : 0;
  const A = D.aux || {};
  const SIG = A.sigma ? f32(A.sigma) : null, TH = A.theta ? f32(A.theta) : null, SAL = A.sal ? f32(A.sal) : null;
  const SUN = A.sun || null, CHLMAX = A.chlmax || null;
  // Mixed-layer depth: several definitions (aux.mlds); data built before that carry one (aux.mld).
  const MS = A.mlds || (A.mld ? { ref: 10, source: 'grid', methods: [{ key: 'dsig', label: 'Δσθ = 0.03 kg m⁻³',
               cite: 'density threshold; de Boyer Montégut et al. 2004', values: A.mld }] } : null);
  const MLDM = MS ? MS.methods : [], MLDK = Object.fromEntries(MLDM.map(m => [m.key, m]));
  const MLD_DASH = { dsig: 'solid', dt: 'dash', dsigv: 'dot', ht: 'dashdot', pe: 'longdash' };
  const MLD_HAS_BLT = !!(MLDK.dt && MLDK.dsigv);
  Object.assign(st, { night: false, secDepth: 0, sig: !!SIG, chl: !!CHLMAX, tsBy: 'depth',
                      mlds: new Set(['dsig', 'dt'].filter(k => MLDK[k])), blt: false, spread: false, mldSmooth: false,
                      mld3d: MLDK.dsig ? 'dsig' : (MLDM[0] ? MLDM[0].key : '') });
  const runMedian = (vals, w) => {   // vals may contain null
    const h = w >> 1, out = new Array(vals.length).fill(null);
    for (let j = 0; j < vals.length; j++) {
      if (vals[j] == null) continue;
      const win = [];
      for (let q = Math.max(0, j - h); q <= Math.min(vals.length - 1, j + h); q++) if (vals[q] != null) win.push(vals[q]);
      win.sort((a, b) => a - b); out[j] = win[win.length >> 1];
    }
    return out;
  };
  // A "gap" is a pause between profiles longer than max(3 h, 4 x the median spacing); overlay
  // lines are broken there instead of being drawn straight across missing data.
  const TRACK_GAP_H = 24;   // surface track: break the line where there are no positions for this long
  const GAP = (() => { const d = []; for (let i = 1; i < NP; i++) d.push(D.time[i] - D.time[i - 1]); d.sort((a, b) => a - b);
                       return Math.max(3 * 3600, 4 * (d.length ? d[d.length >> 1] : 0)); })();
  const breakGaps = (ts, ...series) => {      // insert nulls where consecutive times are > GAP apart
    const out = series.map(() => []), tt = [];
    for (let j = 0; j < ts.length; j++) {
      if (j && ts[j] != null && ts[j - 1] != null && ts[j] - ts[j - 1] > GAP) { tt.push(null); out.forEach(o => o.push(null)); }
      tt.push(ts[j]); series.forEach((s, q) => out[q].push(s[j]));
    }
    return [tt, ...out];
  };
  const sunClass = e => e > -0.833 ? 3 : e > -6 ? 2 : e > -12 ? 1 : 0;
  const sunName = ['night', 'nautical twilight', 'civil twilight', 'day'];
  const cur = () => ALLV[st.v];
  window.__echoOn = () => !!cur().echo;
  // Echo profiles inside the date window (the window is set in CTD profiles; matched by time)
  const echoCols = () => { const a = D.time[st.i0], b = D.time[st.i1], c = []; for (let j = 0; j < E.np; j++) if (E.time[j] >= a && E.time[j] <= b) c.push(j); return c; };
  // Columns for a heatmap with irregular times: blank columns are inserted in pauses so cells
  // are not stretched across them (half-width at most EHALF either side of a profile).
  const EHALF = 2 * 3600;
  window.__curVar = () => cur().name;     // the picker keeps the selected variable when switching deployment
  const scaleName = v => v.log ? `log₁₀ ${v.label}` : v.label;
  const tr = (v, x) => v.log ? (x > 0 ? Math.log10(x) : NaN) : x;
  const crange = v => {
    const r = v.log ? v.logRange : v.range;
    const lo = v.cmin ?? r[0], hi = v.cmax ?? r[1];
    return [tr(v, lo), tr(v, hi)];
  };
  const colorscale = v => CMAPS[v.cmap].map((c, i, a) => [i / (a.length - 1), c]);

  // ----- controls
  const varsEl = document.getElementById('vars');
  // Only variables this deployment has data for get a button; sensors it did not carry are listed
  // underneath. A variable recorded for under 90% of the profiles shows its share.
  D.vars.forEach((v, i) => {
    const b = document.createElement('button');
    const part = v.coverage != null && v.coverage < 0.9 ? ` <span class="u">· ${Math.max(1, Math.round(v.coverage * 100))}% of profiles</span>` : '';
    b.innerHTML = `${v.label} <span class="u">${v.units}</span>${part}`;
    b.dataset.vi = i;
    b.onclick = () => { st.v = i; syncControls(); draw(); };
    varsEl.appendChild(b);
  });
  if (E || D.echoMemory) document.getElementById('echoCtl').style.display = '';
  if (!E && D.echoMemory) {
    const m = D.echoMemory.meta || {};
    document.getElementById('echoNote').innerHTML = 'No processed echo profiles received yet; the instrument records raw data on board.' +
      (m.instrument ? `<br>${m.instrument}${m.instrument_serial_number ? ' SN ' + m.instrument_serial_number : ''}` : '');
  }
  if (E) {
    const ev = document.getElementById('evars');
    E.vars.forEach((v, j) => {
      const b = document.createElement('button'), i = D.vars.length + j;
      b.innerHTML = `${v.label} <span class="u">${v.units}</span>`;
      b.dataset.vi = i;
      b.onclick = () => { st.v = i; syncControls(); draw(); };
      ev.appendChild(b);
    });
    const m = E.meta;
    document.getElementById('echoNote').innerHTML =
      `${E.np} descent profiles, 0–${Math.round(E.depth[E.nd - 1] + 2.5)} m, 5 m bins` +
      (m.calibration_date ? ` · calibrated Sv (${m.calibration_source || 'calibration'} ${m.calibration_date})` : '') +
      (m.instrument ? `<br>${m.instrument}${m.instrument_serial_number ? ' SN ' + m.instrument_serial_number : ''}` : '') +
      '<br>Placed along the glider track by time.';
  }
  {
    // Storage used on the echosounder: it should keep growing while it records raw data
    const M = D.echoMemory;
    if (M && M.time.length) {
      const n = M.time.length, last = n - 1, STALL_H = 12;
      let ref = -1; for (let q = last; q >= 0; q--) if (M.time[q] <= M.time[last] - STALL_H * 3600) { ref = q; break; }
      const rate = n > 1 ? (M.usedGB[last] - M.usedGB[0]) / Math.max((M.time[last] - M.time[0]) / 86400, 1e-6) : null;
      const pct = 100 * M.usedGB[last] / M.totalGB;
      let status;
      if (ref < 0) status = `<span class="muted">less than ${STALL_H} h of reports so far</span>`;
      else if (M.usedGB[last] > M.usedGB[ref]) status = `<span style="color:#1d7a3a;font-weight:600">✓ increasing</span> (+${(M.usedGB[last] - M.usedGB[ref]).toFixed(2)} GB in the last ${Math.round((M.time[last] - M.time[ref]) / 3600)} h)`;
      else status = `<span style="color:#c0262d;font-weight:600">⚠ not increasing</span> for ${Math.round((M.time[last] - M.time[ref]) / 3600)} h: is the echosounder still recording?`;
      document.getElementById('echoMemText').innerHTML =
        `<b>Memory used</b> ${M.usedGB[last].toFixed(2)} of ${M.totalGB.toFixed(0)} GB (${pct.toFixed(1)}%) · ${status}` +
        (rate > 0 ? `<br><span class="muted">about ${rate.toFixed(2)} GB/day · full in about ${Math.round((M.totalGB - M.usedGB[last]) / rate)} days · last report ${fmtT(M.time[last])}</span>` : '');
      document.getElementById('echoMem').style.display = '';
      Plotly.newPlot('echoMemPlot', [{ type: 'scatter', mode: 'lines+markers', x: M.time.map(s => new Date(s * 1000).toISOString()), y: M.usedGB,
        line: { color: '#2b5c8a', width: 1.5 }, marker: { size: 4, color: M.estimated.map(e => e ? '#ffffff' : '#2b5c8a'), line: { color: '#2b5c8a', width: 1 } },
        hovertemplate: '%{x|%b %d %H:%M} UTC<br>%{y:.2f} GB<extra></extra>' }],
        { margin: { l: 34, r: 6, t: 4, b: 22 }, paper_bgcolor: 'rgba(0,0,0,0)', plot_bgcolor: 'rgba(0,0,0,0)', showlegend: false,
          xaxis: { type: 'date', tickfont: { size: 9 }, nticks: 4 }, yaxis: { title: { text: 'GB', font: { size: 9 } }, tickfont: { size: 9 }, nticks: 4, rangemode: 'tozero' } },
        { displayModeBar: false, responsive: true });
    }
  }
  {
    // Battery: % remaining from charge used and capacity, date the recovery reserve is reached, voltage,
    // and hull vacuum / leak detect as a health check (from the glider's flight files)
    const BT = D.battery;
    if (BT && BT.series) {
      const S = BT.series, s = BT.stats || {}, L = [], last = k => S[k] ? S[k].v[S[k].v.length - 1] : null;
      if (s.pct != null) {
        const col = s.pct - BT.reservePct < 5 ? 'color:#c0262d;font-weight:600' : s.pct - BT.reservePct < 15 ? 'color:#b4501a;font-weight:600' : 'font-weight:600';
        L.push(`<b>Remaining</b> <span style="${col}">${s.pct.toFixed(1)}%</span> <span class="muted">(${last('amphr_total').toFixed(0)} of ${BT.capacityAh} Ah used)</span>`);
      } else if (S.amphr_total) L.push(`<b>Charge used</b> ${last('amphr_total').toFixed(1)} Ah <span class="muted">(no capacity set)</span>`);
      if (s.ahPerDay != null) L.push(`<span class="muted">using about ${s.ahPerDay.toFixed(1)} Ah/day` + (s.pctPerDay != null ? ` (${s.pctPerDay.toFixed(2)}%/day)` : '') + ` over the last ${s.rateWindowH} h</span>`);
      if (s.daysToReserve != null) {
        const d = s.daysToReserve, warn = d < 7 ? 'color:#c0262d;font-weight:600' : d < 21 ? 'color:#b4501a;font-weight:600' : '';
        L.push(d <= 0 ? `<span style="color:#c0262d;font-weight:600">⚠ below the ${BT.reservePct}% recovery reserve</span>`
          : `<span${warn ? ` style="${warn}"` : ''}>${BT.reservePct}% recovery reserve around <b>${fmtD(s.reserveTime)}</b> (${Math.round(d)} days after the last report)</span>`);
      }
      const v = last('voltage'), cur = last('current');
      if (v != null || cur != null) L.push(`<span class="muted">${v != null ? v.toFixed(2) + ' V' : ''}${v != null && cur != null ? ' · ' : ''}${cur != null ? cur.toFixed(2) + ' A now' : ''}</span>`);
      if (s.vacuum != null || s.leakMin != null) {
        const leakOk = !(s.leakLow && s.leakLow.length);
        L.push(`<b>Hull</b> ` + (s.vacuum != null ? `vacuum ${s.vacuum.toFixed(1)} inHg (${s.vacuumChange >= 0 ? '+' : ''}${s.vacuumChange.toFixed(1)} in 72 h) · ` : '') +
          (s.leakMin != null ? (leakOk ? `<span style="color:#1d7a3a;font-weight:600">✓ leak detect dry</span> (lowest ${s.leakMin.toFixed(2)} V)`
                                       : `<span style="color:#c0262d;font-weight:600">⚠ leak detect low</span> (${s.leakLow.join(', ')}: ${s.leakMin.toFixed(2)} V, below ${BT.leakWarnV} V)`) : ''));
      }
      const lt = Math.max(...Object.values(S).map(x => x.t[x.t.length - 1]));
      L.push(`<span class="muted">last report ${fmtT(lt)}</span>`);
      document.getElementById('batText').innerHTML = L.join('<br>');
      document.getElementById('batCtl').style.display = '';
      const iso = a => a.map(t => new Date(t * 1000).toISOString());
      if (S.amphr_total && BT.capacityAh) {
        const pct = S.amphr_total.v.map(a => 100 * (1 - a / BT.capacityAh));
        Plotly.newPlot('batPlot', [
          { type: 'scatter', mode: 'lines+markers', x: iso(S.amphr_total.t), y: pct, line: { color: '#1d7a3a', width: 1.5 }, marker: { size: 3, color: '#1d7a3a' },
            hovertemplate: '%{x|%b %d %H:%M} UTC<br>%{y:.1f}% remaining<extra></extra>' }],
          { margin: { l: 34, r: 6, t: 4, b: 22 }, paper_bgcolor: 'rgba(0,0,0,0)', plot_bgcolor: 'rgba(0,0,0,0)', showlegend: false,
            xaxis: { type: 'date', tickfont: { size: 9 }, nticks: 4 }, yaxis: { title: { text: '%', font: { size: 9 } }, tickfont: { size: 9 }, nticks: 5, range: [0, 100] },
            shapes: [{ type: 'line', xref: 'paper', x0: 0, x1: 1, y0: BT.reservePct, y1: BT.reservePct, line: { color: '#c0262d', width: 1, dash: 'dash' } }] },
          { displayModeBar: false, responsive: true });
      } else document.getElementById('batPlot').style.display = 'none';
      document.getElementById('batNote').textContent = `% remaining = 1 − m_coulomb_amphr_total / battery capacity (gliders.json). Red dashed line: ${BT.reservePct}% recovery reserve. From the glider's .sbd/.scd files.`;
    }
  }
  {
    // Camera (SoloCam): images taken and free storage, from the glider's science files
    const C = D.camera;
    if (C && (C.imgTime.length || C.diskTime.length)) {
      const s = C.stats || {}, gb = C.freeUnits === 'GB', STALL_H = 12;
      const fmtFree = v => gb ? (v >= 1000 ? (v / 1000).toFixed(2) + ' TB' : v >= 100 ? v.toFixed(0) + ' GB' : v.toFixed(2) + ' GB') : `${v} ${C.freeUnits}`;
      const lines = [];
      if (C.images.length) {
        let st = '';
        if (s.imgRecentH != null) st = s.imgRecent > 0
          ? ` · <span style="color:#1d7a3a;font-weight:600">✓ taking images</span> (+${s.imgRecent.toLocaleString()} in the last ${s.imgRecentH} h)`
          : ` · <span style="color:#c0262d;font-weight:600">⚠ no new images</span> for ${s.imgRecentH} h: is the camera still running?`;
        else st = ` · <span class="muted">less than ${STALL_H} h of reports so far</span>`;
        lines.push(`<b>Images</b> ${C.images[C.images.length - 1].toLocaleString()} on disk` +
          (s.imagesTaken != null ? ` (${s.imagesTaken.toLocaleString()} since the first report${s.resets ? `, count reset ${s.resets}×` : ''})` : '') + st);
        if (s.imgPerDay != null) lines.push(`<span class="muted">about ${Math.round(s.imgPerDay).toLocaleString()} images/day (last ${s.imgWindowH} h)` +
          (s.mbPerImage ? ` · about ${s.mbPerImage} MB per image` : '') + '</span>');
      }
      if (C.free.length) {
        const f = C.free[C.free.length - 1];
        const pct = C.capacityGB && gb ? ` (${(100 * (1 - f / C.capacityGB)).toFixed(1)}% of ${C.capacityGB} GB used)` : '';
        lines.push(`<b>Free space</b> ${fmtFree(f)}${pct}`);
        if (s.daysLeft != null) {
          const warn = s.daysLeft < 7 ? 'color:#c0262d;font-weight:600' : s.daysLeft < 21 ? 'color:#b4501a;font-weight:600' : '';
          lines.push(`<span${warn ? ` style="${warn}"` : ' class="muted"'}>using about ${fmtFree(-s.freePerDay).replace(/(\.\d)\d( GB)/, '$1$2')}/day · out of space around ${fmtD(s.fullTime)}` +
            ` (${Math.round(s.daysLeft)} days after the last report)</span>`);
        } else if (s.freePerDay != null) lines.push('<span class="muted">free space is not going down over the last few days</span>');
      }
      const lastT = Math.max(C.imgTime[C.imgTime.length - 1] || 0, C.diskTime[C.diskTime.length - 1] || 0);
      lines.push(`<span class="muted">last report ${fmtT(lastT)}</span>`);
      document.getElementById('camText').innerHTML = lines.join('<br>');
      document.getElementById('camCtl').style.display = '';          // visible before plotting, so plots fit the panel
      const iso = a => a.map(t => new Date(t * 1000).toISOString());
      const lay = (title, extra) => Object.assign({ margin: { l: 40, r: 6, t: 4, b: 22 }, paper_bgcolor: 'rgba(0,0,0,0)', plot_bgcolor: 'rgba(0,0,0,0)', showlegend: false,
        xaxis: { type: 'date', tickfont: { size: 9 }, nticks: 4 }, yaxis: { title: { text: title, font: { size: 9 } }, tickfont: { size: 9 }, nticks: 4, rangemode: 'tozero' } }, extra || {});
      const cfg = { displayModeBar: false, responsive: true };
      if (C.images.length) Plotly.newPlot('camImgPlot', [{ type: 'scatter', mode: 'lines+markers', x: iso(C.imgTime), y: C.images,
        line: { color: '#6b4fa0', width: 1.5 }, marker: { size: 3, color: '#6b4fa0' }, hovertemplate: '%{x|%b %d %H:%M} UTC<br>%{y:,} images<extra></extra>' }],
        lay('images'), cfg);
      else document.getElementById('camImgPlot').style.display = 'none';
      if (C.free.length) {
        const tr = [{ type: 'scatter', mode: 'lines+markers', x: iso(C.diskTime), y: C.free, line: { color: '#2b5c8a', width: 1.5 },
          marker: { size: 3, color: '#2b5c8a' }, hovertemplate: `%{x|%b %d %H:%M} UTC<br>%{y:.3f} ${C.freeUnits} free<extra></extra>` }];
        if (s.fitT) tr.push({ type: 'scatter', mode: 'lines', x: iso(s.fitT), y: s.fitV, line: { color: '#b4501a', width: 1.5, dash: 'dash' }, hoverinfo: 'skip' });
        const fl = lay(`free (${C.freeUnits})`); fl.yaxis.rangemode = 'normal';      // show the decline, not the whole card
        Plotly.newPlot('camFreePlot', tr, fl, cfg);
      } else document.getElementById('camFreePlot').style.display = 'none';
      document.getElementById('camNote').textContent = 'From sci_solocam_image_files and sci_solocam_free_disk_space in the glider\'s .tbd/.tcd files.' +
        (s.fitT ? ' Dashed: free-space trend used for the estimate.' : '') + (gb ? '' : ` Free-space units (${C.rawUnits || 'none given'}) not recognized; shown as reported.`);
      document.getElementById('camCtl').style.display = '';
    }
  }
  if (D.absent && D.absent.length)
    document.getElementById('absent').textContent = `Not measured on this deployment: ${D.absent.map(a => a.label).join(', ')}.`;
  { const want = new URLSearchParams(location.search).get('v'), j = ALLV.findIndex(v => v.name === want); if (j >= 0) st.v = j; }
  const cmapEl = document.getElementById('cmap');
  Object.keys(CMAPS).forEach(k => cmapEl.add(new Option(k, k)));
  cmapEl.onchange = () => { cur().cmap = cmapEl.value; draw(); };
  const logEl = document.getElementById('log');
  logEl.onchange = () => { cur().log = logEl.checked; cur().cmin = cur().cmax = null; syncControls(); draw(); };
  const cminEl = document.getElementById('cmin'), cmaxEl = document.getElementById('cmax');
  cminEl.onchange = () => { cur().cmin = cminEl.value === '' ? null : +cminEl.value; draw(); };
  cmaxEl.onchange = () => { cur().cmax = cmaxEl.value === '' ? null : +cmaxEl.value; draw(); };
  document.getElementById('auto').onclick = () => { cur().cmin = cur().cmax = null; syncControls(); draw(); };

  const w0 = document.getElementById('w0'), w1 = document.getElementById('w1');
  w0.max = w1.max = NP - 1; w1.value = NP - 1;
  const onWin = () => {
    let a = +w0.value, b = +w1.value; if (a > b) [a, b] = [b, a];
    st.i0 = a; st.i1 = Math.max(b, a + 1); labelWin(); draw(true);
  };
  w0.oninput = w1.oninput = labelWinFromSliders;
  w0.onchange = w1.onchange = onWin;
  function labelWinFromSliders() { let a = +w0.value, b = +w1.value; if (a > b) [a, b] = [b, a]; document.getElementById('winLabel').textContent = `${fmtT(D.time[a])} → ${fmtT(D.time[b])}`; }
  function labelWin() { document.getElementById('winLabel').textContent = `${fmtT(D.time[st.i0])} → ${fmtT(D.time[st.i1])} (${st.i1 - st.i0 + 1} profiles)`; }
  document.getElementById('winAll').onclick = () => { w0.value = 0; w1.value = NP - 1; onWin(); };

  const exEl = document.getElementById('ex');
  const exVal = () => Math.round(Math.pow(10, 1 + 2.5 * exEl.value / 100));   // 10x .. ~3000x
  exEl.oninput = () => { document.getElementById('exLabel').textContent = `(${exVal()}×)`; };
  exEl.onchange = () => { exEl.oninput(); relayoutAspect(); };
  document.getElementById('track').onchange = e => { st.track = e.target.checked; draw(true); };
  // Curtain style: points show only bins that hold data, so gaps in real-time data stay visible
  // (a surface joins neighbouring profiles across a gap and drops cells next to an empty bin).
  // Default: points for real-time data, surface otherwise; ?style=points|surface overrides.
  const styleEl = document.getElementById('style');
  const askedStyle = new URLSearchParams(location.search).get('style');
  st.style = ['points', 'surface'].includes(askedStyle) ? askedStyle : (D.meta && D.meta.data_mode === 'realtime' ? 'points' : 'surface');
  styleEl.value = st.style;
  if (S) styleEl.options[1].text = 'points (samples as sent)';
  const styleNote = () => document.getElementById('styleNote').textContent =
    st.style !== 'points' ? '' : S ? `Each point is one sample as transmitted (${S.n.toLocaleString()} samples; real-time data are thinned). Pauses are left blank.`
                                   : 'Each point is a 5 m bin mean; empty bins and time gaps are left blank.';
  styleNote();
  styleEl.onchange = () => { st.style = styleEl.value; st.styleUser = true; styleNote(); draw(true); };
  // The echo layer has few, widely spaced profiles: surface/heatmap (with pauses left blank) unless
  // a style was chosen by hand.
  const sty = v => v.echo && !st.styleUser && !askedStyle ? 'surface' : st.style;
  if (B) {
    document.getElementById('bathy').onchange = e => { st.bathy = e.target.checked; draw(true); };
    document.getElementById('clip').onchange = e => { st.clip = e.target.checked; draw(true); };
  }

  [['ovNight', 'night', !!SUN], ['ovSig', 'sig', !!SIG], ['ovChl', 'chl', !!CHLMAX]].forEach(([id, key, ok]) => {
    const el = document.getElementById(id);
    if (!ok) { el.parentElement.style.display = 'none'; return; }
    el.onchange = () => { st[key] = el.checked; draw(true); };
  });
  if (MLDM.length) {
    document.getElementById('mldCtl').style.display = '';
    const list = document.getElementById('mldList');
    const swatch = k => { const da = { solid: '', dash: '6,3', dot: '1.5,2.5', dashdot: '6,2.5,1.5,2.5', longdash: '10,3' }[MLD_DASH[k] || 'solid'];
      return `<svg width="30" height="8"><line x1="0" y1="4" x2="30" y2="4" stroke="#0b0b0b" stroke-width="4"/>` +
             `<line x1="0" y1="4" x2="30" y2="4" stroke="#fff" stroke-width="2" stroke-dasharray="${da}"/></svg>`; };
    MLDM.forEach(m => {
      const n = m.values.filter(x => x != null).length;
      const row = document.createElement('label'); row.className = 'mldrow';
      row.innerHTML = `<input type="checkbox" ${st.mlds.has(m.key) ? 'checked' : ''}>${swatch(m.key)}` +
        `<span>${m.label}<span class="c">${m.cite} · ${Math.round(100 * n / NP)}% of profiles</span></span>`;
      row.querySelector('input').onchange = e => { e.target.checked ? st.mlds.add(m.key) : st.mlds.delete(m.key); draw(true); };
      list.appendChild(row);
    });
    if (MLD_HAS_BLT) document.getElementById('mldBlt').onchange = e => { st.blt = e.target.checked; draw(true); };
    else document.getElementById('mldBltRow').style.display = 'none';
    document.getElementById('mldSpread').onchange = e => { st.spread = e.target.checked; draw(true); };
    document.getElementById('mldSmooth').onchange = e => { st.mldSmooth = e.target.checked; draw(true); };
    const s3 = document.getElementById('mld3d');
    s3.add(new Option('none', ''));
    MLDM.forEach(m => s3.add(new Option(m.label, m.key)));
    s3.value = st.mld3d;
    s3.onchange = () => { st.mld3d = s3.value; draw(true); };
    document.getElementById('mldNote').innerHTML =
      (MS.ref != null ? `Thresholds are relative to ${MS.ref} m. ` : '') +
      (MS.source === 'samples' ? `Computed from the individual samples (${MS.samplesUsed} of ${NP} profiles; the rest from 5 m bins). `
                               : 'Computed from the 5 m bins. ') +
      (MLD_HAS_BLT ? 'Barrier layer: between the variable-density MLD and the deeper isothermal layer (|ΔT| = 0.2 °C). ' : '') +
      'Unless smoothed, lines show each profile\'s own value. See the Methods page.';
  }
  document.getElementById('secDepth').onchange = e => { st.secDepth = +e.target.value; draw(true); };
  const tsByEl = document.getElementById('tsBy');
  tsByEl.add(new Option('Depth', 'depth'));
  D.vars.forEach((v, i) => tsByEl.add(new Option(v.label, String(i))));
  tsByEl.onchange = () => { st.tsBy = tsByEl.value; drawTS(); };

  function syncControls() {
    document.querySelectorAll('[data-vi]').forEach(b => b.classList.toggle('on', +b.dataset.vi === st.v));
    const v = cur(); cmapEl.value = v.cmap; logEl.checked = v.log;
    const r = v.log ? v.logRange : v.range;
    cminEl.value = v.cmin ?? r[0]; cmaxEl.value = v.cmax ?? r[1];
  }

  // ----- geometry for the window
  function windowGrid() {
    const i0 = st.i0, i1 = st.i1, n = i1 - i0 + 1;
    // Downsample columns if very large, to keep WebGL responsive.
    const step = Math.max(1, Math.ceil(n * ND / (st.style === 'points' ? 200000 : 600000)));
    const cols = []; for (let i = i0; i <= i1; i += step) cols.push(i);
    return cols;
  }

  // The 3D frame always spans the whole deployment, so a date window is seen in place.
  let FX0 = Infinity, FX1 = -Infinity, FY0 = Infinity, FY1 = -Infinity;
  for (let i = 0; i < NP; i++) { FX0 = Math.min(FX0, X[i]); FX1 = Math.max(FX1, X[i]); FY0 = Math.min(FY0, Y[i]); FY1 = Math.max(FY1, Y[i]); }
  const padX = Math.max(1, 0.03 * (FX1 - FX0)), padY = Math.max(1, 0.03 * (FY1 - FY0));
  FX0 -= padX; FX1 += padX; FY0 -= padY; FY1 += padY;
  function aspect() {
    const sx = FX1 - FX0, sy = FY1 - FY0, m = Math.max(sx, sy);
    const zkm = (zTop() - zBottom()) / 1000;
    if (!st.exUser) {               // first draw: choose exaggeration so depth ~ 40% of width
      const want = 0.4 * m / zkm;
      exEl.value = Math.max(0, Math.min(100, (Math.log10(want) - 1) / 2.5 * 100));
      exEl.oninput(); st.exUser = true;
    }
    return { x: sx / m, y: sy / m, z: Math.min(3, zkm * exVal() / m) };
  }

  function relayoutAspect() {
    Plotly.relayout('c3d', { 'scene.aspectratio': aspect() });
  }

  let lastCols = null, pts3 = null, pts2 = null;
  // The layer a variable lives on: the CTD grid, or the echosounder's own profiles.
  const layerOf = v => v.echo ? { n: E.np, nd: E.nd, X: E.X, Y: E.Y, depth: E.depth } : { n: NP, nd: ND, X, Y, depth: D.depth };
  function draw(keepCamera) {
    const v = cur(), cols = windowGrid(), L = layerOf(v), style = sty(v);
    styleEl.value = style;
    if (v.echo) document.getElementById('styleNote').textContent = style === 'points'
      ? 'Each point is one 5 m echo bin.' : 'Echo layer: surface between descent profiles; pauses over 8 h are left blank.';
    else styleNote();
    let lcols = cols;
    if (v.echo) {     // echo columns in the window; a -1 column (all NaN) breaks the surface at long pauses
      const ec = echoCols(); lcols = [];
      ec.forEach((j, q) => { if (q && E.time[j] - E.time[ec[q - 1]] > 4 * EHALF) lcols.push(-1); lcols.push(j); });
    }
    lastCols = lcols.filter(i => i >= 0);
    const [cmin, cmax] = crange(v);
    const nc = lcols.length;
    const xs = [], ys = [], zs = [], cs = [];
    for (let k = 0; k < L.nd; k++) {
      const xr = new Array(nc), yr = new Array(nc), zr = new Array(nc), cr = new Array(nc);
      for (let j = 0; j < nc; j++) {
        let i = lcols[j], c = NaN;
        if (i < 0) i = lcols[j - 1]; else c = tr(v, v.arr[k * L.n + i]);
        xr[j] = L.X[i]; yr[j] = L.Y[i]; cr[j] = c;
        zr[j] = Number.isFinite(c) ? -L.depth[k] : NaN;   // NaN z = hole in the curtain
      }
      xs.push(xr); ys.push(yr); zs.push(zr); cs.push(cr);
    }
    const cbTitle = `${scaleName(v)}${v.units ? ' (' + v.units + ')' : ''}`;
    const surf = {
      type: 'surface', x: xs, y: ys, z: zs, surfacecolor: cs,
      colorscale: colorscale(v), cmin, cmax, showscale: true,
      colorbar: { title: { text: cbTitle, side: 'right' }, thickness: 14, len: 0.8 },
      hoverinfo: 'none', lighting: { ambient: 1, diffuse: 0, specular: 0, roughness: 1, fresnel: 0 },
      contours: { x: { highlight: false }, y: { highlight: false }, z: { highlight: false } },
    };
    let main3d = surf; pts3 = null;
    if (style === 'points' && S && !v.echo && S.v[st.v]) {   // one marker per transmitted sample
      const px = [], py = [], pz = [], pc = [], vals = S.v[st.v];
      pts3 = [];
      for (let q = 0; q < S.n; q++) {
        const i = S.p[q]; if (i < st.i0 || i > st.i1) continue;
        const c = tr(v, vals[q]); if (!Number.isFinite(c)) continue;
        px.push(S.x[q]); py.push(S.y[q]); pz.push(-S.d[q]); pc.push(c); pts3.push(q);
      }
      main3d = { type: 'scatter3d', mode: 'markers', x: px, y: py, z: pz, hoverinfo: 'none',
        marker: { size: 2.2, color: pc, colorscale: colorscale(v), cmin, cmax, opacity: 1, line: { width: 0 },
                  colorbar: surf.colorbar, showscale: true } };
    } else if (style === 'points' || lastCols.length < 2) {     // one marker per bin that holds data
      const px = [], py = [], pz = [], pc = [];
      for (let k = 0; k < L.nd; k++) for (let j = 0; j < nc; j++) {
        const c = cs[k][j]; if (!Number.isFinite(c)) continue;
        px.push(xs[k][j]); py.push(ys[k][j]); pz.push(-L.depth[k]); pc.push(c);
      }
      main3d = { type: 'scatter3d', mode: 'markers', x: px, y: py, z: pz, hoverinfo: 'none',
        marker: { size: v.echo ? 3.2 : 2.2, color: pc, colorscale: colorscale(v), cmin, cmax, opacity: 1, line: { width: 0 },
                  colorbar: surf.colorbar, showscale: true } };
    }
    const traces = [main3d];
    if (st.track) {
      const all = []; for (let i = 0; i < NP; i += Math.max(1, Math.floor(NP / 4000))) all.push(i);
      // no positions for over TRACK_GAP_H hours (e.g. a shore-server outage) = a gap in the line
      const gapped = idx => { const x = [], y = [], z = [];
        // thinned index lists: never break just because the thinning step itself is long
        const d = []; for (let k = 1; k < idx.length; k++) d.push(D.time[idx[k]] - D.time[idx[k - 1]]); d.sort((a, b) => a - b);
        const lim = Math.max(TRACK_GAP_H * 3600, 3 * (d.length ? d[d.length >> 1] : 0));
        idx.forEach((i, k) => { if (k && D.time[i] - D.time[idx[k - 1]] > lim) { x.push(null); y.push(null); z.push(null); }
                                x.push(X[i]); y.push(Y[i]); z.push(0); });
        return { x, y, z }; };
      traces.push({ type: 'scatter3d', mode: 'lines', ...gapped(all), connectgaps: false,
                    line: { color: '#b9b7b1', width: 2 }, hoverinfo: 'skip', showlegend: false });
      traces.push({ type: 'scatter3d', mode: 'lines', ...gapped(cols), connectgaps: false,
                    line: { color: '#52514e', width: 3 }, hoverinfo: 'skip', showlegend: false });
      traces.push({ type: 'scatter3d', mode: 'markers', x: [X[cols[0]]], y: [Y[cols[0]]], z: [0],
                    marker: { size: 4, color: '#0b0b0b' }, hovertext: ['start'], hoverinfo: 'text', showlegend: false });
    }
    const line3d = (arr, color, width, name, smooth = true) => {
      const xs3 = [], ys3 = [], zs3 = [];
      const sm = smooth ? runMedian(cols.map(i => arr[i]), 7) : cols.map(i => arr[i]);
      cols.forEach((i, j) => { xs3.push(X[i]); ys3.push(Y[i]); zs3.push(sm[j] == null ? null : -sm[j]); });
      const [, bx, by, bz] = breakGaps(cols.map(i => D.time[i]), xs3, ys3, zs3);
      traces.push({ type: 'scatter3d', mode: 'lines', x: bx, y: by, z: bz, connectgaps: false,
                    line: { color, width }, hoverinfo: 'skip', showlegend: false, name });
    };
    if (st.mld3d && MLDK[st.mld3d]) line3d(MLDK[st.mld3d].values, '#ffffff', 5, 'MLD', st.mldSmooth);
    if (st.chl && CHLMAX) line3d(CHLMAX, '#eb6834', 4, 'Chl max');
    if (B && st.bathy) {
      const zb = zBottom(), z = [], c = [];
      for (let r = 0; r < B.ny; r++) {
        const zr = new Array(B.nx), cr = new Array(B.nx);
        for (let q = 0; q < B.nx; q++) {
          const e = BZ[r * B.nx + q];
          cr[q] = e;
          zr[q] = !Number.isFinite(e) ? NaN : e > 0 ? e * LAND_SCALE : (e < zb ? NaN : e);
        }
        z.push(zr); c.push(cr);
      }
      const lo = -Math.max(B.maxDepth, 1), hi = Math.max(B.maxLand, 1), f0 = -lo / (hi - lo);
      traces.push({ type: 'surface', x: B.x, y: B.y, z, surfacecolor: c, cmin: lo, cmax: hi, showscale: false,
        colorscale: [[0, '#3f4a55'], [Math.max(0, f0 - 1e-4), '#c9d1d8'], [f0, '#d8ccad'], [1, '#7d6e4f']],
        opacity: 1, hoverinfo: 'none',
        lighting: { ambient: 0.55, diffuse: 0.6, specular: 0.05, roughness: 0.9 }, lightposition: { x: 1e5, y: 1e5, z: 2e5 },
        contours: { x: { highlight: false }, y: { highlight: false }, z: { highlight: false } } });
      if (B.coast) traces.push({ type: 'scatter3d', mode: 'lines', x: B.coast.x, y: B.coast.y, z: B.coast.x.map(v => v === null ? null : 0),
        line: { color: '#2b2b29', width: 2 }, hoverinfo: 'skip', showlegend: false, connectgaps: false });
    }
    const gd = document.getElementById('c3d');
    const layout = {
      margin: { l: 0, r: 0, t: 0, b: 0 }, paper_bgcolor: '#fcfcfb', showlegend: false,
      uirevision: 'keep',
      scene: {
        xaxis: { title: { text: 'km east' }, range: [FX0, FX1], showspikes: false, gridcolor: '#e2e0db' },
        yaxis: { title: { text: 'km north' }, range: [FY0, FY1], showspikes: false, gridcolor: '#e2e0db' },
        zaxis: { title: { text: 'depth (m)' }, range: [zBottom(), zTop()], showspikes: false, gridcolor: '#e2e0db',
                 tickvals: niceDepths().map(d => -d), ticktext: niceDepths().map(String) },
        aspectmode: 'manual', aspectratio: aspect(),
        camera: keepCamera && gd.layout ? gd.layout.scene.camera : { eye: { x: 1.15, y: -1.3, z: 0.7 } },
      },
    };
    Plotly.react(gd, traces, layout, { responsive: true, displaylogo: false });
    draw2d(v, cmin, cmax, cbTitle);
  }

  function niceDepths() { const m = -zBottom(), s = m > 4000 ? 1000 : m > 1500 ? 500 : m > 600 ? 200 : m > 250 ? 100 : 50, out = []; for (let d = 0; d <= m; d += s) out.push(d); return out; }

  function echoSection(v) {     // echo heatmap columns, blank in pauses between profiles
    const x = [], z = [], idx = [];
    for (let k = 0; k < E.nd; k++) z.push([]);
    const blank = s => { x.push(new Date(s * 1000).toISOString()); idx.push(-1); z.forEach(r => r.push(null)); };
    for (let j = 0; j < E.np; j++) {
      const t0 = E.time[j];
      if (j && t0 - E.time[j - 1] > 2 * EHALF) blank(t0 - EHALF);
      x.push(E.timesISO[j]); idx.push(j);
      for (let k = 0; k < E.nd; k++) { const c = tr(v, v.arr[k * E.np + j]); z[k].push(Number.isFinite(c) ? c : null); }
      if (j < E.np - 1 && E.time[j + 1] - t0 > 2 * EHALF) blank(t0 + EHALF);
    }
    return { x, z, idx };
  }

  function draw2d(v, cmin, cmax, cbTitle) {
    // full deployment; the 3D window is shaded
    const step = Math.max(1, Math.ceil(NP / 3000));
    const cols = []; for (let i = 0; i < NP; i += step) cols.push(i);
    const t = cols.map(i => timesISO[i]);
    let trace;
    if (v.echo) {
      const es = echoSection(v);
      trace = { type: 'heatmap', x: es.x, y: E.depth, z: es.z, colorscale: colorscale(v), zmin: cmin, zmax: cmax,
                showscale: false, hoverinfo: 'none', connectgaps: false };
    } else {
      const z = [];
      for (let k = 0; k < ND; k++) { const r = new Array(cols.length); for (let j = 0; j < cols.length; j++) { const c = tr(v, v.arr[k * NP + cols[j]]); r[j] = Number.isFinite(c) ? c : null; } z.push(r); }
      trace = { type: 'heatmap', x: t, y: D.depth, z, colorscale: colorscale(v), zmin: cmin, zmax: cmax,
                showscale: false, hoverinfo: 'none', connectgaps: false };
    }
    pts2 = null;
    const style = sty(v);
    if (v.echo && style === 'points') {      // echo bins as markers
      const px = [], py = [], pc = [];
      for (let k = 0; k < E.nd; k++) for (let j = 0; j < E.np; j++) {
        const c = tr(v, v.arr[k * E.np + j]); if (!Number.isFinite(c)) continue;
        px.push(E.timesISO[j]); py.push(E.depth[k]); pc.push(c);
      }
      trace = { type: 'scattergl', mode: 'markers', x: px, y: py, hoverinfo: 'none', showlegend: false,
        marker: { size: 4, color: pc, colorscale: colorscale(v), cmin, cmax, line: { width: 0 } } };
    } else if (v.echo) {
      // heatmap already built
    } else if (style === 'points' && S && S.v[st.v]) {   // transmitted samples
      const px = [], py = [], pc = [], vals = S.v[st.v];
      pts2 = [];
      for (let q = 0; q < S.n; q++) {
        const c = tr(v, vals[q]); if (!Number.isFinite(c)) continue;
        px.push(new Date(sTime(q) * 1000).toISOString()); py.push(S.d[q]); pc.push(c); pts2.push(q);
      }
      trace = { type: 'scattergl', mode: 'markers', x: px, y: py, hoverinfo: 'none', showlegend: false,
        marker: { size: 3, color: pc, colorscale: colorscale(v), cmin, cmax, line: { width: 0 } } };
    } else if (style === 'points') {     // same bins as markers: gaps stay blank
      const px = [], py = [], pc = [], z = trace.z;
      for (let k = 0; k < ND; k++) for (let j = 0; j < cols.length; j++) {
        if (z[k][j] == null) continue; px.push(t[j]); py.push(D.depth[k]); pc.push(z[k][j]);
      }
      trace = { type: 'scattergl', mode: 'markers', x: px, y: py, hoverinfo: 'none', showlegend: false,
        marker: { size: 3, color: pc, colorscale: colorscale(v), cmin, cmax, line: { width: 0 } } };
    }
    const shapes = (st.i0 > 0 || st.i1 < NP - 1) ? [
      { type: 'rect', xref: 'x', yref: 'paper', x0: timesISO[0], x1: timesISO[st.i0], y0: 0, y1: 1, fillcolor: '#fcfcfb', opacity: 0.5, line: { width: 0 } },
      { type: 'rect', xref: 'x', yref: 'paper', x0: timesISO[st.i1], x1: timesISO[NP - 1], y0: 0, y1: 1, fillcolor: '#fcfcfb', opacity: 0.5, line: { width: 0 } },
    ] : [];
    const dMax = v.echo ? E.depth[E.nd - 1] + 2.5 : D.depth[ND - 1] * 1.03;
    const yMax = st.secDepth ? Math.min(st.secDepth, dMax) : dMax, traces2 = [trace];
    if (B) {
      const xs = [], ys = [];
      cols.forEach(i => { xs.push(timesISO[i]); ys.push(Number.isFinite(BOTTOM[i]) ? Math.min(BOTTOM[i], yMax) : yMax); });
      traces2.push({ type: 'scatter', mode: 'lines', x: xs.concat([xs[xs.length - 1], xs[0]]), y: ys.concat([yMax, yMax]),
        fill: 'toself', fillcolor: 'rgba(63,74,85,0.85)', line: { color: '#2b2b29', width: 1 }, hoverinfo: 'skip', showlegend: false });
    }
    if (st.sig && A.sigLines) {
      const L = A.sigLines;
      const [lt, ld] = breakGaps(L.t, L.d);
      traces2.push({ type: 'scattergl', mode: 'lines', x: lt.map(v => v == null ? null : new Date(v * 1000).toISOString()), y: ld,
        line: { color: 'rgba(11,11,11,0.5)', width: 0.8 }, connectgaps: false, hoverinfo: 'skip', name: 'σθ contours', showlegend: true });
      traces2.push({ type: 'scatter', mode: 'text', x: L.labels.map(l => new Date(l.t * 1000).toISOString()), y: L.labels.map(l => l.d),
        text: L.labels.map(l => l.txt), textfont: { size: 9, color: '#0b0b0b' }, hoverinfo: 'skip', showlegend: false, cliponaxis: true });
    } else if (st.sig && SIG) {
      const zs = [];
      for (let k = 0; k < ND; k++) {      // 5-column running mean along time, display only
        const raw = cols.map(i => SIG[k * NP + i]), r = new Array(cols.length);
        for (let j = 0; j < cols.length; j++) {
          if (!Number.isFinite(raw[j])) { r[j] = null; continue; }
          let sum = 0, n = 0; for (let q = Math.max(0, j - 2); q <= Math.min(cols.length - 1, j + 2); q++) if (Number.isFinite(raw[q])) { sum += raw[q]; n++; }
          r[j] = sum / n;
        }
        zs.push(r);
      }
      traces2.push({ type: 'contour', x: t, y: D.depth, z: zs, showscale: false, hoverinfo: 'skip', connectgaps: false,
        contours: { coloring: 'lines', start: A.sigStart, end: A.sigEnd, size: A.sigStep, showlabels: true,
                    labelfont: { size: 9, color: '#0b0b0b' } },
        line: { color: 'rgba(11,11,11,0.55)', width: 0.7, smoothing: 0.8 }, colorscale: [[0, '#0b0b0b'], [1, '#0b0b0b']], name: 'σθ' });
    }
    if (MLDM.length) {
      // Filled bands between two per-profile depth series, as closed polygons, one per run of profiles
      // where both exist (and lo < hi) without a time gap.
      const bands = (lo, hi) => {
        const xs = [], ys = []; let run = [];
        const flush = () => {
          if (run.length > 1) {
            run.forEach(j => { xs.push(timesISO[j]); ys.push(lo[j]); });
            run.slice().reverse().forEach(j => { xs.push(timesISO[j]); ys.push(hi[j]); });
            xs.push(null); ys.push(null);
          }
          run = [];
        };
        cols.forEach(i => {
          const ok = lo[i] != null && hi[i] != null && hi[i] > lo[i];
          if (!ok || (run.length && D.time[i] - D.time[run[run.length - 1]] > GAP)) flush();
          if (ok) run.push(i);
        });
        flush();
        return [xs, ys];
      };
      if (st.spread) {
        const on = MLDM.filter(m => st.mlds.has(m.key));
        const lo = new Array(NP).fill(null), hi = new Array(NP).fill(null);
        for (let i = 0; i < NP; i++) {
          const v = on.map(m => m.values[i]).filter(x => x != null);
          if (v.length >= 2) { lo[i] = Math.min(...v); hi[i] = Math.max(...v); }
        }
        const [bx, by] = bands(lo, hi);
        if (bx.length) traces2.push({ type: 'scatter', mode: 'lines', x: bx, y: by, fill: 'toself', fillcolor: 'rgba(11,11,11,0.22)',
          line: { width: 0 }, hoverinfo: 'skip', name: 'MLD spread (ticked methods)', showlegend: true });
      }
      if (st.blt && MLD_HAS_BLT) {
        const [bx, by] = bands(MLDK.dsigv.values, MLDK.dt.values);
        if (bx.length) traces2.push({ type: 'scatter', mode: 'lines', x: bx, y: by, fill: 'toself', fillcolor: 'rgba(0,0,0,0)',
          fillpattern: { shape: '/', fgcolor: '#0b0b0b', size: 7, solidity: 0.25 }, line: { width: 0.6, color: 'rgba(11,11,11,0.6)' },
          hoverinfo: 'skip', name: 'Barrier layer', showlegend: true });
      }
      MLDM.filter(m => st.mlds.has(m.key)).forEach(m => {
        const vals = cols.map(i => m.values[i]);
        const [tg, y] = breakGaps(cols.map(i => D.time[i]), st.mldSmooth ? runMedian(vals, 7) : vals);
        const tx = tg.map(v => v == null ? null : new Date(v * 1000).toISOString());
        const dash = MLD_DASH[m.key] || 'solid';
        traces2.push({ type: 'scattergl', mode: 'lines', x: tx, y, line: { color: '#0b0b0b', width: 3.6 }, connectgaps: false, hoverinfo: 'skip', showlegend: false });
        traces2.push({ type: 'scattergl', mode: 'lines', x: tx, y, line: { color: '#ffffff', width: 1.8, dash },
                       connectgaps: false, hoverinfo: 'skip', showlegend: false });
        // legend entry only (the white line would not show on the legend's light background)
        traces2.push({ type: 'scatter', mode: 'lines', x: [null], y: [null], line: { color: '#52514e', width: 2, dash },
                       hoverinfo: 'skip', name: 'MLD ' + m.label, showlegend: true });
      });
    }
    if (st.chl && CHLMAX) {
      const [tg, y] = breakGaps(cols.map(i => D.time[i]), runMedian(cols.map(i => CHLMAX[i]), 7));
      const tx = tg.map(v => v == null ? null : new Date(v * 1000).toISOString());
      traces2.push({ type: 'scattergl', mode: 'lines', x: tx, y, line: { color: '#0b0b0b', width: 3 }, connectgaps: false, hoverinfo: 'skip', showlegend: false });
      traces2.push({ type: 'scattergl', mode: 'lines', x: tx, y, line: { color: '#eb6834', width: 1.6 }, connectgaps: false, hoverinfo: 'skip',
                     name: 'Chlorophyll-max depth', showlegend: true });
    }
    if (SUN) {
      traces2.push({ type: 'heatmap', x: t, y: [0], z: [cols.map(i => sunClass(SUN[i]))], yaxis: 'y2', zmin: 0, zmax: 3, showscale: false,
        colorscale: [[0, '#1d2733'], [0.25, '#1d2733'], [0.25, '#4a5868'], [0.5, '#4a5868'], [0.5, '#8f9aa6'], [0.75, '#8f9aa6'], [0.75, '#f2d77c'], [1, '#f2d77c']],
        hoverinfo: 'none' });
      if (st.night) {   // shade runs with the sun below the horizon
        let run = null;
        cols.forEach((i, j) => {
          const dark = SUN[i] <= -0.833;
          if (dark && run === null) run = j;
          if ((!dark || j === cols.length - 1) && run !== null) {
            shapes.push({ type: 'rect', xref: 'x', yref: 'y', x0: t[run], x1: t[j], y0: 0, y1: yMax, fillcolor: 'rgba(29,39,51,0.22)', line: { width: 0 }, layer: 'above' });
            run = null;
          }
        });
      }
    }
    // satellite vs glider strip (temperature and chlorophyll only)
    const strip = satStrip(v);
    const annotations = [];
    if (strip) { strip.traces.forEach(tr => traces2.push(tr)); annotations.push(strip.note); }
    const top = strip ? 0.74 : 1;
    Plotly.react('c2d', traces2, {
      margin: { l: 56, r: 20, t: strip ? 46 : 26, b: 36 }, paper_bgcolor: '#fcfcfb', plot_bgcolor: '#f3f2ef',
      xaxis: { type: 'date', showgrid: false }, yaxis: { range: [yMax, 0], title: { text: 'depth (m)' }, showgrid: false, domain: [0, SUN ? top - 0.07 : top] },
      yaxis2: { domain: [top - 0.05, top], showticklabels: true, tickvals: [0], ticktext: ['sun'], fixedrange: true, showgrid: false, zeroline: false },
      ...(strip ? { yaxis3: strip.axis } : {}), annotations,
      legend: { orientation: 'h', x: 1, xanchor: 'right', y: 1.0, yanchor: 'bottom', bgcolor: 'rgba(0,0,0,0)', font: { size: 11 } },
      shapes, uirevision: 'keep2', dragmode: 'zoom',
    }, { responsive: true, displaylogo: false });
    drawTS();
  }

  // ----- satellite vs glider, one value per UTC day
  function satStrip(v) {
    if (!SATM || !SATM.days || !SATM.days.length) return null;
    const isT = v.name === 'temperature', isC = v.name === 'chlorophyll';
    if (!isT && !isC) return null;
    const days = SATM.days, noon = d => d + 'T12:00:00Z';
    const g = days.filter(d => (isT ? d.T : d.chl) != null);
    const sv = days.filter(d => (isT ? d.sst : d.satChl) != null);
    const unit = isT ? '°C' : 'mg m⁻³', dig = isT ? 2 : 3;
    const gLabel = isT ? 'Glider 0–5 m' : 'Glider 0–10 m, night';
    const traces = [
      { type: 'scatter', mode: 'lines+markers', x: g.map(d => noon(d.date)), y: g.map(d => isT ? d.T : d.chl), yaxis: 'y3',
        line: { color: '#0b0b0b', width: 1.2 }, marker: { size: 4, color: '#0b0b0b' }, name: gLabel, showlegend: true,
        customdata: g.map(d => [d.date, isT ? `0–${d.Tdepth || 5} m, ${d.nProfiles} profiles` : `0–10 m, ${d.nNight} night profiles`,
          (() => { const s = isT ? d.sst : d.satChl, x = isT ? d.T : d.chl; return s == null ? 'no satellite value' : `glider − satellite ${(x - s).toFixed(dig)} ${unit}`; })()]),
        hovertemplate: `%{customdata[0]}<br>glider %{y:.${dig}f} ${unit} (%{customdata[1]})<br>%{customdata[2]}<extra></extra>` },
      { type: 'scatter', mode: 'markers', x: sv.map(d => noon(d.date)), y: sv.map(d => isT ? d.sst : d.satChl), yaxis: 'y3',
        marker: { size: 7, color: isT ? '#eb6834' : '#17923b', line: { color: '#ffffff', width: 1 } },
        error_y: isT ? { type: 'data', array: sv.map(d => d.sstErr || 0), visible: true, color: 'rgba(235,104,52,0.6)', thickness: 1, width: 0 } : undefined,
        name: isT ? 'Satellite SST (MUR)' : 'Satellite chlorophyll (observed)', showlegend: true,
        customdata: sv.map(d => [d.date, isT ? `± ${(d.sstErr || 0).toFixed(2)} (MUR analysis error)` : (d.chlProduct || '')]),
        hovertemplate: `%{customdata[0]}<br>satellite %{y:.${dig}f} ${unit} %{customdata[1]}<extra></extra>` },
    ];
    const n = isT ? days.filter(d => d.T != null).length : days.filter(d => d.nNight).length;
    const st = k => days.filter(d => (isT ? d.sstStatus : d.chlStatus) === k).length;
    const parts = [`${sv.length} of ${n} days with a satellite value`];
    if (isC && st('cloud')) parts.push(`${st('cloud')} with no clear view`);
    if (st('pending')) parts.push(`${st('pending')} not fetched yet`);
    if (isC && days.length - n) parts.push(`${days.length - n} without night profiles`);
    const note = { xref: 'paper', yref: 'paper', x: 0, y: 1, xanchor: 'left', yanchor: 'bottom', yshift: 20, showarrow: false,
                   text: `Satellite vs glider: ${parts.join(' · ')}`, font: { size: 11, color: '#5c6670' } };
    const axis = { domain: [0.79, 1], title: { text: unit, font: { size: 11 } }, type: isC ? 'log' : 'linear', showgrid: true,
                   gridcolor: '#e4e2dc', zeroline: false, fixedrange: true,
                   ...(isC ? { tickvals: [0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1, 2, 5, 10, 20, 50], ticktext: ['0.01', '0.02', '0.05', '0.1', '0.2', '0.5', '1', '2', '5', '10', '20', '50'] } : { nticks: 4 }) };
    return { traces, axis, note };
  }

  // ----- T-S diagram
  function drawTS() {
    const el = document.getElementById('ts');
    if (!TH || !SAL || !A.ts) { el.innerHTML = '<div class="muted" style="padding:16px">No temperature/salinity for a T–S diagram.</div>'; return; }
    const T = A.ts, cols = [];
    const n = st.i1 - st.i0 + 1, step = Math.max(1, Math.ceil(n * ND / 60000));
    for (let i = st.i0; i <= st.i1; i += step) cols.push(i);
    const xs = [], ys = [], cs = [], cd = [];
    const byVar = st.tsBy !== 'depth' ? D.vars[+st.tsBy] : null;
    for (const i of cols) for (let k = 0; k < ND; k++) {
      const q = k * NP + i, s0 = SAL[q], t0 = TH[q];
      if (!Number.isFinite(s0) || !Number.isFinite(t0)) continue;
      let c = D.depth[k];
      if (byVar) { c = tr(byVar, byVar.arr[q]); if (!Number.isFinite(c)) continue; }
      xs.push(s0); ys.push(t0); cs.push(c); cd.push([i, k]);
    }
    let cscale, cmin, cmax, ctitle;
    if (byVar) { cscale = colorscale(byVar); [cmin, cmax] = crange(byVar); ctitle = `${scaleName(byVar)}${byVar.units ? ' (' + byVar.units + ')' : ''}`; }
    else { cscale = CMAPS.deep.map((c, i, a) => [i / (a.length - 1), c]); cmin = 0; cmax = D.depth[ND - 1]; ctitle = 'depth (m)'; }
    const traces = [
      { type: 'contour', x: T.s, y: T.t, z: T.z, showscale: false, hoverinfo: 'skip',
        contours: { coloring: 'lines', start: T.start, end: T.end, size: T.step, showlabels: true, labelfont: { size: 9, color: '#7a7873' } },
        line: { color: '#b9b7b1', width: 0.8 }, colorscale: [[0, '#b9b7b1'], [1, '#b9b7b1']] },
      { type: 'scattergl', mode: 'markers', x: xs, y: ys, customdata: cd, hoverinfo: 'none',
        marker: { size: 3, color: cs, colorscale: cscale, cmin, cmax, opacity: 0.75,
                  colorbar: { title: { text: ctitle, side: 'right' }, thickness: 10, len: 0.8 } } },
    ];
    Plotly.react(el, traces, {
      margin: { l: 52, r: 8, t: 10, b: 40 }, paper_bgcolor: '#fcfcfb', plot_bgcolor: '#fcfcfb', showlegend: false,
      xaxis: { title: { text: 'Salinity (PSU)' }, range: T.srange, showgrid: false, zeroline: false },
      yaxis: { title: { text: `${T.tname} (°C)` }, range: T.trange, showgrid: false, zeroline: false },
      uirevision: 'ts',
    }, { responsive: true, displaylogo: false });
  }

  // ----- readout
  const ro = document.getElementById('readout');
  function mldRows(i) {                      // every MLD definition for profile i, and the barrier layer
    if (!MLDM.length) return '';
    let r = `<tr><td colspan="2" style="padding-top:4px">Mixed-layer depth</td></tr>`;
    MLDM.forEach(m => { const x = m.values[i];
      r += `<tr><td${st.mlds.has(m.key) ? ' style="color:var(--ink)"' : ''}>&nbsp; ${m.label}</td><td>${x != null ? x + ' m' : '—'}</td></tr>`; });
    if (MLD_HAS_BLT) { const a = MLDK.dt.values[i], b = MLDK.dsigv.values[i];
      r += `<tr><td>&nbsp; Barrier layer</td><td>${a != null && b != null ? Math.max(0, a - b).toFixed(1) + ' m' : '—'}</td></tr>`; }
    return r;
  }
  function readout(i, k) {
    if (i == null || k == null || i < 0 || k < 0) return;
    let rows = `<tr><td>Time</td><td>${fmtT(D.time[i])}</td></tr>
      <tr><td>Lat, Lon</td><td>${D.lat[i].toFixed(4)}, ${D.lon[i].toFixed(4)}</td></tr>
      <tr><td>Depth bin</td><td>${D.depth[k]} m</td></tr>` +
      (B ? `<tr><td>Seafloor</td><td>${Number.isFinite(BOTTOM[i]) ? (BOTTOM[i] > 0 ? Math.round(BOTTOM[i]) + ' m' : 'land (' + Math.round(-BOTTOM[i]) + ' m elev.)') : '—'}</td></tr>` : '');
    const q = k * NP + i;
    if (TH) rows += `<tr><td>${A.ts ? A.ts.tname : 'θ'}</td><td>${Number.isFinite(TH[q]) ? TH[q].toFixed(3) + ' °C' : '—'}</td></tr>`;
    if (SIG) rows += `<tr><td>σθ</td><td>${Number.isFinite(SIG[q]) ? SIG[q].toFixed(3) + ' kg m⁻³' : '—'}</td></tr>`;
    rows += mldRows(i);
    if (CHLMAX) rows += `<tr><td>Chl max</td><td>${CHLMAX[i] != null ? CHLMAX[i] + ' m (' + A.chlmaxVal[i] + ')' : '—'}</td></tr>`;
    if (SUN) rows += `<tr><td>Sun</td><td>${SUN[i].toFixed(1)}° · ${sunName[sunClass(SUN[i])]}</td></tr>`;
    D.vars.forEach((v, j) => {
      const val = v.arr[k * NP + i];
      rows += `<tr><td${j === st.v ? ' style="color:var(--ink);font-weight:600"' : ''}>${v.label}</td><td>${Number.isFinite(val) ? val.toPrecision(4) + ' ' + v.units : '—'}</td></tr>`;
    });
    ro.classList.remove('muted'); ro.innerHTML = `<table>${rows}</table>`;
  }
  function readoutEcho(j, k) {               // one echo bin, plus the nearest CTD profile at that depth
    if (j == null || k == null || j < 0 || k < 0) return;
    let rows = `<tr><td>Time</td><td>${fmtT(E.time[j])}</td></tr>
      <tr><td>Lat, Lon</td><td>${E.lat[j].toFixed(4)}, ${E.lon[j].toFixed(4)}</td></tr>
      <tr><td>Depth bin</td><td>${E.depth[k] - 2.5}–${E.depth[k] + 2.5} m</td></tr>`;
    const val = (v) => v.arr[k * E.np + j];
    E.vars.forEach(v => {
      const x = val(v), on = ALLV[st.v] === v;
      rows += `<tr><td${on ? ' style="color:var(--ink);font-weight:600"' : ''}>${v.label}</td><td>${Number.isFinite(x) ? x.toFixed(1) + ' ' + v.units : '—'}</td></tr>`;
    });
    if (E.vars.length === 2) {
      const d = val(E.vars[1]) - val(E.vars[0]);
      rows += `<tr><td>Sv 120 − 70</td><td>${Number.isFinite(d) ? d.toFixed(1) + ' dB' : '—'}</td></tr>`;
    }
    // nearest CTD profile in time, same depth bin
    let lo = 0, hi = NP - 1; const t = E.time[j];
    while (lo < hi) { const m = (lo + hi) >> 1; if (D.time[m] < t) lo = m + 1; else hi = m; }
    const i = lo > 0 && Math.abs(D.time[lo - 1] - t) < Math.abs(D.time[lo] - t) ? lo - 1 : lo;
    const kc = depthIdx(E.depth[k]), dtm = Math.round(Math.abs(D.time[i] - t) / 60);
    rows += `<tr><td colspan="2" style="padding-top:4px">Nearest CTD profile (${dtm} min)</td></tr>`;
    D.vars.forEach(v => {
      const x = v.arr[kc * NP + i];
      rows += `<tr><td>${v.label}</td><td>${Number.isFinite(x) ? x.toPrecision(4) + ' ' + v.units : '—'}</td></tr>`;
    });
    rows += mldRows(i);
    ro.classList.remove('muted'); ro.innerHTML = `<table>${rows}</table>`;
  }
  function readoutSample(q) {               // one transmitted sample, plus its profile's derived values
    const i = S.p[q], la = D.lat[i], lo = D.lon[i];
    let rows = `<tr><td>Time</td><td>${fmtT(sTime(q))}</td></tr>
      <tr><td>Profile pos.</td><td>${la.toFixed(4)}, ${lo.toFixed(4)}</td></tr>
      <tr><td>Depth</td><td>${S.d[q].toFixed(1)} m (sample)</td></tr>` +
      (B ? `<tr><td>Seafloor</td><td>${Number.isFinite(BOTTOM[i]) ? (BOTTOM[i] > 0 ? Math.round(BOTTOM[i]) + ' m' : 'land') : '—'}</td></tr>` : '');
    rows += mldRows(i);
    if (CHLMAX) rows += `<tr><td>Chl max</td><td>${CHLMAX[i] != null ? CHLMAX[i] + ' m (' + A.chlmaxVal[i] + ')' : '—'}</td></tr>`;
    if (SUN) rows += `<tr><td>Sun</td><td>${SUN[i].toFixed(1)}° · ${sunName[sunClass(SUN[i])]}</td></tr>`;
    D.vars.forEach((v, j) => {
      const val = S.v[j] ? S.v[j][q] : NaN;
      rows += `<tr><td${j === st.v ? ' style="color:var(--ink);font-weight:600"' : ''}>${v.label}</td><td>${Number.isFinite(val) ? val.toPrecision(4) + ' ' + v.units : '—'}</td></tr>`;
    });
    ro.classList.remove('muted'); ro.innerHTML = `<table>${rows}</table>`;
  }
  const g3 = document.getElementById('c3d'), g2 = document.getElementById('c2d');
  const depthIdx = d => { let b = 0, bd = Infinity; D.depth.forEach((x, k) => { const q = Math.abs(x - d); if (q < bd) { bd = q; b = k; } }); return b; };
  const eDepthIdx = d => { let b = 0, bd = Infinity; E.depth.forEach((x, k) => { const q = Math.abs(x - d); if (q < bd) { bd = q; b = k; } }); return b; };
  function bind() {
    g3.on('plotly_hover', e => {
      const p = e.points && e.points[0]; if (!p || p.curveNumber !== 0) return;
      if (pts3 && p.pointNumber != null) return readoutSample(pts3[p.pointNumber]);
      if (cur().echo) {
        const k = eDepthIdx(-p.z);
        let j = lastCols[0], bd = Infinity;
        for (const c of lastCols) { const q = (E.X[c] - p.x) ** 2 + (E.Y[c] - p.y) ** 2; if (q < bd) { bd = q; j = c; } }
        return readoutEcho(j, k);
      }
      // Locate the cell from the hovered coordinates (robust to plotly's index ordering).
      const k = depthIdx(-p.z);
      let i = lastCols[0], bd = Infinity;
      for (const c of lastCols) { const q = (X[c] - p.x) ** 2 + (Y[c] - p.y) ** 2; if (q < bd) { bd = q; i = c; } }
      readout(i, k);
    });
    document.getElementById('ts').on && document.getElementById('ts').on('plotly_hover', e => {
      const p = e.points && e.points.find(pt => pt.customdata); if (p) readout(p.customdata[0], p.customdata[1]);
    });
    g2.on('plotly_hover', e => {
      const p = e.points && e.points.find(pt => pt.curveNumber === 0); if (!p) return;
      if (pts2 && p.pointNumber != null) return readoutSample(pts2[p.pointNumber]);
      const t = new Date(p.x).getTime() / 1000;
      if (cur().echo) {                       // nearest echo profile in time
        let b = 0, bd = Infinity; E.time.forEach((s, j) => { const q = Math.abs(s - t); if (q < bd) { bd = q; b = j; } });
        return bd <= EHALF ? readoutEcho(b, eDepthIdx(p.y)) : null;
      }
      let lo = 0, hi = NP - 1; while (lo < hi) { const m = (lo + hi) >> 1; if (D.time[m] < t) lo = m + 1; else hi = m; }
      readout(lo, depthIdx(p.y));
    });
    g2.on('plotly_click', e => {   // click the section to centre a 2-day window there
      const p = e.points && e.points.find(pt => pt.curveNumber === 0); if (!p) return;
      const t = new Date(p.x).getTime() / 1000;
      let a = 0; while (a < NP - 1 && D.time[a] < t - 86400) a++;
      let b = a; while (b < NP - 1 && D.time[b] < t + 86400) b++;
      w0.value = a; w1.value = b; onWin();
    });
  }

  syncControls(); labelWin(); draw(false); bind();
})();
</script></body></html>
"""

if __name__ == "__main__":
    main()

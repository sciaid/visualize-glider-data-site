#!/usr/bin/env python3
"""
glider_health.py - Health checks for the gliders out now, shown as the glider health table on the
site's real-time page (one row per glider, click a row for its plots).

1. Build health/<DEPLOYMENT>_health.nc from the files the glider sends (one folder per
   deployment under the active-gliders folder, see active_gliders.py):

    python scripts/glider_health.py --all
    python scripts/glider_health.py FOLDER DEPLOYMENT

   From the flight files (.sbd/.scd, and .dbd/.dcd when recovered):
     m_coulomb_amphr_total, m_coulomb_current, m_battery      battery
     m_vacuum, m_leakdetect_voltage(_forward, _science)      hull
     m_gps_lat, m_gps_lon                                     distance over the last 24 h
     m_water_vx, m_water_vy                                   depth-averaged currents (currents map)
     c_<instrument>_on (-1 off, >= 0 on)                      which instruments are switched on
   From the science files (.tbd/.tcd/.ebd/.ecd): the time each instrument's data last arrived.

2. build_site.py adds the table to realtime.qmd (health_section) and a one-line status to each
   deployment page (status_line), also using camera/ (solocam_tbd.py) and echo/ (echo_ad2.py).

Battery: % remaining = 100 x (1 - m_coulomb_amphr_total / capacity); capacity by glider (or by
deployment) and the recovery reserve are in gliders.json "battery". Rates use the last 72 h.

Requirements: pip install dbdreader numpy netCDF4
"""
from __future__ import annotations

import argparse
import datetime as dt
import html
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from solocam_tbd import IMG, DISK, drop_placeholders, CACHE_DIR, Skip, good_times, deployment_start, ensure_cache, merge, sci_files  # noqa: E402

try:
    import netCDF4
except ImportError:  # pragma: no cover
    sys.exit("netCDF4 is required:  pip install netCDF4 numpy dbdreader")

ROOT = Path(__file__).resolve().parent.parent
HEALTH_DIR = ROOT / "health"
CAMERA_DIR = ROOT / "camera"
ECHO_DIR = ROOT / "echo"
FLIGHT_SUFFIXES = {".sbd", ".scd", ".dbd", ".dcd"}
WINDOW_H = 72.0          # rates (battery, camera, echosounder memory) from the last 72 h of reports
STALL_H = 12.0           # camera / echosounder storage not growing over this long -> warning
SENSOR_H = 24.0          # instrument switched on in the last 24 h but no data for 24 h -> warning
LEAK_WARN_V = 2.0        # leak-detect voltage below this (dry ~2.5 V) -> warning
FLIGHT = {   # sensor -> (variable in the health file, long name)
    "m_coulomb_amphr_total": ("amphr_total", "Charge used since the coulomb counter was reset"),
    "m_coulomb_current": ("current", "Battery current draw"),
    "m_battery": ("voltage", "Battery voltage"),
    "m_vacuum": ("vacuum", "Hull vacuum"),
    "m_leakdetect_voltage": ("leak_aft", "Leak detect voltage (aft)"),
    "m_leakdetect_voltage_forward": ("leak_forward", "Leak detect voltage (forward)"),
    "m_leakdetect_voltage_science": ("leak_science", "Leak detect voltage (science bay)"),
    "m_gps_lat": ("gps_lat", "GPS latitude"),
    "m_gps_lon": ("gps_lon", "GPS longitude"),
    "m_water_vx": ("water_vx", "Depth-averaged current, eastward relative to magnetic north (glider-measured, per dive segment, as sent)"),
    "m_water_vy": ("water_vy", "Depth-averaged current, northward relative to magnetic north (glider-measured, per dive segment, as sent)"),
}
# instrument: (label, c_*_on flag, science-variable prefixes whose arrival counts as data)
INSTRUMENTS = {
    "ctd": ("CTD", "c_profile_on", ("sci_water_temp", "sci_water_cond")),
    "flbbcd": ("FLBBCD", "c_flbbcd_on", ("sci_flbbcd_",)),
    "oxy4": ("Oxygen optode", "c_oxy4_on", ("sci_oxy4_",)),
    "solocam": ("Camera", "c_solocam_on", ("sci_solocam_",)),
    "ad2cp": ("AD2CP / echosounder", "c_ad2cp_on", ("sci_ad2cp_",)),
    "azfp": ("AZFP", "c_azfp_on", ("sci_azfp_",)),
    "bsipar": ("PAR", "c_bsipar_on", ("sci_bsipar_",)),
    "dmon": ("DMON", "c_dmon_on", ("sci_dmon_",)),
    "wispr": ("WISPR", "c_wispr_on", ("sci_wispr_",)),
}


def _f(var):
    a = var[:]
    return np.ma.filled(a.astype("f8"), np.nan) if np.ma.isMaskedArray(a) else np.asarray(a, "f8")


# --------------------------------------------------------------------------- reading glider files
def _get(dbd, p):
    try:
        t, v = dbd.get(p, continue_on_reading_error=True)
    except TypeError:
        t, v = dbd.get(p)
    t, v = np.asarray(t, float), np.asarray(v, float)
    ok = good_times(t)                                   # impossible time stamps (damaged files) out
    return t[ok], v[ok]


def read_flight(files, cache):
    import dbdreader
    dbd = dbdreader.MultiDBD(filenames=[str(f) for f in files], cacheDir=str(cache))
    eng = set(dbd.parameterNames.get("eng", []))
    series, units = {}, {}
    for p in list(FLIGHT) + [f for _, f, _ in INSTRUMENTS.values()]:
        if p in eng:
            series[p] = _get(dbd, p); units[p] = dbd.parameterUnits.get(p, "")
    dbd.close()
    return series, units


def read_sci_last(files, cache, start):
    """{instrument: time of its newest science value} from the science files."""
    import dbdreader
    dbd = dbdreader.MultiDBD(filenames=[str(f) for f in files], cacheDir=str(cache))
    sci = dbd.parameterNames.get("sci", [])
    out = {}
    for key, (_, _, prefixes) in INSTRUMENTS.items():
        names = [p for p in sci if p.startswith(prefixes) and not p.endswith("_timestamp")][:3]
        last = None
        for p in names:
            t, v = _get(dbd, p)
            ok = np.isfinite(t) & np.isfinite(v) & (t >= (start or 0))
            if ok.any():
                last = max(last or 0, float(t[ok].max()))
        out[key] = last if names else "not in tbd"
    dbd.close()
    return out


def write_health(path, deployment, series, units, sci_last, nfiles, capacity, reserve):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    ds = netCDF4.Dataset(tmp, "w")
    ds.deployment_name = deployment
    ds.source = f"{nfiles} flight and science files read with dbdreader (glider_health.py)"
    if capacity:
        ds.battery_capacity_ah = float(capacity)
    ds.recovery_reserve_pct = float(reserve)
    ds.science_last_data = json.dumps(sci_last, sort_keys=True)
    for sensor, (t, v) in series.items():
        name = FLIGHT[sensor][0] if sensor in FLIGHT else sensor
        long = FLIGHT[sensor][1] if sensor in FLIGHT else f"{sensor} (-1 off, >= 0 on)"
        ds.createDimension(name, t.size)
        x = ds.createVariable(f"{name}_time", "f8", (name,)); x[:] = t
        x.units = "seconds since 1970-01-01T00:00:00Z"
        x = ds.createVariable(name, "f8", (name,), zlib=True); x[:] = v
        x.units = units.get(sensor, ""); x.long_name = long; x.source_sensor = sensor
    ds.close()
    tmp.replace(path)


def capacity_for(cfg, deployment):
    b = cfg.get("battery", {})
    dep = b.get("deployments", {}).get(deployment, {})
    return dep.get("capacity_ah", b.get("capacity_ah", {}).get(deployment.rsplit("-", 1)[0])), float(b.get("reserve_pct", 15))


def build_one(folder, deployment, out_dir, capacity=None, reserve=15.0, cache_dir=None):
    flight = sorted(p for p in Path(folder).rglob("*") if p.is_file() and p.suffix.lower() in FLIGHT_SUFFIXES)
    if not flight:
        raise Skip(f"no .sbd/.scd/.dbd/.dcd files in {folder}")
    cache = Path(cache_dir or CACHE_DIR)
    flight = ensure_cache(flight, cache)
    if not flight:
        raise Skip("no readable flight files (cache files missing)")
    start = deployment_start(deployment)
    raw, units = read_flight(flight, cache)
    series = {k: merge(t, v, start) for k, (t, v) in raw.items()}
    series = {k: tv for k, tv in series.items() if tv[0].size}
    if not series:
        raise Skip("no flight values since the deployment started")
    sci = ensure_cache(sci_files(folder), cache)
    sci_last = read_sci_last(sci, cache, start) if sci else {}
    out = Path(out_dir) / f"{deployment}_health.nc"
    before = out.read_bytes() if out.exists() else None
    write_health(out, deployment, series, units, sci_last, len(flight) + len(sci), capacity, reserve)
    state = "unchanged" if before == out.read_bytes() else ("new" if before is None else "updated")
    print(f"{deployment}: {len(flight)} flight and {len(sci)} science files")
    s = summarize(deployment, health_dir=out_dir)
    if s:
        for line in s["textLines"]:
            print("  " + line)
    print(f"  -> {out} ({state})")


# --------------------------------------------------------------------------- summaries for the site
def _window(t, hours=WINDOW_H):
    if t.size < 2:
        return np.arange(t.size)
    w = np.where(t >= t[-1] - hours * 3600)[0]
    if w.size < 3 or (t[-1] - t[w[0]]) < 12 * 3600:
        w = np.arange(t.size)
    return w


def _slope_per_day(t, v):
    w = _window(t)
    if w.size < 2 or t[w[-1]] <= t[w[0]]:
        return None, None
    days = (t[w] - t[w[0]]) / 86400
    return float(np.polyfit(days, v[w], 1)[0]), (t[w[-1]] - t[w[0]]) / 3600


RESET_AH = 0.05          # a fall in the coulomb counter larger than this = it lost charge at a reset


def undo_resets(a):
    """Charge used with counter resets undone: (series, Ah lost). m_coulomb_amphr_total can only go up;
    after a reset of the glider it restarts from its last saved value, a little lower (3.6 Ah on
    amlr06, 2026-12-25). The charge in between was used but is no longer counted."""
    d = np.diff(a)
    lost = np.where(d < -RESET_AH, -d, 0.0)
    return a + np.r_[0.0, np.cumsum(lost)], float(lost.sum())


def _haversine_km(la1, lo1, la2, lo2):
    la1, lo1, la2, lo2 = map(np.radians, (la1, lo1, la2, lo2))
    a = np.sin((la2 - la1) / 2) ** 2 + np.cos(la1) * np.cos(la2) * np.sin((lo2 - lo1) / 2) ** 2
    return 6371.0088 * 2 * np.arcsin(np.sqrt(a))


def distance_24h(t, la, lo, hours=24.0, gap=1800):
    """Distance along the surfacing positions over the last `hours` (one GPS fix per surfacing: the
    last fix before a gap of 30 min), in km, and the hours actually covered."""
    ok = np.isfinite(t) & np.isfinite(la) & np.isfinite(lo) & (np.abs(la) <= 90) & (np.abs(lo) <= 180)
    t, la, lo = t[ok], la[ok], lo[ok]
    if t.size < 2:
        return None, None
    last = np.r_[np.diff(t) > gap, True]
    t, la, lo = t[last], la[last], lo[last]
    first = np.searchsorted(t, t[-1] - hours * 3600, side="right") - 1    # surfacing at or before the window start
    first = max(first, 0)
    if first >= t.size - 1:
        return None, None
    km = float(np.sum(_haversine_km(la[first:-1], lo[first:-1], la[first + 1:], lo[first + 1:])))
    return km, (t[-1] - t[first]) / 3600


def _load(p):
    with netCDF4.Dataset(p) as d:
        S = {}
        for name in d.dimensions:
            if name in d.variables and f"{name}_time" in d.variables:
                t, v = _f(d[f"{name}_time"]), _f(d[name])
                ok = np.isfinite(t) & np.isfinite(v)
                S[name] = (t[ok], v[ok])
        attrs = {k: d.getncattr(k) for k in d.ncattrs()}
    return S, attrs


def camera_summary(name, camera_dir=CAMERA_DIR):
    p = Path(camera_dir) / f"{name}_camera.nc"
    if not p.exists():
        return None
    with netCDF4.Dataset(p) as c:
        def pair(tn, vn):
            if tn not in c.variables or vn not in c.variables:
                return np.array([]), np.array([])
            t, v = _f(c[tn]), _f(c[vn]); ok = np.isfinite(t) & np.isfinite(v)
            return t[ok], v[ok]
        it, im = pair("img_time", "image_files")
        dt_, fr = pair("disk_time", "free_disk_space")
        filtered, _ = drop_placeholders({IMG: (it, im), DISK: (dt_, fr)})   # files written before the filter
        it, im = filtered[IMG]
        dt_, fr = filtered[DISK]
        unit = str(getattr(c["free_disk_space"], "units", "")).lower() if "free_disk_space" in c.variables else ""
    k = {"bytes": 1, "kbytes": 1e3, "mbytes": 1e6, "gbytes": 1e9}.get(unit, 1e6)
    fr = fr * k / 1e9                                                    # GB
    out = {"imgT": [int(x) for x in it], "img": [int(x) for x in im],
           "freeT": [int(x) for x in dt_], "freeGB": [round(float(x), 3) for x in fr]}
    if im.size:
        d = np.diff(im)
        inc = np.where(d < 0, im[1:], d)                                 # a drop = camera count reset
        out["images"] = int(im[-1])
        ref = np.where(it <= it[-1] - STALL_H * 3600)[0]
        if ref.size:
            out["imgRecent"] = int(inc[ref[-1]:].sum()); out["imgRecentH"] = round((it[-1] - it[ref[-1]]) / 3600)
        w = _window(it)
        span = (it[w[-1]] - it[w[0]]) / 86400
        if span > 0:
            out["imgPerDay"] = round(float(inc[w[0]:w[-1]].sum()) / span)
        out["last"] = int(it[-1])
    if fr.size:
        out["free"] = round(float(fr[-1]), 2)
        slope, _ = _slope_per_day(dt_, fr)
        if slope is not None:
            out["usePerDay"] = round(-slope, 2)
            if slope < 0:
                out["daysLeft"] = round(float(fr[-1] / -slope), 1)
                out["fullTime"] = int(dt_[-1] + fr[-1] / -slope * 86400)
        out["last"] = max(out.get("last", 0), int(dt_[-1]))
    return out


def echo_summary(name, echo_dir=ECHO_DIR):
    p = Path(echo_dir) / f"{name}_echo.nc"
    if not p.exists():
        return None
    with netCDF4.Dataset(p) as e:
        if "mem_used" not in e.variables:
            return None
        t, u, tot = _f(e["mem_time"]), _f(e["mem_used"]) / 1e9, _f(e["mem_total"]) / 1e9
    ok = np.isfinite(t) & np.isfinite(u)
    t, u = t[ok], u[ok]
    if not t.size:
        return None
    total = float(np.nanmax(tot))
    o = np.argsort(t); t, u = t[o], u[o]
    out = {"t": [int(x) for x in t], "usedGB": [round(float(x), 3) for x in u], "totalGB": round(total, 1),
           "used": round(float(u[-1]), 2), "pct": round(100 * float(u[-1]) / total, 1), "last": int(t[-1])}
    ref = np.where(t <= t[-1] - STALL_H * 3600)[0]
    if ref.size:
        out["growGB"] = round(float(u[-1] - u[ref[-1]]), 2); out["growH"] = round((t[-1] - t[ref[-1]]) / 3600)
    slope, _ = _slope_per_day(t, u)
    if slope is not None:
        out["usePerDay"] = round(slope, 3)
        if slope > 0:
            left = (total - u[-1]) / slope
            out["daysLeft"] = round(float(left), 1); out["fullTime"] = int(t[-1] + left * 86400)
    return out


def summarize(name, health_dir=HEALTH_DIR, camera_dir=CAMERA_DIR, echo_dir=ECHO_DIR):
    """Everything the health table and the deployment-page status line show for one deployment."""
    p = Path(health_dir) / f"{name}_health.nc"
    S, A = _load(p) if p.exists() else ({}, {})
    cam, echo = camera_summary(name, camera_dir), echo_summary(name, echo_dir)
    if not (S or cam or echo):
        return None
    out = {"name": name, "camera": cam, "echo": echo}
    lasts = [int(v[0][-1]) for v in S.values() if v[0].size] + [x["last"] for x in (cam, echo) if x]
    out["last"] = max(lasts)
    # battery
    cap, reserve = A.get("battery_capacity_ah"), float(A.get("recovery_reserve_pct", 15))
    if "amphr_total" in S:
        t, a = S["amphr_total"]
        b = {"used": round(float(a[-1]), 1), "reservePct": reserve,
             "t": [int(x) for x in t], "ah": [round(float(x), 2) for x in a]}
        full, lost = undo_resets(a)                       # rate and reserve date: with resets undone
        rate, _ = _slope_per_day(t, full)
        if rate is not None:
            b["ahPerDay"] = round(rate, 2)
        if lost:
            b["lostAh"] = round(lost, 1)
        if cap:
            b["capacity"] = float(cap); b["pct"] = round(100 * (1 - a[-1] / cap), 1)
            if rate and rate > 0:
                left = (cap * (1 - reserve / 100) - full[-1]) / rate
                b["daysToReserve"] = round(float(left), 1); b["reserveTime"] = int(t[-1] + left * 86400)
        if "voltage" in S:
            b["voltage"] = round(float(S["voltage"][1][-1]), 2)
        out["battery"] = b
    # hull
    if "vacuum" in S or any(k in S for k in ("leak_aft", "leak_forward", "leak_science")):
        h = {}
        if "vacuum" in S:
            t, v = S["vacuum"]; r = np.where(t >= t[-1] - WINDOW_H * 3600)[0]
            h["vacuum"] = round(float(v[-1]), 2); h["vacuumChange"] = round(float(v[-1] - v[r[0]]), 2)
        leaks = {k.split("_")[1]: float(S[k][1][-1]) for k in ("leak_aft", "leak_forward", "leak_science") if k in S}
        if leaks:
            h["leakMin"] = round(min(leaks.values()), 2)
            h["leakLow"] = [k for k, v in leaks.items() if v < LEAK_WARN_V]
        out["hull"] = h
    # distance over the last 24 h
    if "gps_lat" in S and "gps_lon" in S:
        t1, la = S["gps_lat"]; t2, lo = S["gps_lon"]
        if t1.size == t2.size and np.allclose(t1, t2):
            km, hrs = distance_24h(t1, la, lo)
            if km is not None:
                out["dist24"] = {"km": round(km, 1), "hours": round(hrs, 1), "kmPerDay": round(km / hrs * 24, 1)}
    # instruments: switched on (c_*_on >= 0) and still sending data
    sci_last = json.loads(A.get("science_last_data", "{}"))
    sensors = []
    t_ref = out["last"]
    for key, (label, flag, _) in INSTRUMENTS.items():
        f = S.get(flag)
        if f is None or not f[0].size or not (f[1] >= 0).any():
            continue                                        # not used on this deployment
        t, v = f
        on_recent = bool(((t >= t_ref - SENSOR_H * 3600) & (v >= 0)).any()) or v[-1] >= 0
        last_on = float(t[v >= 0].max())
        data = sci_last.get(key)
        item = {"key": key, "label": label}
        if not on_recent:
            item.update(status="off", since=int(last_on))
        elif data in (None, "not in tbd"):
            item.update(status="on" if data == "not in tbd" else "nodata", note="not in the .tbd list" if data == "not in tbd" else "")
        else:
            age = (t_ref - data) / 3600
            item.update(status="ok" if age <= SENSOR_H else "stale", lastData=int(data), ageH=round(age))
        sensors.append(item)
    out["sensors"] = sensors
    # a camera that is switched off is not filling its disk: keep its numbers, drop the date
    if cam and any(x["key"] == "solocam" and x["status"] == "off" for x in sensors):
        cam["off"] = True
        cam.pop("fullTime", None); cam.pop("daysLeft", None)
    # which limit comes first
    limits = []
    if out.get("battery", {}).get("reserveTime"):
        limits.append(("Battery reserve", out["battery"]["reserveTime"]))
    if cam and cam.get("fullTime"):
        limits.append(("Camera full", cam["fullTime"]))
    if echo and echo.get("fullTime"):
        limits.append(("Echosounder full", echo["fullTime"]))
    if limits:
        out["first"] = min(limits, key=lambda x: x[1])
    out["textLines"] = text_lines(out)
    return out


def _d(t):
    return dt.datetime.fromtimestamp(t, dt.timezone.utc).strftime("%Y-%m-%d")


def text_lines(s):
    L = []
    b = s.get("battery")
    if b:
        L.append(f"battery: {b.get('pct', '?')}% remaining ({b['used']} Ah used)"
                 + (f", {b['reservePct']:g}% reserve ~{_d(b['reserveTime'])}" if "reserveTime" in b else ""))
    c = s.get("camera")
    if c and c.get("off"):
        L.append(f"camera: switched off, {c.get('free', '?')} GB free")
    if c and c.get("fullTime"):
        L.append(f"camera: {c.get('free', '?')} GB free, full ~{_d(c['fullTime'])}")
    e = s.get("echo")
    if e:
        L.append(f"echosounder: {e['used']} of {e['totalGB']} GB used" + (f", full ~{_d(e['fullTime'])}" if "fullTime" in e else ""))
    if s.get("dist24"):
        L.append(f"distance: {s['dist24']['km']} km over the last {s['dist24']['hours']:g} h")
    bad = [x for x in s.get("sensors", []) if x["status"] in ("off", "stale", "nodata")]
    L.append("instruments: " + ("all switched on and sending" if not bad else "; ".join(
        f"{x['label']} {x['status']}" for x in bad)))
    return L


# --------------------------------------------------------------------------- HTML for the site
def _cls(days):
    return "hb-red" if days is not None and days < 7 else "hb-amber" if days is not None and days < 21 else ""


def _ago(t, now, source=None):
    """'14 h ago (Dec 24 06:12 UTC, Glider DAC)': the age is worked out when the site is built, so
    the time stamp lets a reader check it on a page that is a few hours old."""
    h = max(0.0, (now - t) / 3600)
    age = f"{h:.0f} h ago" if h < 48 else f"{h / 24:.1f} days ago"
    stamp = dt.datetime.fromtimestamp(t, dt.timezone.utc)
    return f"{age} ({stamp:%b} {stamp.day} {stamp:%H:%M} UTC" + (f", {source})" if source else ")")


def status_line(s, now=None, link="../realtime.qmd#glider-health"):
    """One line for the deployment page, above the curtain."""
    now = now or dt.datetime.now(dt.timezone.utc).timestamp()
    parts = []
    b = s.get("battery")
    if b and "pct" in b:
        parts.append(f"Battery {b['pct']:.0f}%" + (f" (reserve ~{_d(b['reserveTime'])})" if "reserveTime" in b else ""))
    if s.get("camera") and s["camera"].get("fullTime"):
        parts.append(f"camera full ~{_d(s['camera']['fullTime'])}")
    if s.get("echo") and s["echo"].get("fullTime"):
        parts.append(f"echosounder full ~{_d(s['echo']['fullTime'])}")
    bad = [x["label"] for x in s.get("sensors", []) if x["status"] in ("off", "stale", "nodata")]
    if bad:
        parts.append("⚠ check " + ", ".join(bad))
    hull = s.get("hull", {})
    if hull.get("leakLow"):
        parts.append("⚠ leak detect low")
    parts.append(f"last report {_ago(s['last'], now, s.get('lastSource'))}")
    return f"**Glider health:** {' · '.join(parts)} · [all gliders]({link})\n\n"


def health_section(summaries, now=None):
    """The glider health table (HTML) for realtime.qmd: one row per glider, click for its plots."""
    now = now or dt.datetime.now(dt.timezone.utc).timestamp()
    esc = html.escape
    rows, details = [], {}
    for s in sorted(summaries, key=lambda s: (s.get("first") or ("", 9e12))[1]):
        n = s["name"]
        b, c, e, h = s.get("battery"), s.get("camera"), s.get("echo"), s.get("hull", {})
        cells = [f'<td><a href="deployments/{esc(n)}.html">{esc(n)}</a></td>',
                 f'<td data-sort="{s["last"]}">{_ago(s["last"], now, s.get("lastSource"))}</td>']
        d24 = s.get("dist24")
        cells.append(f'<td data-sort="{d24["km"] if d24 else ""}">' + (f'{d24["km"]:.1f} km' + (
            f' <span class="hb-muted">({d24["hours"]:.0f} h)</span>' if abs(d24["hours"] - 24) >= 2 else "") if d24 else "—") + "</td>")
        if b and "pct" in b:
            dres = b.get("daysToReserve")
            cells.append(f'<td data-sort="{b["pct"]}">{b["pct"]:.0f}% <span class="hb-muted">({b["used"]:.0f}/{b["capacity"]:.0f} Ah)</span></td>')
            cells.append(f'<td class="{_cls(dres)}" data-sort="{b.get("reserveTime", "")}">' + (_d(b["reserveTime"]) if "reserveTime" in b else "—") + "</td>")
        else:
            cells += ['<td>—</td>', '<td>—</td>']
        if c and c.get("fullTime"):
            st = "" if c.get("imgRecentH") is None else (" ✓" if c.get("imgRecent", 0) > 0 else ' <span class="hb-red">⚠ no new images</span>')
            cells.append(f'<td class="{_cls(c.get("daysLeft"))}" data-sort="{c["fullTime"]}">{_d(c["fullTime"])}{st}</td>')
        elif c and c.get("off"):
            cells.append(f'<td class="hb-muted">off, {c.get("free", 0):.0f} GB free</td>')
        else:
            cells.append("<td>—</td>")
        if e:
            grow = "" if e.get("growH") is None else (" ✓" if e.get("growGB", 0) > 0 else ' <span class="hb-red">⚠ not recording?</span>')
            cells.append(f'<td data-sort="{e["pct"]}">{e["pct"]:.0f}% used{grow}</td>')
        else:
            cells.append("<td>—</td>")
        bad = [x for x in s.get("sensors", []) if x["status"] in ("off", "stale", "nodata")]
        sens = ("✓ all on" if s.get("sensors") else "—") if not bad else '<span class="hb-red">⚠ ' + ", ".join(
            esc(x["label"]) + (" off" if x["status"] == "off" else " no data") for x in bad) + "</span>"
        cells.append(f"<td>{sens}</td>")
        hull = "—" if not h else ('<span class="hb-red">⚠ leak low</span>' if h.get("leakLow") else "✓")
        cells.append(f"<td>{hull}</td>")
        first = s.get("first")
        cells.append(f'<td data-sort="{first[1] if first else ""}"><b>' + (f"{first[0]}, {_d(first[1])}" if first else "—") + "</b></td>")
        rows.append(f'<tr class="hb-row" data-name="{esc(n)}">' + "".join(cells) + "</tr>")
        details[n] = {k: s.get(k) for k in ("battery", "camera", "echo", "hull", "sensors", "dist24")}
    if not rows:
        return "No glider health data yet (run `python scripts/glider_health.py --all`).\n"
    return HEALTH_HTML.replace("__ROWS__", "\n".join(rows)).replace("__DATA__", json.dumps(details, separators=(",", ":")))


HEALTH_HTML = """```{=html}
<div class="table-responsive">
<table class="table table-sm hb-table" id="hbTable">
<thead><tr><th>Glider</th><th title="Time of the newest data from the glider (glider clock, UTC): the newer of the glider files in the active-gliders folder and the Glider DAC, named in brackets. The age is worked out when the site is built.">Last report</th><th title="Along the surfacing GPS positions">Last 24 h</th>
<th>Battery</th><th title="Charge used reaches the recovery reserve at the last 72 h rate">Reserve reached</th>
<th>Camera full</th><th>Echosounder</th><th>Instruments</th><th>Hull</th><th>Ends first</th></tr></thead>
<tbody>
__ROWS__
</tbody></table></div>
<div id="hbDetail" class="hb-detail" style="display:none"></div>
<style>
  .hb-table td, .hb-table th { white-space:nowrap; font-size:.9em; }
  .hb-row { cursor:pointer; } .hb-row:hover { background:#f3f2ef; } .hb-row.sel { background:#eaf2fc; }
  .hb-muted { color:#7a7873; } .hb-red { color:#c0262d; font-weight:600; } .hb-amber { color:#b4501a; font-weight:600; }
  .hb-detail { border:1px solid #e2e0db; border-radius:6px; padding:10px 12px; margin:6px 0 14px; }
  .hb-plots { display:grid; grid-template-columns:repeat(auto-fit, minmax(260px, 1fr)); gap:10px; }
  .hb-plots > div { height:180px; }
</style>
<script>window.Plotly || document.write('<script src="viewer/plotly-basic.min.js"><\\/script>');</script>
<script>
(function () {
  const D = __DATA__, box = document.getElementById('hbDetail');
  const iso = a => a.map(t => new Date(t * 1000).toISOString());
  const fmt = t => t == null ? '' : new Date(t * 1000).toISOString().slice(0, 16).replace('T', ' ') + ' UTC';
  const lay = (title, extra) => Object.assign({ margin: { l: 44, r: 8, t: 24, b: 28 }, title: { text: title, font: { size: 12 } },
    paper_bgcolor: 'rgba(0,0,0,0)', plot_bgcolor: 'rgba(0,0,0,0)', showlegend: false, xaxis: { type: 'date', nticks: 5 },
    yaxis: { nticks: 5 } }, extra || {});
  const cfg = { displayModeBar: false, responsive: true };
  function show(row) {
    document.querySelectorAll('.hb-row').forEach(r => r.classList.toggle('sel', r === row));
    const n = row.dataset.name, d = D[n], plots = [];
    let html = `<b>${n}</b>`;
    if (d.sensors && d.sensors.length) html += '<br>Instruments: ' + d.sensors.map(s =>
      `${s.label} ` + ({ ok: '✓', stale: `<span class="hb-red">⚠ no data for ${s.ageH} h</span>`,
        off: `<span class="hb-red">⚠ switched off since ${fmt(s.since)}</span>`, nodata: '<span class="hb-red">⚠ on, but no data received</span>',
        on: `on (${s.note})` })[s.status]).join(' · ');
    if (d.battery && d.battery.voltage != null) html += `<br>Battery ${d.battery.voltage} V` + (d.battery.ahPerDay != null ? `, using ${d.battery.ahPerDay} Ah/day (last 72 h)` : '') +
      (d.battery.lostAh ? `; the glider's counter lost ${d.battery.lostAh} Ah at resets, included in the reserve date but not in the %` : '');
    if (d.hull && d.hull.vacuum != null) html += `<br>Hull vacuum ${d.hull.vacuum} inHg (${d.hull.vacuumChange >= 0 ? '+' : ''}${d.hull.vacuumChange} in 72 h)` +
      (d.hull.leakMin != null ? `, lowest leak-detect ${d.hull.leakMin} V (warning below 2.0 V)` : '');
    if (d.camera && d.camera.imgPerDay != null) html += `<br>Camera about ${d.camera.imgPerDay.toLocaleString()} images/day, ${d.camera.usePerDay} GB/day`;
    if (d.echo && d.echo.usePerDay != null) html += `<br>Echosounder ${d.echo.used} of ${d.echo.totalGB} GB, ${d.echo.usePerDay} GB/day`;
    html += '<div class="hb-plots">' + ['hbBat', 'hbImg', 'hbFree', 'hbEcho'].map(id => `<div id="${id}"></div>`).join('') + '</div>';
    box.innerHTML = html; box.style.display = '';
    const B = d.battery, C = d.camera, E = d.echo;
    if (B && B.capacity) Plotly.newPlot('hbBat', [{ type: 'scatter', mode: 'lines+markers', x: iso(B.t), y: B.ah.map(a => 100 * (1 - a / B.capacity)),
      line: { color: '#1d7a3a' }, marker: { size: 3 }, hovertemplate: '%{x|%b %d %H:%M}<br>%{y:.1f}%<extra></extra>' }],
      lay('Battery remaining (%)', { yaxis: { range: [0, 100] }, shapes: [{ type: 'line', xref: 'paper', x0: 0, x1: 1, y0: B.reservePct, y1: B.reservePct, line: { color: '#c0262d', dash: 'dash', width: 1 } }] }), cfg);
    else document.getElementById('hbBat').remove();
    if (C && C.img.length) Plotly.newPlot('hbImg', [{ type: 'scatter', mode: 'lines', x: iso(C.imgT), y: C.img, line: { color: '#6b4fa0' } }], lay('Camera images on disk'), cfg);
    else document.getElementById('hbImg').remove();
    if (C && C.freeGB.length) Plotly.newPlot('hbFree', [{ type: 'scatter', mode: 'lines', x: iso(C.freeT), y: C.freeGB, line: { color: '#2b5c8a' } }], lay('Camera free space (GB)'), cfg);
    else document.getElementById('hbFree').remove();
    if (E) Plotly.newPlot('hbEcho', [{ type: 'scatter', mode: 'lines+markers', x: iso(E.t), y: E.usedGB, line: { color: '#2b5c8a' }, marker: { size: 3 } }],
      lay(`Echosounder memory used (GB of ${E.totalGB})`, { yaxis: { rangemode: 'tozero' } }), cfg);
    else document.getElementById('hbEcho').remove();
  }
  document.querySelectorAll('.hb-row').forEach(r => r.addEventListener('click', e => { if (e.target.tagName !== 'A') show(r); }));
})();
</script>
```
"""


# --------------------------------------------------------------------------- command line
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("folder", nargs="?", help="deployment folder (searched recursively)")
    ap.add_argument("deployment", nargs="?", help="deployment name as on the site, e.g. chovy-20261203")
    ap.add_argument("--all", action="store_true", help="every deployment folder in the active-gliders folder (gliders.local.json)")
    ap.add_argument("--root", help="active-gliders folder (default: \"active_folder\" in gliders.local.json)")
    ap.add_argument("--cache-dir", help="folder for .cac/.ccc cache files (default: <repo>/cache)")
    ap.add_argument("--out-dir", default=str(HEALTH_DIR), help="default: <repo>/health")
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

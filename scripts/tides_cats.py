#!/usr/bin/env python3
"""
tides_cats.py - Predicted tides along each active Antarctic glider's track, next to the
depth-averaged current the glider measured on every dive.

    python scripts/tides_cats.py --all            # every deployment in health/ south of 60 S
    python scripts/tides_cats.py amlr08-20261119  # one deployment

Writes tides/<deployment>_tides.nc, read by build_site.py (Tides and currents on the real-time page).
Run it after glider_health.py, which supplies the GPS fixes and measured currents
(update_gliders.py does this).

Tide model: CATS2008_v2023, Circum-Antarctic Tidal Simulation (Howard et al. 2024,
doi:10.15784/601772; CC BY 4.0), 2 km grid, barotropic: its currents are averages over the full water
depth. Download CATS2008_v2023.nc (1.8 GB) once from https://www.usap-dc.org/view/dataset/601772 (the
site checks that you are a person, so a script cannot fetch it) into

    tide_model/CATS2008_v2023.nc        in the repository folder (never committed: .gitignore)

The first run cuts out the area around the gliders (tide_model/region/), and later runs read only
that. The large file is needed again only if a glider leaves the area.

What is computed (pyTMD: Sutterley et al., doi:10.21105/joss.08566; minor constituents inferred):
  hourly    tide height and tidal current at the glider's position (straight line between GPS fixes),
            and at its last position for FORECAST_DAYS days ahead
  per dive  tidal current averaged over the dive, from the last GPS fix before it to the first fix
            after it, every STEP_S seconds along the line between them - the same average the
            glider's own current is, so the two can be subtracted

Requirements: pip install pyTMD pygeomag numpy netCDF4
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
from pathlib import Path

import numpy as np
import netCDF4

import fetch_currents

ROOT = Path(__file__).resolve().parent.parent
HEALTH_DIR, OUT_DIR = ROOT / "health", ROOT / "tides"
MODEL_FILE = ROOT / "tide_model" / "CATS2008_v2023.nc"
REGION_DIR = ROOT / "tide_model" / "region"
REGION_FILE = REGION_DIR / "CATS2008_v2023" / "CATS2008_v2023.nc"     # layout pyTMD expects
MODEL = "CATS2008-v2023"
MODEL_URL = "https://www.usap-dc.org/view/dataset/601772"
SOURCE = "CATS2008_v2023 (Howard et al. 2024, doi:10.15784/601772), predicted with pyTMD"
MAX_LAT = -60.0            # only gliders whose whole track is south of this
MARGIN_KM = 60.0           # cut-out area: this far beyond the gliders' tracks
NEED_KM = 10.0             # cut out again when a track comes this close to its edge
STEP_S = 600
FORECAST_DAYS = 7
MISSING_NOTE = (f"  note: no tide model, so no tides. Download CATS2008_v2023.nc (1.8 GB) from\n"
                f"  {MODEL_URL}\n  and put it at {MODEL_FILE}")


# --------------------------------------------------------------------------- tide model
def _xy(path, lat, lon):
    """Positions in the model's grid coordinates (km), from its own projection."""
    import pyproj
    with netCDF4.Dataset(path) as ds:
        crs = pyproj.CRS.from_user_input(ds["mapping"].spatial_proj4)
    return pyproj.Transformer.from_crs(4326, crs, always_xy=True).transform(np.asarray(lon), np.asarray(lat))


def _covers(path, lat, lon, margin):
    if not Path(path).exists():
        return False
    x, y = _xy(path, lat, lon)
    with netCDF4.Dataset(path) as ds:
        gx, gy = np.asarray(ds["x"][:], float), np.asarray(ds["y"][:], float)
    return bool(np.min(x) - margin >= gx.min() and np.max(x) + margin <= gx.max()
                and np.min(y) - margin >= gy.min() and np.max(y) + margin <= gy.max())


def cut_region(lat, lon, src=MODEL_FILE, dst=REGION_FILE):
    """Copy the part of the model around the positions (all variables, unscaled) to a small file, so
    that the 1.8 GB file is never held in memory."""
    x, y = _xy(src, lat, lon)
    dst = Path(dst); dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(".part")
    with netCDF4.Dataset(src) as a, netCDF4.Dataset(tmp, "w") as b:
        a.set_auto_maskandscale(False)
        cut = {}
        for name, val in (("x", x), ("y", y)):
            g = np.asarray(a[name][:], float)
            k = np.where((g >= np.min(val) - MARGIN_KM) & (g <= np.max(val) + MARGIN_KM))[0]
            if k.size < 2:
                raise ValueError("positions are outside the tide model's grid")
            cut[a[name].dimensions[0]] = slice(int(k[0]), int(k[-1]) + 1)
        b.setncatts({k: a.getncattr(k) for k in a.ncattrs()})
        for n, d in a.dimensions.items():
            b.createDimension(n, cut[n].stop - cut[n].start if n in cut else len(d))
        for n, v in a.variables.items():
            at = {k: v.getncattr(k) for k in v.ncattrs()}
            fill = at.pop("_FillValue", None)
            num = v.dtype is not str and v.dtype.kind in "iuf"
            w = b.createVariable(n, v.datatype, v.dimensions, fill_value=fill, **({"zlib": True} if num and v.ndim else {}))
            w.set_auto_maskandscale(False)
            w.setncatts(at)
            w[...] = v[tuple(cut.get(d, slice(None)) for d in v.dimensions)] if v.ndim else v[...]
    tmp.replace(dst)
    print(f"  cut the gliders' area out of the tide model: {dst.stat().st_size / 1e6:.0f} MB")


def predict(lat, lon, t, directory=REGION_DIR):
    """Tide height (m) and current (cm/s east, north) at positions and times (epoch s). NaN on land."""
    import pyTMD.compute
    lat, lon, t = (np.asarray(a, float) for a in (lat, lon, t))
    kw = dict(directory=directory, model=MODEL, epoch=(1970, 1, 1, 0, 0, 0), type="drift", standard="UTC",
              method="linear", extrapolate=True, cutoff=5.0)
    h = pyTMD.compute.tide_elevations(lon, lat, t, **kw)
    c = pyTMD.compute.tide_currents(lon, lat, t, **kw)
    arr = lambda a: np.ma.filled(np.ma.asarray(getattr(a, "values", a), float), np.nan).ravel()
    get = lambda k: arr(c[k].to_dataarray() if hasattr(c[k], "to_dataarray") else c[k])
    return arr(h), get("u"), get("v")


# --------------------------------------------------------------------------- one deployment
def track(seg):
    """Position against time through the GPS fixes: (t, lat, lon)."""
    t = np.r_[seg["t0"], seg["t1"]]
    la, lo = np.r_[seg["lat0"], seg["lat1"]], np.r_[seg["lon0"], seg["lon1"]]
    t, k = np.unique(t, return_index=True)
    return t, la[k], lo[k]


def build(name, seg, out_dir=OUT_DIR, directory=REGION_DIR):
    t, la, lo = track(seg)
    th = np.arange(np.ceil(t[0] / 3600), np.floor(t[-1] / 3600) + FORECAST_DAYS * 24 + 1) * 3600.0
    hla, hlo = np.interp(th, t, la), np.interp(th, t, lo)
    # every STEP_S along each dive, all dives in one prediction
    n = np.maximum(np.round((seg["t1"] - seg["t0"]) / STEP_S).astype(int), 1) + 1
    f = np.concatenate([np.linspace(0, 1, k) for k in n])
    who = np.repeat(np.arange(n.size), n)
    along = lambda a, b: seg[a][who] + f * (seg[b][who] - seg[a][who])
    tq = np.r_[th, along("t0", "t1")]
    h, u, v = predict(np.r_[hla, along("lat0", "lat1")], np.r_[hlo, along("lon0", "lon1")], tq, directory)
    w = np.ones(who.size); edge = np.r_[0, np.cumsum(n)]                  # trapezoid: half weight at the ends
    w[edge[:-1]] = w[edge[1:] - 1] = 0.5
    mean = lambda a: np.bincount(who, w * a[th.size:]) / np.bincount(who, w)
    su, sv = mean(u), mean(v)

    Path(out_dir).mkdir(parents=True, exist_ok=True)
    path = Path(out_dir) / f"{name}_tides.nc"
    with netCDF4.Dataset(path, "w") as ds:
        ds.setncatts({"deployment_name": name, "tide_model": SOURCE,
                      "last_fix_time": float(t[-1]), "history": f"{dt.datetime.now(dt.timezone.utc):%Y-%m-%dT%H:%MZ} tides_cats.py",
                      "comment": "Positions between GPS fixes are on a straight line; after the last fix the tide is "
                                 "for the last position. Measured currents are relative to true north."})
        ds.createDimension("time", th.size); ds.createDimension("dive", su.size)
        tu = "seconds since 1970-01-01T00:00:00Z"
        for nm, dim, val, unit, ln in (
                ("time", "time", th, tu, "Time"), ("latitude", "time", hla, "degrees_north", "Latitude"),
                ("longitude", "time", hlo, "degrees_east", "Longitude"),
                ("tide_height", "time", h[:th.size], "m", "Tide height"),
                ("tide_u", "time", u[:th.size], "cm s-1", "Tidal current, eastward (depth mean)"),
                ("tide_v", "time", v[:th.size], "cm s-1", "Tidal current, northward (depth mean)"),
                ("dive_start", "dive", seg["t0"], tu, "Last GPS fix before the dive"),
                ("dive_end", "dive", seg["t1"], tu, "First GPS fix after the dive"),
                ("dive_u", "dive", seg["u"], "cm s-1", "Measured depth-averaged current, eastward"),
                ("dive_v", "dive", seg["v"], "cm s-1", "Measured depth-averaged current, northward"),
                ("dive_tide_u", "dive", su, "cm s-1", "Tidal current averaged over the dive, eastward"),
                ("dive_tide_v", "dive", sv, "cm s-1", "Tidal current averaged over the dive, northward")):
            x = ds.createVariable(nm, "f8" if "time" in nm or unit == tu else "f4", (dim,), zlib=True)
            x[:] = val; x.units, x.long_name = unit, ln
    return path


# --------------------------------------------------------------------------- moon
def moon_phases(t0, t1):
    """New and full moons between two times: [(epoch s, "new"|"full")]. Meeus, Astronomical
    Algorithms ch. 49, main terms (good to a few minutes)."""
    out = []
    k0 = int((t0 / 86400 / 365.25 + 1970 - 2000) * 12.3685) - 2
    for j in range(2 * k0, 2 * k0 + int((t1 - t0) / 86400 / 14) + 10):
        k, full = j / 2, j % 2 == 1
        T = k / 1236.85
        jde = 2451550.09766 + 29.530588861 * k + 0.00015437 * T * T
        E = 1 - 0.002516 * T
        M, Mp, F, O = (np.radians(x) for x in (2.5534 + 29.10535670 * k, 201.5643 + 385.81693528 * k,
                                              160.7108 + 390.67050284 * k, 124.7746 - 1.56375588 * k))
        s = np.sin
        c = ((-0.40614 if full else -0.40720) * s(Mp) + (0.17302 if full else 0.17241) * E * s(M)
             + (0.01614 if full else 0.01608) * s(2 * Mp) + (0.01043 if full else 0.01039) * s(2 * F)
             + (0.00734 if full else 0.00739) * E * s(Mp - M) - (0.00515 if full else 0.00514) * E * s(Mp + M)
             + (0.00209 if full else 0.00208) * E * E * s(2 * M) - 0.00111 * s(Mp - 2 * F) - 0.00057 * s(Mp + 2 * F)
             + 0.00056 * E * s(2 * Mp + M) - 0.00042 * s(3 * Mp) + 0.00042 * E * s(M + 2 * F)
             + 0.00038 * E * s(M - 2 * F) - 0.00024 * E * s(2 * Mp - M) - 0.00017 * s(O))
        t = (jde + c - 2440587.5) * 86400 - 69.2                             # TT -> UTC
        if t0 <= t <= t1:
            out.append((float(t), "full" if full else "new"))
    return out


# --------------------------------------------------------------------------- web page
def summary(path):
    """What the page needs from one tides file, with how much of the measured current is tide."""
    with netCDF4.Dataset(path) as ds:
        g = lambda n: np.ma.filled(ds[n][:].astype(float), np.nan)
        d = {n: g(n) for n in ds.variables}
        last = float(ds.last_fix_time)
        name = ds.deployment_name
    r = lambda a, k=1: [None if not np.isfinite(x) else round(float(x), k) for x in a]
    m, p = d["dive_u"] + 1j * d["dive_v"], d["dive_tide_u"] + 1j * d["dive_tide_v"]
    ok = np.isfinite(m) & np.isfinite(p) & (np.abs(m) > 0)              # exactly 0,0: no current computed
    out = {"name": name, "last": int(last), "t": [int(x) for x in d["time"]], "h": r(d["tide_height"], 2),
           "u": r(d["tide_u"]), "v": r(d["tide_v"]), "s0": [int(x) for x in d["dive_start"][ok]],
           "s1": [int(x) for x in d["dive_end"][ok]], "mu": r(m[ok].real), "mv": r(m[ok].imag),
           "pu": r(p[ok].real), "pv": r(p[ok].imag),
           "moon": [[int(a), b] for a, b in moon_phases(d["time"][0], d["time"][-1])], "n": int(ok.sum())}
    if ok.sum() >= 20:
        a, b = m[ok], p[ok]
        var = np.mean(np.abs(a - a.mean()) ** 2)
        q = a - b
        out.update(measured=round(float(np.mean(np.abs(a))), 1), tide=round(float(np.mean(np.abs(b))), 1),
                   explained=round(float(100 * (1 - np.mean(np.abs(q - q.mean()) ** 2) / var))))
    return out


def section(paths):
    """Tides and currents (HTML) for realtime.qmd, or "" when there are no tides files."""
    data = [summary(p) for p in paths]
    if not data:
        return ""
    return HTML.replace("__OPTIONS__", "".join(f"<option>{d['name']}</option>" for d in data)).replace(
        "__DATA__", json.dumps({d["name"]: d for d in data}, separators=(",", ":")))


HTML = """```{=html}
<div class="td-bar"><label for="tdSel">Glider</label> <select id="tdSel">__OPTIONS__</select>
<span id="tdSum"></span></div>
<div id="tdPlot" style="height:760px"></div>
<style>
  .td-bar { margin:4px 0 6px; font-size:.95em; } .td-bar select { margin:0 12px 0 4px; }
  .td-box > summary { cursor:pointer; font-weight:600; color:#1f5f9e; padding:6px 0; }
  .td-box > summary:hover { text-decoration:underline; }
  .td-box[open] > summary { margin-bottom:6px; }
  .td-box .td-hide, .td-box[open] .td-show { display:none; } .td-box[open] .td-hide { display:inline; }
</style>
<script>window.Plotly || document.write('<script src="viewer/plotly-basic.min.js"><\\/script>');</script>
<script>
(function () {
  const D = __DATA__, sel = document.getElementById('tdSel');
  const iso = a => a.map(t => new Date(t * 1000).toISOString());
  const spd = (u, v) => u.map((x, i) => x == null || v[i] == null ? null : Math.hypot(x, v[i]));
  const C = { tide: '#9db9d6', dive: '#1f5f9e', meas: '#6b4fa0', rest: '#d9822b' };
  function show(n) {
    const d = D[n], x = iso(d.t), mid = iso(d.s0.map((a, i) => (a + d.s1[i]) / 2));
    const ru = d.mu.map((a, i) => a - d.pu[i]), rv = d.mv.map((a, i) => a - d.pv[i]);
    document.getElementById('tdSum').textContent = d.explained == null ? `${d.n} dives so far` :
      `${d.n} dives: measured current averages ${d.measured} cm/s, tide ${d.tide} cm/s. ` +
      (d.explained > 0 ? `The predicted tide accounts for ${d.explained}% of the dive-to-dive variation.`
        : 'Subtracting the predicted tide does not reduce the dive-to-dive variation.');
    const tr = [{ x, y: d.h, yaxis: 'y', mode: 'lines', line: { color: C.dive, width: 1.2 }, showlegend: false,
      hovertemplate: '%{y:.2f} m<extra>Tide height</extra>' }];
    [['y2', spd(d.u, d.v), spd(d.pu, d.pv), spd(d.mu, d.mv), spd(ru, rv)], ['y3', d.u, d.pu, d.mu, ru], ['y4', d.v, d.pv, d.mv, rv]]
      .forEach(([ax, h, p, m, r], i) => {
        const T = (name, X, y, o) => tr.push(Object.assign({ x: X, y, yaxis: ax, name, legendgroup: name, showlegend: i === 0,
          hovertemplate: `%{y:.1f} cm/s<extra>${name}</extra>` }, o));
        T('Tide, hourly', x, h, { mode: 'lines', line: { color: C.tide, width: 1 } });
        T('Measured by glider, per dive', mid, m, { mode: 'lines+markers', line: { color: C.meas, width: 1 }, marker: { size: 5 } });
        T('Tide, averaged over the same dive', mid, p, { mode: 'lines+markers', line: { color: C.dive, width: 1.2 }, marker: { size: 4, symbol: 'square' } });
        T('Measured minus tide', mid, r, { mode: 'lines+markers', line: { color: C.rest, width: 1 }, marker: { size: 4 }, visible: 'legendonly' });
      });
    const moon = d.moon.map(m => ({ x: iso([m[0]])[0], y: 1, xref: 'x', yref: 'paper', yanchor: 'bottom', showarrow: false,
      text: (m[1] === 'full' ? '○' : '●') + ' ' + m[1] + ' moon', font: { size: 11 } }));
    const line = (t, o) => ({ type: 'line', xref: 'x', yref: 'paper', x0: t, x1: t, y0: 0, y1: 1, line: o });
    const last = iso([d.last])[0], from = iso([Math.max(d.t[0], d.last - 14 * 86400), d.t[d.t.length - 1]]);
    const ax = (t, dom) => ({ title: { text: t, font: { size: 12 } }, domain: dom, zeroline: true, zerolinecolor: '#c9c6bf', nticks: 5 });
    Plotly.newPlot('tdPlot', tr, { margin: { l: 58, r: 12, t: 26, b: 34 }, paper_bgcolor: 'rgba(0,0,0,0)', plot_bgcolor: 'rgba(0,0,0,0)',
      hovermode: 'x', legend: { orientation: 'h', y: -0.05, yanchor: 'top' },
      xaxis: { type: 'date', range: from, anchor: 'y4' },
      yaxis: ax('Tide height (m)', [.80, 1]), yaxis2: Object.assign(ax('Speed (cm/s)', [.53, .76]), { rangemode: 'tozero' }),
      yaxis3: ax('East (cm/s)', [.265, .495]), yaxis4: ax('North (cm/s)', [0, .23]),
      annotations: moon.concat([{ x: last, y: 0, yref: 'paper', yanchor: 'bottom', xanchor: 'left', showarrow: false, text: ' forecast →', font: { size: 11, color: '#7a7873' } }]),
      shapes: d.moon.map(m => line(iso([m[0]])[0], { color: '#b9b5ab', width: 1, dash: 'dot' })).concat([line(last, { color: '#7a7873', width: 1 })]) },
      { responsive: true, displaylogo: false });
  }
  sel.addEventListener('change', () => show(sel.value));
  // The section starts collapsed (<details id="tidesBox">). A Plotly plot drawn while hidden gets
  // the wrong size, so draw it when the section is first opened; a link to #tides-and-currents
  // opens it.
  const box = document.getElementById('tidesBox');
  if (!box) { show(sel.value); return; }
  let drawn = false;
  box.addEventListener('toggle', () => { if (box.open && !drawn) { drawn = true; show(sel.value); } });
  const openFromHash = () => { if (location.hash === '#tides-and-currents') box.open = true; };
  window.addEventListener('hashchange', openFromHash); openFromHash();
})();
</script>
```
"""


# --------------------------------------------------------------------------- command line
def main(argv=None):
    ap = argparse.ArgumentParser(description="Predicted tides along active Antarctic gliders' tracks (CATS2008_v2023).")
    ap.add_argument("deployment", nargs="*", help="deployment name(s)")
    ap.add_argument("--all", action="store_true", help="every deployment in health/")
    ap.add_argument("--root", help="ignored (accepted so that update_gliders.py can pass it to every step)")
    a = ap.parse_args(argv)
    names = a.deployment or ([p.name.replace("_health.nc", "") for p in sorted(HEALTH_DIR.glob("*_health.nc"))] if a.all else [])
    if not names:
        ap.error("give a deployment name or --all")
    if not MODEL_FILE.exists() and not REGION_FILE.exists():
        print(MISSING_NOTE)
        return 0
    try:
        import pyTMD.compute  # noqa: F401
    except ImportError:
        sys.exit("pyTMD is required:  pip install pyTMD")
    segs = {}
    for n in names:
        s = fetch_currents.sbd_segments(HEALTH_DIR / f"{n}_health.nc")
        if not isinstance(s, dict):
            print(f"{n}: skipped ({s or 'no currents in its health file'})")
        elif np.r_[s["lat0"], s["lat1"]].max() > MAX_LAT:
            print(f"{n}: skipped (not an Antarctic glider)")
        else:
            segs[n] = s
    if not segs:
        return 0
    la = np.concatenate([np.r_[s["lat0"], s["lat1"]] for s in segs.values()])
    lo = np.concatenate([np.r_[s["lon0"], s["lon1"]] for s in segs.values()])
    if not _covers(REGION_FILE, la, lo, NEED_KM):
        if not MODEL_FILE.exists():
            print("  a glider has left the area cut out of the tide model.\n" + MISSING_NOTE)
            return 1
        cut_region(la, lo)
    failed = 0
    for n, s in segs.items():
        try:
            d = summary(build(n, s))
        except Exception as e:                                              # one glider must not stop the others
            print(f"{n}: FAILED ({type(e).__name__}: {e})"); failed += 1
            continue
        print(f"{n}: {d['n']} dives" + (f", measured {d['measured']} cm/s, tide {d['tide']} cm/s on average; tide accounts for "
                                       f"{d['explained']}% of the variation" if "explained" in d else ""))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())

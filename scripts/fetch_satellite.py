#!/usr/bin/env python3
"""Satellite SST and chlorophyll around each real-time glider, for the Real-time map.

Called by fetch_currents.py for every active glider (each source in its own process, like the
current models). For the last SAT_DAYS days it writes:

* one PNG per day and variable (``sat/<glider>_<var>_<date>.png``), drawn on a Web Mercator row
  spacing so it lines up with the Leaflet map, and
* the satellite value at the glider's position each day next to the glider's own near-surface
  value, for the glider pop-up.

SST: MUR SST v4.1 (NASA JPL, 0.01 deg, daily, gap-free foundation temperature) from the
CoastWatch West Coast ERDDAP, with its per-pixel analysis error.

Chlorophyll: Copernicus-GlobColour multi-sensor 4 km daily, near real time. The gap-free (L4)
field is drawn on the map; the observed-only (L3) field on the same grid says which pixels a
satellite actually saw that day. On the map observed pixels are opaque and interpolated ones
faint; at the glider the value is taken from observed pixels where there are any.

Sea ice (Antarctic gliders only): NOAA/NSIDC near-real-time Climate Data Record of passive
microwave sea ice concentration, version 4 (G10016 v4; AMSR2, 25 km polar stereographic grid,
daily, about one day behind). Passive microwave sees through cloud, so every day is complete. The
daily hemisphere files are read from NSIDC's public HTTPS archive and resampled (nearest pixel) to
the glider's latitude/longitude box; open water (0 %) is left transparent.

Glider values: temperature is the mean of the 0-5 m bin over the day's profiles (0-10 m on days
with no data above 5 m, as in decimated real-time files); chlorophyll is
the mean of the 0-10 m bins over the day's night profiles (sun below the horizon), because
daytime fluorescence is lowered by non-photochemical quenching.
"""
import datetime as dt
import time
import warnings
import urllib.error
import urllib.request
from pathlib import Path

import netCDF4
import numpy as np

SAT_DAYS = 7
MATCH_KM = 5.0              # satellite pixels within this distance of the glider's position
NIGHT_SUN_ELEV = 0.0        # degrees; profiles with the sun below this count as night
T_DEPTH, CHL_DEPTH = 5.0, 10.0
T_DEPTH_FALLBACK = 10.0     # real-time files often have no samples above ~6 m (decimated data)

MUR_ERDDAP = "https://coastwatch.pfeg.noaa.gov/erddap/griddap/jplMURSST41"
MUR_NAME = "MUR SST v4.1 (NASA JPL, 0.01°, daily, gap-free), via NOAA CoastWatch ERDDAP"
MUR_URL = "https://podaac.jpl.nasa.gov/dataset/MUR-JPL-L4-GLOB-v4.1"
MUR_STRIDE = 2              # every 2nd 0.01 deg pixel (~2 km)
# NOAA Coral Reef Watch CoralTemp v3.1: night-only SST and SST anomaly, 0.05 deg, daily, gap-free.
# Same CoastWatch server as MUR; the latitude axis runs north to south.
CRW_ERDDAP = "https://coastwatch.pfeg.noaa.gov/erddap/griddap/NOAA_DHW"
CRW_NAME = ("NOAA Coral Reef Watch CoralTemp v3.1 night-only SST (0.05°, daily, gap-free), "
            "via NOAA CoastWatch ERDDAP (MUR was not available)")
CRW_ANOM_NAME = ("NOAA Coral Reef Watch CoralTemp v3.1 night-only SST anomaly (0.05°, daily; "
                 "relative to the 1985-2012 climatology), via NOAA CoastWatch ERDDAP")
CRW_URL = "https://coralreefwatch.noaa.gov/satellite/coraltemp.php"
OSTIA = "METOFFICE-GLO-SST-L4-NRT-OBS-SST-V2"       # Copernicus Marine; fallback when ERDDAP refuses
OSTIA_NAME = "OSTIA SST (UK Met Office, 0.05°, daily, gap-free), via Copernicus Marine (MUR was not available)"
OSTIA_DOI = "https://doi.org/10.48670/moi-00165"
CHL_L4 = "cmems_obs-oc_glo_bgc-plankton_nrt_l4-gapfree-multi-4km_P1D"
CHL_L3 = "cmems_obs-oc_glo_bgc-plankton_nrt_l3-multi-4km_P1D"
CHL_NAME = "Copernicus-GlobColour chlorophyll, multi-sensor 4 km daily (gap-free L4 and observed-only L3)"
CHL_DOI = "https://doi.org/10.48670/moi-00279"
ICE_URL = "https://noaadata.apps.nsidc.org/NOAA/G10016_V4/south/daily/{year}/"
ICE_NAME = ("NOAA/NSIDC near-real-time Climate Data Record of passive microwave sea ice concentration, "
            "version 4 (G10016 v4; AMSR2, 25 km, daily)")
ICE_DOI = "https://doi.org/10.7265/tm2n-1m33"
ICE_LAT = -50.0             # gliders south of this get the sea-ice layer
# NSIDC Sea Ice Polar Stereographic South (EPSG:3412): Hughes 1980 ellipsoid, true scale at 70 S
ICE_A, ICE_E, ICE_TS = 6378273.0, 0.081816153, 70.0
USER_AGENT = "Mozilla/5.0 (X11; Linux x86_64) visualize-glider-data-site (+https://github.com/sciaid/visualize-glider-data-site)"

# cmocean colour maps sampled at 11 stops (Thyng et al. 2016, doi:10.5670/oceanog.2016.66),
# the same stops the curtain viewer uses
CMAPS = {
    "thermal": ["#042333", "#0f326a", "#40349f", "#674396", "#8b538d", "#b15f82", "#d66c6c", "#f3824d", "#fca63c", "#f7d045", "#e8fa5b"],
    # cmocean "ice" reversed, sampled from 0.98 down to 0.25 (its darkest quarter left out), so full
    # ice is the darkest colour and every concentration stays visible on the light basemap
    "ice": ["#e1f7f9", "#c0e6e8", "#9cd4da", "#7dc1d1", "#68aeca", "#559ac2", "#4786bb", "#4072b4", "#3e5da8", "#3e4992", "#383975"],
    # cmocean "balance", sampled from 0.08 to 0.92; the middle (0 anomaly) is near white
    "balance": ["#283784", "#0d5bbe", "#3686ba", "#71a8bd", "#b6c9cf", "#f1eceb", "#dfbbb0", "#cf8970", "#bf573a", "#a31f25", "#700e27"],
    "algae": ["#d7f9d0", "#b2e3a5", "#8ecf7c", "#66bb58", "#3ba83f", "#17923b", "#0d7a3f", "#11633b", "#134d33", "#11372a", "#0b2219"],
}


def _f(v):
    a = v[:]
    return np.ma.filled(a.astype("f8"), np.nan) if np.ma.isMaskedArray(a) else np.asarray(a, "f8")


# --------------------------------------------------------------------------- #
# Glider near-surface values per UTC day
# --------------------------------------------------------------------------- #
def sun_elevation(t, lat, lon):
    """Solar elevation (degrees) for unix times t (low-precision almanac, ~0.5 deg)."""
    d = np.asarray(t, "f8") / 86400.0 + 2440587.5 - 2451545.0
    g = np.radians((357.529 + 0.98560028 * d) % 360)
    q = (280.459 + 0.98564736 * d) % 360
    L = np.radians(q + 1.915 * np.sin(g) + 0.020 * np.sin(2 * g))
    e = np.radians(23.439 - 0.00000036 * d)
    ra = np.arctan2(np.cos(e) * np.sin(L), np.cos(L))
    dec = np.arcsin(np.sin(e) * np.sin(L))
    gmst = (18.697374558 + 24.06570982441908 * d) % 24
    ha = np.radians(gmst * 15 + np.asarray(lon, "f8")) - ra
    la = np.radians(np.asarray(lat, "f8"))
    return np.degrees(np.arcsin(np.sin(la) * np.sin(dec) + np.cos(la) * np.cos(dec) * np.cos(ha)))


def glider_daily(t, la, lo, z, T, C, keep=None, sun=None):
    """Per UTC day: the glider's median position and its 0-5 m temperature (all profiles; 0-10 m
    on days with no data above 5 m) and 0-10 m chlorophyll (night profiles).
    t, la, lo: per profile; z: bin centres; T, C: [depth, profile] arrays or None."""
    t, la, lo, z = (np.asarray(a, "f8") for a in (t, la, lo, z))
    ok = np.isfinite(t) & np.isfinite(la) & np.isfinite(lo)
    keep = ok if keep is None else keep & ok
    if not keep.any():
        return {}
    sun = sun_elevation(t, la, lo) if sun is None else np.asarray(sun, "f8")
    night = sun < NIGHT_SUN_ELEV

    def col_mean(a, zmax, use):
        if a is None:
            return None
        a = np.asarray(a, "f8")[z < zmax]                       # depth x profile
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)       # profiles with no shallow data
            prof = np.nanmean(a, axis=0) if a.size else np.full(t.size, np.nan)
        return np.where(use, prof, np.nan)

    T5, T10 = col_mean(T, T_DEPTH, keep), col_mean(T, T_DEPTH_FALLBACK, keep)
    Cn = col_mean(C, CHL_DEPTH, keep & night)
    days = np.array([dt.datetime.fromtimestamp(x, dt.timezone.utc).date().isoformat() if k else ""
                     for x, k in zip(np.nan_to_num(t), keep)])
    out = {}
    for d in sorted(set(days) - {""}):
        m = days == d
        rec = {"lat": round(float(np.median(la[m])), 4), "lon": round(float(np.median(lo[m])), 4),
               "nProfiles": int(m.sum()), "nNight": int((m & night).sum())}
        if T5 is not None and np.isfinite(T5[m]).any():
            rec["T"], rec["Tdepth"] = round(float(np.nanmean(T5[m])), 2), T_DEPTH
        elif T10 is not None and np.isfinite(T10[m]).any():           # no data above 5 m that day
            rec["T"], rec["Tdepth"] = round(float(np.nanmean(T10[m])), 2), T_DEPTH_FALLBACK
        mn = m & night
        if Cn is not None and np.isfinite(Cn[mn]).any():
            rec["chl"] = round(float(np.nanmean(Cn[mn])), 3)
        if mn.any():                                               # chlorophyll is matched at night positions
            rec["latNight"], rec["lonNight"] = round(float(np.median(la[mn])), 4), round(float(np.median(lo[mn])), 4)
        out[d] = rec
    return out


def glider_surface(ds, now):
    """glider_daily for the last SAT_DAYS of a real-time grid file."""
    t = _f(ds["time"])
    get = lambda n: _f(ds[n]) if n in ds.variables else None
    keep = np.isfinite(t) & (t >= now - (SAT_DAYS + 1) * 86400)
    return glider_daily(t, _f(ds["latitude"]), _f(ds["longitude"]), _f(ds["depth"]),
                        get("temperature"), get("chlorophyll"), keep)


# --------------------------------------------------------------------------- #
# Images
# --------------------------------------------------------------------------- #
def _hex(c):
    return [int(c[i:i + 2], 16) for i in (1, 3, 5)]


def _merc(lat):
    return np.log(np.tan(np.pi / 4 + np.radians(lat) / 2))


def write_png(path, lat, lon, values, lo, hi, cmap, log=False, alpha=None):
    """values[lat, lon] -> RGBA PNG, north up, rows resampled to even Web Mercator spacing so a
    Leaflet imageOverlay with the lat/lon bounds lines up. alpha: per-pixel opacity 0..1."""
    from PIL import Image
    v = np.log10(np.clip(values, 1e-3, None)) if log else values
    l0, l1 = (np.log10(lo), np.log10(hi)) if log else (lo, hi)
    x = np.clip((v - l0) / (l1 - l0), 0, 1) * (len(CMAPS[cmap]) - 1)
    stops = np.array([_hex(c) for c in CMAPS[cmap]], "f8")
    i0 = np.clip(np.floor(np.nan_to_num(x)).astype(int), 0, len(stops) - 2)
    fr = (np.nan_to_num(x) - i0)[..., None]
    rgb = stops[i0] * (1 - fr) + stops[i0 + 1] * fr
    a = np.where(np.isfinite(v), 1.0 if alpha is None else alpha, 0.0)
    rgba = np.dstack([rgb, a[..., None] * 255]).astype("u1")
    order = np.argsort(lat)[::-1]                                   # north first
    lat, rgba = lat[order], rgba[order]
    my = np.linspace(_merc(lat[0]), _merc(lat[-1]), lat.size)       # even Mercator rows
    rows = np.abs(_merc(lat)[None, :] - my[:, None]).argmin(axis=1)
    Image.fromarray(rgba[rows], "RGBA").save(path, optimize=True)


def color_range(stack, log=False, pad=0.0):
    v = stack[np.isfinite(stack)]
    if log:
        v = v[v > 0]
    if not v.size:
        return None
    lo, hi = np.percentile(v, [2, 98])
    if hi <= lo:
        hi = lo + (0.1 if not log else lo)
    return [round(float(lo - pad), 3), round(float(hi + pad), 3)]


# --------------------------------------------------------------------------- #
# Values at the glider
# --------------------------------------------------------------------------- #
def near(lat, lon, la, lo, km=MATCH_KM):
    """Boolean [lat, lon] mask of grid cells within km of (la, lo)."""
    dy = (lat[:, None] - la) * 111.2
    dx = (lon[None, :] - lo) * 111.2 * np.cos(np.radians(la))
    return np.hypot(dy, dx) <= km


def _date(t):
    return dt.datetime.fromtimestamp(float(t), dt.timezone.utc).date().isoformat()


# --------------------------------------------------------------------------- #
# MUR SST
# --------------------------------------------------------------------------- #
PROBE_TIMEOUT = 20      # seconds for the once-per-run "is this server up?" check


def _host(url):
    import urllib.parse
    return urllib.parse.urlparse(url).netloc


def _unreachable(exc):
    """True for errors that mean the server cannot be reached from here at all (no route, timeout,
    refused, or a 403 to the whole build machine), as opposed to a bad request (404, 500)."""
    if isinstance(exc, urllib.error.HTTPError):
        return exc.code == 403
    return isinstance(exc, (urllib.error.URLError, TimeoutError, ConnectionError, OSError))


def server_check(url, workdir):
    """Once per run and server: a quick request (PROBE_TIMEOUT s) to the server's front page. If it
    fails, or a download from that server failed earlier for the same reason, every later request to
    it in this run fails at once instead of waiting out timeouts again for each glider and layer.
    The marker files live in the run's temporary folder, shared by the worker processes."""
    host = _host(url)
    down, up = Path(workdir) / f"down_{host}", Path(workdir) / f"up_{host}"
    if down.exists():
        raise ConnectionError(f"{host} not reachable earlier in this run")
    if up.exists():
        return
    front = f"https://{host}/erddap/index.html" if "/erddap/" in url else f"https://{host}/"
    try:
        req = urllib.request.Request(front, headers={"User-Agent": USER_AGENT})
        with urllib.request.urlopen(req, timeout=PROBE_TIMEOUT) as r:
            r.read(1)
        up.touch()
    except Exception as exc:
        if _unreachable(exc):
            down.touch()
            raise ConnectionError(f"{host} not reachable ({type(exc).__name__}: {exc})") from None
        up.touch()                       # answered, just not that page: let the real request try


def mark_down(url, workdir):
    Path(workdir, f"down_{_host(url)}").touch()


def _get(url, path, tries=3):
    workdir = Path(path).parent
    server_check(url, workdir)
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    for k in range(tries):
        try:
            with urllib.request.urlopen(req, timeout=180) as r, open(path, "wb") as f:
                f.write(r.read())
            return
        except Exception as exc:
            if _unreachable(exc):
                mark_down(url, workdir)          # the server went away: no retries, now or later
                raise
            if k == tries - 1:
                raise
            time.sleep(10 * (k + 1))


def sst_layer(g, box, out, workdir):
    """MUR from the CoastWatch ERDDAP. If MUR fails, Coral Reef Watch CoralTemp (also 0.05 deg,
    night-only); if that fails too (the same server sometimes answers 403 to the build machines),
    OSTIA from Copernicus Marine."""
    try:
        return mur_layer(g, box, out, workdir)
    except Exception as exc:
        print(f"    MUR not available ({type(exc).__name__}: {exc}); trying Coral Reef Watch", flush=True)
    try:
        return crw_sst_layer(g, box, out, workdir)
    except Exception as exc:
        print(f"    Coral Reef Watch not available ({type(exc).__name__}: {exc}); using OSTIA", flush=True)
        return ostia_layer(g, box, out, workdir)


def _crw_read(g, box, workdir):
    """CoralTemp SST and SST anomaly for the last SAT_DAYS days, downloaded once per glider (the
    SST fallback and the anomaly layer share the file)."""
    fn = Path(workdir) / f"{g['name']}_crw.nc"
    down = Path(workdir) / "crw_unreachable"     # one failure skips it for the other gliders this run
    if not fn.exists():
        if down.exists():
            raise ConnectionError("Coral Reef Watch server not reachable earlier in this run")
        lat0, lat1, lon0, lon1 = box
        sub = f"[last-{SAT_DAYS - 1}:1:last][({lat1:.3f}):1:({lat0:.3f})][({lon0:.3f}):1:({lon1:.3f})]"
        try:
            _get(f"{CRW_ERDDAP}.nc?CRW_SST{sub},CRW_SSTANOMALY{sub}", fn, tries=2)
        except (OSError, urllib.error.URLError) as exc:
            if not isinstance(exc, urllib.error.HTTPError) or exc.code >= 500:
                down.write_text(str(exc))
            raise
    with netCDF4.Dataset(fn) as ds:
        t, lat, lon = _f(ds["time"]), _f(ds["latitude"]), _f(ds["longitude"])
        sst, anom = _f(ds["CRW_SST"]), _f(ds["CRW_SSTANOMALY"])
    if lat[0] > lat[-1]:                    # north-to-south axis: flip to south-to-north
        lat, sst, anom = lat[::-1], sst[:, ::-1], anom[:, ::-1]
    sst[(sst < -5) | (sst > 45)] = np.nan   # fill values (land, ice) not caught as masked
    anom[np.abs(anom) > 30] = np.nan
    return t, lat, lon, sst, anom


def crw_sst_layer(g, box, out, workdir):
    t, lat, lon, sst, _ = _crw_read(g, box, workdir)
    b = sat_block(g, "sst", t, lat, lon, sst, None, None, out)
    b.update(source=CRW_NAME, url=CRW_URL)
    return b


def ssta_layer(g, box, out, workdir):
    """SST anomaly (°C) from Coral Reef Watch, on a symmetric colour scale centred on 0."""
    t, lat, lon, _, anom = _crw_read(g, box, workdir)
    v = anom[np.isfinite(anom)]
    if not v.size:
        raise ValueError("no SST anomaly values in the box")
    m = max(1.0, float(np.ceil(np.percentile(np.abs(v), 98) * 2) / 2))   # nearest 0.5 °C, at least 1
    b = sat_block(g, "ssta", t, lat, lon, anom, None, None, out, rng=[-m, m], cmap="balance")
    b.update(source=CRW_ANOM_NAME, url=CRW_URL)
    return b


def ostia_layer(g, box, out, workdir):
    import copernicusmarine
    lat0, lat1, lon0, lon1 = box
    today = dt.datetime.now(dt.timezone.utc).date()
    fn = f"{g['name']}_ostia.nc"
    copernicusmarine.subset(
        dataset_id=OSTIA, variables=["analysed_sst", "analysis_error"],
        minimum_longitude=lon0, maximum_longitude=lon1, minimum_latitude=lat0, maximum_latitude=lat1,
        start_datetime=f"{today - dt.timedelta(days=SAT_DAYS + 2)}T00:00:00", end_datetime=f"{today}T23:59:59",
        output_directory=str(workdir), output_filename=fn, disable_progress_bar=True)
    with netCDF4.Dataset(Path(workdir) / fn) as ds:
        tv = ds["time"]
        tt = netCDF4.num2date(tv[:], tv.units, only_use_cftime_datetimes=False, only_use_python_datetimes=True)
        t = np.array([x.replace(tzinfo=dt.timezone.utc).timestamp() for x in tt])
        sst, err = _f(ds["analysed_sst"]), _f(ds["analysis_error"])
        if getattr(ds["analysed_sst"], "units", "K").lower().startswith("k") or np.nanmedian(sst) > 200:
            sst = sst - 273.15
        lat, lon = _f(ds["latitude"]), _f(ds["longitude"])
    keep = np.argsort(t)[-SAT_DAYS:]
    b = sat_block(g, "sst", t[keep], lat, lon, sst[keep], err[keep], None, out)
    b.update(source=OSTIA_NAME, url=OSTIA_DOI)
    return b


def mur_layer(g, box, out, workdir):
    lat0, lat1, lon0, lon1 = box
    s = MUR_STRIDE
    # time by index (last-6 .. last); "(last-6)" in parentheses would mean 6 seconds before the last time
    sub = f"[last-{SAT_DAYS - 1}:1:last][({lat0:.2f}):{s}:({lat1:.2f})][({lon0:.2f}):{s}:({lon1:.2f})]"
    url = f"{MUR_ERDDAP}.nc?analysed_sst{sub},analysis_error{sub}"
    fn = Path(workdir) / f"{g['name']}_mur.nc"
    _get(url, fn)
    with netCDF4.Dataset(fn) as ds:
        t, lat, lon = _f(ds["time"]), _f(ds["latitude"]), _f(ds["longitude"])
        sst, err = _f(ds["analysed_sst"]), _f(ds["analysis_error"])
    return sat_block(g, "sst", t, lat, lon, sst, err, None, out)


# --------------------------------------------------------------------------- #
# Chlorophyll
# --------------------------------------------------------------------------- #
def _cm_read(dataset, g, box, workdir, tag):
    import copernicusmarine
    lat0, lat1, lon0, lon1 = box
    today = dt.datetime.now(dt.timezone.utc).date()
    fn = f"{g['name']}_{tag}.nc"
    copernicusmarine.subset(
        dataset_id=dataset, variables=["CHL"],
        minimum_longitude=lon0, maximum_longitude=lon1, minimum_latitude=lat0, maximum_latitude=lat1,
        start_datetime=f"{today - dt.timedelta(days=SAT_DAYS + 3)}T00:00:00", end_datetime=f"{today}T23:59:59",
        output_directory=str(workdir), output_filename=fn, disable_progress_bar=True)
    with netCDF4.Dataset(Path(workdir) / fn) as ds:
        tv = ds["time"]
        tt = netCDF4.num2date(tv[:], tv.units, only_use_cftime_datetimes=False, only_use_python_datetimes=True)
        t = np.array([x.replace(tzinfo=dt.timezone.utc).timestamp() for x in tt])
        return t, _f(ds["latitude"]), _f(ds["longitude"]), _f(ds["CHL"])


def chl_layer(g, box, out, workdir):
    t, lat, lon, l4 = _cm_read(CHL_L4, g, box, workdir, "chl_l4")
    obs = np.zeros(l4.shape, bool)
    note = None
    try:
        t3, lat3, lon3, l3 = _cm_read(CHL_L3, g, box, workdir, "chl_l3")
        if l3.shape[1:] == l4.shape[1:] and np.allclose(lat3, lat) and np.allclose(lon3, lon):
            d3 = [_date(x) for x in t3]
            for k, x in enumerate(t):
                if _date(x) in d3:
                    obs[k] = np.isfinite(l3[d3.index(_date(x))])
        else:
            note = "observed-only (L3) grid does not match the gap-free grid"
    except Exception as exc:                       # the map still shows the gap-free field
        note = f"observed-only (L3) field not available ({type(exc).__name__})"
    keep = np.argsort(t)[-SAT_DAYS:]
    b = sat_block(g, "chl", t[keep], lat, lon, l4[keep], None, obs[keep], out)
    if note:
        b["note"] = note
    return b


# --------------------------------------------------------------------------- #
# Sea ice (Southern Hemisphere)
# --------------------------------------------------------------------------- #
def ps_south_xy(lat, lon):
    """Latitude/longitude (degrees) -> x, y (m) on the NSIDC south polar stereographic grid
    (EPSG:3412; Snyder 1987, eqs. 15-9 and 21-33 to 21-36, as in NSIDC's polar_convert)."""
    e = ICE_E
    phi, lam, phc = np.radians(np.abs(lat)), np.radians(lon), np.radians(ICE_TS)
    t = np.tan(np.pi / 4 - phi / 2) / ((1 - e * np.sin(phi)) / (1 + e * np.sin(phi))) ** (e / 2)
    tc = np.tan(np.pi / 4 - phc / 2) / ((1 - e * np.sin(phc)) / (1 + e * np.sin(phc))) ** (e / 2)
    mc = np.cos(phc) / np.sqrt(1 - e * e * np.sin(phc) ** 2)
    rho = ICE_A * mc * t / tc
    return rho * np.sin(lam), rho * np.cos(lam)


def _ice_files(today, n):
    """The newest n daily file names (with their dates) from the archive listing."""
    import re
    names = []
    for year in sorted({today.year, (today - dt.timedelta(days=n + 5)).year}):
        req = urllib.request.Request(ICE_URL.format(year=year), headers={"User-Agent": USER_AGENT})
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                html = r.read().decode("utf-8", "replace")
        except urllib.error.HTTPError as exc:
            if exc.code == 404:                    # a new year's folder that does not exist yet
                continue
            raise
        names += [(year, m.group(0), m.group(1)) for m in
                  re.finditer(r"sic_pss25_(\d{8})_[a-z0-9]+_icdr_v\d+r\d+\.nc", html)]
    names = sorted(set(names), key=lambda x: x[2])
    return names[-n:]


def ice_layer(g, box, out, workdir):
    """Daily sea ice concentration (%) around the glider for the newest SAT_DAYS days."""
    lat0, lat1, lon0, lon1 = box
    today = dt.datetime.now(dt.timezone.utc).date()
    files = _ice_files(today, SAT_DAYS)
    if not files:
        raise ValueError("no sea-ice files listed")
    d = Path(workdir) / "seaice"                   # shared by all gliders in this run
    d.mkdir(parents=True, exist_ok=True)
    # target grid: about 5 km steps, so the 25 km pixels show as blocks rather than being smoothed
    lat = np.arange(lat0, lat1 + 1e-9, 0.05)
    lon = np.arange(lon0, lon1 + 1e-9, 0.05 / max(0.2, np.cos(np.radians(g["lat"]))))
    LA, LO = np.meshgrid(lat, lon, indexing="ij")
    tx, ty = ps_south_xy(LA, LO)
    t, field = [], []
    for year, name, ymd in files:
        path = d / name
        if not path.exists():
            _get(ICE_URL.format(year=year) + name, path)
        with netCDF4.Dataset(path) as ds:
            x, y = _f(ds["x"]), _f(ds["y"])
            c = np.squeeze(_f(ds["cdr_seaice_conc"]))           # fraction 0-1 (scale_factor applied)
            sup = ds.groups.get("cdr_supplementary")
            surf = np.squeeze(sup["surface_type_mask"][:]) if sup is not None and "surface_type_mask" in sup.variables else None
        if np.nanmax(c) > 1.5:                                   # in case a reader leaves the scaling off
            c = c / 100.0
        c = np.where((c >= 0) & (c <= 1), c * 100.0, np.nan)
        if surf is not None:
            c = np.where(np.asarray(surf) == 50, c, np.nan)       # ocean only (no land, coast, lakes)
        dx, dy = float(x[1] - x[0]), float(y[1] - y[0])
        q = np.rint((tx - x[0]) / dx).astype(int)
        r = np.rint((ty - y[0]) / dy).astype(int)
        ok = (q >= 0) & (q < x.size) & (r >= 0) & (r < y.size)
        f = np.full(LA.shape, np.nan)
        f[ok] = c[r[ok], q[ok]]
        day = dt.datetime.strptime(ymd, "%Y%m%d").replace(tzinfo=dt.timezone.utc) + dt.timedelta(hours=12)
        t.append(day.timestamp())
        field.append(f)
    field = np.array(field)
    alpha = np.where(field > 0, 0.85, 0.0)                       # open water stays transparent
    b = sat_block(g, "ice", np.array(t), lat, lon, field, None, None, out, rng=[0.0, 100.0],
                  cmap="ice", alpha=alpha)
    b.update(source=ICE_NAME, url=ICE_DOI)
    return b


# --------------------------------------------------------------------------- #
# Common: images + values at the glider
# --------------------------------------------------------------------------- #
def sat_block(g, var, t, lat, lon, field, err, obs, out, rng=None, cmap=None, alpha=None):
    """field[time, lat, lon]. err: SST analysis error (same shape) or None. obs: chlorophyll
    observed mask (same shape) or None. cmap: colour map name (default thermal, algae for
    chlorophyll). alpha: per-pixel opacity [time, lat, lon] (default from obs, else opaque)."""
    log = var == "chl"
    if rng is None:                         # given: share another layer's colour scale (WCOFS on MUR's)
        rng = color_range(field, log=log)
    if rng is None:
        raise ValueError(f"no {var} values in the box")
    if log:
        rng = [max(rng[0], 0.01), max(rng[1], rng[0] * 2)]
    sat_dir = Path(out) / "sat"
    sat_dir.mkdir(parents=True, exist_ok=True)
    surf = g.get("surface", {})
    days = []
    for k in np.argsort(t):
        d = _date(t[k])
        f = field[k]
        if not np.isfinite(f).any():
            continue
        img = f"sat/{g['name']}_{var}_{d}.png"
        a = alpha[k] if alpha is not None else None if obs is None else np.where(obs[k], 0.9, 0.4)
        write_png(sat_dir / Path(img).name, lat, lon, f, rng[0], rng[1],
                  cmap or ("algae" if log else "thermal"), log=log, alpha=a)
        day = {"date": d, "img": img}
        if obs is not None:
            day["observedFrac"] = round(float(obs[k][np.isfinite(f)].mean()), 3)
        # value at the glider: its median (night, for chlorophyll) position that day, or the
        # latest fix when it has no data for that day
        s = surf.get(d, {})
        la = s.get("latNight" if log else "lat", s.get("lat", g["lat"]))
        lo = s.get("lonNight" if log else "lon", s.get("lon", g["lon"]))
        m = near(lat, lon, la, lo) & np.isfinite(f)
        if not m.any():                                          # pixel coarser than the radius
            r, q = np.abs(lat - la).argmin(), np.abs(lon - lo).argmin()
            m = np.zeros(f.shape, bool); m[r, q] = np.isfinite(f[r, q])
        if m.any():
            at = {"lat": la, "lon": lo, "fromGlider": bool(s)}
            if obs is not None and (m & obs[k]).any():
                at.update(v=round(float(np.median(f[m & obs[k]])), 3), observed=True)
            else:
                at.update(v=round(float(np.median(f[m])), 3 if log else 2))
                if obs is not None:
                    at["observed"] = False
            if err is not None and np.isfinite(err[k][m]).any():
                at["err"] = round(float(np.nanmedian(err[k][m])), 2)
            day["atGlider"] = at
        days.append(day)
    hy, hx = abs(float(np.median(np.diff(lat)))) / 2, abs(float(np.median(np.diff(lon)))) / 2   # pixel edges
    return {"days": days, "range": rng, "log": log,
            "bounds": [[float(lat.min()) - hy, float(lon.min()) - hx], [float(lat.max()) + hy, float(lon.max()) + hx]],
            "source": MUR_NAME if var == "sst" else CHL_NAME,
            "url": MUR_URL if var == "sst" else CHL_DOI}

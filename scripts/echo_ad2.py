#!/usr/bin/env python3
"""
echo_ad2.py - Build the echosounder layer for one glider deployment from Nortek Signature 100
compact-echosounder .ad2 files (echo-telemetry records, ID 0x29 / DF=41) sent home by the glider.

    python scripts/echo_ad2.py AD2_FOLDER DEPLOYMENT [--out-dir echo] [--track-csv FILE]
    python scripts/echo_ad2.py --all          # every deployment folder in the active-gliders folder

    python scripts/echo_ad2.py "C:\\path\\to\\Active gliders\\amlr08-20261119" amlr08-20261119

--all: every deployment folder under the active-gliders folder set in gliders.local.json (see
active_gliders.py): one folder per deployment, named as on the site, holding everything the glider
sends. A deployment whose folder has no .ad2 files (no echosounder) is reported and skipped.

Writes echo/<DEPLOYMENT>_echo.nc: one combined file with every descent profile found in the folder
(one copy per descent profile, see dedup(); rerun it on the whole folder each time new files arrive),
containing
  time, depth (5 m bin centres), latitude, longitude, sv_70khz, sv_120khz (calibrated Sv, dB),
  plus the raw instrument Sv for both frequencies.
build_site.py / glider_curtain.py pick the file up and show it as a separate echo layer on the
deployment's curtain.

Calibration: Sv_calibrated = Sv_instrument + offset (Echoview Calibration Assistant offsets, by
instrument serial number; table below). Bins the instrument reports as -100 dB (blanked/no data)
become NaN.

Positions: each echo profile's latitude/longitude is interpolated in time along the glider track
from the deployment's IOOS Glider DAC dataset on ERDDAP (needs internet), or from a CSV with
columns time,latitude,longitude (--track-csv). The site does its own interpolation along the same
track, so the curtain does not depend on these.

Record layout (reverse-engineered; validated bit-for-bit against Nortek MIDAS NetCDF exports):
  data byte 1 = offset to echograms (16); bytes 2-5 uint32 time (s since 1970); bytes 10-11 uint16
  number of 5 m depth bins (60); then N echograms, each float16 frequency (kHz) + nbins float16 Sv.
  Depth bins are labelled 0, 5, ... 295 m by MIDAS (upper edge, [z, z+5)); stored here as centres
  2.5 ... 297.5 m to match the site's 5 m grids.

Requirements: pip install numpy netCDF4
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import io
import json
import re
import struct
import sys
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np

try:
    import netCDF4
except ImportError:  # pragma: no cover
    sys.exit("netCDF4 is required:  pip install netCDF4 numpy")

ROOT = Path(__file__).resolve().parent.parent
ERDDAP = "https://gliders.ioos.us/erddap"

# Calibration table: serial number -> glider, calibration date, {frequency kHz: Sv offset dB}.
# Offsets from Echoview Calibration Assistant. Edit/add units here.
CAL_TABLE = {
    107475: {"glider": "amlr08", "cal_date": "2026-07-27", 70.0: -63.344, 120.0: -64.844},
    105815: {"glider": "amlr06", "cal_date": "2026-07-28", 70.0: -60.405, 120.0: -65.109},
}
FREQS = {"sv_70khz": 70.0, "sv_120khz": 120.0}     # echograms written (narrowband channels)
FREQ_TOL = 0.5                                      # kHz
FILL = -100.0
DZ = 5.0
DUP_WINDOW = 120    # s: records closer than this are copies of one descent profile


# ----------------------------------------------------------------------------- ad2 decoding
def _checksum(b):
    s = 0xB58C
    for i in range(0, len(b) - 1, 2):
        s += b[i] | (b[i + 1] << 8)
    if len(b) % 2:
        s += b[-1] << 8
    return s & 0xFFFF


def _records(path):
    d = Path(path).read_bytes()
    i = 0
    while i + 10 <= len(d):
        if d[i] != 0xA5 or d[i + 1] not in (10, 12):
            i += 1
            continue
        hs, rid = d[i + 1], d[i + 2]
        ds, dck, hck = struct.unpack("<HHH", d[i + 4:i + 10]) if hs == 10 else struct.unpack("<IHH", d[i + 4:i + 12])
        if _checksum(d[i:i + hs - 2]) != hck:
            i += 1
            continue
        body = d[i + hs:i + hs + ds]
        if len(body) == ds and _checksum(body) == dck:
            yield rid, body
        i += hs + ds


def n_bins(sv):
    """Depth bins with data (not the -100 fill), all echograms."""
    return int(np.sum(np.isfinite(sv) & (sv != FILL)))


def dedup(recs, window=DUP_WINDOW):
    """One record per descent profile. The glider can send a profile more than once (for example
    when it re-sends its whole backlog), and a re-sent copy may differ slightly (timestamp a few
    seconds off, a bin more or less). Records within `window` s are one profile; keep the copy
    with the most depth bins with data (ties: the copy received first). recs are in received order.
    Returns (kept, notes); notes describe groups whose copies were not identical."""
    order = sorted(range(len(recs)), key=lambda i: (recs[i]["time"], i))
    groups = []
    for i in order:
        if groups and recs[i]["time"] - recs[groups[-1][-1]]["time"] <= window:
            groups[-1].append(i)
        else:
            groups.append([i])
    kept, notes = [], []
    for g in groups:
        best = max(g, key=lambda i: (n_bins(recs[i]["sv"]), -i))
        k = recs[best]
        kept.append(k)
        if any(recs[i]["time"] != k["time"] or not np.array_equal(recs[i]["sv"], k["sv"]) for i in g):
            others = "; ".join(f'{recs[i]["src"]} {_ts(recs[i]["time"])} ({n_bins(recs[i]["sv"])} bins)'
                               for i in g if i != best)
            notes.append(f'{_ts(k["time"])}: kept {k["src"]} ({n_bins(k["sv"])} bins); not used: {others}')
    return kept, notes


def _ts(t):
    return dt.datetime.fromtimestamp(t, dt.timezone.utc).strftime("%Y-%m-%d %H:%M:%S")


STALL_HOURS = 12    # memory used not growing over this long while reports arrive -> warning


def read_memory(files, start=None):
    """Echosounder storage used: every RECSTAT status string (FC = free bytes, TC = total bytes;
    used = TC - FC), timed by the instrument clock (GETCLOCKSTR) sent in the same status block.
    A RECSTAT with no clock reading before it in the file is dated by the file's newest echo
    profile, or between neighbouring files by file order (estimated=True). Reports before
    `start` (epoch s; e.g. bench tests before the deployment) are dropped. Returns a list of
    {time, used, total, estimated, src}, sorted by time, one per distinct report."""
    rows, nodate = [], []
    for k, f in enumerate(sorted(files)):
        clock, ts = None, []
        for rid, b in _records(f):
            if rid == 0x29:
                ts.append(struct.unpack("<I", b[2:6])[0])
            elif rid == 0xA0:
                for m in re.finditer(rb'GETCLOCKSTR,TIME="([^"]+)"|RECSTAT,[^\r\n]*?FC=(\d+),TC=(\d+)', b):
                    if m.group(1):
                        try:
                            clock = dt.datetime.strptime(m.group(1).decode(), "%Y-%m-%d %H:%M:%S").replace(
                                tzinfo=dt.timezone.utc).timestamp()
                        except ValueError:
                            clock = None
                    else:
                        r = {"used": int(m.group(3)) - int(m.group(2)), "total": int(m.group(3)),
                             "src": Path(f).name, "k": k}
                        if clock is not None:
                            rows.append({**r, "time": clock, "estimated": False})
                        else:
                            nodate.append({**r, "fileTime": None})
        for r in nodate:
            if r["k"] == k and r["fileTime"] is None and ts:
                r["fileTime"] = max(ts)
    for r in nodate:                                   # no clock: newest echo profile in the file
        if r["fileTime"] is not None:
            rows.append({**r, "time": float(r["fileTime"]), "estimated": True})
    seen, out = set(), []
    for r in sorted(rows, key=lambda r: (r["time"], r["used"])):
        key = (int(r["time"]), r["used"])
        if key in seen or (start is not None and r["time"] < start):
            continue
        seen.add(key)
        out.append({k: r[k] for k in ("time", "used", "total", "estimated", "src")})
    return out


def memory_check(mem):
    """(message, ok) about whether the storage used keeps growing."""
    if not mem:
        return "no RECSTAT (memory) records in these files", True
    last = mem[-1]
    gb = lambda b: f"{b / 1e9:.2f} GB"
    msg = (f"memory used {gb(last['used'])} of {gb(last['total'])} ({100 * last['used'] / last['total']:.2f}%), "
           f"{len(mem)} reports")
    older = [m for m in mem if m["time"] <= last["time"] - STALL_HOURS * 3600]
    if not older:
        return msg + f"; less than {STALL_HOURS} h of reports, cannot check growth yet", True
    ref = older[-1]
    days = (last["time"] - ref["time"]) / 86400
    grew = last["used"] - ref["used"]
    if grew <= 0:
        return (msg + f"; WARNING: no increase over the last {days * 24:.0f} h "
                f"(since {dt.datetime.fromtimestamp(ref['time'], dt.timezone.utc):%Y-%m-%d %H:%M} UTC) - "
                "is the echosounder still recording?"), False
    first = mem[0]
    rate = (last["used"] - first["used"]) / max((last["time"] - first["time"]) / 86400, 1e-6)
    return msg + f"; +{gb(grew)} in the last {days * 24:.0f} h, about {gb(rate)}/day overall", True


def read_ad2(files, start=None):
    """Echo-telemetry profiles and instrument serial numbers from .ad2 files (in received order,
    i.e. sorted file names), one record per descent profile (see dedup). An identity record whose
    instrument clock (GETCLOCKSTR in the same block) is before `start` is not counted: gliders can
    send an old stored header (e.g. amlr06 sent one dated 2025-11-23 from SN 107475 in Dec 2026)."""
    recs, sns, stale = [], set(), set()
    for f in sorted(files):
        for rid, b in _records(f):
            if rid == 0xA0:
                m = re.search(rb"SN=(\d+)", b)
                if m:
                    c = re.search(rb'GETCLOCKSTR,TIME="([^"]+)"', b)
                    t = None
                    if c:
                        try:
                            t = dt.datetime.strptime(c.group(1).decode()[:19], "%Y-%m-%d %H:%M:%S").replace(
                                tzinfo=dt.timezone.utc).timestamp()
                        except ValueError:
                            t = None
                    if start is not None and t is not None and t < start:
                        stale.add((int(m.group(1)), Path(f).name, c.group(1).decode()[:19]))
                    else:
                        sns.add(int(m.group(1)))
            elif rid == 0x29:
                off = b[1]
                t = struct.unpack("<I", b[2:6])[0]
                nb = struct.unpack("<H", b[10:12])[0]
                v = np.frombuffer(b[off:], "<f2").astype(np.float64)
                ne = len(v) // (nb + 1)
                v = v[:ne * (nb + 1)].reshape(ne, nb + 1)
                recs.append({"time": t, "freq": v[:, 0], "sv": v[:, 1:], "src": Path(f).name})
    kept, notes = dedup(recs)
    for sn, f, t in sorted(stale):
        if sn not in sns:
            notes.append(f"ignored an old identity record from another instrument: SN {sn}, clock {t}, in {f}")
    return kept, sns, notes


# ----------------------------------------------------------------------------- glider track
def _get(url, timeout=120):
    req = urllib.request.Request(url, headers={"User-Agent": "visualize-glider-data-site echo_ad2.py"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read().decode("utf-8")


def erddap_dataset_id(deployment):
    """The DAC dataset for a deployment name like amlr08-20261119 (delayed preferred)."""
    q = urllib.parse.quote(f'"^{re.escape(deployment)}T[0-9]{{4}}(-delayed)?$"', safe="")
    rows = list(csv.reader(io.StringIO(_get(f"{ERDDAP}/tabledap/allDatasets.csv?datasetID&datasetID=~{q}"))))[2:]
    ids = [r[0] for r in rows if r]
    if not ids:
        raise LookupError(f"no ERDDAP dataset found for {deployment}")
    return sorted(ids, key=lambda s: (not s.endswith("-delayed"), s))[0]


def read_track_csv(text):
    rows = list(csv.DictReader(io.StringIO(text)))
    rows = [r for r in rows if r.get("time") and r["time"] != "UTC"]           # ERDDAP units row
    t = np.array([dt.datetime.fromisoformat(r["time"].replace("Z", "+00:00")).timestamp() for r in rows])
    la = np.array([float(r["latitude"] or "nan") for r in rows])
    lo = np.array([float(r["longitude"] or "nan") for r in rows])
    ok = np.isfinite(t) & np.isfinite(la) & np.isfinite(lo)
    o = np.argsort(t[ok])
    return t[ok][o], la[ok][o], lo[ok][o]


def erddap_track(dataset_id):
    url = (f"{ERDDAP}/tabledap/{dataset_id}.csv?time,latitude,longitude"
           f"&distinct()")
    return read_track_csv(_get(url, timeout=300))


def interp_track(t, tt, la, lo, max_gap=6 * 3600):
    """Linear interpolation in time; NaN outside the track by more than max_gap."""
    lat = np.interp(t, tt, la)
    lon = np.interp(t, tt, lo)
    out = (t < tt[0] - max_gap) | (t > tt[-1] + max_gap)
    lat[out] = np.nan
    lon[out] = np.nan
    return lat, lon


# ----------------------------------------------------------------------------- output
def write_echo(path, deployment, profs, sn, cal, lat, lon, track_source, mem=()):
    """With no profiles (the instrument sends no processed echo data), only the memory reports
    and the metadata are written."""
    nb = profs[0]["sv"].shape[1] if profs else 0
    nt = len(profs)
    freqs = profs[0]["freq"] if profs else np.array([])
    depth = np.arange(nb) * DZ + DZ / 2
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.nc")
    ds = netCDF4.Dataset(tmp, "w")
    ds.title = f"{deployment} echosounder telemetry (Nortek Signature 100, calibrated Sv)"
    ds.deployment_name = deployment
    ds.glider_name = deployment.rsplit("-", 1)[0]
    ds.instrument = "Nortek Signature 100 compact echosounder"
    ds.instrument_serial_number = int(sn)
    ds.calibration_date = cal["cal_date"]
    ds.calibration_source = "Echoview Calibration Assistant"
    ds.processing = ("Descent profiles processed on the instrument (GETTMECHO, DF=41), 5 m bins from 0-300 m, "
                     "sent via Iridium in .ad2 files; decoded and calibrated by echo_ad2.py")
    ds.position_source = track_source
    ds.source_files = ", ".join(sorted({p["src"] for p in profs} | {m["src"] for m in mem}))
    lt = profs[-1]["time"] if profs else mem[-1]["time"]
    last = dt.datetime.fromtimestamp(lt, dt.timezone.utc)
    ds.history = (f"echo_ad2.py; {nt} profiles, {len(mem)} memory reports up to {last:%Y-%m-%dT%H:%M:%SZ}")  # data-only
    ds.createDimension("time", nt)
    ds.createDimension("depth", nb)
    ds.createDimension("nv", 2)
    v = ds.createVariable("time", "f8", ("time",)); v[:] = [p["time"] for p in profs]
    v.units = "seconds since 1970-01-01T00:00:00Z"; v.standard_name = "time"
    v.comment = "instrument timestamp of the descent profile"
    v = ds.createVariable("depth", "f4", ("depth",)); v[:] = depth
    v.units = "m"; v.positive = "down"; v.bounds = "depth_bnds"; v.comment = "bin centre"
    v = ds.createVariable("depth_bnds", "f4", ("depth", "nv")); v[:] = np.c_[depth - DZ / 2, depth + DZ / 2]
    for name, arr, unit in (("latitude", lat, "degrees_north"), ("longitude", lon, "degrees_east")):
        v = ds.createVariable(name, "f8", ("time",), fill_value=np.nan); v[:] = arr
        v.units = unit; v.standard_name = name; v.comment = f"interpolated in time along the glider track ({track_source})"
    for name, f in (FREQS.items() if profs else ()):
        e = int(np.argmin(np.abs(freqs - f)))
        if abs(freqs[e] - f) > FREQ_TOL:
            continue
        raw = np.stack([p["sv"][e] for p in profs]).T            # depth x time
        raw = np.where(raw == FILL, np.nan, raw)
        off = cal.get(f)
        for vname, data, desc in ((f"{name}_raw", raw, "as reported by the instrument (no calibration)"),
                                  (name, raw + off if off is not None else raw * np.nan,
                                   f"calibrated: instrument Sv + {off} dB")):
            v = ds.createVariable(vname, "f4", ("depth", "time"), fill_value=np.float32(np.nan), zlib=True)
            v[:] = data.astype("f4")
            v.units = "dB re 1 m-1"
            v.long_name = f"Volume backscattering strength {f:g} kHz, {desc}"
            v.frequency_khz = float(freqs[e])
            if vname == name:
                v.calibration_offset_db = float(off) if off is not None else np.nan
                v.calibration_date = cal["cal_date"]
    if mem:                                                  # storage used, for the "still recording" check
        ds.createDimension("mem", len(mem))
        v = ds.createVariable("mem_time", "f8", ("mem",)); v[:] = [m["time"] for m in mem]
        v.units = "seconds since 1970-01-01T00:00:00Z"
        v.comment = ("instrument clock (GETCLOCKSTR) in the same status block; where there is none, the "
                     "newest echo profile in the same .ad2 file (mem_time_estimated = 1)")
        v = ds.createVariable("mem_used", "f8", ("mem",)); v[:] = [m["used"] for m in mem]
        v.units = "bytes"; v.long_name = "Echosounder storage used (RECSTAT TC - FC)"
        v = ds.createVariable("mem_total", "f8", ("mem",)); v[:] = [m["total"] for m in mem]
        v.units = "bytes"; v.long_name = "Echosounder storage capacity (RECSTAT TC)"
        v = ds.createVariable("mem_time_estimated", "i1", ("mem",)); v[:] = [int(m["estimated"]) for m in mem]
    ds.close()
    tmp.replace(path)


class Skip(Exception):
    """Nothing to write for this deployment (reported, not an error)."""


def guard_shrink(out, n_prof, n_mem, force=False):
    """Refuse to replace an echo file with one holding fewer profiles or memory reports (e.g. the
    folder is missing .ad2 files that an earlier run had). --force overrides."""
    if force or not out.exists():
        return
    with netCDF4.Dataset(out) as e:
        old_p = e.dimensions["time"].size if "time" in e.dimensions else 0
        old_m = e.dimensions["mem"].size if "mem" in e.dimensions else 0
    if n_prof < old_p or n_mem < old_m:
        raise Skip(f"{out.name} has {old_p} profiles and {old_m} memory reports; these files give only "
                   f"{n_prof} and {n_mem}. Copy the missing .ad2 files into the folder (or use --force).")


def build_one(ad2_dir, deployment, out_dir, track_csv=None, dataset_id=None, force=False):
    files = sorted(Path(ad2_dir).rglob("*.ad2"))
    if not files:
        raise Skip(f"no .ad2 files in {ad2_dir}")
    try:                                       # deployment start from its name (e.g. amlr06-20261121)
        start = dt.datetime.strptime(deployment.rsplit("-", 1)[1][:8], "%Y%m%d").replace(
            tzinfo=dt.timezone.utc).timestamp() - 86400
    except (IndexError, ValueError):
        start = None
    profs, sns, notes = read_ad2(files, start)
    mem = read_memory(files, start)
    msg, ok = memory_check(mem)
    if len(sns) > 1:
        raise SystemExit(f"{ad2_dir} holds files from more than one instrument (SN {sorted(sns)})")
    if not sns:
        raise SystemExit("no instrument serial number in these files (no configuration string)")
    sn = sns.pop()
    if sn not in CAL_TABLE:
        raise SystemExit(f"SN {sn} is not in CAL_TABLE; add its calibration offsets to {Path(__file__).name}")
    cal = CAL_TABLE[sn]
    glider = deployment.rsplit("-", 1)[0]
    if cal["glider"] != glider:
        print(f"  note: SN {sn} is listed for {cal['glider']}, deployment is {glider}")
    print(f"{deployment}: {len(files)} .ad2 files, {len(profs)} echo profiles, SN {sn} "
          f"({cal['glider']}, calibrated {cal['cal_date']})")
    for n in notes:
        print(("  note: " if n.startswith("ignored") else "  differing copies of one profile - ") + n)
    print(f"  {'' if ok else '!! '}{msg}")
    if not profs:
        if not mem:
            raise Skip("no echo-telemetry (0x29) records and no memory reports yet; nothing written")
        out = Path(out_dir) / f"{deployment}_echo.nc"
        guard_shrink(out, 0, len(mem), force)
        before = out.read_bytes() if out.exists() else None
        write_echo(out, deployment, [], sn, cal, [], [], "none", mem)
        state = "unchanged" if before == out.read_bytes() else ("new" if before is None else "updated")
        print(f"  no echo profiles yet; memory reports only -> {out} ({state})")
        return

    t = np.array([p["time"] for p in profs], float)
    lat = lon = np.full(t.size, np.nan)
    try:
        if track_csv:
            tt, la, lo = read_track_csv(Path(track_csv).read_text(encoding="utf-8"))
            src = f"track file {Path(track_csv).name}"
        else:
            did = dataset_id or erddap_dataset_id(deployment)
            tt, la, lo = erddap_track(did)
            src = f"{ERDDAP}/tabledap/{did}"
        lat, lon = interp_track(t, tt, la, lo)
        print(f"  positions from {src}: {np.isfinite(lat).sum()} of {t.size} profiles")
    except Exception as e:                                   # offline etc.: the site still places them
        src = "none (track unavailable when the file was built)"
        print(f"  note: no positions ({e}); the site interpolates along its own track")

    out = Path(out_dir) / f"{deployment}_echo.nc"
    guard_shrink(out, len(profs), len(mem), force)
    before = out.read_bytes() if out.exists() else None
    write_echo(out, deployment, profs, sn, cal, lat, lon, src, mem)
    t0 = dt.datetime.fromtimestamp(t[0], dt.timezone.utc)
    t1 = dt.datetime.fromtimestamp(t[-1], dt.timezone.utc)
    state = "unchanged" if before == out.read_bytes() else ("new" if before is None else "updated")
    print(f"  {len(profs)} profiles {t0:%Y-%m-%d %H:%M} -> {t1:%Y-%m-%d %H:%M} UTC -> {out} ({state})")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("ad2_dir", nargs="?", help="folder with the deployment's .ad2 files (searched recursively)")
    ap.add_argument("deployment", nargs="?", help="deployment name as on the site, e.g. amlr08-20261119")
    ap.add_argument("--all", action="store_true", help="every deployment folder in the active-gliders folder (gliders.local.json)")
    ap.add_argument("--root", help="active-gliders folder (default: \"active_folder\" in gliders.local.json)")
    ap.add_argument("--out-dir", default=str(ROOT / "echo"), help="default: <repo>/echo")
    ap.add_argument("--force", action="store_true", help="write even if the result has fewer profiles or memory reports than before")
    ap.add_argument("--track-csv", help="CSV with time,latitude,longitude instead of ERDDAP")
    ap.add_argument("--dataset-id", help="ERDDAP dataset ID (default: found from the deployment name)")
    a = ap.parse_args(argv)

    if a.all:
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        import active_gliders
        jobs = [(str(folder), name) for name, folder in active_gliders.deployments(a.root)]
    elif a.ad2_dir and a.deployment:
        jobs = [(a.ad2_dir, a.deployment)]
    else:
        ap.error("give AD2_FOLDER DEPLOYMENT, or --all")
    for folder, name in jobs:
        try:
            build_one(folder, name, a.out_dir, a.track_csv if not a.all else None,
                      a.dataset_id if not a.all else None, a.force)
        except Skip as e:
            print(f"{name}: skipped - {e}")
        except SystemExit as e:              # one bad deployment does not stop the others
            if not a.all:
                raise
            print(f"{name}: FAILED - {e}")


if __name__ == "__main__":
    main()

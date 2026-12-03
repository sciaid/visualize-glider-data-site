#!/usr/bin/env python3
"""Scripps (SIO) Spray gliders of the California Underwater Glider Network (CUGN) on CalCOFI
Line 90, for the Real-time map's "Other gliders" layer.

Called by fetch_currents.py. From the IOOS Glider DAC ERDDAP it finds SIO Spray real-time
datasets (IDs ``spNNN-YYYYMMDDTHHMM``) that reported in the last OUT_DAYS days and overlap
SPRAY_BOX, the part of Line 90 near the ESD transects. For each it returns:

* its track for the last TRACK_DAYS days, cut to SPRAY_BOX (so it can come in several pieces);
* its latest fix, and whether that fix is inside the box (Sprays run out to ~500 km, so they
  spend much of each line offshore of the cut);
* the 0-10 m mean temperature and salinity of its latest profile inside the box.

SPRAY_BOX's western edge (119.5 W) is about 50 km past the farthest point any ESD glider has
reached on Line 90 (amlr08, March 2026, 118.95 W).
"""
import csv
import datetime as dt
import io
import urllib.error
import urllib.parse
import urllib.request

ERDDAP = "https://gliders.ioos.us/erddap"
INSTITUTION = "Scripps Institution of Oceanography"
SPRAY_BOX = (32.0, 33.6, -119.5, -117.0)       # lat0, lat1, lon0, lon1
OUT_DAYS = 14          # same rule as the ESD gliders: no report in 14 days = not out
TRACK_DAYS = 7
SURFACE_M = 10.0
SOURCE = ("California Underwater Glider Network (Scripps Institution of Oceanography; Spray gliders), "
          "real-time data via the IOOS Glider DAC")
URL = "https://spraydata.ucsd.edu/projects/cugn/"
DOI = "https://doi.org/10.21238/S8SPRAY1618"     # Rudnick (2016), California Underwater Glider Network
USER_AGENT = "visualize-glider-data-site (+https://github.com/sciaid/visualize-glider-data-site)"


def _csv(url, timeout=120):
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        rows = list(csv.reader(io.StringIO(r.read().decode("utf-8"))))
    head = rows[0]
    return [dict(zip(head, x)) for x in rows[2:] if x]          # row 1 holds units


def _t(s):
    return dt.datetime.strptime(s, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=dt.timezone.utc).timestamp()


def _inside(la, lo, box=SPRAY_BOX):
    return box[0] <= la <= box[1] and box[2] <= lo <= box[3]


def candidates(now):
    lat0, lat1, lon0, lon1 = SPRAY_BOX
    q = ("datasetID,institution,maxTime,minLatitude,maxLatitude,minLongitude,maxLongitude"
         f"&institution={urllib.parse.quote(chr(34) + INSTITUTION + chr(34))}"
         f"&datasetID=~{urllib.parse.quote(chr(34) + r'sp[0-9]+-[0-9]{8}T[0-9]{4}' + chr(34))}")
    out = []
    for r in _csv(f"{ERDDAP}/tabledap/allDatasets.csv?{q}"):
        try:
            age = now - _t(r["maxTime"])
            box = [float(r[k]) for k in ("minLatitude", "maxLatitude", "minLongitude", "maxLongitude")]
        except (ValueError, KeyError):
            continue
        if age > OUT_DAYS * 86400:
            continue
        if box[1] < lat0 or box[0] > lat1 or box[3] < lon0 or box[2] > lon1:
            continue                       # never came near this part of Line 90
        out.append(r["datasetID"])
    return sorted(out)


def spray(ds_id, now):
    since = dt.datetime.fromtimestamp(now - TRACK_DAYS * 86400, dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    try:
        rows = _csv(f"{ERDDAP}/tabledap/{ds_id}.csv?profile_id,time,latitude,longitude"
                    f"&time>={since}&distinct()")
    except urllib.error.HTTPError as exc:
        if exc.code != 404:                # ERDDAP answers 404 when nothing matches
            raise
        rows = []
    fixes = sorted({(_t(r["time"]), float(r["latitude"]), float(r["longitude"]), r["profile_id"])
                    for r in rows if r["latitude"] not in ("", "NaN") and r["longitude"] not in ("", "NaN")})
    g = {"name": ds_id.split("T")[0], "dataset": ds_id, "url": f"{ERDDAP}/tabledap/{ds_id}.html",
         "segments": [], "inBox": False}
    if not fixes:                          # reported within OUT_DAYS but not in the last week:
        return None                        # recovered, nothing to draw
    t, la, lo, _ = fixes[-1]
    g.update(time=int(t), lat=round(la, 4), lon=round(lo, 4), inBox=_inside(la, lo))
    seg = []
    for t, la, lo, _ in fixes:
        if _inside(la, lo):
            seg.append([round(la, 4), round(lo, 4)])
        elif seg:
            g["segments"].append(seg); seg = []
    if seg:
        g["segments"].append(seg)
    last_in = [f for f in fixes if _inside(f[1], f[2])]
    if last_in:
        t, la, lo, pid = last_in[-1]
        prof = _csv(f"{ERDDAP}/tabledap/{ds_id}.csv?depth,temperature,salinity"
                    f"&profile_id={urllib.parse.quote(pid)}&depth<={SURFACE_M:g}")
        def mean(k):
            v = [float(r[k]) for r in prof if r.get(k) not in (None, "", "NaN")]
            return round(sum(v) / len(v), 2) if v else None
        g["lastIn"] = {"time": int(t), "lat": round(la, 4), "lon": round(lo, 4),
                       "T": mean("temperature"), "S": mean("salinity")}
    return g


def spray_gliders(now=None):
    """{"box": [...], "gliders": [...], "source": ..., "url": ...}; gliders that fail are listed
    with a reason rather than dropped silently."""
    import time
    now = now or time.time()
    out = []
    for ds_id in candidates(now):
        try:
            g = spray(ds_id, now)
            if g:
                out.append(g)
        except Exception as exc:
            out.append({"name": ds_id.split("T")[0], "dataset": ds_id, "segments": [], "inBox": False,
                        "reason": f"could not be read ({type(exc).__name__})"})
    return {"box": list(SPRAY_BOX), "trackDays": TRACK_DAYS, "gliders": out, "source": SOURCE, "url": URL, "doi": DOI}


if __name__ == "__main__":
    import json
    print(json.dumps(spray_gliders(), indent=1)[:3000])

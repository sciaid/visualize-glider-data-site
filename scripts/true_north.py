"""
true_north.py - Turn a Slocum glider's depth-averaged current (m_water_vx, m_water_vy) from
magnetic to true north.

A Slocum computes these in its local mission coordinates, whose y axis points to MAGNETIC north, so
used as they are they are rotated by the magnetic declination (about 11 deg around the Antarctic
Peninsula and off Southern California). Checked in December 2026 on amlr06, amlr08 and chovy: at a
surfacing, (GPS fix - dead-reckoned position) / dive time is the change in the glider's current
estimate, in true coordinates; against the change in m_water_vx/vy it was rotated clockwise by
11.9, 11.4 and 14.1 deg (coherence 0.97-1.00).

Declination: World Magnetic Model through pygeomag (pip install pygeomag).
"""
from __future__ import annotations

import datetime as dt
import functools

import numpy as np


@functools.lru_cache(maxsize=1)
def _model():
    from pygeomag import GeoMag
    return GeoMag()


@functools.lru_cache(maxsize=4096)
def _decl(lat, lon, year):
    return float(_model().calculate(glat=lat, glon=lon, alt=0, time=year).d)


def declination(lat, lon, t):
    """Magnetic declination (deg, east positive) at positions and times (epoch s); 0.1 deg / 0.1 yr steps."""
    lat, lon, t = np.broadcast_arrays(*(np.atleast_1d(np.asarray(a, float)) for a in (lat, lon, t)))
    out = np.full(lat.shape, np.nan)
    for i in np.where(np.isfinite(lat) & np.isfinite(lon) & np.isfinite(t))[0]:
        d = dt.datetime.fromtimestamp(t[i], dt.timezone.utc)
        out[i] = _decl(round(lat[i], 1), round(lon[i], 1), round(d.year + d.timetuple().tm_yday / 365.25, 1))
    return out


def to_true(vx, vy, lat, lon, t):
    """(east, north) relative to true north from components relative to magnetic north."""
    a = np.radians(declination(lat, lon, t))
    vx, vy = np.asarray(vx, float), np.asarray(vy, float)
    return vx * np.cos(a) + vy * np.sin(a), vy * np.cos(a) - vx * np.sin(a)

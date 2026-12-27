#!/usr/bin/env python3
"""
compact_data.py - Make the curtain viewer's data files smaller for the published site.

    python scripts/compact_data.py viewer/data            # in the site build, just before rendering

Rewrites viewer/data/<deployment>.json in place. Meant for the site build only: the files in the
repository stay as build_site.py writes them (the viewer reads both forms).

Each array of measurements (32-bit numbers) becomes 16-bit steps: value = lo + step * n, n = 0..65534,
65535 = no data. lo and step cover the 0.1st to 99.9th percentile; the few values outside are kept
exactly in a separate list, so one spike does not coarsen the rest. An array is left as it was when
the largest rounding (step / 2) would exceed MAX_ERROR for that variable. The salinity copy among the
derived quantities is replaced by a pointer to the salinity variable when the two are identical.
"""
from __future__ import annotations

import base64
import json
import sys
from pathlib import Path

import numpy as np

# Largest rounding allowed (units of the variable), well below what the sensors resolve
MAX_ERROR = {"temperature": 2e-4, "salinity": 1e-4, "chlorophyll": 5e-4, "oxygen_concentration": 0.01,
             "cdom": 2e-3, "backscatter_700": 1e-7, "sigma": 1e-4, "theta": 2e-4, "sal": 1e-4,
             "x": 2e-3, "y": 2e-3, "depth": 0.02}                  # x, y in km; depth in m


def floats(b64):
    return np.frombuffer(base64.b64decode(b64), "<f4")


def _b64(a):
    return base64.b64encode(a.tobytes()).decode()


def pack(b64, max_error):
    """16-bit form of a base64 float32 array, or the array unchanged when it cannot hold max_error."""
    if not isinstance(b64, str):
        return b64
    a = floats(b64).astype("f8")
    ok = np.isfinite(a)
    if not ok.any():
        return b64
    lo, hi = np.percentile(a[ok], [0.1, 99.9])
    step = (hi - lo) / 65534 or 1.0
    if step / 2 > max_error:
        return b64
    out = ok & ((a < lo) | (a > hi))
    n = np.full(a.size, 65535, "<u2")
    m = ok & ~out
    n[m] = np.clip(np.round((a[m] - lo) / step), 0, 65534).astype("<u2")
    i = np.where(out)[0]
    return {"q": _b64(n), "lo": float(lo), "step": float(step), "i": _b64(i.astype("<u4")), "v": _b64(a[i].astype("<f4"))}


def unpack(p):
    """float32 values, as the viewer computes them (used to check the result)."""
    if isinstance(p, str):
        return floats(p)
    n = np.frombuffer(base64.b64decode(p["q"]), "<u2")
    a = np.where(n == 65535, np.nan, p["lo"] + p["step"] * n).astype("f4")
    a[np.frombuffer(base64.b64decode(p["i"]), "<u4")] = floats(p["v"])
    return a


def check(old, new, max_error, what):
    a, b = floats(old).astype("f8"), unpack(new).astype("f8")
    if a.size != b.size or (np.isfinite(a) != np.isfinite(b)).any():
        raise ValueError(f"{what}: missing values changed")
    ok = np.isfinite(a)
    # allow for the 32-bit rounding of the original numbers themselves
    lim = max_error * 1.001 + 1.2e-7 * np.abs(a[ok])
    if (np.abs(a[ok] - b[ok]) > lim).any():
        raise ValueError(f"{what}: off by up to {np.abs(a[ok] - b[ok]).max():g}")


def compact(D):
    def do(holder, key, name):
        old = holder[key]
        if isinstance(old, str):
            new = pack(old, MAX_ERROR[name])
            check(old, new, MAX_ERROR[name], name)
            holder[key] = new

    sal = next((v["data"] for v in D["vars"] if v["name"] == "salinity"), None)
    aux = D.get("aux") or {}
    if isinstance(aux.get("sal"), str) and aux["sal"] == sal:
        aux["sal"] = {"same": "salinity"}
    for v in D["vars"]:
        if v["name"] in MAX_ERROR:
            do(v, "data", v["name"])
    for k in ("sigma", "theta", "sal"):
        if aux.get(k):
            do(aux, k, k)
    S = D.get("samples")
    if S:                                                          # times and profile numbers stay exact
        for k in ("depth", "x", "y"):
            do(S, k, k)
        for j, v in enumerate(D["vars"]):
            if v["name"] in MAX_ERROR and S["vars"][j]:
                do(S["vars"], j, v["name"])
    return D


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    before = after = 0
    for p in sorted(Path(argv[0]).glob("*.json")):
        if p.name == "index.json" or p.name.endswith(".sat.json"):
            continue
        text = p.read_text(encoding="utf-8")
        try:
            new = json.dumps(compact(json.loads(text)), separators=(",", ":"))
        except Exception as exc:                                   # leave that file as it was
            print(f"  {p.name}: left as it is ({type(exc).__name__}: {exc})")
            new = text
        if len(new) < len(text):
            p.write_text(new, encoding="utf-8")
        before += len(text); after += min(len(new), len(text))
    print(f"viewer data: {before / 1e6:.0f} MB -> {after / 1e6:.0f} MB")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""
update_gliders.py - Everything that is built from the files the gliders send, in one run, for every
deployment folder in the active-gliders folder (gliders.local.json):

    python scripts/update_gliders.py

  1. echo_ad2.py --all       echosounder layer and memory      -> echo/
  2. solocam_tbd.py --all    camera images and free space      -> camera/
  3. glider_health.py --all  battery, hull, instruments, GPS   -> health/
  4. realtime_tbd.py --all   real-time curtain grids           -> realtime/
  5. tides_cats.py --all     tides along Antarctic tracks      -> tides/

Then commit echo/, camera/, health/, realtime/, tides/ and cache/ (GitHub Desktop) and push; the site
rebuilds on GitHub. One step failing does not stop the others.

Requirements: pip install dbdreader gsw numpy netCDF4 pygeomag pyTMD
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
STEPS = ["echo_ad2.py", "solocam_tbd.py", "glider_health.py", "realtime_tbd.py", "tides_cats.py"]


def main(argv=None):
    extra = list(argv if argv is not None else sys.argv[1:])     # e.g. --root "D:\\gliders"
    failed = []
    for step in STEPS:
        print(f"\n===== {step} =====", flush=True)
        r = subprocess.run([sys.executable, str(HERE / step), "--all"] + extra)
        if r.returncode:
            failed.append(step)
    print("\nDone." + (f" These steps failed: {', '.join(failed)}" if failed else
                       " Commit echo/, camera/, health/, realtime/, tides/ and cache/, then push."))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())

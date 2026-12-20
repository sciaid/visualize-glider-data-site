"""
active_gliders.py - Where the files coming off the gliders live, shared by echo_ad2.py and
solocam_tbd.py.

All files from one deployment go in one folder named exactly as the deployment is on the site
(glider-YYYYMMDD), under the active-gliders folder set in gliders.json (repository root):

    C:\\Claude_work\\PROJECTS\\Active gliders\\
        amlr06-20261121\\    .sbd/.tbd/.scd/.tcd, .ad2, logs ... (subfolders are fine)
        chovy-20261203\\

gliders.json:
    {"active_folder": "C:\\\\Claude_work\\\\PROJECTS\\\\Active gliders",
     "camera": {"chovy-20261203": {"disk_gb": 2000}}}        # optional per-deployment settings

`--all` in either script processes every deployment folder found there. When a glider is
recovered, move its folder out (e.g. to "Recovered gliders"); its site data stay as last built.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CONFIG = ROOT / "gliders.json"
NAME_RE = re.compile(r"^[A-Za-z0-9_]+-\d{8}$")


def load_config(path=CONFIG):
    p = Path(path)
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}


def deployments(folder=None, config=None):
    """[(deployment name, folder)] for every subfolder of the active-gliders folder named like a
    deployment (glider-YYYYMMDD). Other subfolders are reported and skipped."""
    cfg = config if config is not None else load_config()
    root = Path(folder or cfg.get("active_folder") or "")
    if not str(root) or not root.is_dir():
        raise SystemExit(f"active-gliders folder not found: '{root}' (set \"active_folder\" in {CONFIG.name} "
                         "or pass --root)")
    out = []
    for d in sorted(p for p in root.iterdir() if p.is_dir()):
        if NAME_RE.match(d.name):
            out.append((d.name, d))
        else:
            print(f"  ignoring folder '{d.name}': not named like a deployment (glider-YYYYMMDD)")
    if not out:
        print(f"no deployment folders in {root}")
    return out

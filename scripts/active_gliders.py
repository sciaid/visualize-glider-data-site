"""
active_gliders.py - Where the files coming off the gliders live, shared by echo_ad2.py and
solocam_tbd.py.

All files from one deployment go in one folder named exactly as the deployment is on the site
(glider-YYYYMMDD), under the active-gliders folder:

    C:\\path\\to\\Active gliders\\
        amlr06-20261121\\    .sbd/.tbd/.scd/.tcd, .ad2, logs ... (subfolders are fine)
        chovy-20261203\\

Settings come from two files in the repository root:
    gliders.json        shared settings, committed (battery capacities, per-deployment options)
    gliders.local.json  this computer only, NOT committed (.gitignore), so local folder names stay
                        out of the public repository:
                            {"active_folder": "C:\\\\path\\\\to\\\\Active gliders"}
Keys in gliders.local.json override gliders.json. --root on the command line overrides both.

`--all` in either script processes every deployment folder found there. When a glider is
recovered, move its folder out (e.g. to "Recovered gliders"); its site data stay as last built.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CONFIG = ROOT / "gliders.json"
LOCAL_CONFIG = ROOT / "gliders.local.json"      # not committed: local folder paths
NAME_RE = re.compile(r"^[A-Za-z0-9_]+-\d{8}$")


def _read(p):
    p = Path(p)
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}


def load_config(path=CONFIG, local=LOCAL_CONFIG):
    """gliders.json, with gliders.local.json (this computer only) laid over it key by key."""
    cfg = _read(path)
    for k, v in _read(local).items():
        cfg[k] = {**cfg[k], **v} if isinstance(v, dict) and isinstance(cfg.get(k), dict) else v
    return cfg


def deployments(folder=None, config=None):
    """[(deployment name, folder)] for every subfolder of the active-gliders folder named like a
    deployment (glider-YYYYMMDD). Other subfolders are reported and skipped."""
    cfg = config if config is not None else load_config()
    setting = folder or cfg.get("active_folder") or ""
    root = Path(setting)
    if not setting or not root.is_dir():
        raise SystemExit(
            (f"active-gliders folder not found: '{root}'.\n" if setting else "active-gliders folder not set.\n") + f"Create {LOCAL_CONFIG.name} in the repository folder "
            f"({ROOT}) containing\n"
            '    {"active_folder": "C:\\\\path\\\\to\\\\Active gliders"}\n'
            "(doubled backslashes), or pass --root. That file stays on this computer (not committed).")
    out = []
    for d in sorted(p for p in root.iterdir() if p.is_dir()):
        if NAME_RE.match(d.name):
            out.append((d.name, d))
        else:
            print(f"  ignoring folder '{d.name}': not named like a deployment (glider-YYYYMMDD)")
    if not out:
        print(f"no deployment folders in {root}")
    return out

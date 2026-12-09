"""Pre-flight check for the live demo: stdlib only, so it works before OpenCV is even imported.

check_demo_ready(root) returns a list of problems (empty list = ready). It reads the frozen
deployment json, then looks for the gallery session s1 (meta.csv and every crop it lists).
Nothing is opened, written or fitted here.
"""

import csv
import json
from pathlib import Path

# Same keys as visionid.live.REQUIRED_KEYS (a test keeps the two in sync; live is not imported
# here because it pulls in the image libraries).
REQUIRED_KEYS = ("pid", "measure", "candidate", "n_components", "threshold")
GALLERY_SESSION = "s1"


def check_demo_ready(root: Path) -> list[str]:
    root = Path(root)
    deploy = root / "reports" / "results" / "webcam_deployment.json"
    if not deploy.is_file():
        return [f"missing deployment file: {deploy}"]
    try:
        cfg = json.loads(deploy.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        return [f"cannot read deployment file {deploy}: {exc}"]
    if not isinstance(cfg, dict):
        return [f"deployment file {deploy} is not a json object"]
    missing = [k for k in REQUIRED_KEYS if k not in cfg]
    if missing:
        return [f"deployment file {deploy} is missing keys {missing}"]
    folder = root / "data" / "webcam" / str(cfg["pid"]) / GALLERY_SESSION
    meta = folder / "meta.csv"
    if not meta.is_file():
        return [f"missing gallery (run scripts/enroll.py first): {meta}"]
    try:
        with open(meta, encoding="utf-8", newline="") as f:
            rows = list(csv.DictReader(f))
        names = [f"{int(r['n']):03d}.png" for r in rows]
    except (OSError, ValueError, KeyError) as exc:
        return [f"cannot read {meta}: {exc}"]
    if not names:
        return [f"empty gallery: {meta}"]
    gone = [n for n in names if not (folder / n).is_file()]
    if gone:
        return [f"{len(gone)} gallery crops missing in {folder}, first: {gone[0]}"]
    return []

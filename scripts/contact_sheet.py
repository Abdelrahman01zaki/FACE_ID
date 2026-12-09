"""Contact sheet and capture-quality summary for one webcam session (read-only, no distances).

    python scripts/contact_sheet.py --session s3

Writes reports/figures/webcam_<id>_<session>_sheet.png (git-ignored: it contains faces).
"""

import argparse
import csv
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
TILE = 112
COLS = 8


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--id", default="p01", dest="pid")
    parser.add_argument("--session", required=True)
    args = parser.parse_args()

    folder = ROOT / "data" / "webcam" / args.pid / args.session
    if not (folder / "meta.csv").exists():
        raise SystemExit(f"no session found: {folder}")
    with open(folder / "meta.csv", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))

    tiles = []
    for r in rows:
        n = int(r["n"])
        img = cv2.imread(str(folder / f"{n:03d}.png"), cv2.IMREAD_GRAYSCALE)
        if img is None:
            raise SystemExit(f"missing crop {n} in {folder}")
        tile = cv2.resize(img, (TILE, TILE), interpolation=cv2.INTER_AREA)
        cv2.putText(tile, str(n), (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, 0, 3)
        cv2.putText(tile, str(n), (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, 255, 1)
        tiles.append(tile)
    while len(tiles) % COLS:
        tiles.append(np.zeros((TILE, TILE), dtype=np.uint8))
    sheet = np.vstack([np.hstack(tiles[i : i + COLS]) for i in range(0, len(tiles), COLS)])

    out = ROOT / "reports" / "figures" / f"webcam_{args.pid}_{args.session}_sheet.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out), sheet)

    widths = np.array([int(r["box_w"]) for r in rows])
    means = np.array([float(r["crop_mean"]) for r in rows])
    order = np.argsort(widths)
    print(f"session {args.pid}/{args.session}: {len(rows)} crops")
    print(f"Haar box width  min/median/max = {widths.min()}/{int(np.median(widths))}/{widths.max()}")
    print(f"crop mean       min/median/max = {means.min():.0f}/{np.median(means):.0f}/{means.max():.0f}")
    small = ", ".join(f"#{rows[i]['n']}={widths[i]}" for i in order[:3])
    large = ", ".join(f"#{rows[i]['n']}={widths[i]}" for i in order[-3:])
    print(f"3 narrowest boxes: {small}")
    print(f"3 widest boxes:    {large}")
    print(f"saved {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()

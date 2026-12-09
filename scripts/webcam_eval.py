"""Webcam verification, following reports/webcam_protocol.md.

    python scripts/webcam_eval.py select   # s1 gallery, s2 validation, ORL: choose and freeze
    python scripts/webcam_eval.py test     # s3, ONCE, with the frozen choices

Face crops are read from data/webcam (git-ignored). Only distances and rates are written to
reports/results/, never images or models.
"""

import argparse
import csv
import json
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from visionid.data import load_faces, open_set_split  # noqa: E402
from visionid.enroll_utils import crop_box_with_margin, validate_id, validate_session  # noqa: E402
from visionid.preprocessing import preprocess_face_bgr, preprocess_images  # noqa: E402
from visionid.verify import evaluate, select_config  # noqa: E402

WEBCAM_ROOT = ROOT / "data" / "webcam"
RES_DIR = ROOT / "reports" / "results"
SELECTION = RES_DIR / "webcam_selection.json"
TEST_RESULT = RES_DIR / "webcam_test.json"
MARGIN = 0.10
SPLIT_SEED = 0
PRIMARY = "mahcosine"
MEASURES = (PRIMARY, "euclidean")


def load_session(pid, session):
    """Re-crop every stored crop to MARGIN around the Haar box, then preprocess (4096 values)."""
    validate_id(pid)
    validate_session(session)
    folder = WEBCAM_ROOT / pid / session
    if not (folder / "meta.csv").exists():
        raise SystemExit(f"no session found: {folder}")
    with open(folder / "meta.csv", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise SystemExit(f"empty meta.csv: {folder}")
    feats = []
    for r in rows:
        crop = cv2.imread(str(folder / f"{int(r['n']):03d}.png"), cv2.IMREAD_GRAYSCALE)
        if crop is None:
            raise SystemExit(f"missing crop {r['n']} in {folder}")
        box = (
            int(r["box_x"]) - int(r["crop_x0"]),
            int(r["box_y"]) - int(r["crop_y0"]),
            int(r["box_w"]),
            int(r["box_h"]),
        )
        x0, y0, x1, y1 = crop_box_with_margin(crop.shape, box, MARGIN)
        feats.append(preprocess_face_bgr(crop[y0:y1, x0:x1]))
    return np.stack(feats)


def load_orl():
    """ORL known-train (PCA fit), unknown_val and unknown_test people (impostors), seed 0 split."""
    images, y = load_faces()
    X = preprocess_images(images)
    s = open_set_split(y, seed=SPLIT_SEED)
    return X[s["train"]], X[s["unknown_val"]], X[s["unknown_test"]]


def cmd_select(pid):
    if SELECTION.exists():
        raise SystemExit(f"selection already frozen: {SELECTION}")
    orl_train, imp_val, _ = load_orl()
    gallery = load_session(pid, "s1")
    genuine = load_session(pid, "s2")
    print(f"gallery s1={len(gallery)}  genuine s2={len(genuine)}  ORL impostors={len(imp_val)}")
    out = {
        "pid": pid,
        "split_seed": SPLIT_SEED,
        "margin": MARGIN,
        "primary": PRIMARY,
        "n_gallery": int(len(gallery)),
        "n_genuine_val": int(len(genuine)),
        "n_impostor_val": int(len(imp_val)),
        "configs": {},
    }
    for measure in MEASURES:
        cfg = select_config(orl_train, gallery, genuine, imp_val, measure)
        out["configs"][measure] = cfg
        print(
            f"\n{measure}: candidate={cfg['candidate']} n_components={cfg['n_components']} "
            f"threshold={cfg['threshold']:.4f}\n"
            f"  validation AUROC={cfg['val_AUROC']:.4f}  FRR={cfg['val_FRR']:.3f}  "
            f"FAR={cfg['val_FAR']:.3f}  (FAR vs ORL impostors: optimistic)"
        )
        for cand in ("A", "B"):
            line = "  ".join(
                f"{k.split('-')[1]}:{v:.3f}" for k, v in cfg["grid_AUROC"].items() if k[0] == cand
            )
            print(f"  AUROC grid {cand}  {line}")
    RES_DIR.mkdir(parents=True, exist_ok=True)
    SELECTION.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nsaved {SELECTION.relative_to(ROOT)}  (frozen: the script refuses to run select again)")


def cmd_test(pid):
    if not SELECTION.exists():
        raise SystemExit("run 'select' first")
    if TEST_RESULT.exists():
        raise SystemExit(f"test already run once, refusing to run again: {TEST_RESULT}")
    sel = json.loads(SELECTION.read_text(encoding="utf-8"))
    if sel["pid"] != pid:
        raise SystemExit(f"selection was made for {sel['pid']}, not {pid}")
    orl_train, _, imp_test = load_orl()
    gallery = load_session(pid, "s1")
    if len(gallery) != sel["n_gallery"]:
        raise SystemExit("gallery size changed since selection")
    genuine = load_session(pid, "s3")
    results = {
        m: evaluate(sel["configs"][m], orl_train, gallery, genuine, imp_test) for m in MEASURES
    }
    RES_DIR.mkdir(parents=True, exist_ok=True)
    TEST_RESULT.write_text(json.dumps({"pid": pid, "results": results}, indent=2), encoding="utf-8")
    print(f"s3 genuine={len(genuine)}  ORL impostors={len(imp_test)}  (test, used once)")
    for m, r in results.items():
        tag = "PRIMARY" if m == PRIMARY else "baseline"
        print(
            f"\n{m} [{tag}]: candidate={r['candidate']} n_components={r['n_components']} "
            f"threshold={r['threshold']:.4f}\n"
            f"  FRR={r['FRR']:.3f}  FAR={r['FAR']:.3f} (vs ORL impostors: optimistic)  "
            f"AUROC={r['AUROC']:.4f}\n"
            f"  genuine distance min/median/max = {r['genuine_distance']['min']:.3f}/"
            f"{r['genuine_distance']['median']:.3f}/{r['genuine_distance']['max']:.3f}\n"
            f"  impostor distance min/median/max = {r['impostor_distance']['min']:.3f}/"
            f"{r['impostor_distance']['median']:.3f}/{r['impostor_distance']['max']:.3f}"
        )
    print(f"\nsaved {TEST_RESULT.relative_to(ROOT)}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["select", "test"])
    parser.add_argument("--id", default="p01", dest="pid")
    args = parser.parse_args()
    if args.stage == "select":
        cmd_select(args.pid)
    else:
        cmd_test(args.pid)


if __name__ == "__main__":
    main()

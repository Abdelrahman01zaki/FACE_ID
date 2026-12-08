"""Enroll webcam face crops for one pseudonymous person and one session.

Saves grayscale crops (no resize, no equalization) and a meta.csv per session.
Full frames are never saved. Keys: SPACE = start capture, q = quit.
"""

import argparse
import csv
import statistics
import sys
import time
from pathlib import Path
from typing import TextIO

import cv2

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from visionid.enroll_utils import (  # noqa: E402
    MAX_INDEX,
    crop_box_with_margin,
    crop_path,
    make_session_dir,
    should_capture,
    validate_id,
    validate_session,
)

WINDOW = "enroll"
CAMERA_INDEX = 0
MARGIN = 0.25
HAAR_SCALE = 1.1
HAAR_NEIGHBORS = 5
HAAR_MIN_SIZE = (80, 80)
META_HEADER = [
    "n", "frame_idx", "box_x", "box_y", "box_w", "box_h",
    "crop_x0", "crop_y0", "crop_x1", "crop_y1",
    "frame_w", "frame_h", "crop_mean",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--id", required=True, dest="pid", help="pseudonym, e.g. p01")
    parser.add_argument("--session", required=True, help="session label, e.g. s1")
    parser.add_argument("--n", type=int, default=40, help="crops to save")
    parser.add_argument("--every", type=int, default=5, help="consider every Nth frame")
    parser.add_argument("--max-frames", type=int, default=1500, help="safety cap")
    parser.add_argument("--root", type=Path, default=ROOT / "data" / "webcam")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    pid = validate_id(args.pid)
    session = validate_session(args.session)
    if not 1 <= args.n <= MAX_INDEX:
        raise SystemExit(f"--n must be in 1..{MAX_INDEX}")
    if args.every < 1 or args.max_frames < 1:
        raise SystemExit("--every and --max-frames must be >= 1")
    session_dir = args.root / pid / session
    if session_dir.exists():
        raise SystemExit(f"session exists, refusing to overwrite: {session_dir}")

    path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    cascade = cv2.CascadeClassifier(path)
    if cascade.empty():
        raise SystemExit(f"could not load cascade: {path}")
    cap = cv2.VideoCapture(CAMERA_INDEX, cv2.CAP_MSMF)
    if not cap.isOpened():
        raise SystemExit("camera failed to open")

    meta_file: TextIO | None = None
    writer = None
    capturing = False
    saved = 0
    seen = 0
    zero = 0
    multi = 0
    widths: list[int] = []
    means: list[float] = []
    t0 = 0.0
    print("Move your head slowly (small turns left/right/up/down) while capturing.")
    print("SPACE = start capture, q = quit. Click the video window first.")
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                print("camera read failed")
                break
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = cascade.detectMultiScale(
                gray, HAAR_SCALE, HAAR_NEIGHBORS, minSize=HAAR_MIN_SIZE
            )
            n_faces = len(faces)

            if capturing and writer is not None and meta_file is not None:
                if n_faces == 0:
                    zero += 1
                elif n_faces > 1:
                    multi += 1
                if should_capture(seen, args.every, n_faces):
                    x, y, w, h = (int(v) for v in faces[0])
                    x0, y0, x1, y1 = crop_box_with_margin(gray.shape, (x, y, w, h), MARGIN)
                    crop = gray[y0:y1, x0:x1]
                    saved += 1
                    if not cv2.imwrite(str(crop_path(args.root, pid, session, saved)), crop):
                        raise SystemExit("cv2.imwrite failed")
                    mean = float(crop.mean())
                    widths.append(x1 - x0)
                    means.append(mean)
                    writer.writerow(
                        [saved, seen, x, y, w, h, x0, y0, x1, y1,
                         gray.shape[1], gray.shape[0], f"{mean:.1f}"]
                    )
                    meta_file.flush()
                seen += 1
                if saved >= args.n or seen >= args.max_frames:
                    break

            for fx, fy, fw, fh in faces:
                cv2.rectangle(frame, (fx, fy), (fx + fw, fy + fh), (0, 255, 0), 2)
            if capturing:
                label = f"saved {saved}/{args.n}  faces={n_faces}"
            else:
                label = f"PREVIEW faces={n_faces} | SPACE start, q quit"
            cv2.putText(frame, label, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            cv2.imshow(WINDOW, frame)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key == ord(" ") and not capturing:
                make_session_dir(args.root, pid, session)
                meta_file = open(session_dir / "meta.csv", "w", newline="", encoding="utf-8")
                writer = csv.writer(meta_file)
                writer.writerow(META_HEADER)
                capturing = True
                t0 = time.perf_counter()
    finally:
        if meta_file is not None:
            meta_file.close()
        cap.release()
        cv2.destroyAllWindows()

    if not capturing:
        print("nothing saved")
        return
    elapsed = time.perf_counter() - t0
    status = "COMPLETE" if saved >= args.n else "INCOMPLETE (session dir stays and blocks this label)"
    print(f"{status}: saved={saved}/{args.n} frames_seen={seen} zero_face={zero} multi_face={multi}")
    print(f"elapsed={elapsed:.1f}s effective_fps={seen / elapsed:.1f}")
    if widths:
        print(
            f"crop_width min/median/max={min(widths)}/{statistics.median(widths):.0f}/{max(widths)} "
            f"crop_mean min/max={min(means):.0f}/{max(means):.0f}"
        )


if __name__ == "__main__":
    main()

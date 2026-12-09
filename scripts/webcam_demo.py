"""Live webcam demo: "is this p01?" with the frozen deployment threshold (Amendment 4).

    python scripts/webcam_demo.py

Keys: q = quit. Nothing is saved: no frames, no crops, no model. PCA is fitted at start from the
ORL known-train images (candidate A) and the gallery is the s1 crops, as in webcam_eval/deploy.
No accuracy is claimed for this demo.
"""

import argparse
import sys
import time
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from visionid.live import LiveVerifier, load_deployment  # noqa: E402
from visionid.preflight import check_demo_ready  # noqa: E402
from visionid.verify import fit_pca  # noqa: E402

sys.path.insert(0, str(ROOT / "scripts"))
import webcam_eval as ev  # noqa: E402

WINDOW = "VisionID demo (q = quit)"
CAMERA_INDEX = 0
HAAR_SCALE = 1.1
HAAR_NEIGHBORS = 5
HAAR_MIN_SIZE = (80, 80)
SMOOTH_WINDOW = 5
GREEN, RED, GRAY = (0, 200, 0), (0, 0, 255), (160, 160, 160)


def build_verifier():
    cfg = load_deployment(ev.RES_DIR / "webcam_deployment.json")
    orl_train, _, _ = ev.load_orl()
    gallery = ev.load_session(cfg["pid"], "s1")
    pca = fit_pca(cfg["candidate"], orl_train, gallery)
    print(f"{cfg['pid']}: measure={cfg['measure']} candidate={cfg['candidate']} "
          f"n_components={cfg['n_components']} threshold={cfg['threshold']:.4f} gallery={len(gallery)}")
    return LiveVerifier(pca, cfg["n_components"], gallery, cfg["measure"], cfg["threshold"],
                        cfg["pid"], margin=ev.MARGIN, window=SMOOTH_WINDOW)


def draw(frame, r, thr, fps, shown):
    for x, y, w, h in r.others:
        cv2.rectangle(frame, (x, y), (x + w, y + h), GRAY, 1)
        cv2.putText(frame, "not evaluated", (x, y - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.45, GRAY, 1)
    if r.box is not None:
        x, y, w, h = r.box
        color = GREEN if r.accepted else RED
        cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
        cv2.putText(frame, shown if r.accepted else r.label, (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2)
        info = f"d={r.distance:.3f}  median={r.smoothed:.3f}  thr={thr:.3f}"
    else:
        info = f"No face  thr={thr:.3f}"
    cv2.putText(frame, f"{info}  faces={r.n_faces}  fps={fps:.1f}", (10, 25),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name", default=None,
                        help="name shown on screen instead of the pseudonym (never saved)")
    args = parser.parse_args()
    problems = check_demo_ready(ROOT)
    if problems:
        raise SystemExit("demo is not ready:\n  " + "\n  ".join(problems))
    verifier = build_verifier()
    shown = args.name or verifier.pid
    cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    if cascade.empty():
        raise SystemExit("could not load Haar cascade")
    cap = cv2.VideoCapture(CAMERA_INDEX, cv2.CAP_MSMF)
    if not cap.isOpened():
        raise SystemExit("camera failed to open")
    frames = faces_frames = accepted = multi = 0
    fps, t_prev = 0.0, time.perf_counter()
    t0 = t_prev
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                print("camera read failed")
                break
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = cascade.detectMultiScale(gray, HAAR_SCALE, HAAR_NEIGHBORS, minSize=HAAR_MIN_SIZE)
            r = verifier.step(gray, faces)
            frames += 1
            faces_frames += r.n_faces > 0
            multi += r.n_faces > 1
            accepted += r.accepted
            now = time.perf_counter()
            fps = 0.9 * fps + 0.1 * (1.0 / max(now - t_prev, 1e-6)) if frames > 1 else 0.0
            t_prev = now
            draw(frame, r, verifier.threshold, fps, shown)
            cv2.imshow(WINDOW, frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    except KeyboardInterrupt:
        print("stopped with Ctrl+C")
    finally:
        cap.release()
        cv2.destroyAllWindows()
    elapsed = time.perf_counter() - t0
    print(f"frames={frames} with_face={faces_frames} multi_face={multi} accepted={accepted} "
          f"elapsed={elapsed:.1f}s mean_fps={frames / max(elapsed, 1e-6):.1f}")
    print("console summary of one demo run, not an accuracy measurement")


if __name__ == "__main__":
    main()

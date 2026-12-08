"""Measure webcam backends and Haar detection. Saves nothing to disk."""

import time

import cv2

N_FRAMES = 60
BACKENDS = {"DSHOW": cv2.CAP_DSHOW, "MSMF": cv2.CAP_MSMF, "ANY": cv2.CAP_ANY}


def check(name: str, backend: int, cascade: cv2.CascadeClassifier) -> None:
    start = time.perf_counter()
    cap = cv2.VideoCapture(0, backend)
    try:
        ok, frame = cap.read() if cap.isOpened() else (False, None)
        if not ok:
            print(f"{name}: FAILED")
            return
        first = time.perf_counter() - start

        start = time.perf_counter()
        read = sum(cap.read()[0] for _ in range(N_FRAMES))
        fps = read / (time.perf_counter() - start)

        counts = {"0": 0, "1": 0, "2+": 0}
        brightness = []
        for _ in range(N_FRAMES):
            ok, frame = cap.read()
            if not ok:
                continue
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            brightness.append(gray.mean())
            faces = cascade.detectMultiScale(gray, 1.1, 5, minSize=(80, 80))
            counts["2+" if len(faces) > 1 else str(len(faces))] += 1
            for x, y, w, h in faces:
                cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
            cv2.imshow(name, frame)
            cv2.waitKey(1)

        mean = sum(brightness) / len(brightness) if brightness else float("nan")
        size = f"{frame.shape[1]}x{frame.shape[0]}" if frame is not None else "?"
        print(
            f"{name}: size={size} first_frame={first:.2f}s fps={fps:.1f} "
            f"brightness={mean:.0f} faces={counts}"
        )
    finally:
        cap.release()
        cv2.destroyAllWindows()


def main() -> None:
    path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    cascade = cv2.CascadeClassifier(path)
    if cascade.empty():
        raise SystemExit(f"could not load cascade: {path}")
    for name, backend in BACKENDS.items():
        check(name, backend, cascade)


if __name__ == "__main__":
    main()

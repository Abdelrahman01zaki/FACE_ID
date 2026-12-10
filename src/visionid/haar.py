"""Haar face detector for the web app (v1.1), same parameters as scripts/webcam_demo.py.

A test compares the three constants with the demo script so they cannot drift apart.
One cascade object is shared and every call takes a lock: forum reports say detectMultiScale is
not thread-safe on a shared instance (secondary sources, not the OpenCV docs).
"""

import threading
from pathlib import Path
from typing import Callable

import cv2
import numpy as np

from visionid.live import Box

HAAR_SCALE = 1.1
HAAR_NEIGHBORS = 5
HAAR_MIN_SIZE = (80, 80)
CASCADE_NAME = "haarcascade_frontalface_default.xml"

Detector = Callable[[np.ndarray], list[Box]]


def cascade_path() -> Path:
    return Path(cv2.__file__).resolve().parent / "data" / CASCADE_NAME


def make_detector(path: Path | None = None) -> Detector:
    """gray frame -> list of (x, y, w, h). Fails loudly if the cascade is missing or empty."""
    cascade_file = Path(path) if path is not None else cascade_path()
    if not cascade_file.is_file():
        raise FileNotFoundError(f"Haar cascade not found: {cascade_file}")
    try:
        cascade = cv2.CascadeClassifier(str(cascade_file))
    except (cv2.error, SystemError) as exc:
        # MEASURED: an existing but invalid file raises here (SystemError caused by cv2.error)
        raise RuntimeError(f"Haar cascade could not be loaded: {cascade_file}") from exc
    if cascade.empty():
        raise RuntimeError(f"Haar cascade could not be loaded: {cascade_file}")
    lock = threading.Lock()

    def detect(gray: np.ndarray) -> list[Box]:
        with lock:
            faces = cascade.detectMultiScale(gray, HAAR_SCALE, HAAR_NEIGHBORS, minSize=HAAR_MIN_SIZE)
        return [(int(f[0]), int(f[1]), int(f[2]), int(f[3])) for f in faces]

    return detect

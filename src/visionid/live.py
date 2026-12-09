"""Live verification logic for the webcam demo (no camera, no drawing here, so it is testable).

Per frame: pick the LARGEST Haar box (DESIGN), crop it with the same margin as the evaluation,
preprocess it exactly like the stored crops, score it as the distance to the nearest gallery crop
(same `nn_scores` as webcam_eval/webcam_deploy), then smooth the distance with the median of the
last few frames (DESIGN; the window length is a GUESS) and compare it with the frozen threshold.
Accept iff smoothed distance <= threshold (same rule as `openset`). The buffer is cleared when no
face is found, so a decision never carries over from one appearance to the next.
"""

import json
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from visionid.enroll_utils import crop_box_with_margin
from visionid.features import PCA
from visionid.preprocessing import preprocess_face_bgr
from visionid.verify import nn_scores

Box = tuple[int, int, int, int]
REQUIRED_KEYS = ("pid", "measure", "candidate", "n_components", "threshold")


def largest_box(faces: Sequence[Sequence[int]] | np.ndarray) -> Box | None:
    """Largest (x, y, w, h) by area; the first one wins a tie. None if there is no face.
    OpenCV returns an empty tuple when it finds nothing, so only len() is used."""
    if len(faces) == 0:
        return None
    boxes = [tuple(int(v) for v in f) for f in faces]
    best = max(range(len(boxes)), key=lambda i: (boxes[i][2] * boxes[i][3], -i))
    x, y, w, h = boxes[best]
    return x, y, w, h


def probe_vector(gray: np.ndarray, box: Box, margin: float) -> np.ndarray:
    """One face (box in a grayscale frame) -> (4096,) vector: crop with margin, preprocess.

    Shared by the webcam demo and the web app so both score exactly the same pixels.
    """
    x0, y0, x1, y1 = crop_box_with_margin(gray.shape, box, margin)
    return preprocess_face_bgr(gray[y0:y1, x0:x1])


class MedianSmoother:
    """Median of the last `window` distances."""

    def __init__(self, window: int = 5) -> None:
        if window < 1:
            raise ValueError("window must be >= 1")
        self._buf: deque[float] = deque(maxlen=window)

    def update(self, distance: float) -> float:
        self._buf.append(float(distance))
        return float(np.median(np.fromiter(self._buf, dtype=float)))

    def reset(self) -> None:
        self._buf.clear()

    def __len__(self) -> int:
        return len(self._buf)


def load_deployment(path: Path) -> dict[str, Any]:
    """Read the frozen deployment json and check that every field the demo needs is there."""
    cfg = json.loads(Path(path).read_text(encoding="utf-8"))
    missing = [k for k in REQUIRED_KEYS if k not in cfg]
    if missing:
        raise ValueError(f"deployment file {path} is missing {missing}")
    return cfg


@dataclass
class FrameResult:
    n_faces: int
    box: Box | None
    others: list[Box] = field(default_factory=list)
    distance: float | None = None
    smoothed: float | None = None
    accepted: bool = False
    label: str = "No face"


class LiveVerifier:
    def __init__(
        self,
        pca: PCA,
        n_components: int,
        gallery: np.ndarray,
        measure: str,
        threshold: float,
        pid: str,
        margin: float = 0.10,
        window: int = 5,
    ) -> None:
        self.pca = pca
        self.n_components = int(n_components)
        self.gallery = gallery
        self.measure = measure
        self.threshold = float(threshold)
        self.pid = pid
        self.margin = margin
        self.smoother = MedianSmoother(window)

    def score(self, gray: np.ndarray, box: Box) -> float:
        """Distance of one face (box in a grayscale frame) to the nearest gallery crop."""
        probe = probe_vector(gray, box, self.margin)
        d = nn_scores(self.pca, self.n_components, self.gallery, probe[None, :], self.measure)
        return float(d[0])

    def step(self, gray: np.ndarray, faces: Sequence[Sequence[int]] | np.ndarray) -> FrameResult:
        box = largest_box(faces)
        if box is None:
            self.smoother.reset()
            return FrameResult(n_faces=0, box=None)
        others = [b for b in (tuple(int(v) for v in f) for f in faces) if b != box]
        d = self.score(gray, box)
        ds = self.smoother.update(d)
        accepted = ds <= self.threshold
        return FrameResult(
            n_faces=len(faces),
            box=box,
            others=[(o[0], o[1], o[2], o[3]) for o in others],
            distance=d,
            smoothed=ds,
            accepted=accepted,
            label=self.pid if accepted else "Unknown",
        )

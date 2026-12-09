"""Multi-person live verification for the local web app (v1.1). No camera and no web code here.

Same pipeline as `visionid.live` (largest Haar box, crop with margin, preprocess, PCA, distance to
the nearest stored crop with `nn_scores`). DESIGN, not tuned on any data: the distance to every
enrolled person is smoothed on its own (median of the last `window` frames), and the person with
the smallest smoothed distance is accepted iff that distance is <= threshold.

The threshold comes from the ONE-person webcam calibration (reports/results/webcam_deployment.json).
It is NOT calibrated for several people, and no accuracy is claimed for several people.

`nn_scores` mutates the shared PCA (set_n_components), and the galleries can change while frames
arrive, so every public method that touches the PCA or the state takes one lock.
"""

import threading
from dataclasses import dataclass, field
from typing import Mapping, Sequence

import numpy as np

from visionid.features import PCA
from visionid.live import Box, MedianSmoother, largest_box, probe_vector
from visionid.people import FEATURE_DIM
from visionid.verify import nn_scores


@dataclass
class MultiResult:
    n_faces: int
    box: Box | None
    others: list[Box] = field(default_factory=list)
    n_people: int = 0
    distances: dict[str, float] = field(default_factory=dict)
    smoothed: dict[str, float] = field(default_factory=dict)
    best_id: str | None = None
    best_smoothed: float | None = None
    accepted: bool = False
    person_id: str | None = None


class MultiVerifier:
    def __init__(
        self,
        pca: PCA,
        n_components: int,
        measure: str,
        threshold: float,
        margin: float = 0.10,
        window: int = 5,
    ) -> None:
        if n_components < 1:
            raise ValueError("n_components must be >= 1")
        if window < 1:
            raise ValueError("window must be >= 1")
        if not np.isfinite(threshold):
            raise ValueError("threshold must be finite")
        self.pca = pca
        self.n_components = int(n_components)
        self.measure = measure
        self.threshold = float(threshold)
        self.margin = margin
        self.window = int(window)
        self._galleries: dict[str, np.ndarray] = {}
        self._smoothers: dict[str, MedianSmoother] = {}
        self._lock = threading.RLock()

    def set_galleries(self, galleries: Mapping[str, np.ndarray]) -> None:
        """Replace all galleries ({id: (n, 4096)}) and clear every smoothing buffer.

        Everything is validated first; if anything is wrong the current state is kept.
        """
        checked: dict[str, np.ndarray] = {}
        for pid, g in galleries.items():
            arr = np.asarray(g, dtype=np.float32)
            if arr.ndim != 2 or arr.shape[1] != FEATURE_DIM or len(arr) == 0:
                raise ValueError(f"gallery of {pid!r} must have shape (n, {FEATURE_DIM}), n >= 1")
            if not np.all(np.isfinite(arr)):
                raise ValueError(f"gallery of {pid!r} contains NaN or infinity")
            checked[str(pid)] = arr
        with self._lock:
            self._galleries = checked
            self._smoothers = {pid: MedianSmoother(self.window) for pid in checked}

    def person_ids(self) -> list[str]:
        with self._lock:
            return sorted(self._galleries)

    def reset(self) -> None:
        """Forget the last frames of every person (the galleries stay)."""
        with self._lock:
            self._reset_smoothers()

    def _reset_smoothers(self) -> None:
        for smoother in self._smoothers.values():
            smoother.reset()

    def step(self, gray: np.ndarray, faces: Sequence[Sequence[int]] | np.ndarray) -> MultiResult:
        with self._lock:
            n_people = len(self._galleries)
            box = largest_box(faces)
            if box is None:
                self._reset_smoothers()
                return MultiResult(n_faces=0, box=None, n_people=n_people)
            others_raw = [b for b in (tuple(int(v) for v in f) for f in faces) if b != box]
            result = MultiResult(
                n_faces=len(faces),
                box=box,
                others=[(o[0], o[1], o[2], o[3]) for o in others_raw],
                n_people=n_people,
            )
            if not self._galleries:
                return result
            probe = probe_vector(gray, box, self.margin)[None, :]
            for pid, gallery in self._galleries.items():
                d = float(nn_scores(self.pca, self.n_components, gallery, probe, self.measure)[0])
                result.distances[pid] = d
                result.smoothed[pid] = self._smoothers[pid].update(d)
            best_id = min(result.smoothed, key=lambda p: (result.smoothed[p], p))
            result.best_id = best_id
            result.best_smoothed = result.smoothed[best_id]
            result.accepted = result.best_smoothed <= self.threshold
            result.person_id = best_id if result.accepted else None
            return result

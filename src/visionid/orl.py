"""ORL reference data shared by the webcam scripts and the web app (no camera needed).

The PCA is always fitted on the ORL known-train images and stays fixed (design decision).
The ORL unknown people serve as impostors. Split seed and crop margin are frozen values from
reports/webcam_protocol.md; do not change them without a new dated amendment.
"""

import numpy as np

from visionid.data import load_faces, open_set_split
from visionid.preprocessing import preprocess_images

CROP_MARGIN = 0.10
SPLIT_SEED = 0


def orl_reference(
    images: np.ndarray, y: np.ndarray, seed: int = SPLIT_SEED
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Preprocess ORL images and return (known-train, unknown_val, unknown_test) features."""
    X = preprocess_images(images)
    s = open_set_split(y, seed=seed)
    return X[s["train"]], X[s["unknown_val"]], X[s["unknown_test"]]


def load_orl() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Same three arrays from the real ORL data (scikit-learn downloads it on first use)."""
    images, y = load_faces()
    return orl_reference(images, y)

"""Privacy guard: no image, array, model file or data folder may be tracked by git.

Only the numbered report figures (reports/figures/NN_name.png) are allowed.
Webcam files live in data/ and models/ and must stay out of the repository.
"""

import re
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SENSITIVE = re.compile(
    r"\.(jpe?g|png|bmp|gif|tiff?|webp|npy|npz|joblib|pkl|pickle|h5|onnx|ipynb)$", re.IGNORECASE
)
ALLOWED = re.compile(r"^reports/figures/\d{2}_[^/]+\.png$")
FORBIDDEN_DIRS = ("data/", "models/")


def tracked_files() -> list[str]:
    out = subprocess.run(
        ["git", "ls-files"], cwd=ROOT, capture_output=True, text=True, check=True
    )
    return out.stdout.splitlines()


@pytest.mark.skipif(
    shutil.which("git") is None or not (ROOT / ".git").exists(), reason="not a git checkout"
)
def test_no_images_models_or_data_are_tracked():
    bad = [
        f
        for f in tracked_files()
        if f.startswith(FORBIDDEN_DIRS) or (SENSITIVE.search(f) and not ALLOWED.match(f))
    ]
    assert bad == [], bad

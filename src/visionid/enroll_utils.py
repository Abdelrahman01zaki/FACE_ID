"""Pure helpers for webcam enrollment: validation, naming, cropping, sampling.

No camera and no OpenCV here, so everything can be unit-tested on paper.
"""

import re
from pathlib import Path

# re.fullmatch (not re.match + "$"): "$" also matches before a trailing newline.
_ID = re.compile(r"p\d{2}")
_SESSION = re.compile(r"s[1-9]")

MAX_INDEX = 999


def validate_id(pid: str) -> str:
    """Pseudonym only: 'p' + two digits (p01 ... p99). Rejects real names and paths."""
    if not _ID.fullmatch(pid):
        raise ValueError(f"id must look like 'p01', got {pid!r}")
    return pid


def validate_session(session: str) -> str:
    """Session label: 's1' ... 's9'. Which session is gallery/val/test is decided elsewhere."""
    if not _SESSION.fullmatch(session):
        raise ValueError(f"session must look like 's1', got {session!r}")
    return session


def crop_box_with_margin(
    frame_shape: tuple[int, ...],
    box: tuple[int, int, int, int],
    margin: float = 0.25,
) -> tuple[int, int, int, int]:
    """Haar box (x, y, w, h) grown by `margin` of w and h, clipped to the frame.

    Returns (x0, y0, x1, y1) as slice bounds: frame[y0:y1, x0:x1].
    """
    if margin < 0:
        raise ValueError("margin must be >= 0")
    height, width = frame_shape[0], frame_shape[1]
    x, y, w, h = box
    if w <= 0 or h <= 0:
        raise ValueError("box must have positive width and height")
    dx = round(w * margin)
    dy = round(h * margin)
    x0 = max(0, x - dx)
    y0 = max(0, y - dy)
    x1 = min(width, x + w + dx)
    y1 = min(height, y + h + dy)
    if x1 <= x0 or y1 <= y0:
        raise ValueError("box lies outside the frame")
    return x0, y0, x1, y1


def crop_path(root: Path, pid: str, session: str, n: int) -> Path:
    """root/<id>/<session>/NNN.png, with 1 <= n <= 999."""
    validate_id(pid)
    validate_session(session)
    if not 1 <= n <= MAX_INDEX:
        raise ValueError(f"index must be in 1..{MAX_INDEX}, got {n}")
    return Path(root) / pid / session / f"{n:03d}.png"


def should_capture(frame_idx: int, every: int, n_faces: int) -> bool:
    """Save a frame only every `every` frames AND only if Haar found exactly one face."""
    if every < 1:
        raise ValueError("every must be >= 1")
    return n_faces == 1 and frame_idx % every == 0


def make_session_dir(root: Path, pid: str, session: str) -> Path:
    """Create root/<id>/<session>. Refuses to reuse an existing session (no overwrite)."""
    validate_id(pid)
    validate_session(session)
    path = Path(root) / pid / session
    path.mkdir(parents=True, exist_ok=False)
    return path

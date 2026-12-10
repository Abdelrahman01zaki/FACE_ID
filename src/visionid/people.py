"""Local people store for the web app (v1.1): one folder per enrolled person under a root.

    root/<id>/meta.json     display name, consent record, creation time, number of crops
    root/<id>/gallery.npy   (n, 4096) float32 flattened 64x64 preprocessed faces (as in the CLI demo).
                            This is the face itself: biometric data, removed by delete_person.

Everything stays on this machine (data/ is git-ignored). Deleting a person removes the whole
folder. The id is random, never derived from the name, so a name never becomes part of a path.
No accuracy is claimed for several people (see reports/webcam_protocol.md).
"""

import json
import os
import re
import secrets
import shutil
import unicodedata
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import numpy as np

_ID = re.compile(r"u[0-9a-f]{8}")
NAME_MAX = 40
FEATURE_DIM = 4096
MAX_CROPS = 200
CONSENT_VERSION = "2026-12-09-v1"
UNREADABLE = "(unreadable)"
# zero-width (non-)joiners are legitimate in some scripts; every other control, format,
# surrogate, private-use or unassigned character is rejected in display names
_ALLOWED_FORMAT_CHARS = {"\u200c", "\u200d"}


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def validate_person_id(pid: str) -> str:
    """'u' + 8 hex digits. Rejects paths, names and anything with a trailing newline."""
    if not isinstance(pid, str) or not _ID.fullmatch(pid):
        raise ValueError(f"person id must look like 'u1a2b3c4d', got {pid!r}")
    return pid


def validate_display_name(name: str) -> str:
    """Trim, collapse inner whitespace, 1..NAME_MAX characters, text only, no control or invisible characters."""
    if not isinstance(name, str):
        raise ValueError("display name must be a string")
    cleaned = " ".join(name.split())
    if not 1 <= len(cleaned) <= NAME_MAX:
        raise ValueError(f"display name must have 1..{NAME_MAX} characters")
    for ch in cleaned:
        if unicodedata.category(ch).startswith("C") and ch not in _ALLOWED_FORMAT_CHARS:
            raise ValueError("display name must not contain control or invisible characters")
    return cleaned


def _write_json(path: Path, data: dict[str, Any]) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)


def _read_meta(folder: Path) -> dict[str, Any]:
    data = json.loads((folder / "meta.json").read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError("meta.json is not a json object")
    return data


def _folder(root: Path, pid: str) -> Path:
    validate_person_id(pid)
    folder = Path(root) / pid
    if not folder.is_dir():
        raise KeyError(pid)
    return folder


def create_person(
    root: Path,
    display_name: str,
    consent: bool,
    now: Callable[[], datetime] = _utc_now,
) -> str:
    """Create a person folder. Requires consent is True (nothing is created otherwise)."""
    if consent is not True:
        raise ValueError("explicit consent is required")
    name = validate_display_name(display_name)
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    for _ in range(10):
        pid = "u" + secrets.token_hex(4)
        folder = root / pid
        try:
            folder.mkdir()
        except FileExistsError:
            continue
        break
    else:
        raise RuntimeError("could not allocate a person id")
    _write_json(
        folder / "meta.json",
        {
            "id": pid,
            "display_name": name,
            "consent": True,
            "consent_version": CONSENT_VERSION,
            "created_utc": now().astimezone(timezone.utc).isoformat(timespec="seconds"),
            "n_crops": 0,
        },
    )
    return pid


def add_crops(root: Path, pid: str, crops: np.ndarray) -> int:
    """Append preprocessed face vectors (n, 4096). Returns the new total for this person."""
    folder = _folder(root, pid)
    arr = np.asarray(crops, dtype=np.float32)
    if arr.ndim != 2 or arr.shape[1] != FEATURE_DIM or len(arr) == 0:
        raise ValueError(f"crops must have shape (n, {FEATURE_DIM}) with n >= 1")
    if not np.all(np.isfinite(arr)):
        raise ValueError("crops contain NaN or infinity")
    meta = _read_meta(folder)
    gallery = folder / "gallery.npy"
    old = np.load(gallery) if gallery.exists() else np.empty((0, FEATURE_DIM), dtype=np.float32)
    total = len(old) + len(arr)
    if total > MAX_CROPS:
        raise ValueError(f"at most {MAX_CROPS} crops per person (would be {total})")
    tmp = folder / "gallery.tmp.npy"
    np.save(tmp, np.vstack([old, arr]))
    os.replace(tmp, gallery)
    meta["n_crops"] = total
    _write_json(folder / "meta.json", meta)
    return total


def load_gallery(root: Path, pid: str) -> np.ndarray:
    """All stored vectors of one person, shape (n, 4096); n may be 0."""
    folder = _folder(root, pid)
    gallery = folder / "gallery.npy"
    if not gallery.exists():
        return np.empty((0, FEATURE_DIM), dtype=np.float32)
    return np.load(gallery)


def list_people(root: Path) -> list[dict[str, Any]]:
    """id, display_name, n_crops, created_utc for every person folder, oldest first."""
    root = Path(root)
    if not root.is_dir():
        return []
    rows = []
    for child in root.iterdir():
        if not child.is_dir() or not _ID.fullmatch(child.name):
            continue
        try:
            meta = _read_meta(child)
            row = {
                "id": child.name,
                "display_name": str(meta["display_name"]),
                "n_crops": int(meta["n_crops"]),
                "created_utc": str(meta["created_utc"]),
            }
        except (OSError, ValueError, KeyError, TypeError):
            row = {"id": child.name, "display_name": UNREADABLE, "n_crops": 0, "created_utc": ""}
        rows.append(row)
    return sorted(rows, key=lambda r: (r["created_utc"], r["id"]))


def load_all_galleries(root: Path) -> dict[str, np.ndarray]:
    """{id: (n, 4096)} for every person that has at least one stored crop."""
    out: dict[str, np.ndarray] = {}
    for row in list_people(root):
        g = load_gallery(root, row["id"])
        if len(g) > 0:
            out[row["id"]] = g
    return out


def delete_person(root: Path, pid: str) -> bool:
    """Remove the whole folder of one person. False if there was nothing to delete."""
    validate_person_id(pid)
    folder = Path(root) / pid
    if not folder.is_dir():
        return False
    shutil.rmtree(folder)
    return True

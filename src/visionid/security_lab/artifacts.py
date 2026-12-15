"""Safe, privacy-preserving artifact lifecycle utilities for the Security Lab."""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from pathlib import Path
from typing import Any, Protocol

from pydantic import BaseModel


class ArtifactDestinationError(FileExistsError):
    """Raised instead of overwriting an existing experiment artifact."""


class ArtifactWriteError(RuntimeError):
    """Raised when an artifact cannot be atomically finalized."""


class ArtifactIntegrityReference(Protocol):
    artifact_id: str
    algorithm: str
    sha256: str


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def serialize_model(model: BaseModel) -> bytes:
    """Serialize a validated Pydantic model as canonical UTF-8 JSON bytes."""
    data = model.model_dump(mode="json")
    text = json.dumps(
        data,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    )
    return text.encode("utf-8")


def serialize_dict(data: dict[str, Any]) -> bytes:
    """Serialize already-validated dictionary data as canonical UTF-8 JSON bytes."""
    text = json.dumps(data, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)
    return text.encode("utf-8")


def canonical_run_identity(identity: BaseModel) -> str:
    """Serialize a typed run identity with sorted keys and explicit field boundaries."""
    data = identity.model_dump(mode="json")
    return json.dumps(data, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def stable_run_id(identity: str) -> str:
    """Derive a full-SHA-256 run ID from canonical identity text.

    Callers should pass a canonical, collision-controlled representation of
    protocol revision, seed, defense, configuration, and subject split. This
    function hashes that exact UTF-8 text and does not inspect existing artifacts.
    """
    canonical = identity.strip()
    if not canonical:
        raise ValueError("identity must be a non-empty string")
    digest = sha256_bytes(canonical.encode("utf-8"))
    return f"run-{digest}"


def stable_run_id_for_identity(identity: BaseModel) -> str:
    return stable_run_id(canonical_run_identity(identity))


def write_artifact_no_overwrite(destination: Path, data: bytes) -> str:
    """Publish a completed artifact with a no-overwrite, same-filesystem operation.

    A unique sibling temporary file is created exclusively and fsync'd. Publication
    uses os.link(), which atomically refuses an existing destination on supported
    POSIX and Windows filesystems. The temporary file is removed only by this writer
    after successful publication or on failure cleanup.

    Limitations: os.link() requires a supported hard-link filesystem. Cross-device
    publication and filesystems that do not implement hard links will raise OSError.
    No unsafe rename/replace fallback is attempted.
    """
    destination = Path(destination)

    if destination.exists() or destination.is_symlink():
        raise ArtifactDestinationError(f"artifact already exists: {destination.name}")

    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists() or destination.is_symlink():
        raise ArtifactDestinationError(f"artifact already exists: {destination.name}")

    fd = -1
    temporary: Path | None = None
    try:
        fd, temporary_name = tempfile.mkstemp(
            prefix=f".{destination.name}.",
            suffix=".tmp",
            dir=destination.parent,
        )
        temporary = Path(temporary_name)
        with os.fdopen(fd, "wb") as handle:
            fd = -1
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())

        try:
            os.link(temporary, destination)
        except FileExistsError:
            raise ArtifactDestinationError(f"artifact already exists: {destination.name}") from None

        temporary.unlink()
        temporary = None
    except ArtifactDestinationError:
        raise
    except OSError as exc:
        raise ArtifactWriteError(
            f"could not publish artifact {destination.name}: {exc}"
        ) from exc
    finally:
        if fd >= 0:
            try:
                os.close(fd)
            except OSError:
                pass
        if temporary is not None:
            try:
                temporary.unlink(missing_ok=True)
            except OSError:
                pass

    return sha256_bytes(data)


def check_hardlink_support(directory: Path) -> bool:
    """Check hard-link support in a temporary directory without touching research artifacts."""
    root = Path(directory)
    root.mkdir(parents=True, exist_ok=True)
    source_fd, source_name = tempfile.mkstemp(prefix=".hardlink-check-source.", dir=root)
    target = root / (Path(source_name).name + ".target")
    source = Path(source_name)
    try:
        os.close(source_fd)
        os.link(source, target)
        return True
    except (OSError, NotImplementedError):
        return False
    finally:
        try:
            source.unlink(missing_ok=True)
        except OSError:
            pass
        try:
            target.unlink(missing_ok=True)
        except OSError:
            pass


class ArtifactIntegrityError(ValueError):
    """Raised when a persisted artifact cannot be matched to recorded integrity."""


def verify_artifact_hash(path: Path, recorded_integrity: ArtifactIntegrityReference) -> bool:
    """Verify that persisted bytes match a recorded ArtifactIntegrity reference."""
    artifact_id = getattr(recorded_integrity, "artifact_id", None)
    algorithm = getattr(recorded_integrity, "algorithm", None)
    recorded_hash = getattr(recorded_integrity, "sha256", None)
    if artifact_id is None or algorithm != "sha256" or recorded_hash is None:
        raise ArtifactIntegrityError("malformed recorded integrity")

    destination = Path(path)
    if artifact_id != destination.name:
        raise ArtifactIntegrityError("recorded artifact ID does not match the requested path")
    if destination.is_symlink():
        raise ArtifactIntegrityError("artifact must not be a symlink")
    if not destination.is_file():
        raise ArtifactIntegrityError("artifact is missing")

    data = destination.read_bytes()
    actual_hash = sha256_bytes(data)
    if actual_hash != recorded_hash:
        raise ArtifactIntegrityError("artifact SHA-256 mismatch")
    return True


def deserialize_model_bytes(data: bytes, model_type: type[BaseModel]) -> BaseModel:
    """Deserialize and validate one JSON artifact through its Pydantic model."""
    try:
        parsed = json.loads(data.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError("artifact is not valid UTF-8 JSON") from exc
    if not isinstance(parsed, dict):
        raise ValueError("artifact must contain a JSON object")
    return model_type.model_validate(parsed)

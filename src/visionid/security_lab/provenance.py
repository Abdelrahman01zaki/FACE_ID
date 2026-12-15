"""Trusted provenance collection helpers for new Security Lab records.

Pydantic models validate structure only. Callers must use the factory below
after obtaining provenance through the trusted runtime collection boundary.
"""

from __future__ import annotations

from datetime import datetime, timezone

from visionid.security_lab.schema import Provenance


def collect_verified_provenance(
    *,
    protocol_id: str,
    protocol_revision: str,
    git_commit: str,
    git_dirty: bool,
    implementation_version: str,
    software: dict[str, str],
    script: str,
    generated_at: datetime,
) -> Provenance:
    """Collect provenance for a newly generated run.

    This factory deliberately has no caller-supplied provenance_status. Callers
    should obtain git_commit/git_dirty and package versions from the runtime,
    never from untrusted result JSON or arbitrary caller parameters.
    """
    if not git_commit:
        raise ValueError("git_commit is required for verified provenance")
    if not implementation_version:
        raise ValueError("implementation_version is required for verified provenance")
    if not software:
        raise ValueError("software metadata is required for verified provenance")
    if generated_at.tzinfo is None or generated_at.utcoffset() is None:
        raise ValueError("generated_at must be timezone-aware")

    return Provenance(
        provenance_status="verified",
        protocol_id=protocol_id,
        protocol_revision=protocol_revision,
        git_commit=git_commit,
        git_dirty=git_dirty,
        implementation_version=implementation_version,
        software=software,
        script=script,
        generated_at=generated_at.astimezone(timezone.utc),
    )

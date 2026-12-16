"""Versioned, validated result schemas for the VisionID Security Lab.

Historical baseline JSON files are intentionally not rewritten or migrated by
this module. The compatibility model accepts the existing baseline field shape
for read/validation and separates future run manifests from historical records.
"""

from __future__ import annotations

import math
import re
from datetime import datetime, timezone
from typing import Final, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

SCHEMA_VERSION: Final[Literal["1.0"]] = "1.0"
DATASET_ORL: Final[Literal["ORL"]] = "ORL"
SHA256_PATTERN = re.compile(r"^[0-9a-f]{64}$")
GIT_COMMIT_PATTERN = re.compile(r"^[0-9a-f]{7,64}$")


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


def finite_float(value: float) -> float:
    if not math.isfinite(value):
        raise ValueError("value must be finite")
    return value


def utc_datetime(value: datetime) -> datetime:
    if value.tzinfo is None or value.utcoffset() is None:
        raise ValueError("timestamp must be timezone-aware")
    return value.astimezone(timezone.utc)


class QueryRecord(StrictModel):
    index: int = Field(ge=0)
    component: int = Field(ge=-1)
    sigma: float
    distance: float | None = None
    accepted: bool
    wall_time: float | None = None

    @field_validator("sigma", "distance", "wall_time")
    @classmethod
    def validate_finite(cls, value: float | None) -> float | None:
        return None if value is None else finite_float(value)


class HistoricalRandomBaseline(StrictModel):
    n_queries: int = Field(ge=0)
    final_distance: float
    ncc_vs_subject0: float

    @field_validator("final_distance", "ncc_vs_subject0")
    @classmethod
    def validate_finite(cls, value: float) -> float:
        return finite_float(value)


def validate_query_records(records: list[QueryRecord], expected_count: int) -> None:
    if len(records) != expected_count:
        raise ValueError("query count must equal the result count")
    indices = [record.index for record in records]
    if len(indices) != len(set(indices)):
        raise ValueError("query indices must be unique")
    if indices != list(range(expected_count)):
        raise ValueError("query indices must be a continuous sequence starting at zero")


class HistoricalBaselineResult(StrictModel):
    """Compatibility model for the existing attack_baseline_seed*.json files."""

    defense: Literal["baseline"]
    seed: int = Field(ge=0)
    n_queries: int = Field(ge=0)
    final_distance: float
    crossed_threshold: bool
    ncc_vs_subject0: float
    baseline_random: HistoricalRandomBaseline
    queries: list[QueryRecord]
    baseline_queries: list[QueryRecord]

    @field_validator("final_distance", "ncc_vs_subject0")
    @classmethod
    def validate_finite(cls, value: float) -> float:
        return finite_float(value)

    @model_validator(mode="after")
    def validate_query_consistency(self) -> "HistoricalBaselineResult":
        validate_query_records(self.queries, self.n_queries)
        validate_query_records(self.baseline_queries, self.baseline_random.n_queries)
        return self


class Provenance(StrictModel):
    provenance_status: Literal["verified", "partial", "unknown-historical"]
    protocol_id: str = Field(min_length=1)
    protocol_revision: str = Field(min_length=1)
    git_commit: str | None = None
    git_dirty: bool | None = None
    dataset: Literal["ORL"] = DATASET_ORL
    script: str = Field(min_length=1)
    implementation_version: str | None = None
    software: dict[str, str] = Field(default_factory=dict)
    generated_at: datetime | None = None

    @field_validator("git_commit")
    @classmethod
    def validate_git_commit(cls, value: str | None) -> str | None:
        if value is not None and GIT_COMMIT_PATTERN.fullmatch(value) is None:
            raise ValueError("git_commit must be a lowercase hexadecimal Git identifier")
        return value

    @field_validator("generated_at")
    @classmethod
    def validate_generated_at(cls, value: datetime | None) -> datetime | None:
        return None if value is None else utc_datetime(value)

    @model_validator(mode="after")
    def validate_provenance_status(self) -> "Provenance":
        if self.provenance_status == "verified":
            missing = []
            if self.git_commit is None:
                missing.append("git_commit")
            if self.git_dirty is None:
                missing.append("git_dirty")
            if self.implementation_version is None:
                missing.append("implementation_version")
            if not self.software:
                missing.append("software")
            if self.generated_at is None:
                missing.append("generated_at")
            if missing:
                raise ValueError(f"verified provenance missing: {', '.join(missing)}")
        if self.provenance_status == "unknown-historical":
            if self.git_commit is not None or self.git_dirty is not None:
                raise ValueError("unknown-historical provenance cannot assert Git metadata")
            if self.implementation_version is not None or self.software or self.generated_at is not None:
                raise ValueError("unknown-historical provenance cannot assert unverified software metadata")
        if self.provenance_status == "partial":
            if self.git_commit is None and self.git_dirty is None and not self.software:
                raise ValueError("partial provenance must contain at least one verified field")
        return self


class ArtifactIntegrity(StrictModel):
    artifact_id: str = Field(min_length=1)
    algorithm: Literal["sha256"] = "sha256"
    sha256: str

    @field_validator("sha256")
    @classmethod
    def validate_sha256(cls, value: str) -> str:
        if SHA256_PATTERN.fullmatch(value) is None:
            raise ValueError("sha256 must be exactly 64 lowercase hexadecimal characters")
        return value


class SubjectSplit(StrictModel):
    victim_subjects: tuple[int, ...]
    attacker_subjects: tuple[int, ...]
    server_subjects: tuple[int, ...]

    @model_validator(mode="after")
    def validate_disjoint(self) -> "SubjectSplit":
        sets = (
            set(self.victim_subjects),
            set(self.attacker_subjects),
            set(self.server_subjects),
        )
        if sets[0] & sets[1] or sets[0] & sets[2] or sets[1] & sets[2]:
            raise ValueError("victim, attacker, and server subject sets must be disjoint")
        return self


SUPPORTED_PROTOCOL_REVISIONS = ("v1.2-amendment-2a",)
FROZEN_MAX_QUERIES_BY_PROTOCOL_REVISION = {
    "v1.2-amendment-2a": 5000,
}


class ExperimentConfig(StrictModel):
    protocol_revision: str = Field(min_length=1)
    defense: Literal["baseline", "quantized"]
    quantize_step: float | None = None
    n_components: int = Field(gt=0)
    max_queries: int = Field(gt=0)
    stop_threshold: float
    sigma_factor: float
    jpeg_quality: int = Field(ge=1, le=100)
    candidate_side: int = Field(gt=0)
    seeds: tuple[int, ...] = Field(min_length=1)
    subject_split: SubjectSplit

    @field_validator("quantize_step", "stop_threshold", "sigma_factor")
    @classmethod
    def validate_finite(cls, value: float | None) -> float | None:
        if value is None:
            return None
        return finite_float(value)

    @model_validator(mode="after")
    def validate_quantization(self) -> "ExperimentConfig":
        if self.protocol_revision not in SUPPORTED_PROTOCOL_REVISIONS:
            raise ValueError(f"unsupported protocol revision: {self.protocol_revision}")
        frozen_max_queries = FROZEN_MAX_QUERIES_BY_PROTOCOL_REVISION[self.protocol_revision]
        if self.max_queries != frozen_max_queries:
            raise ValueError(
                f"protocol revision {self.protocol_revision} requires max_queries={frozen_max_queries}"
            )
        if self.defense == "quantized":
            if self.quantize_step is None:
                raise ValueError("quantized defense requires quantize_step")
            if self.protocol_revision == "v1.2-amendment-2a" and self.quantize_step != 0.05:
                raise ValueError("v1.2-amendment-2a requires quantize_step=0.05")
        if self.defense == "baseline" and self.quantize_step is not None:
            raise ValueError("baseline defense must not include quantize_step")
        if self.quantize_step is not None and self.quantize_step <= 0:
            raise ValueError("quantize_step must be positive")
        if any(seed < 0 for seed in self.seeds):
            raise ValueError("seeds must be non-negative")
        return self


class RunMetadata(StrictModel):
    schema_version: Literal["1.0"] = SCHEMA_VERSION
    run_id: str = Field(min_length=1)
    experiment_id: str = Field(min_length=1)
    status: Literal["created", "running", "completed", "failed", "canceled"]
    provenance: Provenance
    config: ExperimentConfig
    generated_at: datetime

    @field_validator("generated_at")
    @classmethod
    def validate_generated_at(cls, value: datetime) -> datetime:
        return utc_datetime(value)


class RunProvenanceManifest(StrictModel):
    schema_version: Literal["1.0"] = SCHEMA_VERSION
    run_id: str = Field(min_length=1)
    experiment_id: str = Field(min_length=1)
    status: Literal["running", "completed", "failed", "canceled"]
    provenance: Provenance
    config: ExperimentConfig
    generated_at: datetime

    @field_validator("generated_at")
    @classmethod
    def validate_generated_at(cls, value: datetime) -> datetime:
        return utc_datetime(value)


class BaselineRunResult(StrictModel):
    metadata: RunMetadata
    seed: int = Field(ge=0)
    n_queries: int = Field(ge=0)
    final_distance: float
    crossed_threshold: bool
    ncc_vs_subject0: float
    baseline_random: HistoricalRandomBaseline
    queries: list[QueryRecord]
    baseline_queries: list[QueryRecord]

    @field_validator("final_distance", "ncc_vs_subject0")
    @classmethod
    def validate_finite(cls, value: float) -> float:
        return finite_float(value)

    @model_validator(mode="after")
    def validate_baseline_consistency(self) -> "BaselineRunResult":
        validate_query_records(self.queries, self.n_queries)
        validate_query_records(self.baseline_queries, self.baseline_random.n_queries)
        return self


class QuantizedRunResult(StrictModel):
    metadata: RunMetadata
    seed: int = Field(ge=0)
    n_queries: int = Field(ge=0)
    initial_match: bool
    first_match_index: int | None = Field(default=None, ge=1)
    final_exposed_distance: float
    final_raw_distance: float
    crossed_threshold: bool
    ncc_vs_subject0: float
    raw_accepted: list[bool]
    baseline_random: HistoricalRandomBaseline
    queries: list[QueryRecord]
    baseline_queries: list[QueryRecord]

    @field_validator("final_exposed_distance", "final_raw_distance", "ncc_vs_subject0")
    @classmethod
    def validate_finite(cls, value: float) -> float:
        return finite_float(value)

    @model_validator(mode="after")
    def validate_quantized(self) -> "QuantizedRunResult":
        if self.metadata.config.defense != "quantized":
            raise ValueError("quantized result requires quantized experiment config")
        if self.metadata.config.quantize_step is None:
            raise ValueError("quantized result requires quantize_step")
        validate_query_records(self.queries, self.n_queries)
        validate_query_records(self.baseline_queries, self.n_queries)
        if len(self.raw_accepted) != self.n_queries + 1:
            raise ValueError("raw_accepted length must equal total POST count (n_queries + 1)")
        if self.initial_match:
            if self.n_queries != 0:
                raise ValueError("initial_match requires n_queries to be zero")
            if self.first_match_index != 1:
                raise ValueError("initial_match requires first_match_index to be 1")
        elif self.first_match_index is not None:
            if self.first_match_index < 2 or self.first_match_index > self.n_queries + 1:
                raise ValueError("first_match_index must be within the hill-climb POST range")
        return self


class RunIdentity(StrictModel):
    protocol_id: str = Field(min_length=1)
    protocol_revision: str = Field(min_length=1)
    seed: int = Field(ge=0)
    defense: Literal["baseline", "quantized"]
    experiment_config: ExperimentConfig
    subject_split: SubjectSplit

    @model_validator(mode="after")
    def validate_identity_consistency(self) -> "RunIdentity":
        if self.experiment_config.subject_split != self.subject_split:
            raise ValueError("subject_split must match experiment_config.subject_split")
        if self.experiment_config.protocol_revision != self.protocol_revision:
            raise ValueError("protocol_revision must match experiment_config.protocol_revision")
        return self


class RunCompatibility(StrictModel):
    protocol_id: str = Field(min_length=1)
    protocol_revision: str = Field(min_length=1)
    seed: int = Field(ge=0)
    experiment_config: ExperimentConfig
    subject_split: SubjectSplit


class PairedSeedComparison(StrictModel):
    seed: int = Field(ge=0)
    status: Literal["completed", "excluded", "censored"]
    baseline_run_reference: str = Field(min_length=1)
    quantized_run_reference: str = Field(min_length=1)
    baseline_identity: RunIdentity
    quantized_identity: RunIdentity

    @model_validator(mode="after")
    def validate_pair_compatibility(self) -> "PairedSeedComparison":
        if self.baseline_identity.seed != self.seed or self.quantized_identity.seed != self.seed:
            raise ValueError("paired identities must both use the paired seed")
        if self.baseline_identity.protocol_id != self.quantized_identity.protocol_id:
            raise ValueError("paired identities must use the same protocol ID")
        if self.baseline_identity.protocol_revision != self.quantized_identity.protocol_revision:
            raise ValueError("paired identities must use the same protocol revision")
        if self.baseline_identity.subject_split != self.quantized_identity.subject_split:
            raise ValueError("paired identities must use the same subject split")
        baseline_config = self.baseline_identity.experiment_config
        quantized_config = self.quantized_identity.experiment_config
        shared_fields = (
            "protocol_revision",
            "n_components",
            "max_queries",
            "stop_threshold",
            "sigma_factor",
            "jpeg_quality",
            "candidate_side",
            "seeds",
        )
        if any(getattr(baseline_config, field) != getattr(quantized_config, field) for field in shared_fields):
            raise ValueError("paired identities must use compatible experiment configurations")
        if self.baseline_identity.defense != "baseline":
            raise ValueError("baseline identity must use defense=baseline")
        if self.quantized_identity.defense != "quantized":
            raise ValueError("quantized identity must use defense=quantized")
        return self


class ComparisonManifest(StrictModel):
    schema_version: Literal["1.0"] = SCHEMA_VERSION
    experiment_id: str = Field(min_length=1)
    protocol_id: str = Field(min_length=1)
    protocol_revision: str = Field(min_length=1)
    baseline_run_id: str = Field(min_length=1)
    quantized_run_id: str = Field(min_length=1)
    seed_count: int = Field(gt=0)
    status: Literal["completed", "failed"]
    result_references: tuple[str, ...] = Field(default_factory=tuple)
    hash_algorithm: Literal["sha256"] = "sha256"
    source_integrity: tuple[ArtifactIntegrity, ...] = Field(default_factory=tuple)
    paired_seeds: tuple[PairedSeedComparison, ...] = Field(default_factory=tuple)
    excluded_or_censored_seeds: tuple[int, ...] = Field(default_factory=tuple)
    generated_at: datetime

    @field_validator("excluded_or_censored_seeds")
    @classmethod
    def validate_excluded_seeds(cls, value: tuple[int, ...]) -> tuple[int, ...]:
        if len(value) != len(set(value)):
            raise ValueError("excluded_or_censored_seeds must contain unique seeds")
        if any(seed < 0 for seed in value):
            raise ValueError("excluded_or_censored_seeds must contain non-negative seeds")
        return value

    @field_validator("generated_at")
    @classmethod
    def validate_generated_at(cls, value: datetime) -> datetime:
        return utc_datetime(value)

    @model_validator(mode="after")
    def validate_integrity_references(self) -> "ComparisonManifest":
        integrity_ids = [record.artifact_id for record in self.source_integrity]
        if len(integrity_ids) != len(set(integrity_ids)):
            raise ValueError("source integrity references must be unique")
        if set(self.result_references) != set(integrity_ids):
            raise ValueError("result references and source integrity references must exactly correspond")
        return self

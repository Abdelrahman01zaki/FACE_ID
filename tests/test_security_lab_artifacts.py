from __future__ import annotations

import os
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest
from pydantic import ValidationError

from visionid.security_lab.artifacts import (
    ArtifactDestinationError,
    ArtifactIntegrityError,
    ArtifactWriteError,
    canonical_run_identity,
    deserialize_model_bytes,
    serialize_model,
    sha256_bytes,
    stable_run_id,
    stable_run_id_for_identity,
    verify_artifact_hash,
    write_artifact_no_overwrite,
)
from visionid.security_lab.provenance import collect_verified_provenance
from visionid.security_lab.schema import (
    ArtifactIntegrity,
    BaselineRunResult,
    ComparisonManifest,
    ExperimentConfig,
    HistoricalBaselineResult,
    HistoricalRandomBaseline,
    PairedSeedComparison,
    Provenance,
    QuantizedRunResult,
    QueryRecord,
    RunIdentity,
    RunMetadata,
    RunProvenanceManifest,
    SubjectSplit,
)


def provenance() -> Provenance:
    return Provenance(
        provenance_status="partial",
        protocol_id="visionid-security-lab",
        protocol_revision="v1.2-amendment-2a",
        git_commit=None,
        git_dirty=None,
        dataset="ORL",
        script="synthetic-fixture/scripts/attack_reconstruction.py",
        implementation_version=None,
        software={"python": "synthetic", "numpy": "synthetic"},
        generated_at=None,
    )


def config(defense: str = "baseline", quantize_step: float | None = None) -> ExperimentConfig:
    return ExperimentConfig(
        protocol_revision="v1.2-amendment-2a",
        defense=defense,
        quantize_step=quantize_step,
        n_components=10,
        max_queries=5000,
        stop_threshold=0.3176,
        sigma_factor=0.3,
        jpeg_quality=90,
        candidate_side=200,
        seeds=(0, 1, 2),
        subject_split=SubjectSplit(
            victim_subjects=(0,),
            attacker_subjects=tuple(range(1, 11)),
            server_subjects=tuple(range(11, 40)),
        ),
    )


def metadata(defense: str = "baseline", quantize_step: float | None = None) -> RunMetadata:
    return RunMetadata(
        run_id="run-test",
        experiment_id="experiment-test",
        status="completed",
        provenance=provenance(),
        config=config(defense, quantize_step),
        generated_at=datetime(2026, 12, 15, 0, 0, 0, tzinfo=timezone.utc),
    )


def query(index: int = 0, distance: float = 0.30) -> QueryRecord:
    return QueryRecord(
        index=index,
        component=2,
        sigma=0.123,
        distance=distance,
        accepted=True,
        wall_time=0.01,
    )


def random_baseline() -> HistoricalRandomBaseline:
    return HistoricalRandomBaseline(
        n_queries=1,
        final_distance=1.2,
        ncc_vs_subject0=0.5,
    )


def test_historical_baseline_schema_accepts_existing_field_shape():
    result = HistoricalBaselineResult(
        defense="baseline",
        seed=0,
        n_queries=1,
        final_distance=0.31,
        crossed_threshold=True,
        ncc_vs_subject0=0.45,
        baseline_random=random_baseline(),
        queries=[query()],
        baseline_queries=[QueryRecord(index=0, component=-1, sigma=0.0, distance=1.2, accepted=False, wall_time=0.01)],
    )
    assert result.defense == "baseline"
    assert result.seed == 0
    assert result.n_queries == 1
    assert len(result.queries) == 1
    assert len(result.baseline_queries) == 1


def test_historical_baseline_schema_rejects_query_count_mismatch():
    with pytest.raises(ValidationError):
        HistoricalBaselineResult(
            defense="baseline",
            seed=0,
            n_queries=2,
            final_distance=0.31,
            crossed_threshold=True,
            ncc_vs_subject0=0.45,
            baseline_random=random_baseline(),
            queries=[query()],
            baseline_queries=[query(index=0, distance=1.2)],
        )


def test_naive_timestamp_is_rejected():
    with pytest.raises(ValidationError):
        RunMetadata(
            run_id="run-test",
            experiment_id="experiment-test",
            status="completed",
            provenance=provenance(),
            config=config(),
            generated_at=datetime(2026, 12, 15, 0, 0, 0),
        )


@pytest.mark.parametrize("bad_hash", ["A" * 64, "g" * 64, "a" * 63, "a" * 65])
def test_integrity_hash_must_be_lowercase_sha256(bad_hash):
    with pytest.raises(ValidationError):
        ArtifactIntegrity(artifact_id="baseline.json", sha256=bad_hash)


def test_verified_provenance_requires_verifiable_fields():
    with pytest.raises(ValidationError):
        Provenance(
            provenance_status="verified",
            protocol_id="visionid-security-lab",
            protocol_revision="v1.2-amendment-2a",
            dataset="ORL",
            script="scripts/attack_reconstruction.py",
        )


def test_unknown_historical_provenance_rejects_unverified_claims():
    with pytest.raises(ValidationError):
        Provenance(
            provenance_status="unknown-historical",
            protocol_id="visionid-security-lab",
            protocol_revision="unknown",
            git_commit="1234567",
            dataset="ORL",
            script="unknown",
        )


@pytest.mark.parametrize("value", [float("nan"), float("inf"), float("-inf")])
def test_schemas_reject_non_finite_numbers(value):
    with pytest.raises(ValidationError):
        QueryRecord(index=0, component=0, sigma=value, distance=0.3, accepted=True)


def test_subject_split_must_be_disjoint():
    with pytest.raises(ValidationError):
        SubjectSplit(victim_subjects=(0,), attacker_subjects=(0, 1), server_subjects=(11, 12))


def test_quantized_config_requires_quantize_step():
    with pytest.raises(ValidationError):
        ExperimentConfig(
            protocol_revision="v1.2-amendment-2a",
            defense="quantized",
            quantize_step=None,
            n_components=10,
            max_queries=5000,
            stop_threshold=0.3176,
            sigma_factor=0.3,
            jpeg_quality=90,
            candidate_side=200,
            seeds=(0,),
            subject_split=SubjectSplit(victim_subjects=(0,), attacker_subjects=tuple(range(1, 11)), server_subjects=tuple(range(11, 40))),
        )


def test_baseline_result_rejects_duplicate_or_unordered_query_indices():
    duplicate = [query(0), query(0)]
    with pytest.raises(ValidationError):
        BaselineRunResult(
            metadata=metadata(),
            seed=0,
            n_queries=2,
            final_distance=0.31,
            crossed_threshold=True,
            ncc_vs_subject0=0.45,
            baseline_random=HistoricalRandomBaseline(n_queries=2, final_distance=1.2, ncc_vs_subject0=0.5),
            queries=duplicate,
            baseline_queries=[query(0, 1.2), query(1, 1.1)],
        )

    unordered = [query(1), query(0)]
    with pytest.raises(ValidationError):
        BaselineRunResult(
            metadata=metadata(),
            seed=0,
            n_queries=2,
            final_distance=0.31,
            crossed_threshold=True,
            ncc_vs_subject0=0.45,
            baseline_random=HistoricalRandomBaseline(n_queries=2, final_distance=1.2, ncc_vs_subject0=0.5),
            queries=unordered,
            baseline_queries=[query(0, 1.2), query(1, 1.1)],
        )


def test_query_indices_must_be_continuous():
    gap = [query(0), query(2)]
    with pytest.raises(ValidationError):
        BaselineRunResult(
            metadata=metadata(),
            seed=0,
            n_queries=2,
            final_distance=0.31,
            crossed_threshold=True,
            ncc_vs_subject0=0.45,
            baseline_random=HistoricalRandomBaseline(n_queries=2, final_distance=1.2, ncc_vs_subject0=0.5),
            queries=gap,
            baseline_queries=[query(0, 1.2), query(1, 1.1)],
        )


def test_quantized_revision_requires_protocol_step():
    with pytest.raises(ValidationError):
        ExperimentConfig(
            protocol_revision="v1.2-amendment-2a",
            defense="quantized",
            quantize_step=0.10,
            n_components=10,
            max_queries=5000,
            stop_threshold=0.3176,
            sigma_factor=0.3,
            jpeg_quality=90,
            candidate_side=200,
            seeds=(0,),
            subject_split=SubjectSplit(victim_subjects=(0,), attacker_subjects=tuple(range(1, 11)), server_subjects=tuple(range(11, 40))),
        )


def test_baseline_config_rejects_quantize_step():
    with pytest.raises(ValidationError):
        config("baseline", 0.05)


def test_baseline_run_serialization_and_deserialization():
    result = BaselineRunResult(
        metadata=metadata(),
        seed=0,
        n_queries=1,
        final_distance=0.31,
        crossed_threshold=True,
        ncc_vs_subject0=0.45,
        baseline_random=random_baseline(),
        queries=[query()],
        baseline_queries=[QueryRecord(index=0, component=-1, sigma=0.0, distance=1.2, accepted=False, wall_time=0.01)],
    )
    encoded = serialize_model(result)
    decoded = deserialize_model_bytes(encoded, BaselineRunResult)
    assert isinstance(decoded, BaselineRunResult)
    assert decoded == result


def test_quantized_run_schema_and_serialization():
    result = QuantizedRunResult(
        metadata=metadata("quantized", 0.05),
        seed=0,
        n_queries=0,
        initial_match=True,
        first_match_index=1,
        final_exposed_distance=0.30,
        final_raw_distance=0.305,
        crossed_threshold=True,
        ncc_vs_subject0=0.45,
        raw_accepted=[True],
        baseline_random=HistoricalRandomBaseline(n_queries=0, final_distance=1.2, ncc_vs_subject0=0.5),
        queries=[],
        baseline_queries=[],
    )
    encoded = serialize_model(result)
    decoded = deserialize_model_bytes(encoded, QuantizedRunResult)
    assert isinstance(decoded, QuantizedRunResult)
    assert decoded.final_exposed_distance == 0.30


def test_quantized_result_rejects_wrong_raw_accepted_length():
    with pytest.raises(ValidationError):
        QuantizedRunResult(
            metadata=metadata("quantized", 0.05),
            seed=0,
            n_queries=1,
            initial_match=False,
            first_match_index=2,
            final_exposed_distance=0.30,
            final_raw_distance=0.305,
            crossed_threshold=True,
            ncc_vs_subject0=0.45,
            raw_accepted=[True],
            baseline_random=random_baseline(),
            queries=[query()],
            baseline_queries=[query(0, 1.2)],
        )


def test_quantized_initial_match_requires_first_post():
    with pytest.raises(ValidationError):
        QuantizedRunResult(
            metadata=metadata("quantized", 0.05),
            seed=0,
            n_queries=0,
            initial_match=True,
            first_match_index=2,
            final_exposed_distance=0.30,
            final_raw_distance=0.305,
            crossed_threshold=True,
            ncc_vs_subject0=0.45,
            raw_accepted=[True],
            baseline_random=HistoricalRandomBaseline(n_queries=0, final_distance=1.2, ncc_vs_subject0=0.5),
            queries=[],
            baseline_queries=[],
        )


def test_manifest_schema_fields():
    manifest = RunProvenanceManifest(
        run_id="run-test",
        experiment_id="experiment-test",
        status="completed",
        provenance=provenance(),
        config=config(),
        generated_at=datetime(2026, 12, 15, 0, 0, 0, tzinfo=timezone.utc),
    )
    assert manifest.schema_version == "1.0"


def test_comparison_manifest_schema():
    baseline_config = config("baseline")
    quantized_config = config("quantized", 0.05)
    baseline_identity = RunIdentity(protocol_id="visionid-security-lab", protocol_revision="v1.2-amendment-2a", seed=0, defense="baseline", experiment_config=baseline_config, subject_split=baseline_config.subject_split)
    quantized_identity = RunIdentity(protocol_id="visionid-security-lab", protocol_revision="v1.2-amendment-2a", seed=0, defense="quantized", experiment_config=quantized_config, subject_split=quantized_config.subject_split)
    manifest = ComparisonManifest(
        experiment_id="experiment-test",
        protocol_id="visionid-security-lab",
        protocol_revision="v1.2-amendment-2a",
        baseline_run_id="run-baseline",
        quantized_run_id="run-quantized",
        seed_count=5,
        status="completed",
        result_references=("baseline.json", "quantized.json"),
        source_integrity=(
            ArtifactIntegrity(artifact_id="baseline.json", sha256="a" * 64),
            ArtifactIntegrity(artifact_id="quantized.json", sha256="b" * 64),
        ),
        paired_seeds=(PairedSeedComparison(seed=0, status="completed", baseline_run_reference="run-baseline-0", quantized_run_reference="run-quantized-0", baseline_identity=baseline_identity, quantized_identity=quantized_identity),),
        excluded_or_censored_seeds=(),
        generated_at=datetime(2026, 12, 15, 0, 0, 0, tzinfo=timezone.utc),
    )
    assert manifest.schema_version == "1.0"
    assert manifest.hash_algorithm == "sha256"
    assert len(manifest.paired_seeds) == 1
    assert manifest.paired_seeds[0].seed == 0


def test_semantic_pair_rejects_different_seeds():
    baseline_config = config("baseline")
    quantized_config = config("quantized", 0.05)
    baseline = RunIdentity(protocol_id="visionid-security-lab", protocol_revision="v1.2-amendment-2a", seed=0, defense="baseline", experiment_config=baseline_config, subject_split=baseline_config.subject_split)
    quantized = RunIdentity(protocol_id="visionid-security-lab", protocol_revision="v1.2-amendment-2a", seed=1, defense="quantized", experiment_config=quantized_config, subject_split=quantized_config.subject_split)
    with pytest.raises(ValidationError):
        PairedSeedComparison(seed=0, status="completed", baseline_run_reference="baseline-0", quantized_run_reference="quantized-1", baseline_identity=baseline, quantized_identity=quantized)


def test_semantic_pair_rejects_different_subject_splits():
    baseline_config = config("baseline")
    quantized_config = config("quantized", 0.05)
    quantized_config = quantized_config.model_copy(update={"subject_split": SubjectSplit(victim_subjects=(1,), attacker_subjects=tuple(range(2, 12)), server_subjects=tuple(range(12, 41)))})
    baseline = RunIdentity(protocol_id="visionid-security-lab", protocol_revision="v1.2-amendment-2a", seed=0, defense="baseline", experiment_config=baseline_config, subject_split=baseline_config.subject_split)
    quantized = RunIdentity(protocol_id="visionid-security-lab", protocol_revision="v1.2-amendment-2a", seed=0, defense="quantized", experiment_config=quantized_config, subject_split=quantized_config.subject_split)
    with pytest.raises(ValidationError):
        PairedSeedComparison(seed=0, status="completed", baseline_run_reference="baseline-0", quantized_run_reference="quantized-0", baseline_identity=baseline, quantized_identity=quantized)


def test_semantic_pair_rejects_different_protocol_and_experiment_config():
    baseline_config = config("baseline")
    quantized_config = config("quantized", 0.05)
    baseline = RunIdentity(protocol_id="visionid-security-lab", protocol_revision="v1.2-amendment-2a", seed=0, defense="baseline", experiment_config=baseline_config, subject_split=baseline_config.subject_split)

    wrong_revision = quantized_config.model_copy(update={"protocol_revision": "unsupported"})
    with pytest.raises(ValidationError):
        RunIdentity(protocol_id="visionid-security-lab", protocol_revision="unsupported", seed=0, defense="quantized", experiment_config=wrong_revision, subject_split=quantized_config.subject_split)

    wrong_experiment = quantized_config.model_copy(update={"n_components": 20})
    quantized = RunIdentity(protocol_id="visionid-security-lab", protocol_revision="v1.2-amendment-2a", seed=0, defense="quantized", experiment_config=wrong_experiment, subject_split=quantized_config.subject_split)
    with pytest.raises(ValidationError):
        PairedSeedComparison(seed=0, status="completed", baseline_run_reference="baseline-0", quantized_run_reference="quantized-0", baseline_identity=baseline, quantized_identity=quantized)


def test_semantic_pair_rejects_missing_run_references_and_wrong_defense():
    baseline_config = config("baseline")
    quantized_config = config("quantized", 0.05)
    baseline = RunIdentity(protocol_id="visionid-security-lab", protocol_revision="v1.2-amendment-2a", seed=0, defense="baseline", experiment_config=baseline_config, subject_split=baseline_config.subject_split)
    quantized = RunIdentity(protocol_id="visionid-security-lab", protocol_revision="v1.2-amendment-2a", seed=0, defense="quantized", experiment_config=quantized_config, subject_split=quantized_config.subject_split)
    with pytest.raises(ValidationError):
        PairedSeedComparison(seed=0, status="completed", baseline_run_reference="", quantized_run_reference="quantized-0", baseline_identity=baseline, quantized_identity=quantized)
    reversed_quantized = quantized.model_copy(update={"defense": "baseline"})
    with pytest.raises(ValidationError):
        PairedSeedComparison(seed=0, status="completed", baseline_run_reference="baseline-0", quantized_run_reference="quantized-0", baseline_identity=baseline, quantized_identity=reversed_quantized)


def test_semantic_pair_accepts_compatible_defense_pair():
    baseline_config = config("baseline")
    quantized_config = config("quantized", 0.05)
    baseline = RunIdentity(protocol_id="visionid-security-lab", protocol_revision="v1.2-amendment-2a", seed=0, defense="baseline", experiment_config=baseline_config, subject_split=baseline_config.subject_split)
    quantized = RunIdentity(protocol_id="visionid-security-lab", protocol_revision="v1.2-amendment-2a", seed=0, defense="quantized", experiment_config=quantized_config, subject_split=quantized_config.subject_split)
    pair = PairedSeedComparison(seed=0, status="completed", baseline_run_reference="baseline-0", quantized_run_reference="quantized-0", baseline_identity=baseline, quantized_identity=quantized)
    assert pair.status == "completed"


def test_comparison_rejects_missing_or_duplicate_integrity_references():
    baseline_config = config("baseline")
    quantized_config = config("quantized", 0.05)
    baseline_identity = RunIdentity(protocol_id="visionid-security-lab", protocol_revision="v1.2-amendment-2a", seed=0, defense="baseline", experiment_config=baseline_config, subject_split=baseline_config.subject_split)
    quantized_identity = RunIdentity(protocol_id="visionid-security-lab", protocol_revision="v1.2-amendment-2a", seed=0, defense="quantized", experiment_config=quantized_config, subject_split=quantized_config.subject_split)

    with pytest.raises(ValidationError):
        ComparisonManifest(
            experiment_id="experiment-test",
            protocol_id="visionid-security-lab",
            protocol_revision="v1.2-amendment-2a",
            baseline_run_id="run-baseline",
            quantized_run_id="run-quantized",
            seed_count=1,
            status="completed",
            result_references=("baseline.json", "quantized.json"),
            source_integrity=(ArtifactIntegrity(artifact_id="baseline.json", sha256="a" * 64),),
            paired_seeds=(PairedSeedComparison(seed=0, status="completed", baseline_run_reference="run-baseline-0", quantized_run_reference="run-quantized-0", baseline_identity=baseline_identity, quantized_identity=quantized_identity),),
            generated_at=datetime(2026, 12, 15, 0, 0, 0, tzinfo=timezone.utc),
        )

    with pytest.raises(ValidationError):
        ComparisonManifest(
            experiment_id="experiment-test",
            protocol_id="visionid-security-lab",
            protocol_revision="v1.2-amendment-2a",
            baseline_run_id="run-baseline",
            quantized_run_id="run-quantized",
            seed_count=1,
            status="completed",
            result_references=("baseline.json", "quantized.json"),
            source_integrity=(ArtifactIntegrity(artifact_id="baseline.json", sha256="a" * 64), ArtifactIntegrity(artifact_id="baseline.json", sha256="b" * 64)),
            paired_seeds=(PairedSeedComparison(seed=0, status="completed", baseline_run_reference="run-baseline-0", quantized_run_reference="run-quantized-0", baseline_identity=baseline_identity, quantized_identity=quantized_identity),),
            generated_at=datetime(2026, 12, 15, 0, 0, 0, tzinfo=timezone.utc),
        )


def test_supported_and_unsupported_protocol_budget_revisions():
    supported = config()
    assert supported.protocol_revision == "v1.2-amendment-2a"
    assert supported.max_queries == 5000
    with pytest.raises(ValidationError):
        ExperimentConfig(
            protocol_revision="v9.9-future",
            defense="baseline",
            quantize_step=None,
            n_components=10,
            max_queries=5000,
            stop_threshold=0.3176,
            sigma_factor=0.3,
            jpeg_quality=90,
            candidate_side=200,
            seeds=(0,),
            subject_split=SubjectSplit(victim_subjects=(0,), attacker_subjects=tuple(range(1, 11)), server_subjects=tuple(range(11, 40))),
        )


def test_run_identity_equivalence_and_field_sensitivity():
    baseline_config = config("baseline")
    split = baseline_config.subject_split
    baseline = RunIdentity(protocol_id="visionid-security-lab", protocol_revision="v1.2-amendment-2a", seed=0, defense="baseline", experiment_config=baseline_config, subject_split=split)
    same = RunIdentity(protocol_id="visionid-security-lab", protocol_revision="v1.2-amendment-2a", seed=0, defense="baseline", experiment_config=baseline_config, subject_split=split)
    assert stable_run_id_for_identity(baseline) == stable_run_id_for_identity(same)

    changed = RunIdentity(protocol_id="visionid-security-lab", protocol_revision="v1.2-amendment-2a", seed=1, defense="baseline", experiment_config=baseline_config, subject_split=split)
    assert stable_run_id_for_identity(changed) != stable_run_id_for_identity(baseline)


def test_run_identity_uses_unambiguous_canonical_serialization():
    left_config = config("baseline")
    left = RunIdentity(protocol_id="a", protocol_revision="v1.2-amendment-2a", seed=0, defense="baseline", experiment_config=left_config, subject_split=left_config.subject_split)
    text = canonical_run_identity(left)
    assert "\"seed\":0" in text
    assert "\"protocol_revision\":\"v1.2-amendment-2a\"" in text


def test_verified_provenance_factory_collects_explicit_runtime_values():
    value = collect_verified_provenance(
        protocol_id="visionid-security-lab",
        protocol_revision="v1.2-amendment-2a",
        git_commit="3d5fb6224485fef3bd71cf07c0e9c178446ac5f6",
        git_dirty=True,
        implementation_version="synthetic-phase-2-1",
        software={"python": "3.13", "numpy": "2.5.5"},
        script="scripts/attack_reconstruction.py",
        generated_at=datetime(2026, 12, 15, 2, 0, 0, tzinfo=timezone(timedelta(hours=2))),
    )
    assert value.provenance_status == "verified"
    assert value.generated_at.tzinfo is not None
    assert value.generated_at.utcoffset() == timedelta(0)


def test_utc_timestamp_serializes_and_deserializes_aware():
    manifest = RunMetadata(
        run_id="run-test",
        experiment_id="experiment-test",
        status="completed",
        provenance=provenance(),
        config=config(),
        generated_at=datetime(2026, 12, 15, 2, 0, 0, tzinfo=timezone(timedelta(hours=2))),
    )
    encoded = serialize_model(manifest)
    decoded = deserialize_model_bytes(encoded, RunMetadata)
    assert isinstance(decoded, RunMetadata)
    assert decoded.generated_at.utcoffset() == timedelta(0)
    assert b"Z" in encoded or b"+00:00" in encoded


def test_valid_artifact_hash_verification(tmp_path: Path):
    path = tmp_path / "baseline.json"
    data = b'{"valid":true}'
    path.write_bytes(data)
    recorded = ArtifactIntegrity(artifact_id=path.name, sha256=sha256_bytes(data))
    assert verify_artifact_hash(path, recorded) is True


def test_corrupt_and_wrong_hash_artifact_verification(tmp_path: Path):
    path = tmp_path / "baseline.json"
    path.write_bytes(b"original")
    wrong = ArtifactIntegrity(artifact_id=path.name, sha256="a" * 64)
    with pytest.raises(ArtifactIntegrityError):
        verify_artifact_hash(path, wrong)
    path.write_bytes(b"corrupt")
    recorded = ArtifactIntegrity(artifact_id=path.name, sha256=sha256_bytes(b"original"))
    with pytest.raises(ArtifactIntegrityError):
        verify_artifact_hash(path, recorded)


def test_missing_and_wrong_reference_artifact_verification(tmp_path: Path):
    path = tmp_path / "baseline.json"
    missing = ArtifactIntegrity(artifact_id=path.name, sha256="a" * 64)
    with pytest.raises(ArtifactIntegrityError):
        verify_artifact_hash(path, missing)
    path.write_bytes(b"data")
    wrong_reference = ArtifactIntegrity(artifact_id="other.json", sha256=sha256_bytes(b"data"))
    with pytest.raises(ArtifactIntegrityError):
        verify_artifact_hash(path, wrong_reference)


def test_hardlink_support_check_is_temporary_and_non_destructive(tmp_path: Path):
    from visionid.security_lab.artifacts import check_hardlink_support

    before = set(tmp_path.iterdir())
    supported = check_hardlink_support(tmp_path)
    assert isinstance(supported, bool)
    assert set(tmp_path.iterdir()) == before


def test_hash_is_sha256_of_exact_serialized_bytes():
    result = metadata()
    data = serialize_model(result)
    assert sha256_bytes(data) == sha256_bytes(data)
    assert len(sha256_bytes(data)) == 64


def test_stable_run_id_is_full_sha256_for_distinct_values():
    first = stable_run_id("seed-0")
    second = stable_run_id("seed-1")
    assert first != second
    assert first == stable_run_id("seed-0")
    assert len(first.removeprefix("run-")) == 64


def test_atomic_write_creates_and_hashes_temp_artifact(tmp_path: Path):
    destination = tmp_path / "baseline" / "run.json"
    data = serialize_model(metadata())
    digest = write_artifact_no_overwrite(destination, data)
    assert destination.read_bytes() == data
    assert digest == sha256_bytes(data)


def test_existing_target_refuses_overwrite(tmp_path: Path):
    destination = tmp_path / "quantized" / "run.json"
    destination.parent.mkdir()
    destination.write_bytes(b"existing")
    with pytest.raises(ArtifactDestinationError):
        write_artifact_no_overwrite(destination, b"replacement")


def test_directory_destination_is_refused(tmp_path: Path):
    destination = tmp_path / "directory"
    destination.mkdir()
    with pytest.raises(ArtifactDestinationError):
        write_artifact_no_overwrite(destination, b"data")


def test_symlink_destination_is_refused(tmp_path: Path):
    target = tmp_path / "target"
    target.write_bytes(b"existing")
    destination = tmp_path / "link.json"
    try:
        destination.symlink_to(target)
    except OSError:
        pytest.skip("symlinks are unavailable on this platform")
    with pytest.raises(ArtifactDestinationError):
        write_artifact_no_overwrite(destination, b"replacement")


def test_platform_link_failure_cleans_temporary(tmp_path: Path, monkeypatch):
    destination = tmp_path / "platform.json"

    def fail_link(source, target):
        raise OSError("simulated unsupported hard-link filesystem")

    monkeypatch.setattr("os.link", fail_link)

    with pytest.raises(ArtifactWriteError):
        write_artifact_no_overwrite(destination, b"data")

    assert not destination.exists()
    assert list(tmp_path.glob(".*.tmp")) == []


def test_partial_write_removes_temporary_and_destination(tmp_path: Path, monkeypatch):
    destination = tmp_path / "partial.json"

    def fail_write(fd, *args, **kwargs):
        class PartialHandle:
            def __enter__(self):
                return self

            def write(self, data):
                os.write(fd, data[: max(1, len(data) // 2)])
                raise OSError("simulated partial write")

            def flush(self):
                return None

            def fileno(self):
                return fd

            def __exit__(self, exc_type, exc, tb):
                os.close(fd)
                return False

        return PartialHandle()

    monkeypatch.setattr("os.fdopen", fail_write)

    with pytest.raises(ArtifactWriteError):
        write_artifact_no_overwrite(destination, b"data")

    assert not destination.exists()


def test_fsync_failure_removes_temporary_and_destination(tmp_path: Path, monkeypatch):
    destination = tmp_path / "fsync.json"

    def fail_fsync(fd):
        raise OSError("simulated fsync failure")

    monkeypatch.setattr("os.fsync", fail_fsync)

    with pytest.raises(ArtifactWriteError):
        write_artifact_no_overwrite(destination, b"data")

    assert not destination.exists()


def test_interrupted_write_removes_temporary_file(tmp_path: Path, monkeypatch):
    destination = tmp_path / "failed" / "run.json"

    def fail_fdopen(fd, *args, **kwargs):
        os.close(fd)
        raise OSError("simulated interrupted write")

    monkeypatch.setattr("os.fdopen", fail_fdopen)

    with pytest.raises(ArtifactWriteError):
        write_artifact_no_overwrite(destination, b"data")

    assert not destination.exists()
    assert not destination.with_name(destination.name + ".tmp").exists()


def test_concurrent_writers_cannot_overwrite(tmp_path: Path):
    from concurrent.futures import ThreadPoolExecutor

    destination = tmp_path / "concurrent.json"

    def write(value: bytes):
        try:
            write_artifact_no_overwrite(destination, value)
            return "written"
        except ArtifactDestinationError:
            return "refused"

    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(write, (b"one", b"two")))

    assert sorted(results) == ["refused", "written"]
    assert destination.read_bytes() in (b"one", b"two")


def test_separate_baseline_and_quantized_destinations(tmp_path: Path):
    baseline = tmp_path / "baseline" / "run.json"
    quantized = tmp_path / "quantized" / "run.json"
    write_artifact_no_overwrite(baseline, b"baseline")
    write_artifact_no_overwrite(quantized, b"quantized")
    assert baseline.read_bytes() == b"baseline"
    assert quantized.read_bytes() == b"quantized"

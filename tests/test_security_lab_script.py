import importlib.util
import json
import sys
import types
from pathlib import Path

import pytest

from visionid.security_lab.schema import HistoricalBaselineResult

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "attack_reconstruction.py"


def load_script_module(monkeypatch):
    monkeypatch.setenv("ATTACK_MAX_QUERIES", "7")
    monkeypatch.setitem(sys.modules, "cv2", types.ModuleType("cv2"))
    stubs = {
        "visionid.app": {"create_app": lambda *args, **kwargs: None},
        "visionid.data": {"load_faces": lambda *args, **kwargs: None},
        "visionid.features": {"PCA": type("PCA", (), {})},
        "visionid.people": {
            "add_crops": lambda *args, **kwargs: None,
            "create_person": lambda *args, **kwargs: None,
        },
        "visionid.preprocessing": {"preprocess_images": lambda *args, **kwargs: None},
    }
    for module_name, attributes in stubs.items():
        stub = types.ModuleType(module_name)
        for name, value in attributes.items():
            setattr(stub, name, value)
        monkeypatch.setitem(sys.modules, module_name, stub)
    spec = importlib.util.spec_from_file_location("visionid_attack_reconstruction_review", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def valid_result_payload():
    query = {
        "index": 0,
        "component": 0,
        "sigma": 0.1,
        "distance": 0.25,
        "accepted": True,
        "wall_time": 0.01,
    }
    return {
        "defense": "baseline",
        "seed": 0,
        "n_queries": 1,
        "final_distance": 0.25,
        "crossed_threshold": True,
        "ncc_vs_subject0": 0.5,
        "baseline_random": {
            "n_queries": 1,
            "final_distance": 0.3,
            "ncc_vs_subject0": 0.4,
        },
        "queries": [query.copy()],
        "baseline_queries": [query.copy()],
    }


def test_attack_query_budget_cannot_be_overridden(monkeypatch):
    module = load_script_module(monkeypatch)
    assert module.MAX_QUERIES == 5000


def test_existing_temp_directory_is_refused_without_changing_bytes(monkeypatch, tmp_path):
    module = load_script_module(monkeypatch)
    target = tmp_path / "baseline"
    target.mkdir()
    marker = target / "keep.bin"
    original = bytes((0, 255)) + b"preserve"
    marker.write_bytes(original)

    with pytest.raises(FileExistsError):
        module.prepare_temp_directory(target)

    assert marker.read_bytes() == original
    assert sorted(path.name for path in target.iterdir()) == ["keep.bin"]


@pytest.mark.parametrize("kind", ["file", "directory"])
def test_preflight_rejects_existing_result_paths(monkeypatch, tmp_path, kind):
    module = load_script_module(monkeypatch)
    target = tmp_path / "existing-result"
    if kind == "file":
        target.write_bytes(b"not overwritten")
    else:
        target.mkdir()

    with pytest.raises(FileExistsError):
        module.preflight_result_targets([target])


def test_preflight_rejects_dangling_symlink(monkeypatch):
    module = load_script_module(monkeypatch)

    class DanglingSymlinkPath:
        def exists(self):
            return False

        def is_symlink(self):
            return True

        def __str__(self):
            return "synthetic-dangling-result-link"

    with pytest.raises(FileExistsError, match="synthetic-dangling-result-link"):
        module.preflight_result_targets([DanglingSymlinkPath()])


def test_result_preflight_precedes_setup_or_attack(monkeypatch, tmp_path):
    module = load_script_module(monkeypatch)
    result_dir = tmp_path / "results"
    result_dir.mkdir()
    target = result_dir / "attack_baseline_seed0.json"
    target.write_bytes(b"existing")
    temp_root = tmp_path / "temporary"
    monkeypatch.setattr(module, "RESULTS_DIR", result_dir)
    monkeypatch.setattr(module, "TMP_ROOT", temp_root)
    monkeypatch.setattr(module, "SEEDS", (0,))

    def unexpected_call(*args, **kwargs):
        pytest.fail("result preflight must run before setup or attack")

    for name in (
        "prepare_temp_directory",
        "load_faces",
        "build_attacker_pca",
        "build_server_client",
        "hill_climb",
        "random_baseline",
    ):
        monkeypatch.setattr(module, name, unexpected_call)

    with pytest.raises(FileExistsError):
        module.run_baseline_defense()

    assert target.read_bytes() == b"existing"
    assert not temp_root.exists()


def test_existing_result_file_is_not_overwritten_byte_for_byte(monkeypatch, tmp_path):
    module = load_script_module(monkeypatch)
    target = tmp_path / "attack_baseline_seed0.json"
    original = b'{"preserve":true}' + bytes((0, 255))
    target.write_bytes(original)

    with pytest.raises(FileExistsError):
        module.publish_result_exclusive(target, valid_result_payload())

    assert target.read_bytes() == original


@pytest.mark.parametrize(
    ("field", "invalid_value"),
    [
        ("final_distance", float("nan")),
        ("final_distance", float("inf")),
        ("query_distance", float("-inf")),
    ],
)
def test_non_finite_result_values_are_rejected_without_publication(
    monkeypatch, tmp_path, field, invalid_value
):
    module = load_script_module(monkeypatch)
    payload = valid_result_payload()
    if field == "query_distance":
        payload["queries"][0]["distance"] = invalid_value
    else:
        payload[field] = invalid_value
    target = tmp_path / "attack_baseline_seed0.json"

    with pytest.raises(ValueError):
        module.publish_result_exclusive(target, payload)

    assert not target.exists()
    assert list(tmp_path.iterdir()) == []


def test_successful_publication_matches_historical_baseline_schema(monkeypatch, tmp_path):
    module = load_script_module(monkeypatch)
    target = tmp_path / "attack_baseline_seed0.json"

    module.publish_result_exclusive(target, valid_result_payload())

    published = json.loads(
        target.read_text(encoding="utf-8"),
        parse_constant=lambda value: pytest.fail(value),
    )
    validated = HistoricalBaselineResult.model_validate(published)
    assert validated.seed == 0
    assert set(published) == set(valid_result_payload())


@pytest.mark.parametrize("runner", ["hill_climb", "random_baseline"])
def test_missing_final_distance_fails_explicitly(monkeypatch, runner):
    module = load_script_module(monkeypatch)
    monkeypatch.setattr(module, "z_to_jpeg", lambda *args: b"synthetic")
    monkeypatch.setattr(module, "query_server", lambda *args: None)
    monkeypatch.setattr(module, "MAX_QUERIES", 0)
    z0 = module.np.zeros(1)
    sigma = module.np.zeros(1)

    with pytest.raises(ValueError, match="no valid distance"):
        if runner == "hill_climb":
            module.hill_climb(None, None, z0, sigma, 0)
        else:
            module.random_baseline(None, None, z0, sigma, 0, 0)


def test_gitignore_allows_only_explicit_result_manifests(tmp_path):
    gitignore = (ROOT / ".gitignore").read_text(encoding="utf-8")
    assert "reports/results/*" in gitignore
    assert "!reports/results/*_manifest.json" in gitignore

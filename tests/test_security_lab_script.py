import importlib.util
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "attack_reconstruction.py"


def load_script_module(monkeypatch):
    monkeypatch.setenv("ATTACK_MAX_QUERIES", "7")
    spec = importlib.util.spec_from_file_location("visionid_attack_reconstruction_review", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_attack_query_budget_cannot_be_overridden(monkeypatch):
    module = load_script_module(monkeypatch)
    assert module.MAX_QUERIES == 5000


def test_gitignore_allows_only_explicit_result_manifests(tmp_path):
    gitignore = (ROOT / ".gitignore").read_text(encoding="utf-8")
    assert "reports/results/*" in gitignore
    assert "!reports/results/*_manifest.json" in gitignore

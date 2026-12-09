import json

from visionid.live import REQUIRED_KEYS as LIVE_KEYS
from visionid.preflight import REQUIRED_KEYS, check_demo_ready

CFG = {"pid": "p01", "measure": "mahcosine", "candidate": "A", "n_components": 10, "threshold": 0.3}


def _make(root, cfg=CFG, n_rows=2, n_files=2, write_meta=True):
    res = root / "reports" / "results"
    res.mkdir(parents=True)
    if cfg is not None:
        (res / "webcam_deployment.json").write_text(json.dumps(cfg), encoding="utf-8")
    gal = root / "data" / "webcam" / "p01" / "s1"
    gal.mkdir(parents=True)
    if write_meta:
        lines = ["n,box_x"] + [f"{i},1" for i in range(1, n_rows + 1)]
        (gal / "meta.csv").write_text("\n".join(lines) + "\n", encoding="utf-8")
    for i in range(1, n_files + 1):
        (gal / f"{i:03d}.png").write_bytes(b"x")


def test_keys_match_live():
    assert REQUIRED_KEYS == LIVE_KEYS


def test_ready(tmp_path):
    _make(tmp_path)
    assert check_demo_ready(tmp_path) == []


def test_no_deployment_file(tmp_path):
    _make(tmp_path, cfg=None)
    assert "missing deployment file" in check_demo_ready(tmp_path)[0]


def test_broken_json(tmp_path):
    _make(tmp_path)
    (tmp_path / "reports" / "results" / "webcam_deployment.json").write_text("{", encoding="utf-8")
    assert "cannot read deployment file" in check_demo_ready(tmp_path)[0]


def test_missing_key(tmp_path):
    _make(tmp_path, cfg={k: v for k, v in CFG.items() if k != "threshold"})
    assert "threshold" in check_demo_ready(tmp_path)[0]


def test_no_meta(tmp_path):
    _make(tmp_path, write_meta=False)
    assert "missing gallery" in check_demo_ready(tmp_path)[0]


def test_missing_crop(tmp_path):
    _make(tmp_path, n_rows=3, n_files=2)
    assert "1 gallery crops missing" in check_demo_ready(tmp_path)[0]

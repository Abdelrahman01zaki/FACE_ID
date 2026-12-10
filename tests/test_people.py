from datetime import datetime, timezone

import numpy as np
import pytest

from visionid.people import (
    FEATURE_DIM,
    MAX_CROPS,
    NAME_MAX,
    add_crops,
    create_person,
    delete_person,
    list_people,
    load_all_galleries,
    load_gallery,
    validate_display_name,
    validate_person_id,
)

FIXED = datetime(2026, 12, 9, 10, 0, 0, tzinfo=timezone.utc)


def crops(n: int, seed: int = 0) -> np.ndarray:
    """Random vectors with the right shape. No real faces anywhere in the tests."""
    return np.random.default_rng(seed).random((n, FEATURE_DIM)).astype(np.float32)


def test_create_requires_consent_and_creates_nothing_without_it(tmp_path):
    root = tmp_path / "root"
    for bad in (False, None, 1, "yes"):
        with pytest.raises(ValueError):
            create_person(root, "Ali", consent=bad)  # type: ignore[arg-type]
    assert list_people(root) == []
    assert not any(root.iterdir()) if root.exists() else True


def test_create_and_list(tmp_path):
    root = tmp_path / "root"
    a = create_person(root, "  Ali   Hassan ", consent=True, now=lambda: FIXED)
    b = create_person(root, "Mona", consent=True, now=lambda: FIXED)
    assert a != b
    validate_person_id(a)
    rows = list_people(root)
    assert [r["display_name"] for r in rows] == sorted(
        ["Ali Hassan", "Mona"], key=lambda n: {"Ali Hassan": a, "Mona": b}[n]
    )
    assert all(r["n_crops"] == 0 for r in rows)
    assert all(r["created_utc"] == "2026-12-09T10:00:00+00:00" for r in rows)
    meta = (root / a / "meta.json").read_text(encoding="utf-8")
    assert '"consent": true' in meta and "consent_version" in meta


def test_display_name_rules():
    assert validate_display_name("  Ali   Hassan ") == "Ali Hassan"
    assert validate_display_name("أحمد") == "أحمد"
    assert validate_display_name("x" * NAME_MAX) == "x" * NAME_MAX
    for bad in ("", "   ", "x" * (NAME_MAX + 1), "a\x00b", "a\x1bb"):
        with pytest.raises(ValueError):
            validate_display_name(bad)


def test_invalid_ids_are_rejected_everywhere(tmp_path):
    root = tmp_path / "root"
    create_person(root, "Ali", consent=True)
    bad_ids = ["../x", "u123", "U0000000a", "u0000000g", "", "u00000000/", "u0000000a\n", "p01"]
    for bad in bad_ids:
        with pytest.raises(ValueError):
            validate_person_id(bad)
        with pytest.raises(ValueError):
            delete_person(root, bad)
        with pytest.raises(ValueError):
            add_crops(root, bad, crops(1))
        with pytest.raises(ValueError):
            load_gallery(root, bad)


def test_add_crops_and_load(tmp_path):
    root = tmp_path / "root"
    pid = create_person(root, "Ali", consent=True)
    first = crops(5, seed=1)
    assert add_crops(root, pid, first) == 5
    assert add_crops(root, pid, crops(3, seed=2)) == 8
    g = load_gallery(root, pid)
    assert g.shape == (8, FEATURE_DIM) and g.dtype == np.float32
    np.testing.assert_allclose(g[:5], first)
    assert list_people(root)[0]["n_crops"] == 8


def test_add_crops_validation_leaves_data_unchanged(tmp_path):
    root = tmp_path / "root"
    pid = create_person(root, "Ali", consent=True)
    add_crops(root, pid, crops(2))
    nan = crops(1)
    nan[0, 0] = np.nan
    for bad in (crops(1)[:, :10], np.empty((0, FEATURE_DIM)), nan, np.zeros(FEATURE_DIM)):
        with pytest.raises(ValueError):
            add_crops(root, pid, bad)
    with pytest.raises(KeyError):
        add_crops(root, "u00000000", crops(1))
    assert len(load_gallery(root, pid)) == 2
    add_crops(root, pid, crops(MAX_CROPS - 2))
    with pytest.raises(ValueError):
        add_crops(root, pid, crops(1))
    assert len(load_gallery(root, pid)) == MAX_CROPS


def test_delete_removes_everything_and_only_that_person(tmp_path):
    root = tmp_path / "root"
    a = create_person(root, "Ali", consent=True)
    b = create_person(root, "Mona", consent=True)
    add_crops(root, a, crops(4))
    add_crops(root, b, crops(3, seed=5))
    assert delete_person(root, a) is True
    assert not (root / a).exists()
    assert [r["id"] for r in list_people(root)] == [b]
    assert delete_person(root, a) is False
    assert len(load_gallery(root, b)) == 3


def test_no_temp_files_and_nothing_outside_root(tmp_path):
    root = tmp_path / "root"
    pid = create_person(root, "Ali", consent=True)
    add_crops(root, pid, crops(2))
    assert {p.name for p in (root / pid).iterdir()} == {"meta.json", "gallery.npy"}
    assert {p.name for p in tmp_path.iterdir()} == {"root"}


def test_load_all_galleries_skips_people_without_crops(tmp_path):
    root = tmp_path / "root"
    a = create_person(root, "Ali", consent=True)
    create_person(root, "Mona", consent=True)
    add_crops(root, a, crops(2))
    out = load_all_galleries(root)
    assert list(out) == [a] and out[a].shape == (2, FEATURE_DIM)


def test_unreadable_meta_is_listed_and_still_deletable(tmp_path):
    root = tmp_path / "root"
    pid = create_person(root, "Ali", consent=True)
    (root / pid / "meta.json").write_text("not json", encoding="utf-8")
    assert list_people(root) == [
        {"id": pid, "display_name": "(unreadable)", "n_crops": 0, "created_utc": ""}
    ]
    assert delete_person(root, pid) is True
    assert list_people(root) == []


def test_list_people_of_a_missing_root_is_empty(tmp_path):
    assert list_people(tmp_path / "does_not_exist") == []


def test_display_name_rejects_invisible_and_non_text():
    for bad in ("a\u202eb", "a\u200bb", "a\x9fb", None, 5):
        with pytest.raises(ValueError):
            validate_display_name(bad)  # type: ignore[arg-type]
    assert validate_display_name("a\u200cb") == "a\u200cb"

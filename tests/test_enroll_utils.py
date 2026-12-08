from pathlib import Path

import pytest

from visionid.enroll_utils import (
    crop_box_with_margin,
    crop_path,
    make_session_dir,
    should_capture,
    validate_id,
    validate_session,
)


def test_validate_id_accepts_pseudonyms():
    assert validate_id("p01") == "p01"
    assert validate_id("p99") == "p99"


@pytest.mark.parametrize(
    "bad", ["", "p1", "p001", "P01", "abdo", "../p01", "p01/x", "p01\n", " p01"]
)
def test_validate_id_rejects_everything_else(bad):
    with pytest.raises(ValueError):
        validate_id(bad)


def test_validate_session():
    assert validate_session("s1") == "s1"
    for bad in ["", "s0", "s10", "S1", "1", "s1\n", "../s1"]:
        with pytest.raises(ValueError):
            validate_session(bad)


def test_crop_box_margin_by_hand():
    # frame 480x640 (h, w); box x=100,y=100,w=200,h=200; margin 0.25 -> 50 px each side
    assert crop_box_with_margin((480, 640, 3), (100, 100, 200, 200), 0.25) == (50, 50, 350, 350)


def test_crop_box_is_clipped_to_frame():
    # box touches the top-left corner: the margin cannot go negative
    assert crop_box_with_margin((480, 640), (0, 0, 100, 100), 0.5) == (0, 0, 150, 150)
    # box touches the bottom-right corner: stays inside 640x480
    assert crop_box_with_margin((480, 640), (540, 380, 100, 100), 0.5) == (490, 330, 640, 480)


def test_crop_box_rejects_bad_input():
    with pytest.raises(ValueError):
        crop_box_with_margin((480, 640), (10, 10, 0, 50))
    with pytest.raises(ValueError):
        crop_box_with_margin((480, 640), (10, 10, 50, 50), margin=-0.1)
    with pytest.raises(ValueError):
        crop_box_with_margin((480, 640), (900, 900, 50, 50))


def test_crop_path_format():
    assert crop_path(Path("data/webcam"), "p01", "s2", 7) == Path("data/webcam/p01/s2/007.png")
    assert crop_path(Path("data/webcam"), "p01", "s2", 999).name == "999.png"


def test_crop_path_rejects_bad_index_and_names():
    for n in (0, 1000, -1):
        with pytest.raises(ValueError):
            crop_path(Path("d"), "p01", "s1", n)
    with pytest.raises(ValueError):
        crop_path(Path("d"), "..", "s1", 1)


def test_should_capture_needs_exactly_one_face_and_the_right_frame():
    assert should_capture(10, 5, 1) is True
    assert should_capture(11, 5, 1) is False
    assert should_capture(10, 5, 0) is False
    assert should_capture(10, 5, 2) is False
    assert should_capture(0, 5, 1) is True
    with pytest.raises(ValueError):
        should_capture(10, 0, 1)


def test_make_session_dir_refuses_to_overwrite(tmp_path):
    made = make_session_dir(tmp_path, "p01", "s1")
    assert made == tmp_path / "p01" / "s1" and made.is_dir()
    with pytest.raises(FileExistsError):
        make_session_dir(tmp_path, "p01", "s1")
    assert make_session_dir(tmp_path, "p01", "s2").is_dir()

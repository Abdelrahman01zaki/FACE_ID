from pathlib import Path

import cv2
import numpy as np
import pytest

from visionid.frames import (
    MAX_FRAME_BYTES,
    MAX_SIDE,
    MIN_SIDE,
    FrameError,
    decode_frame,
    jpeg_size,
)
from visionid.haar import (
    HAAR_MIN_SIZE,
    HAAR_NEIGHBORS,
    HAAR_SCALE,
    cascade_path,
    make_detector,
)


def make_image(h: int, w: int, seed: int = 1) -> np.ndarray:
    """Smooth random colour image (small JPEG). No real faces in the tests."""
    small = np.random.default_rng(seed).integers(0, 256, size=(12, 16, 3), dtype=np.uint8)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_CUBIC)


def jpeg_bytes(h: int = 480, w: int = 640, seed: int = 1) -> bytes:
    ok, buf = cv2.imencode(".jpg", make_image(h, w, seed))
    assert ok
    return buf.tobytes()


@pytest.mark.parametrize("h,w", [(480, 640), (247, 321), (160, 160), (1080, 1920)])
def test_jpeg_size_reads_the_header(h, w):
    assert jpeg_size(jpeg_bytes(h, w)) == (w, h)


def test_not_jpeg_is_rejected():
    ok, png = cv2.imencode(".png", make_image(200, 200))
    assert ok
    for bad in (b"", b"abc", bytes(100), png.tobytes()):
        with pytest.raises(FrameError) as err:
            decode_frame(bad)
        assert err.value.code == "not_jpeg"


def test_truncated_header_is_rejected():
    data = jpeg_bytes()
    for cut in (3, 4, 10, 20):
        with pytest.raises(FrameError) as err:
            jpeg_size(data[:cut])
        assert err.value.code == "bad_jpeg"


def test_dimension_limits_use_the_header_only():
    for h, w in ((100, 300), (300, 100), (MIN_SIDE - 1, 400), (400, MAX_SIDE + 1)):
        with pytest.raises(FrameError) as err:
            decode_frame(jpeg_bytes(h, w))
        assert err.value.code == "bad_size"


def test_forged_huge_dimensions_are_refused_before_decoding():
    data = bytearray(jpeg_bytes(200, 300))
    i = data.index(b"\xff\xc0")
    assert data[i + 4] == 8  # sample precision byte: this really is the SOF0 header
    data[i + 5 : i + 9] = (60000).to_bytes(2, "big") * 2
    with pytest.raises(FrameError) as err:
        decode_frame(bytes(data))
    assert err.value.code == "bad_size"


def test_decode_matches_the_demo_conversion():
    data = jpeg_bytes(480, 640, seed=3)
    gray = decode_frame(data)
    colour = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    assert gray.shape == (480, 640) and gray.dtype == np.uint8
    np.testing.assert_array_equal(gray, cv2.cvtColor(colour, cv2.COLOR_BGR2GRAY))


def test_oversized_body_is_refused():
    with pytest.raises(FrameError) as err:
        decode_frame(b"\xff\xd8\xff" + bytes(MAX_FRAME_BYTES))
    assert err.value.code == "too_large"


def test_haar_constants_match_the_demo_script():
    demo = Path(__file__).resolve().parents[1] / "scripts" / "webcam_demo.py"
    text = demo.read_text(encoding="utf-8")
    assert f"HAAR_SCALE = {HAAR_SCALE}" in text
    assert f"HAAR_NEIGHBORS = {HAAR_NEIGHBORS}" in text
    assert f"HAAR_MIN_SIZE = {HAAR_MIN_SIZE}" in text


def test_detector_loads_the_real_cascade_and_finds_nothing_in_a_blank_frame():
    assert cascade_path().is_file()
    detect = make_detector()
    assert detect(np.zeros((480, 640), dtype=np.uint8)) == []


def test_missing_or_broken_cascade_is_an_error(tmp_path):
    with pytest.raises(FileNotFoundError):
        make_detector(tmp_path / "missing.xml")
    broken = tmp_path / "broken.xml"
    broken.write_text("not a cascade", encoding="utf-8")
    with pytest.raises(RuntimeError):
        make_detector(broken)

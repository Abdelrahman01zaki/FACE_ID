"""Decode one camera frame sent by the browser (v1.1). No web code here.

The JPEG header is read first (pure Python, no pixel is decoded), so a tiny file that DECLARES a
huge image is refused before OpenCV allocates anything: OpenCV's own default limit is about 2**30
pixels. Decoding is the same as the CLI demo: colour decode, then BGR2GRAY.
MIN_SIDE and MAX_SIDE are DESIGN values (a GUESS), not tuned on data.
"""

import cv2
import numpy as np

MAX_FRAME_BYTES = 1_000_000
MIN_SIDE = 160
MAX_SIDE = 1920

_SOF_MARKERS = frozenset({0xC0, 0xC1, 0xC2, 0xC3, 0xC5, 0xC6, 0xC7, 0xC9, 0xCA, 0xCB, 0xCD, 0xCE, 0xCF})
_STANDALONE = frozenset({0x01, *range(0xD0, 0xDA)})  # TEM, RST0-7, SOI, EOI have no length field


class FrameError(ValueError):
    """A frame that must be refused. `code` is a short machine-readable reason."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(f"{code}: {message}")
        self.code = code


def jpeg_size(data: bytes) -> tuple[int, int]:
    """(width, height) from the first JPEG frame header, without decoding any pixel."""
    if data[:3] != b"\xff\xd8\xff":
        raise FrameError("not_jpeg", "the body does not start like a JPEG file")
    i, n = 2, len(data)
    while i + 4 <= n:
        if data[i] != 0xFF:
            raise FrameError("bad_jpeg", "unexpected byte between JPEG segments")
        marker = data[i + 1]
        if marker == 0xFF:  # fill byte
            i += 1
            continue
        if marker in _STANDALONE:
            i += 2
            continue
        if marker == 0xDA:  # start of scan before any frame header
            break
        length = int.from_bytes(data[i + 2 : i + 4], "big")
        if length < 2:
            raise FrameError("bad_jpeg", "invalid segment length")
        if marker in _SOF_MARKERS:
            if length < 8 or i + 9 > n:
                raise FrameError("bad_jpeg", "truncated frame header")
            height = int.from_bytes(data[i + 5 : i + 7], "big")
            width = int.from_bytes(data[i + 7 : i + 9], "big")
            return width, height
        i += 2 + length
    raise FrameError("bad_jpeg", "no frame header found")


def decode_frame(data: bytes) -> np.ndarray:
    """JPEG bytes -> grayscale uint8 frame (height, width). Raises FrameError."""
    if len(data) > MAX_FRAME_BYTES:
        raise FrameError("too_large", f"at most {MAX_FRAME_BYTES} bytes")
    width, height = jpeg_size(data)
    if not (MIN_SIDE <= width <= MAX_SIDE and MIN_SIDE <= height <= MAX_SIDE):
        raise FrameError(
            "bad_size",
            f"each side must be {MIN_SIDE}..{MAX_SIDE} pixels, got {width}x{height}",
        )
    flags = cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION
    image = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), flags)
    if image is None or image.shape[:2] != (height, width):
        raise FrameError("undecodable", "the JPEG could not be decoded as declared")
    return np.asarray(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY))

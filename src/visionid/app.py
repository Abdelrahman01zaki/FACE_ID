"""HTTP layer of the local web app (v1.1). Local only: bound to 127.0.0.1 by the run script.

Security design (DESIGN, checked by tests; not taken from an official source):
  - the Host header must be localhost or 127.0.0.1 (DNS rebinding),
  - every write (POST/PUT/PATCH/DELETE) that carries an Origin header must be same-origin, i.e. the
    Origin must equal the Host of the request (another website cannot drive the app),
  - consent must be literally true and for the consent text version this app serves.

The threshold comes from the ONE-person calibration and is NOT calibrated for several people.
"""

import math
import threading
from pathlib import Path
from typing import Any, Awaitable, Callable
from urllib.parse import urlparse

import numpy as np
from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel, StrictBool, StrictStr
from starlette.concurrency import run_in_threadpool
from starlette.middleware.trustedhost import TrustedHostMiddleware
from starlette.responses import JSONResponse, Response

from visionid.features import PCA
from visionid.frames import MAX_FRAME_BYTES, FrameError, decode_frame
from visionid.live import Box, probe_vector
from visionid.multi import MultiVerifier
from visionid.people import (
    CONSENT_VERSION,
    add_crops,
    create_person,
    delete_person,
    list_people,
    load_all_galleries,
    validate_display_name,
    validate_person_id,
)
from visionid.security_lab import LabConfig, security_lab_overview
from visionid.threshold_analysis import verification_threshold_overview
from visionid.webui import install_pages, install_security_headers

APP_VERSION = "1.1.0-dev"
ENROLL_TARGET = 40
ALLOWED_HOSTS = ["localhost", "127.0.0.1"]
SAFE_METHODS = ("GET", "HEAD", "OPTIONS")
CALIBRATION_NOTE = (
    "The threshold was calibrated for ONE person on one webcam. It is NOT calibrated for several "
    "people, and no accuracy is claimed for several people."
)
CONSENT_TEXT = (
    "I agree that VisionID stores my face data (64x64 grayscale pixel vectors made from the "
    "camera) and the display name I typed, on this computer only, to recognise me on the live "
    "page. I can delete everything about me at any time with the Delete button. VisionID is a "
    "student project, not a security product."
)

Detector = Callable[[np.ndarray], list[Box]]


class PersonIn(BaseModel):
    display_name: StrictStr
    consent: StrictBool
    consent_version: StrictStr


async def read_frame_body(request: Request) -> bytes:
    """Raw image/jpeg body of at most MAX_FRAME_BYTES (checked on the header and while streaming)."""
    content_type = request.headers.get("content-type", "").split(";")[0].strip().lower()
    if content_type != "image/jpeg":
        raise HTTPException(415, "send the frame as a raw image/jpeg body")
    declared = request.headers.get("content-length", "")
    if declared.isdigit() and int(declared) > MAX_FRAME_BYTES:
        raise HTTPException(413, "frame is too large")
    chunks: list[bytes] = []
    size = 0
    async for chunk in request.stream():
        size += len(chunk)
        if size > MAX_FRAME_BYTES:
            raise HTTPException(413, "frame is too large")
        chunks.append(chunk)
    return b"".join(chunks)


def validate_quantize_step(value: object) -> float | None:
    """Validate the optional `quantize_step` deployment key (Security Lab Defence #2).

    Called once in create_app(), never per request. None/missing disables quantization, so the
    v1.1 deployment is unaffected. Rejects 0, negatives, NaN/inf, bools and strings explicitly
    instead of coercing them.
    """
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError("quantize_step must be a positive finite number")
    try:
        step = float(value)
    except OverflowError:
        raise ValueError("quantize_step must be a positive finite number") from None
    if not math.isfinite(step) or step <= 0:
        raise ValueError("quantize_step must be a positive finite number")
    return step


def quantize_distance(distance: float | None, step: float | None) -> float | None:
    """Round the EXPOSED distance to the nearest multiple of `step`, ties rounded up (half-up).

    The tie convention is explicit because Python's round() uses banker's rounding. Only the value
    sent to the client changes; the accept/reject decision is taken on the raw distance by
    MultiVerifier.step(). Distances here are >= 0 (Euclidean on unit rows for mahcosine).
    Ties are decided on the stored binary float value, not on its decimal spelling.
    """
    if distance is None or step is None:
        return distance
    return math.floor(distance / step + 0.5) * step


def create_app(
    pca: PCA,
    detector: Detector,
    data_dir: Path,
    deployment: dict[str, Any],
    static_dir: Path | None = None,
    lab_config: LabConfig | None = None,
) -> FastAPI:
    """`deployment` needs measure, n_components and threshold (see webcam_deployment.json).

    Optional `quantize_step` (Security Lab Defence #2) rounds only the distance sent to the client.
    When lab_config is explicitly supplied, it takes precedence over `quantize_step` in deployment;
    otherwise the deployment key is preserved for compatibility and converted to LabConfig.
    """
    root = Path(data_dir)
    effective_lab_config = lab_config if lab_config is not None else LabConfig.from_deployment(deployment)
    quantize_step = effective_lab_config.quantize_step()
    engine = MultiVerifier(
        pca,
        int(deployment["n_components"]),
        str(deployment["measure"]),
        float(deployment["threshold"]),
    )
    store_lock = threading.RLock()

    def reload_galleries() -> None:
        engine.set_galleries(load_all_galleries(root))

    reload_galleries()

    app = FastAPI(title="VisionID local app", docs_url=None, redoc_url=None, openapi_url=None)
    app.state.engine = engine
    app.state.detector = detector  # used by the frame endpoints (S5b)
    app.state.root = root
    app.state.store_lock = store_lock
    app.state.reload_galleries = reload_galleries

    @app.middleware("http")
    async def refuse_cross_origin_writes(
        request: Request, call_next: Callable[[Request], Awaitable[Response]]
    ) -> Response:
        if request.method not in SAFE_METHODS:
            origin = request.headers.get("origin")
            if origin is not None and urlparse(origin).netloc != request.headers.get("host", ""):
                return JSONResponse({"detail": "cross-origin request refused"}, status_code=403)
        return await call_next(request)

    app.add_middleware(TrustedHostMiddleware, allowed_hosts=ALLOWED_HOSTS)
    install_security_headers(app)
    if static_dir is not None:
        install_pages(app, Path(static_dir))

    @app.get("/api/status")
    def status() -> dict[str, Any]:
        with store_lock:
            n_people = len(list_people(root))
        return {
            "app_version": APP_VERSION,
            "measure": engine.measure,
            "threshold": engine.threshold,
            "calibration_note": CALIBRATION_NOTE,
            "consent_version": CONSENT_VERSION,
            "consent_text": CONSENT_TEXT,
            "enroll_target": ENROLL_TARGET,
            "n_people": n_people,
        }

    @app.get("/api/security-lab/status")
    def security_lab_status() -> dict[str, Any]:
        return security_lab_overview(effective_lab_config)

    @app.get("/api/verification-threshold-analysis")
    def verification_threshold_analysis() -> dict[str, Any]:
        return verification_threshold_overview(engine.measure, engine.threshold)

    @app.get("/api/people")
    def get_people() -> dict[str, Any]:
        with store_lock:
            return {"people": list_people(root), "enroll_target": ENROLL_TARGET}

    @app.post("/api/people", status_code=201)
    def post_person(body: PersonIn) -> dict[str, Any]:
        if body.consent_version != CONSENT_VERSION:
            raise HTTPException(400, "consent text version does not match this app")
        try:
            name = validate_display_name(body.display_name)
            with store_lock:
                pid = create_person(root, name, body.consent)
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc
        return {"id": pid, "display_name": name}

    @app.delete("/api/people/{pid}")
    def remove_person(pid: str) -> dict[str, Any]:
        with store_lock:
            try:
                deleted = delete_person(root, pid)
            except ValueError:
                raise HTTPException(404, "no such person") from None
            if not deleted:
                raise HTTPException(404, "no such person")
            reload_galleries()
        return {"deleted": True}

    def crop_count(pid: str) -> int:
        try:
            validate_person_id(pid)
        except ValueError:
            raise HTTPException(404, "no such person") from None
        with store_lock:
            for row in list_people(root):
                if row["id"] == pid:
                    return int(row["n_crops"])
        raise HTTPException(404, "no such person")

    def analyse(data: bytes) -> tuple[np.ndarray, list[Box]]:
        try:
            gray = decode_frame(data)
        except FrameError as exc:
            raise HTTPException(422, str(exc)) from exc
        return gray, detector(gray)

    def analyse_for_enroll(data: bytes) -> tuple[list[Box], np.ndarray | None]:
        gray, faces = analyse(data)
        if len(faces) != 1:
            return faces, None
        return faces, probe_vector(gray, faces[0], engine.margin)

    @app.post("/api/people/{pid}/frames")
    async def post_enroll_frame(pid: str, request: Request) -> dict[str, Any]:
        have = crop_count(pid)
        if have >= ENROLL_TARGET:
            raise HTTPException(409, f"gallery is complete ({have} crops); delete the person to enrol again")
        data = await read_frame_body(request)
        faces, vector = await run_in_threadpool(analyse_for_enroll, data)
        out: dict[str, Any] = {
            "accepted": False,
            "reason": None,
            "n_faces": len(faces),
            "box": list(faces[0]) if len(faces) == 1 else None,
            "n_crops": have,
            "target": ENROLL_TARGET,
            "complete": False,
        }
        if vector is None:
            out["reason"] = "no_face" if not faces else "several_faces"
            return out
        with store_lock:
            current = crop_count(pid)
            if current >= ENROLL_TARGET:
                out.update(reason="complete", n_crops=current, complete=True)
                return out
            try:
                total = add_crops(root, pid, vector[None, :])
            except ValueError as exc:
                raise HTTPException(422, str(exc)) from exc
            reload_galleries()
        out.update(accepted=True, n_crops=total, complete=total >= ENROLL_TARGET)
        return out

    @app.post("/api/live")
    async def post_live(request: Request) -> dict[str, Any]:
        data = await read_frame_body(request)
        gray, faces = await run_in_threadpool(analyse, data)
        result = await run_in_threadpool(engine.step, gray, faces)
        with store_lock:
            names = {row["id"]: row["display_name"] for row in list_people(root)}
        pid = result.person_id
        name = names.get(pid) if pid is not None else None
        if result.box is None:
            state = "no_face"
        elif result.n_people == 0:
            state = "no_people"
        elif result.accepted and name is not None:
            state = "match"
        else:
            state, pid, name = "unknown", None, None
        distance = quantize_distance(result.best_smoothed, quantize_step)
        return {
            "state": state,
            "n_faces": result.n_faces,
            "box": list(result.box) if result.box is not None else None,
            "others": [list(o) for o in result.others],
            "frame": {"width": int(gray.shape[1]), "height": int(gray.shape[0])},
            "n_people": result.n_people,
            "person_id": pid,
            "name": name,
            "distance": distance,
            "threshold": engine.threshold,
        }

    return app

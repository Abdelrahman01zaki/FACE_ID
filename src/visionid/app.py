"""HTTP layer of the local web app (v1.1). Local only: bound to 127.0.0.1 by the run script.

Security design (DESIGN, checked by tests; not taken from an official source):
  - the Host header must be localhost or 127.0.0.1 (DNS rebinding),
  - every write (POST/PUT/PATCH/DELETE) that carries an Origin header must be same-origin, i.e. the
    Origin must equal the Host of the request (another website cannot drive the app),
  - consent must be literally true and for the consent text version this app serves.

The threshold comes from the ONE-person calibration and is NOT calibrated for several people.
"""

import threading
from pathlib import Path
from typing import Any, Awaitable, Callable
from urllib.parse import urlparse

import numpy as np
from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel, StrictBool, StrictStr
from starlette.middleware.trustedhost import TrustedHostMiddleware
from starlette.responses import JSONResponse, Response

from visionid.features import PCA
from visionid.live import Box
from visionid.multi import MultiVerifier
from visionid.people import (
    CONSENT_VERSION,
    create_person,
    delete_person,
    list_people,
    load_all_galleries,
    validate_display_name,
)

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


def create_app(pca: PCA, detector: Detector, data_dir: Path, deployment: dict[str, Any]) -> FastAPI:
    """`deployment` needs measure, n_components and threshold (see webcam_deployment.json)."""
    root = Path(data_dir)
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

    return app

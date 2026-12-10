"""Static pages and security headers of the local web app (v1.1). No face logic here.

The pages are a fixed whitelist read once at startup (a missing file stops the start, not the
first request); nothing is served from a directory, so path traversal has nothing to hit.
The headers are a DESIGN checked by tests, not a security audit. camera=(self) is the only
permission the pages need (enrol and live open the camera). Whether the browser lets
video.srcObject through this CSP is UNVERIFIED until the manual test.
"""

from pathlib import Path
from typing import Awaitable, Callable

from fastapi import FastAPI, Request
from starlette.responses import Response

PAGES: dict[str, tuple[str, str]] = {
    "/": ("index.html", "text/html"),
    "/static/app.js": ("app.js", "text/javascript"),
    "/static/style.css": ("style.css", "text/css"),
}

SECURITY_HEADERS: dict[str, str] = {
    "Content-Security-Policy": (
        "default-src 'none'; script-src 'self'; style-src 'self'; img-src 'self' data:; "
        "connect-src 'self'; base-uri 'none'; form-action 'none'; frame-ancestors 'none'"
    ),
    "X-Content-Type-Options": "nosniff",
    "Cache-Control": "no-store",
    "Referrer-Policy": "no-referrer",
    "Permissions-Policy": "camera=(self), microphone=(), geolocation=()",
    "Cross-Origin-Resource-Policy": "same-origin",
    "X-Frame-Options": "DENY",
}


def install_security_headers(app: FastAPI) -> None:
    """Add SECURITY_HEADERS to every response, including the 400/403/404 error responses."""

    @app.middleware("http")
    async def add_security_headers(
        request: Request, call_next: Callable[[Request], Awaitable[Response]]
    ) -> Response:
        response = await call_next(request)
        for name, value in SECURITY_HEADERS.items():
            response.headers[name] = value
        return response


def _page_handler(body: bytes, media_type: str) -> Callable[[], Response]:
    def handler() -> Response:
        return Response(content=body, media_type=media_type)

    return handler


def _no_content() -> Response:
    return Response(status_code=204)


def install_pages(app: FastAPI, static_dir: Path) -> None:
    """Serve exactly the files listed in PAGES from static_dir (FileNotFoundError if one is missing)."""
    for url, (filename, media_type) in PAGES.items():
        body = (Path(static_dir) / filename).read_bytes()
        app.add_api_route(url, _page_handler(body, media_type), methods=["GET"], include_in_schema=False)
    app.add_api_route("/favicon.ico", _no_content, methods=["GET"], include_in_schema=False)

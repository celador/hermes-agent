"""LOCAL PATCH (gateway gzip, t_ad64f4d6/t_f05584ae; not upstream). Response middlewares for the API server: security headers and gzip.

``security_headers_middleware`` adds the security headers to every answer (errors included).

``gzip_middleware`` gzips finished JSON/text answers when the client accepts gzip. Chat
transcripts (``/api/sessions/{id}/messages``), the session list, ``/api/jobs`` and
``/api/model/options`` are 40-900 KB of JSON and compress 3-10x. Native HTTP clients
(URLSession, OkHttp, browsers) send ``Accept-Encoding: gzip`` and decode transparently, so
they gain it with no change; a client that sends no ``Accept-Encoding`` gets the same bytes
as before.

Only plain ``web.Response`` objects with an in-memory bytes body are touched. SSE and other
``StreamResponse``s are prepared and written by the handler before this middleware sees them,
and ``FileResponse``/payload bodies pass through, as do 1xx/204/206/304, ranged requests and
anything already carrying a ``Content-Encoding``. ``Vary: Accept-Encoding`` goes on every
answer whose encoding depends on the header, so a cache never hands gzip to a client that did
not ask. ``API_SERVER_GZIP=0`` turns it off.
"""

from __future__ import annotations

import asyncio
import gzip
import os

from aiohttp import web

GZIP_MIN_BYTES = 1024
# Level 5: on a 1.35 MB JSON body level 6 saved ~1% more for ~25% more CPU (20 ms vs 25 ms).
GZIP_LEVEL = 5
# Bodies this large compress in an executor: a 900 KB transcript takes 10-75 ms (machine load).
GZIP_EXECUTOR_MIN_BYTES = 64 * 1024
_COMPRESSIBLE_TYPES = frozenset({"application/json", "application/javascript", "application/xml",
                                 "image/svg+xml"})


_SECURITY_HEADERS = {
    "Content-Security-Policy": "default-src 'none'; frame-ancestors 'none'",
    "Permissions-Policy": "camera=(), microphone=(), geolocation=()",
    "Strict-Transport-Security": "max-age=31536000; includeSubDomains",
    "X-Content-Type-Options": "nosniff",
    "X-Frame-Options": "DENY",
    "X-XSS-Protection": "0",
    "Referrer-Policy": "no-referrer"}


@web.middleware
async def security_headers_middleware(request, handler):
    """Add security headers to all responses (including errors)."""
    response = await handler(request)
    for k, v in _SECURITY_HEADERS.items():
        response.headers.setdefault(k, v)
    return response


def gzip_enabled() -> bool:
    return os.environ.get("API_SERVER_GZIP", "1").strip().lower() not in ("0", "false", "no", "off")


def compressible_type(ctype: str | None) -> bool:
    """JSON / text / XML; never an event stream, images, audio or already-compressed files."""
    base = (ctype or "").split(";", 1)[0].strip().lower()
    if base == "text/event-stream":
        return False
    return base.startswith("text/") or base in _COMPRESSIBLE_TYPES or base.endswith(("+json", "+xml"))


def accepts_gzip(header: str | None) -> bool:
    """RFC 9110 ``Accept-Encoding``: gzip (or x-gzip, or ``*``) with q > 0; an explicit
    ``gzip;q=0`` wins over ``*``."""
    if not header:
        return False
    q_gzip: float | None = None
    q_star: float | None = None
    for part in header.split(","):
        token, *params = [p.strip() for p in part.split(";")]
        q = 1.0
        for p in params:
            k, _, v = p.partition("=")
            if k.strip().lower() == "q":
                try:
                    q = float(v.strip())
                except ValueError:
                    q = 0.0
        token = token.lower()
        if token in ("gzip", "x-gzip"):
            q_gzip = q if q_gzip is None else max(q_gzip, q)
        elif token == "*":
            q_star = q
    if q_gzip is not None:
        return q_gzip > 0
    return bool(q_star and q_star > 0)


def gzip_bytes(body: bytes) -> bytes:
    """Deterministic gzip (``mtime=0``): equal bodies give equal bytes."""
    return gzip.compress(body, GZIP_LEVEL, mtime=0)


def _add_vary_accept_encoding(response: web.StreamResponse) -> None:
    vary = response.headers.get("Vary", "")
    tokens = {t.strip().lower() for t in vary.split(",") if t.strip()}
    if "accept-encoding" in tokens or "*" in tokens:
        return
    response.headers["Vary"] = f"{vary}, Accept-Encoding" if vary.strip() else "Accept-Encoding"


@web.middleware
async def gzip_middleware(request: web.Request, handler):
    response = await handler(request)
    # ``type() is``: subclasses (FileResponse is a StreamResponse; json_response/text answers are
    # plain Response) and prepared streams must never be re-encoded here.
    if type(response) is not web.Response or response.prepared or not gzip_enabled():
        return response
    body = response.body
    if (not isinstance(body, (bytes, bytearray)) or len(body) < GZIP_MIN_BYTES
            or response.status < 200 or response.status in (204, 206, 304)
            or request.headers.get("Range") or "Content-Encoding" in response.headers
            or not compressible_type(response.content_type)):
        return response
    _add_vary_accept_encoding(response)
    if not accepts_gzip(request.headers.get("Accept-Encoding")):
        return response
    raw = bytes(body)
    if len(raw) >= GZIP_EXECUTOR_MIN_BYTES:
        packed = await asyncio.get_running_loop().run_in_executor(None, gzip_bytes, raw)
    else:
        packed = gzip_bytes(raw)
    if len(packed) >= len(raw):
        return response
    response.body = packed  # aiohttp recomputes Content-Length from the new body
    response.headers["Content-Encoding"] = "gzip"
    return response

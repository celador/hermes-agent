"""gzip for finished JSON/text answers (gateway.platforms.api_server_response_middleware).

Mirrors the Irios relay's compression rules: only when the request accepts gzip, never on
streams/ranges/tiny or already-encoded bodies, byte-identical after decode, and clients that
send no Accept-Encoding get today's bytes unchanged.
"""

import gzip
import json
import os
import secrets
import socket

import aiohttp
import pytest
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer

from gateway.config import PlatformConfig
from gateway.platforms import api_server_response_middleware as gz
from gateway.platforms.api_server import APIServerAdapter, gzip_middleware, security_headers_middleware

BIG = json.dumps({"messages": [
    {"id": i, "role": "assistant", "content": "Some longer transcript text with tool output. " * 20}
    for i in range(200)]}, separators=(",", ":")).encode()


# ---- negotiation (unit)


def test_accepts_gzip():
    yes = ["gzip", "gzip, deflate, br", "br;q=1.0, gzip;q=0.8, *;q=0.1", "GZIP", "x-gzip", "*",
           "deflate, *;q=0.5", "gzip;q=0.001"]
    no = [None, "", "identity", "br", "deflate, br", "gzip;q=0", "gzip;q=0, *", "*;q=0", "gzip;q=0.0",
          "gzip;q=bad"]
    for h in yes:
        assert gz.accepts_gzip(h), h
    for h in no:
        assert not gz.accepts_gzip(h), h


def test_compressible_types():
    for t in ["application/json", "application/json; charset=utf-8", "text/plain", "text/html",
              "text/markdown", "application/problem+json", "application/xml", "image/svg+xml"]:
        assert gz.compressible_type(t), t
    for t in [None, "", "audio/mpeg", "image/png", "image/jpeg", "application/zip", "application/gzip",
              "application/octet-stream", "application/pdf", "video/mp4", "text/event-stream",
              "text/event-stream; charset=utf-8"]:
        assert not gz.compressible_type(t), t


def test_gzip_bytes_is_deterministic():
    assert gz.gzip_bytes(BIG) == gz.gzip_bytes(BIG)
    assert gzip.decompress(gz.gzip_bytes(BIG)) == BIG


# ---- middleware on a test app


async def _sse(request):
    resp = web.StreamResponse(status=200, headers={"Content-Type": "text/event-stream"})
    await resp.prepare(request)
    await resp.write(b"data: " + BIG + b"\n\n")
    await resp.write_eof()
    return resp


def _app() -> web.Application:
    app = web.Application(middlewares=[security_headers_middleware, gz.gzip_middleware])
    app.router.add_get("/big", lambda r: web.Response(body=BIG, content_type="application/json"))
    app.router.add_get("/bigerr", lambda r: web.json_response(json.loads(BIG), status=404))
    app.router.add_get("/small", lambda r: web.json_response({"ok": True}))
    app.router.add_get("/text", lambda r: web.Response(text=BIG.decode()))
    app.router.add_get("/png", lambda r: web.Response(body=BIG, content_type="image/png"))
    app.router.add_get("/noise", lambda r: web.Response(body=os.urandom(8192), content_type="text/plain"))
    app.router.add_get("/encoded", lambda r: web.Response(
        body=gzip.compress(BIG), content_type="application/json", headers={"Content-Encoding": "gzip"}))
    app.router.add_get("/vary", lambda r: web.Response(
        body=BIG, content_type="application/json", headers={"Vary": "Origin"}))
    app.router.add_get("/nocontent", lambda r: web.Response(status=204))
    app.router.add_get("/notmod", lambda r: web.Response(status=304, body=BIG, content_type="application/json"))
    app.router.add_get("/sse", _sse)
    return app


async def _get(client, path, accept="gzip, deflate, br", **headers):
    # aiohttp's client adds "Accept-Encoding: gzip, deflate" by itself: skip it to send none.
    skip = ()
    if accept is None:
        skip = ("Accept-Encoding",)
    else:
        headers["Accept-Encoding"] = accept
    resp = await client.get(path, headers=headers, skip_auto_headers=skip, auto_decompress=False)
    raw = await resp.read()
    return resp, raw


@pytest.mark.asyncio
async def test_big_json_is_gzipped_and_decodes_byte_identical():
    async with TestClient(TestServer(_app()), auto_decompress=False) as client:
        resp, raw = await _get(client, "/big")
        assert resp.status == 200
        assert resp.headers["Content-Encoding"] == "gzip"
        assert "Accept-Encoding" in resp.headers["Vary"]
        assert int(resp.headers["Content-Length"]) == len(raw)
        assert len(raw) < len(BIG) / 4
        assert gzip.decompress(raw) == BIG
        assert resp.headers["X-Content-Type-Options"] == "nosniff"   # outer middleware still runs
        # Error answers with a big JSON body follow the same rules; text/* compresses too.
        resp, raw = await _get(client, "/bigerr")
        assert resp.status == 404 and resp.headers["Content-Encoding"] == "gzip"
        assert json.loads(gzip.decompress(raw)) == json.loads(BIG)
        resp, raw = await _get(client, "/text")
        assert resp.headers["Content-Encoding"] == "gzip" and gzip.decompress(raw) == BIG


@pytest.mark.asyncio
async def test_old_clients_get_todays_bytes():
    async with TestClient(TestServer(_app()), auto_decompress=False) as client:
        for accept in (None, "identity", "br", "gzip;q=0"):
            resp, raw = await _get(client, "/big", accept=accept)
            assert "Content-Encoding" not in resp.headers, accept
            assert raw == BIG, accept
            assert resp.headers["Vary"] == "Accept-Encoding", accept  # caches must key on it


@pytest.mark.asyncio
async def test_never_encoded():
    async with TestClient(TestServer(_app()), auto_decompress=False) as client:
        resp, raw = await _get(client, "/small")                     # under 1 KB
        assert "Content-Encoding" not in resp.headers and "Vary" not in resp.headers
        assert json.loads(raw) == {"ok": True}
        resp, raw = await _get(client, "/png")                       # not a text type
        assert "Content-Encoding" not in resp.headers and raw == BIG
        resp, raw = await _get(client, "/noise")                     # incompressible: sent as is
        assert "Content-Encoding" not in resp.headers and len(raw) == 8192
        resp, raw = await _get(client, "/encoded")                   # already encoded: untouched
        assert resp.headers["Content-Encoding"] == "gzip" and gzip.decompress(raw) == BIG
        resp, raw = await _get(client, "/big", Range="bytes=0-99")   # ranged request
        assert "Content-Encoding" not in resp.headers
        resp, raw = await _get(client, "/nocontent")
        assert resp.status == 204 and "Content-Encoding" not in resp.headers
        resp, raw = await _get(client, "/notmod")
        assert resp.status == 304 and "Content-Encoding" not in resp.headers
        resp, raw = await _get(client, "/sse")                       # event stream: never
        assert resp.headers["Content-Type"].startswith("text/event-stream")
        assert "Content-Encoding" not in resp.headers
        assert raw == b"data: " + BIG + b"\n\n"


@pytest.mark.asyncio
async def test_existing_vary_is_extended_not_replaced():
    async with TestClient(TestServer(_app()), auto_decompress=False) as client:
        resp, raw = await _get(client, "/vary")
        assert resp.headers["Vary"] == "Origin, Accept-Encoding"
        assert gzip.decompress(raw) == BIG


@pytest.mark.asyncio
async def test_switch_off(monkeypatch):
    monkeypatch.setenv("API_SERVER_GZIP", "0")
    async with TestClient(TestServer(_app()), auto_decompress=False) as client:
        resp, raw = await _get(client, "/big")
        assert "Content-Encoding" not in resp.headers and "Vary" not in resp.headers and raw == BIG


@pytest.mark.asyncio
async def test_big_body_compresses_off_the_event_loop(monkeypatch):
    calls = []
    real = gz.gzip_bytes
    monkeypatch.setattr(gz, "gzip_bytes", lambda b: (calls.append(len(b)), real(b))[1])
    monkeypatch.setattr(gz, "GZIP_EXECUTOR_MIN_BYTES", 1)
    async with TestClient(TestServer(_app()), auto_decompress=False) as client:
        resp, raw = await _get(client, "/big")
        assert resp.headers["Content-Encoding"] == "gzip" and gzip.decompress(raw) == BIG
    assert calls == [len(BIG)]


# ---- the real server wires it (connect() on a free loopback port)


@pytest.mark.asyncio
async def test_connect_wires_gzip_middleware():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    key = secrets.token_hex(32)
    adapter = APIServerAdapter(PlatformConfig(enabled=True, extra={"host": "127.0.0.1", "port": port, "key": key}))
    assert await adapter.connect() is True
    try:
        assert gzip_middleware is gz.gzip_middleware
        assert adapter._app.middlewares[-1] is gz.gzip_middleware   # innermost: sees the finished body
        async with aiohttp.ClientSession(auto_decompress=False) as session:
            url = f"http://127.0.0.1:{port}/v1/capabilities"
            auth = {"Authorization": f"Bearer {key}"}
            async with session.get(url, headers={**auth, "Accept-Encoding": "gzip"}) as resp:
                packed = await resp.read()
                assert resp.status == 200, packed[:200]
                encoded = resp.headers.get("Content-Encoding")
            async with session.get(url, headers=auth, skip_auto_headers=("Accept-Encoding",)) as resp:
                plain = await resp.read()
                assert "Content-Encoding" not in resp.headers
        if len(plain) >= gz.GZIP_MIN_BYTES:
            assert encoded == "gzip"
            assert json.loads(gzip.decompress(packed)) == json.loads(plain)
        else:
            assert encoded is None and packed == plain
    finally:
        await adapter.disconnect()

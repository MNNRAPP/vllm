# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Security bounds for chat image, audio, and video downloads.

A caller who can submit a media URL chooses the server that answers it.
These tests exercise that download, not a stand-in client.

Two properties have to hold for every modality, on both the sync path
(``HTTPConnection.get_bytes`` / ``MediaConnector.fetch_*``) and the async
path (``HTTPConnection.async_get_bytes`` / ``MediaConnector.fetch_*_async``):

* The configured fetch timeout is a deadline for the whole response. A
  peer that keeps sending bytes must not be allowed to hold the worker
  until the peer decides to stop.
* The response is not stored without a byte budget. The budget is the
  server's existing per-clip media limit
  (``VLLM_MAX_AUDIO_CLIP_FILESIZE_MB``). Reading the attacker-chosen body
  and only then rejecting it still fails: the socket must be given up
  before that much of the body has been accepted, allowing one extra read
  that crosses the budget.

The responses are chunked and omit Content-Length, so a check of that
header alone does not satisfy the tests.
"""

from __future__ import annotations

import asyncio
import threading
import time
from collections.abc import Callable
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import BytesIO
from typing import Any

import pytest
from PIL import Image

import vllm.envs as envs
from vllm.connections import HTTPConnection
from vllm.multimodal.utils import MediaConnector

# One extra read may cross the budget before the client stops.
_READ_SLACK = 2 * 1024 * 1024
# How much more than the budget the peer is willing to send. Larger than
# the slack, so accepting the whole body cannot pass.
_EXTRA_BODY = 8 * 1024 * 1024

_TIMEOUT_ENV = {
    "image": "VLLM_IMAGE_FETCH_TIMEOUT",
    "audio": "VLLM_AUDIO_FETCH_TIMEOUT",
    "video": "VLLM_VIDEO_FETCH_TIMEOUT",
}


def _byte_budget() -> int:
    return envs.VLLM_MAX_AUDIO_CLIP_FILESIZE_MB * 1024 * 1024


def _ceiling() -> int:
    return _byte_budget() + _READ_SLACK


class _PlanServer(ThreadingHTTPServer):
    def __init__(self, chunks: list[tuple[bytes, float]]) -> None:
        self.chunks = chunks
        self.bytes_written = 0
        self.finished_body = False
        super().__init__(("127.0.0.1", 0), _ChunkedHandler)
        self.daemon_threads = True

    @property
    def offered(self) -> int:
        return sum(len(chunk) for chunk, _delay in self.chunks)

    @property
    def url(self) -> str:
        host, port = self.server_address[:2]
        return f"http://{host}:{port}/media"


class _ChunkedHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def do_GET(self) -> None:  # noqa: N802
        server: _PlanServer = self.server  # type: ignore[assignment]
        self.send_response(200)
        self.send_header("Content-Type", "application/octet-stream")
        self.send_header("Transfer-Encoding", "chunked")
        self.end_headers()
        try:
            for chunk, delay in server.chunks:
                if delay:
                    time.sleep(delay)
                self.wfile.write(f"{len(chunk):X}\r\n".encode("ascii"))
                self.wfile.write(chunk)
                self.wfile.write(b"\r\n")
                self.wfile.flush()
                server.bytes_written += len(chunk)
            self.wfile.write(b"0\r\n\r\n")
            self.wfile.flush()
            server.finished_body = True
        except OSError:
            return

    def log_message(self, format: str, *args: Any) -> None:
        return


@contextmanager
def _streaming_server(chunks: list[tuple[bytes, float]]):
    server = _PlanServer(chunks)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield server
    finally:
        server.shutdown()
        server.server_close()


def _oversized_chunks() -> list[tuple[bytes, float]]:
    """A fast body larger than the media byte budget, with no idle gap."""
    total = _byte_budget() + _EXTRA_BODY
    chunk = b"\x00" * (64 * 1024)
    chunks: list[tuple[bytes, float]] = []
    remaining = total
    while remaining > 0:
        piece = chunk if remaining >= len(chunk) else chunk[:remaining]
        chunks.append((piece, 0.0))
        remaining -= len(piece)
    return chunks


def _slow_chunks(timeout_s: float) -> list[tuple[bytes, float]]:
    """Bytes keep arriving well inside the idle timeout, for longer than it."""
    gap = min(0.2, timeout_s / 5)
    # Long enough that waiting for the peer is visibly past the deadline.
    duration = timeout_s * 4
    count = max(2, int(duration / gap))
    return [(b"\x01" * 4096, gap) for _ in range(count)]


def _tiny_png() -> bytes:
    buffer = BytesIO()
    Image.new("RGB", (1, 1), (255, 0, 0)).save(buffer, format="PNG")
    return buffer.getvalue()


def _connector() -> tuple[MediaConnector, HTTPConnection]:
    connection = HTTPConnection()
    return MediaConnector(connection=connection), connection


async def _close_async(connection: HTTPConnection) -> None:
    client = getattr(connection, "_async_client", None)
    close = getattr(client, "close", None)
    if client is not None and close is not None and not getattr(
            client, "closed", False):
        await close()


def _assert_download_stopped(server: _PlanServer,
                             retained: bytes | None) -> None:
    ceiling = _ceiling()
    assert server.bytes_written <= ceiling, (
        "media download accepted "
        f"{server.bytes_written} bytes; the per-clip budget is {_byte_budget()}"
    )
    assert not server.finished_body or server.offered <= ceiling
    if retained is not None:
        assert len(retained) <= ceiling


def _call_sync(fn: Callable[[], Any]) -> bytes | None:
    try:
        value = fn()
    except Exception:
        return None
    if isinstance(value, (bytes, bytearray)):
        return bytes(value)
    return None


def _run_async(coro: Any) -> bytes | None:
    async def _wrapped() -> bytes | None:
        try:
            value = await coro
        except Exception:
            return None
        if isinstance(value, (bytes, bytearray)):
            return bytes(value)
        return None

    return asyncio.run(_wrapped())


def test_sync_get_bytes_stops_unbounded_body() -> None:
    connection = HTTPConnection()
    with _streaming_server(_oversized_chunks()) as server:
        retained = _call_sync(
            lambda: connection.get_bytes(server.url, timeout=60))
        _assert_download_stopped(server, retained)


def test_async_get_bytes_stops_unbounded_body() -> None:
    connection = HTTPConnection()

    async def _fetch() -> bytes:
        try:
            return await connection.async_get_bytes(server_url, timeout=60)
        finally:
            await _close_async(connection)

    with _streaming_server(_oversized_chunks()) as server:
        server_url = server.url
        retained = _run_async(_fetch())
        _assert_download_stopped(server, retained)


def test_sync_get_bytes_deadline_bounds_a_live_stream() -> None:
    timeout_s = 1.0
    connection = HTTPConnection()
    started = time.monotonic()
    with _streaming_server(_slow_chunks(timeout_s)) as server:
        retained = _call_sync(
            lambda: connection.get_bytes(server.url, timeout=timeout_s))
        elapsed = time.monotonic() - started
        assert elapsed < timeout_s * 2, (
            "fetch kept reading a live stream for "
            f"{elapsed:.2f}s after a {timeout_s:.0f}s timeout"
        )
        assert server.bytes_written < server.offered
        if retained is not None:
            assert len(retained) < server.offered


def test_async_get_bytes_deadline_bounds_a_live_stream() -> None:
    timeout_s = 1.0
    connection = HTTPConnection()

    async def _fetch() -> bytes:
        try:
            return await connection.async_get_bytes(
                server_url, timeout=timeout_s)
        finally:
            await _close_async(connection)

    started = time.monotonic()
    with _streaming_server(_slow_chunks(timeout_s)) as server:
        server_url = server.url
        retained = _run_async(_fetch())
        elapsed = time.monotonic() - started
        assert elapsed < timeout_s * 2
        assert server.bytes_written < server.offered
        if retained is not None:
            assert len(retained) < server.offered


@pytest.mark.parametrize("modality", ["image", "audio", "video"])
def test_sync_fetch_stops_unbounded_body(modality: str) -> None:
    connector, _connection = _connector()
    fetch = {
        "image": connector.fetch_image,
        "audio": connector.fetch_audio,
        "video": connector.fetch_video,
    }[modality]
    with _streaming_server(_oversized_chunks()) as server:
        _call_sync(lambda: fetch(server.url))
        _assert_download_stopped(server, None)


@pytest.mark.parametrize("modality", ["image", "audio", "video"])
def test_async_fetch_stops_unbounded_body(modality: str) -> None:
    connector, connection = _connector()
    fetch = {
        "image": connector.fetch_image_async,
        "audio": connector.fetch_audio_async,
        "video": connector.fetch_video_async,
    }[modality]

    async def _fetch() -> None:
        try:
            await fetch(server_url)
        finally:
            await _close_async(connection)

    with _streaming_server(_oversized_chunks()) as server:
        server_url = server.url
        _run_async(_fetch())
        _assert_download_stopped(server, None)


@pytest.mark.parametrize("modality", ["image", "audio", "video"])
def test_sync_fetch_deadline_bounds_a_live_stream(
    modality: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    timeout_s = 1
    monkeypatch.setenv(_TIMEOUT_ENV[modality], str(timeout_s))
    connector, _connection = _connector()
    fetch = {
        "image": connector.fetch_image,
        "audio": connector.fetch_audio,
        "video": connector.fetch_video,
    }[modality]
    started = time.monotonic()
    with _streaming_server(_slow_chunks(timeout_s)) as server:
        _call_sync(lambda: fetch(server.url))
        elapsed = time.monotonic() - started
        assert elapsed < timeout_s * 2
        assert server.bytes_written < server.offered


@pytest.mark.parametrize("modality", ["image", "audio", "video"])
def test_async_fetch_deadline_bounds_a_live_stream(
    modality: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    timeout_s = 1
    monkeypatch.setenv(_TIMEOUT_ENV[modality], str(timeout_s))
    connector, connection = _connector()
    fetch = {
        "image": connector.fetch_image_async,
        "audio": connector.fetch_audio_async,
        "video": connector.fetch_video_async,
    }[modality]

    async def _fetch() -> None:
        try:
            await fetch(server_url)
        finally:
            await _close_async(connection)

    started = time.monotonic()
    with _streaming_server(_slow_chunks(timeout_s)) as server:
        server_url = server.url
        _run_async(_fetch())
        elapsed = time.monotonic() - started
        assert elapsed < timeout_s * 2
        assert server.bytes_written < server.offered


def test_small_download_still_succeeds() -> None:
    png = _tiny_png()
    connection = HTTPConnection()
    with _streaming_server([(png, 0.0)]) as server:
        body = connection.get_bytes(server.url, timeout=5)
    assert body == png

    connector, connection = _connector()

    async def _fetch() -> bytes:
        try:
            return await connection.async_get_bytes(server_url, timeout=5)
        finally:
            await _close_async(connection)

    with _streaming_server([(png, 0.0)]) as server:
        server_url = server.url
        assert _run_async(_fetch()) == png

    connector, _connection = _connector()
    with _streaming_server([(png, 0.0)]) as server:
        image = connector.fetch_image(server.url)
    assert image.size == (1, 1)

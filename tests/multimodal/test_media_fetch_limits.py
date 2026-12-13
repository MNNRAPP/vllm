# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import asyncio
import threading
import time
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from vllm.connections import HTTPConnection
from vllm.multimodal.utils import MediaConnector

_MAX_BYTES = 1024 * 1024
_CHUNK = 64 * 1024
_TOTAL = 64 * 1024 * 1024


class _Server(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, mode: str) -> None:
        self.mode = mode
        self.bytes_written = 0
        self.finished_body = False
        super().__init__(("127.0.0.1", 0), _Handler)

    @property
    def url(self) -> str:
        host, port = self.server_address[:2]
        return f"http://{host}:{port}/media"


class _Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def do_GET(self) -> None:  # noqa: N802
        server: _Server = self.server  # type: ignore[assignment]
        try:
            if server.mode == "chunked":
                self._chunked(server)
            else:
                self._trickle(server)
        except OSError:
            return

    def _chunked(self, server: _Server) -> None:
        self.send_response(200)
        self.send_header("Transfer-Encoding", "chunked")
        self.end_headers()
        chunk = b"\0" * _CHUNK
        for _ in range(_TOTAL // _CHUNK):
            self.wfile.write(f"{len(chunk):X}\r\n".encode() + chunk + b"\r\n")
            self.wfile.flush()
            server.bytes_written += len(chunk)
        self.wfile.write(b"0\r\n\r\n")
        self.wfile.flush()
        server.finished_body = True

    def _trickle(self, server: _Server) -> None:
        # Declares a length and sends one byte at a time, well inside the
        # per-read timeout.
        total = 100
        self.send_response(200)
        self.send_header("Content-Length", str(total))
        self.end_headers()
        for _ in range(total):
            time.sleep(0.1)
            self.wfile.write(b"\1")
            self.wfile.flush()
            server.bytes_written += 1
        server.finished_body = True

    def log_message(self, format, *args) -> None:
        return


@contextmanager
def _serve(mode: str):
    server = _Server(mode)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield server
    finally:
        server.shutdown()
        server.server_close()


def _assert_stopped_early(server: _Server) -> None:
    assert not server.finished_body
    # Allow for data already queued in the kernel socket buffers.
    assert server.bytes_written < _MAX_BYTES + 16 * 1024 * 1024


def test_sync_get_bytes_rejects_oversized_body():
    connection = HTTPConnection()
    with _serve("chunked") as server, pytest.raises(ValueError):
        connection.get_bytes(server.url, timeout=30, max_bytes=_MAX_BYTES)
    _assert_stopped_early(server)


def test_async_get_bytes_rejects_oversized_body():
    connection = HTTPConnection()

    async def fetch(url: str) -> bytes:
        try:
            return await connection.async_get_bytes(url,
                                                    timeout=30,
                                                    max_bytes=_MAX_BYTES)
        finally:
            await (await connection.get_async_client()).close()

    with _serve("chunked") as server, pytest.raises(ValueError):
        asyncio.run(fetch(server.url))
    _assert_stopped_early(server)


@pytest.mark.parametrize("modality", ["image", "audio", "video"])
def test_sync_fetch_uses_size_limit(modality, monkeypatch):
    monkeypatch.setenv("VLLM_MEDIA_FETCH_MAX_SIZE_MB", "1")
    connector = MediaConnector(connection=HTTPConnection())
    fetch = getattr(connector, f"fetch_{modality}")
    with _serve("chunked") as server, pytest.raises(ValueError,
                                                    match="maximum allowed"):
        fetch(server.url)
    _assert_stopped_early(server)


def test_sync_get_bytes_timeout_is_a_total_deadline():
    connection = HTTPConnection()
    started = time.monotonic()
    with _serve("trickle") as server, pytest.raises(TimeoutError):
        connection.get_bytes(server.url, timeout=1)
    assert time.monotonic() - started < 2
    assert not server.finished_body

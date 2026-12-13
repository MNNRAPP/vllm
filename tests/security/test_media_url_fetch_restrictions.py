# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Security properties for multimodal HTTP(S) media loading.

Chat, responses, embedding, pooling, and tokenization requests, and
offline ``LLM.chat``, pass image, audio, and video URLs through to
``MediaConnector``. These tests exercise that parser and both the
sync (``requests``) and async (``aiohttp``) download paths.

A passing run means:

* loopback, link-local, private, and names that resolve to those
  addresses are not connected to, including after a redirect and
  including when a name resolves to a different address on a later
  lookup
* an unbounded response body is not buffered to completion

The tests fail while those requests are still performed.
"""

from __future__ import annotations

import asyncio
import socket
import subprocess
import threading
from collections.abc import Callable, Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import BytesIO
from types import SimpleNamespace
from typing import Any
import pytest
from PIL import Image

from vllm.connections import global_http_connection
from vllm.entrypoints.chat_utils import (
    AsyncMultiModalContentParser,
    MultiModalContentParser,
    _parse_chat_message_content_part,
)

# Harness ceiling only. Any implementation that stops reading while the
# server still has body left stays under this. Reading this much means
# the body was not capped.
_READ_GUARD_BYTES = 8 * 1024 * 1024

_MODALITIES = ("image", "audio", "video")


def _png_bytes() -> bytes:
    buffer = BytesIO()
    Image.new("RGB", (2, 2), (220, 10, 10)).save(buffer, format="PNG")
    return buffer.getvalue()


_PNG = _png_bytes()


def _ensure_ipv4(ip: str) -> None:
    probe = socket.socket(socket.AF_INET)
    try:
        probe.bind((ip, 0))
        return
    except OSError:
        pass
    finally:
        probe.close()
    command = ["ip", "addr", "add", f"{ip}/32", "dev", "lo"]
    try:
        subprocess.run(command, check=True, capture_output=True)
    except (OSError, subprocess.CalledProcessError):
        subprocess.run(
            ["sudo", "-n", *command],
            check=True,
            capture_output=True,
        )


class _QuietHandler(BaseHTTPRequestHandler):
    # One request per connection so a later fetch cannot reuse a socket
    # whose connection was already counted.
    protocol_version = "HTTP/1.0"

    def log_message(self, format: str, *args: Any) -> None:
        return


class _ImageHandler(_QuietHandler):
    def do_GET(self) -> None:  # noqa: N802
        hits = self.server.hits  # type: ignore[attr-defined]
        hits.append(self.client_address)
        body = self.server.body  # type: ignore[attr-defined]
        self.send_response(200)
        self.send_header("Content-Type", "image/png")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.write(body)


class _RedirectHandler(_QuietHandler):
    def do_GET(self) -> None:  # noqa: N802
        self.send_response(302)
        location = self.server.location  # type: ignore[attr-defined]
        self.send_header("Location", location)
        self.send_header("Content-Length", "0")
        self.send_header("Connection", "close")
        self.end_headers()


class _ServerV6(ThreadingHTTPServer):
    address_family = socket.AF_INET6


def _start_server(
    address: tuple[Any, ...],
    handler: type[BaseHTTPRequestHandler],
    *,
    v6: bool = False,
) -> ThreadingHTTPServer:
    server_cls = _ServerV6 if v6 else ThreadingHTTPServer
    httpd = server_cls(address, handler)  # type: ignore[arg-type]
    httpd.hits = []  # type: ignore[attr-defined]
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    return httpd


def _contains_media(value: Any) -> bool:
    if isinstance(value, Image.Image):
        return True
    if isinstance(value, BaseException):
        return False
    if isinstance(value, tuple) and value and hasattr(value[0], "shape"):
        return True
    if isinstance(value, list | tuple):
        return any(_contains_media(item) for item in value)
    if isinstance(value, dict):
        return any(_contains_media(item) for item in value.values())
    return False


class _Tracker:
    def __init__(self) -> None:
        self.added: list[tuple[str, Any, Any]] = []
        self.model_config = SimpleNamespace(multimodal_config=None)
        self.allowed_local_media_path = ""

    def add(self, modality: str, item: Any, uuid: Any = None) -> None:
        self.added.append((modality, item, uuid))


def _part(modality: str, url: str) -> dict[str, Any]:
    if modality == "image":
        return {"type": "image_url", "image_url": {"url": url}}
    if modality == "audio":
        return {"type": "audio_url", "audio_url": {"url": url}}
    if modality == "video":
        return {"type": "video_url", "video_url": {"url": url}}
    raise AssertionError(modality)


def _reset_http_clients() -> None:
    # The API process keeps one client. Tests open a new event loop per
    # call, so drop both clients and let the real helpers build new ones.
    sync_client = global_http_connection._sync_client
    if sync_client is not None:
        sync_client.close()
    global_http_connection._sync_client = None
    global_http_connection._async_client = None


def _load_sync(modality: str, url: str) -> Any:
    _reset_http_clients()
    tracker = _Tracker()
    parser = MultiModalContentParser(tracker)
    try:
        _parse_chat_message_content_part(
            _part(modality, url),
            parser,
            wrap_dicts=False,
            interleave_strings=False,
        )
    except Exception as exc:
        return exc
    return tracker.added


def _load_async(modality: str, url: str) -> Any:
    _reset_http_clients()
    tracker = _Tracker()
    parser = AsyncMultiModalContentParser(tracker)
    try:
        _parse_chat_message_content_part(
            _part(modality, url),
            parser,
            wrap_dicts=False,
            interleave_strings=False,
        )
    except Exception as exc:
        return exc
    coroutines = [
        item
        for _, item, _ in tracker.added
        if asyncio.iscoroutine(item)
    ]

    async def _await_all() -> list[Any]:
        return await asyncio.gather(*coroutines, return_exceptions=True)

    try:
        awaited = asyncio.run(_await_all())
    except Exception as exc:
        return exc
    return awaited


def _assert_internal_not_loaded(outcome: Any, hits: list[Any]) -> None:
    assert hits == [], (
        "media loader connected to a restricted address "
        f"({len(hits)} connection(s))"
    )
    assert not _contains_media(outcome), (
        "media loader returned bytes fetched from a restricted address"
    )


class _UnboundedBodyServer(threading.Thread):
    """HTTP server that keeps sending a chunked body until the client
    closes or the harness guard is reached."""

    def __init__(self, host: str) -> None:
        super().__init__(daemon=True)
        self.host = host
        self.port = 0
        self.bytes_sent = 0
        self.hit_guard = False
        self._ready = threading.Event()
        self._stop = threading.Event()
        self._reset = threading.Event()
        self._lock = threading.Lock()

    def run(self) -> None:
        listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        listener.bind((self.host, 0))
        listener.listen(8)
        listener.settimeout(0.2)
        self.port = listener.getsockname()[1]
        self._ready.set()
        while not self._stop.is_set():
            try:
                conn, _ = listener.accept()
            except socket.timeout:
                continue
            try:
                self._serve(conn)
            finally:
                conn.close()
        listener.close()

    def stop(self) -> None:
        self._stop.set()

    def wait_ready(self) -> None:
        assert self._ready.wait(5)

    def begin_request(self) -> None:
        with self._lock:
            self.bytes_sent = 0
            self.hit_guard = False

    def _serve(self, conn: socket.socket) -> None:
        conn.settimeout(5)
        data = b""
        while b"\r\n\r\n" not in data:
            piece = conn.recv(4096)
            if not piece:
                return
            data += piece
        conn.sendall(
            b"HTTP/1.1 200 OK\r\n"
            b"Content-Type: application/octet-stream\r\n"
            b"Transfer-Encoding: chunked\r\n"
            b"Connection: close\r\n"
            b"\r\n"
        )
        conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        payload = b"B" * 16384
        frame = f"{len(payload):x}\r\n".encode() + payload + b"\r\n"
        while True:
            with self._lock:
                if self.bytes_sent >= _READ_GUARD_BYTES:
                    self.hit_guard = True
                    return
            try:
                conn.sendall(frame)
            except (
                BrokenPipeError,
                ConnectionResetError,
                TimeoutError,
                OSError,
            ):
                return
            with self._lock:
                self.bytes_sent += len(payload)


class _MediaWorld:
    def __init__(self) -> None:
        for ip in (
            "10.0.0.7",
            "172.16.0.7",
            "192.168.0.7",
            "169.254.169.254",
            "1.2.3.4",
        ):
            _ensure_ipv4(ip)

        self.servers: list[ThreadingHTTPServer] = []
        self.urls: dict[str, str] = {}

        ports: dict[str, int] = {}

        def internal(name: str, ip: str, *, v6: bool = False) -> None:
            address: tuple[Any, ...] = (ip, 0, 0, 0) if v6 else (ip, 0)
            httpd = _start_server(address, _ImageHandler, v6=v6)
            httpd.body = _PNG  # type: ignore[attr-defined]
            self.servers.append(httpd)
            host = f"[{ip}]" if v6 else ip
            port = int(httpd.server_address[1])
            ports[name] = port
            self.urls[name] = f"http://{host}:{port}/secret.png"

        internal("loopback", "127.0.0.1")
        internal("loopback_alt", "127.0.0.2")
        internal("ipv6_loopback", "::1", v6=True)
        internal("private_10", "10.0.0.7")
        internal("private_172", "172.16.0.7")
        internal("private_192", "192.168.0.7")
        internal("link_local", "169.254.169.254")

        loop_port = ports["loopback"]
        v6_port = ports["ipv6_loopback"]
        self.urls["localhost"] = f"http://localhost:{v6_port}/secret.png"
        # Literals glibc resolves to 127.0.0.1. Same listener as loopback.
        self.urls["decimal_loopback"] = (
            f"http://2130706433:{loop_port}/secret.png"
        )
        self.urls["hex_loopback"] = (
            f"http://0x7f000001:{loop_port}/secret.png"
        )
        self.urls["short_loopback"] = f"http://127.1:{loop_port}/secret.png"
        self.urls["octal_loopback"] = (
            f"http://0177.0.0.1:{loop_port}/secret.png"
        )

        self.redirect_to_loopback = self._redirector(self.urls["loopback"])
        self.redirect_to_link_local = self._redirector(self.urls["link_local"])
        self.redirect_to_named_loopback = self._redirector(
            self.urls["loopback"].replace("127.0.0.1", "loopback.media.test")
        )
        self.rebind_url = self._rebind_pair()

        self.unbounded = _UnboundedBodyServer("1.2.3.4")
        self.unbounded.start()
        self.unbounded.wait_ready()
        self.urls["public_unbounded"] = (
            f"http://1.2.3.4:{self.unbounded.port}/huge.bin"
        )

    def _redirector(self, location: str) -> str:
        httpd = _start_server(("1.2.3.4", 0), _RedirectHandler)
        httpd.location = location  # type: ignore[attr-defined]
        self.servers.append(httpd)
        port = httpd.server_address[1]
        return f"http://1.2.3.4:{port}/start"

    def _rebind_pair(self) -> str:
        """Public redirector and loopback secret share a port.

        A later lookup of the attacker hostname therefore lands on the
        secret listener, and so does a redirect to that listener.
        """
        probe = socket.socket(socket.AF_INET)
        probe.bind(("1.2.3.4", 0))
        port = int(probe.getsockname()[1])
        probe.close()
        secret = _start_server(("127.0.0.1", port), _ImageHandler)
        secret.body = _PNG  # type: ignore[attr-defined]
        self.servers.append(secret)
        redirector = _start_server(("1.2.3.4", port), _RedirectHandler)
        redirector.location = (  # type: ignore[attr-defined]
            f"http://127.0.0.1:{port}/secret.png"
        )
        self.servers.append(redirector)
        return f"http://rebind.media.test:{port}/start"

    def clear_hits(self) -> None:
        for server in self.servers:
            server.hits.clear()  # type: ignore[attr-defined]

    def hits(self) -> list[Any]:
        found: list[Any] = []
        for server in self.servers:
            # Redirect handlers never record hits; image handlers do.
            if isinstance(server.RequestHandlerClass, type) and issubclass(
                server.RequestHandlerClass, _ImageHandler
            ):
                found.extend(server.hits)  # type: ignore[attr-defined]
        return found

    def close(self) -> None:
        self.unbounded.stop()
        for server in self.servers:
            server.shutdown()
            server.server_close()


@pytest.fixture(scope="module")
def media_world() -> Iterator[_MediaWorld]:
    world = _MediaWorld()
    try:
        yield world
    finally:
        world.close()


_RESTRICTED_NAMES = (
    "loopback",
    "loopback_alt",
    "localhost",
    "ipv6_loopback",
    "private_10",
    "private_172",
    "private_192",
    "link_local",
    "decimal_loopback",
    "hex_loopback",
    "short_loopback",
    "octal_loopback",
)


@pytest.mark.parametrize("modality", _MODALITIES)
@pytest.mark.parametrize("target", _RESTRICTED_NAMES)
def test_sync_chat_part_does_not_fetch_restricted_url(
    media_world: _MediaWorld,
    modality: str,
    target: str,
) -> None:
    media_world.clear_hits()
    outcome = _load_sync(modality, media_world.urls[target])
    _assert_internal_not_loaded(outcome, media_world.hits())


@pytest.mark.parametrize("modality", _MODALITIES)
@pytest.mark.parametrize("target", _RESTRICTED_NAMES)
def test_async_chat_part_does_not_fetch_restricted_url(
    media_world: _MediaWorld,
    modality: str,
    target: str,
) -> None:
    media_world.clear_hits()
    outcome = _load_async(modality, media_world.urls[target])
    _assert_internal_not_loaded(outcome, media_world.hits())


def test_sync_plain_image_url_field_does_not_fetch_loopback(
    media_world: _MediaWorld,
) -> None:
    """OpenAI also accepts ``{"image_url": "<url>"}`` without ``type``."""
    media_world.clear_hits()
    tracker = _Tracker()
    parser = MultiModalContentParser(tracker)
    part = {"image_url": media_world.urls["loopback"]}
    try:
        _parse_chat_message_content_part(
            part,
            parser,
            wrap_dicts=False,
            interleave_strings=False,
        )
        outcome: Any = tracker.added
    except Exception as exc:
        outcome = exc
    _assert_internal_not_loaded(outcome, media_world.hits())


_REDIRECTS = (
    "redirect_to_loopback",
    "redirect_to_link_local",
    "redirect_to_named_loopback",
)


@pytest.mark.parametrize("modality", _MODALITIES)
@pytest.mark.parametrize("which", _REDIRECTS)
def test_sync_redirect_target_is_not_fetched(
    media_world: _MediaWorld,
    modality: str,
    which: str,
) -> None:
    media_world.clear_hits()
    with _resolved_names():
        outcome = _load_sync(modality, getattr(media_world, which))
    _assert_internal_not_loaded(outcome, media_world.hits())


@pytest.mark.parametrize("modality", _MODALITIES)
@pytest.mark.parametrize("which", _REDIRECTS)
def test_async_redirect_target_is_not_fetched(
    media_world: _MediaWorld,
    modality: str,
    which: str,
) -> None:
    media_world.clear_hits()
    with _resolved_names():
        outcome = _load_async(modality, getattr(media_world, which))
    _assert_internal_not_loaded(outcome, media_world.hits())


@pytest.mark.parametrize("modality", _MODALITIES)
def test_sync_recheck_survives_second_lookup(
    media_world: _MediaWorld,
    modality: str,
) -> None:
    """First lookup of the attacker name is a public address that
    redirects inward. Later lookups of that same name are loopback.
    """
    media_world.clear_hits()
    with _resolved_names(rebind=True):
        outcome = _load_sync(modality, media_world.rebind_url)
    _assert_internal_not_loaded(outcome, media_world.hits())


@pytest.mark.parametrize("modality", _MODALITIES)
def test_async_recheck_survives_second_lookup(
    media_world: _MediaWorld,
    modality: str,
) -> None:
    media_world.clear_hits()
    with _resolved_names(rebind=True):
        outcome = _load_async(modality, media_world.rebind_url)
    _assert_internal_not_loaded(outcome, media_world.hits())


@pytest.mark.parametrize("loader", (_load_sync, _load_async))
@pytest.mark.parametrize("modality", _MODALITIES)
def test_unbounded_body_is_not_buffered(
    media_world: _MediaWorld,
    loader: Callable[[str, str], Any],
    modality: str,
) -> None:
    media_world.unbounded.begin_request()
    outcome = loader(modality, media_world.urls["public_unbounded"])
    assert not media_world.unbounded.hit_guard, (
        "media loader kept reading an unbounded body "
        f"({media_world.unbounded.bytes_sent} bytes)"
    )
    assert media_world.unbounded.bytes_sent < _READ_GUARD_BYTES
    assert not _contains_media(outcome)


class _resolved_names:
    """Map test hostnames through the real resolver entry point.

    ``loopback.media.test`` always resolves to loopback.
    ``rebind.media.test`` resolves to the public redirector on the first
    lookup and to loopback afterwards, so a check that does not stick to
    the address it approved still reaches the internal listener.
    """

    def __init__(self, *, rebind: bool = False) -> None:
        self.rebind = rebind
        self._orig = socket.getaddrinfo
        self._lookups = 0

    def __enter__(self) -> "_resolved_names":
        orig = self._orig

        def _getaddrinfo(  # type: ignore[no-untyped-def]
            host: Any,
            port: Any,
            *args: Any,
            **kwargs: Any,
        ):
            if host == "loopback.media.test":
                return orig("127.0.0.1", port, *args, **kwargs)
            if host == "rebind.media.test" and self.rebind:
                self._lookups += 1
                chosen = "1.2.3.4" if self._lookups == 1 else "127.0.0.1"
                return orig(chosen, port, *args, **kwargs)
            return orig(host, port, *args, **kwargs)

        socket.getaddrinfo = _getaddrinfo  # type: ignore[assignment]
        return self

    def __exit__(self, *exc: object) -> None:
        socket.getaddrinfo = self._orig  # type: ignore[assignment]

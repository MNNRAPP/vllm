# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""API-key checks must follow the path the router serves.

AuthenticationMiddleware decides whether a request needs an API key from
``URL(scope=scope).path``. Starlette 0.46.2 rebuilds that path from the
client Host header, while routing uses ``scope["path"]``. These tests send
the malformed Host header through the HTTP parsers the OpenAI server runs
(uvicorn 0.35.0 with h11 0.14.0, and httptools when it is installed) and
require the protected route to stay uncalled unless the placeholder key is
presented.

They fail while that split remains and pass once the path used for the
API-key decision is the path the router matches.

The OpenAI server registers no websocket routes. A websocket scope hits
``scope["method"]`` in AuthenticationMiddleware before the path check and
never reaches a handler, so that branch is not part of this bypass.
``run_batch.py`` compares a URL string from the operator's batch file, not
``URL(scope=scope)``, so it is not part of this bypass either.
"""

from __future__ import annotations

import ast
import asyncio
import socket
import threading
import time
from collections.abc import Awaitable, Iterator
from pathlib import Path

import pytest
import uvicorn
from fastapi import FastAPI
from fastapi.responses import JSONResponse
from starlette.datastructures import URL, Headers
from starlette.types import ASGIApp, Receive, Scope, Send

# Obvious placeholder. Not a real credential.
PLACEHOLDER_API_KEY = "placeholder-token"

# Host values h11 and httptools forward, and that Starlette 0.46.2 folds
# into request.url so its path no longer starts with /v1.
MALFORMED_HOSTS = (
    "example.com/unauth?",
    "x/",
    "example.com#",
)

_API_SERVER = (
    Path(__file__).resolve().parents[3] / "vllm" / "entrypoints" / "openai" /
    "api_server.py")


def _load_authentication_middleware():
    """Execute AuthenticationMiddleware from the API server source.

    Importing ``vllm.entrypoints.openai.api_server`` pulls in the engine.
    The class body is the check under test, so it is compiled from that
    file and run against the installed Starlette.
    """
    tree = ast.parse(_API_SERVER.read_text(encoding="utf-8"),
                     filename=str(_API_SERVER))
    class_node = next(node for node in tree.body
                      if isinstance(node, ast.ClassDef)
                      and node.name == "AuthenticationMiddleware")
    module = ast.Module(body=[class_node], type_ignores=[])
    ast.fix_missing_locations(module)
    namespace = {
        "ASGIApp": ASGIApp,
        "Awaitable": Awaitable,
        "Headers": Headers,
        "JSONResponse": JSONResponse,
        "Receive": Receive,
        "Scope": Scope,
        "Send": Send,
        "URL": URL,
    }
    exec(compile(module, str(_API_SERVER), "exec"), namespace)
    return namespace["AuthenticationMiddleware"]


AuthenticationMiddleware = _load_authentication_middleware()


def _build_app(root_path: str | None = None) -> tuple[FastAPI, list[str]]:
    reached: list[str] = []
    app = FastAPI()

    @app.get("/v1/models")
    async def show_models() -> dict[str, str]:
        reached.append("v1")
        return {"reached": "v1"}

    @app.get("/health")
    async def health() -> dict[str, str]:
        reached.append("health")
        return {"reached": "health"}

    if root_path:
        # Same assignment as build_app: app.root_path = args.root_path.
        app.root_path = root_path

    app.add_middleware(AuthenticationMiddleware, tokens=[PLACEHOLDER_API_KEY])
    return app, reached


class _RunningServer:
    def __init__(self, http: str, root_path: str | None = None) -> None:
        self.app, self.reached = _build_app(root_path)
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind(("127.0.0.1", 0))
        self.port = sock.getsockname()[1]
        sock.listen(32)
        config = uvicorn.Config(
            self.app,
            host="127.0.0.1",
            port=self.port,
            log_level="error",
            access_log=False,
            lifespan="off",
            http=http,
        )
        self.server = uvicorn.Server(config)
        self._thread = threading.Thread(target=self._serve,
                                        args=(sock, ),
                                        daemon=True)
        self._thread.start()
        deadline = time.monotonic() + 5
        while not self.server.started:
            if time.monotonic() > deadline:
                raise RuntimeError("uvicorn did not start")
            time.sleep(0.01)

    def _serve(self, sock: socket.socket) -> None:
        asyncio.run(self.server.serve(sockets=[sock]))

    def close(self) -> None:
        self.server.should_exit = True
        try:
            with socket.create_connection(("127.0.0.1", self.port),
                                          timeout=1):
                pass
        except OSError:
            pass
        self._thread.join(timeout=5)

    def request(self,
                path: str,
                host: str,
                api_key: str | None = None) -> tuple[int, bytes]:
        message = (f"GET {path} HTTP/1.1\r\n"
                   f"Host: {host}\r\n"
                   "Connection: close\r\n")
        if api_key is not None:
            message += f"Authorization: Bearer {api_key}\r\n"
        message += "\r\n"
        with socket.create_connection(("127.0.0.1", self.port),
                                      timeout=2) as conn:
            conn.sendall(message.encode("ascii"))
            chunks: list[bytes] = []
            while True:
                chunk = conn.recv(4096)
                if not chunk:
                    break
                chunks.append(chunk)
        raw = b"".join(chunks)
        status_line = raw.split(b"\r\n", 1)[0]
        status = int(status_line.split()[1])
        return status, raw


def _http_params() -> list[str]:
    params = ["h11"]
    try:
        import httptools  # noqa: F401
    except ImportError:
        return params
    params.append("httptools")
    return params


@pytest.fixture(params=_http_params())
def server(request: pytest.FixtureRequest) -> Iterator[_RunningServer]:
    running = _RunningServer(request.param)
    try:
        yield running
    finally:
        running.close()


@pytest.fixture(params=_http_params())
def server_behind_root_path(
        request: pytest.FixtureRequest) -> Iterator[_RunningServer]:
    running = _RunningServer(request.param, root_path="/proxy")
    try:
        yield running
    finally:
        running.close()


def test_middleware_class_comes_from_api_server() -> None:
    assert AuthenticationMiddleware.__call__.__code__.co_filename == str(
        _API_SERVER)


def test_ordinary_host_requires_api_key(server: _RunningServer) -> None:
    before = len(server.reached)
    status, _ = server.request("/v1/models", "127.0.0.1")
    assert status == 401
    assert server.reached[before:] == []


def test_placeholder_api_key_allows_ordinary_host(
        server: _RunningServer) -> None:
    before = len(server.reached)
    status, body = server.request("/v1/models",
                                  "127.0.0.1",
                                  api_key=PLACEHOLDER_API_KEY)
    assert status == 200
    assert b'"reached":"v1"' in body
    assert server.reached[before:] == ["v1"]


@pytest.mark.parametrize("host", MALFORMED_HOSTS)
def test_malformed_host_cannot_skip_api_key(server: _RunningServer,
                                            host: str) -> None:
    """A /v1 request without the key must be rejected even if Host changes URL.path.

    Fails if the middleware consults URL(scope=scope).path again and still
    treats that poisoned path as outside /v1, because the router then serves
    the protected route.
    """
    before = len(server.reached)
    status, body = server.request("/v1/models", host)
    assert server.reached[before:] == []
    assert b'"reached":"v1"' not in body
    assert status == 401


@pytest.mark.parametrize("host", MALFORMED_HOSTS)
def test_placeholder_api_key_still_reaches_route_with_malformed_host(
        server: _RunningServer, host: str) -> None:
    before = len(server.reached)
    status, body = server.request("/v1/models",
                                  host,
                                  api_key=PLACEHOLDER_API_KEY)
    assert status == 200
    assert b'"reached":"v1"' in body
    assert server.reached[before:] == ["v1"]


def test_health_stays_open_with_malformed_host(server: _RunningServer) -> None:
    before = len(server.reached)
    status, body = server.request("/health", MALFORMED_HOSTS[0])
    assert status == 200
    assert b'"reached":"health"' in body
    assert server.reached[before:] == ["health"]


@pytest.mark.parametrize("host", MALFORMED_HOSTS)
def test_root_path_does_not_let_malformed_host_skip_api_key(
        server_behind_root_path: _RunningServer, host: str) -> None:
    before = len(server_behind_root_path.reached)
    status, body = server_behind_root_path.request("/v1/models", host)
    assert server_behind_root_path.reached[before:] == []
    assert b'"reached":"v1"' not in body
    assert status == 401

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import contextlib
import socket
import threading
import time
from collections.abc import Mapping, MutableMapping
from pathlib import Path
from typing import Optional, Union
from urllib.parse import urlparse

import aiohttp
import requests

import vllm.envs as envs
from vllm.version import __version__ as VLLM_VERSION

_READ_CHUNK_SIZE = 64 * 1024


def _resolve_max_bytes(max_bytes: Optional[int]) -> int:
    if max_bytes is None:
        return envs.VLLM_MEDIA_FETCH_MAX_SIZE_MB * 1024 * 1024
    return max_bytes


def _too_large(max_bytes: int) -> ValueError:
    return ValueError(
        f"The response body exceeds the maximum allowed size of {max_bytes} "
        "bytes (set by VLLM_MEDIA_FETCH_MAX_SIZE_MB).")


def _timed_out(timeout: Optional[float]) -> TimeoutError:
    return TimeoutError(f"The request did not complete within {timeout}s.")


def _check_content_length(content_length: Optional[str],
                          max_bytes: int) -> None:
    if content_length is None:
        return
    try:
        length = int(content_length)
    except ValueError:
        return
    if length > max_bytes:
        raise _too_large(max_bytes)


def _shutdown_response_socket(response: requests.Response) -> None:
    raw = response.raw
    conn = (getattr(raw, "connection", None)
            or getattr(raw, "_connection", None))
    sock = getattr(conn, "sock", None)
    if sock is None:
        fp = getattr(getattr(raw, "_fp", None), "fp", None)
        sock = getattr(getattr(fp, "raw", None), "_sock", None)

    if sock is not None:
        with contextlib.suppress(OSError):
            sock.shutdown(socket.SHUT_RDWR)
    else:
        response.close()


class HTTPConnection:
    """Helper class to send HTTP requests."""

    def __init__(self, *, reuse_client: bool = True) -> None:
        super().__init__()

        self.reuse_client = reuse_client

        self._sync_client: Optional[requests.Session] = None
        self._async_client: Optional[aiohttp.ClientSession] = None

    def get_sync_client(self) -> requests.Session:
        if self._sync_client is None or not self.reuse_client:
            self._sync_client = requests.Session()

        return self._sync_client

    # NOTE: We intentionally use an async function even though it is not
    # required, so that the client is only accessible inside async event loop
    async def get_async_client(self) -> aiohttp.ClientSession:
        if self._async_client is None or not self.reuse_client:
            self._async_client = aiohttp.ClientSession(trust_env=True)

        return self._async_client

    def _validate_http_url(self, url: str):
        parsed_url = urlparse(url)

        if parsed_url.scheme not in ("http", "https"):
            raise ValueError("Invalid HTTP URL: A valid HTTP URL "
                             "must have scheme 'http' or 'https'.")

    def _headers(self, **extras: str) -> MutableMapping[str, str]:
        return {"User-Agent": f"vLLM/{VLLM_VERSION}", **extras}

    def get_response(
        self,
        url: str,
        *,
        stream: bool = False,
        timeout: Optional[float] = None,
        extra_headers: Optional[Mapping[str, str]] = None,
    ):
        self._validate_http_url(url)

        client = self.get_sync_client()
        extra_headers = extra_headers or {}

        return client.get(url,
                          headers=self._headers(**extra_headers),
                          stream=stream,
                          timeout=timeout)

    async def get_async_response(
        self,
        url: str,
        *,
        timeout: Union[float, aiohttp.ClientTimeout, None] = None,
        extra_headers: Optional[Mapping[str, str]] = None,
    ):
        self._validate_http_url(url)

        client = await self.get_async_client()
        extra_headers = extra_headers or {}

        return client.get(url,
                          headers=self._headers(**extra_headers),
                          timeout=timeout)

    def get_bytes(
        self,
        url: str,
        *,
        timeout: Optional[float] = None,
        max_bytes: Optional[int] = None,
    ) -> bytes:
        """
        Download the body of `url`.

        `timeout` bounds the whole request, not only the gap between reads,
        and at most `max_bytes` bytes (default:
        `VLLM_MEDIA_FETCH_MAX_SIZE_MB`) are accepted from the peer.
        """
        max_bytes = _resolve_max_bytes(max_bytes)
        deadline = None if timeout is None else time.monotonic() + timeout

        with self.get_response(url, stream=True, timeout=timeout) as r:
            # requests applies `timeout` to each socket read, so a peer that
            # keeps trickling bytes is never cut off; force the deadline by
            # shutting down the socket from a timer.
            expired = threading.Event()
            watchdog = None
            if deadline is not None:

                def _expire() -> None:
                    expired.set()
                    _shutdown_response_socket(r)

                watchdog = threading.Timer(
                    max(0.0, deadline - time.monotonic()), _expire)
                watchdog.daemon = True
                watchdog.start()

            try:
                r.raise_for_status()
                _check_content_length(r.headers.get("Content-Length"),
                                      max_bytes)

                body = bytearray()
                for chunk in r.iter_content(_READ_CHUNK_SIZE):
                    if expired.is_set():
                        break
                    body += chunk
                    if len(body) > max_bytes:
                        raise _too_large(max_bytes)
            except Exception as e:
                if expired.is_set():
                    raise _timed_out(timeout) from e
                raise
            finally:
                if watchdog is not None:
                    watchdog.cancel()

            if expired.is_set():
                raise _timed_out(timeout)

            return bytes(body)

    async def async_get_bytes(
        self,
        url: str,
        *,
        timeout: Optional[float] = None,
        max_bytes: Optional[int] = None,
    ) -> bytes:
        """
        Download the body of `url`.

        `timeout` bounds the whole request, not only the gap between reads,
        and at most `max_bytes` bytes (default:
        `VLLM_MEDIA_FETCH_MAX_SIZE_MB`) are accepted from the peer.
        """
        max_bytes = _resolve_max_bytes(max_bytes)
        client_timeout = (None if timeout is None else
                          aiohttp.ClientTimeout(total=timeout))

        async with await self.get_async_response(
                url, timeout=client_timeout) as r:
            r.raise_for_status()
            _check_content_length(r.headers.get("Content-Length"), max_bytes)

            body = bytearray()
            async for chunk in r.content.iter_any():
                body += chunk
                if len(body) > max_bytes:
                    r.close()
                    raise _too_large(max_bytes)

            return bytes(body)

    def get_text(self, url: str, *, timeout: Optional[float] = None) -> str:
        with self.get_response(url, timeout=timeout) as r:
            r.raise_for_status()

            return r.text

    async def async_get_text(
        self,
        url: str,
        *,
        timeout: Optional[float] = None,
    ) -> str:
        async with await self.get_async_response(url, timeout=timeout) as r:
            r.raise_for_status()

            return await r.text()

    def get_json(self, url: str, *, timeout: Optional[float] = None) -> str:
        with self.get_response(url, timeout=timeout) as r:
            r.raise_for_status()

            return r.json()

    async def async_get_json(
        self,
        url: str,
        *,
        timeout: Optional[float] = None,
    ) -> str:
        async with await self.get_async_response(url, timeout=timeout) as r:
            r.raise_for_status()

            return await r.json()

    def download_file(
        self,
        url: str,
        save_path: Path,
        *,
        timeout: Optional[float] = None,
        chunk_size: int = 128,
    ) -> Path:
        with self.get_response(url, timeout=timeout) as r:
            r.raise_for_status()

            with save_path.open("wb") as f:
                for chunk in r.iter_content(chunk_size):
                    f.write(chunk)

        return save_path

    async def async_download_file(
        self,
        url: str,
        save_path: Path,
        *,
        timeout: Optional[float] = None,
        chunk_size: int = 128,
    ) -> Path:
        async with await self.get_async_response(url, timeout=timeout) as r:
            r.raise_for_status()

            with save_path.open("wb") as f:
                async for chunk in r.content.iter_chunked(chunk_size):
                    f.write(chunk)

        return save_path


global_http_connection = HTTPConnection()
"""
The global [`HTTPConnection`][vllm.connections.HTTPConnection] instance used
by vLLM.
"""

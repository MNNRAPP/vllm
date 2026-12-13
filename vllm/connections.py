# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import ipaddress
import socket
from collections.abc import Mapping, MutableMapping
from pathlib import Path
from typing import Any, Optional
from urllib.parse import urlparse

import aiohttp
import requests
from requests.adapters import HTTPAdapter
from urllib3.connection import HTTPConnection as _U3HTTPConnection
from urllib3.connection import HTTPSConnection as _U3HTTPSConnection
from urllib3.connectionpool import HTTPConnectionPool, HTTPSConnectionPool
from urllib3.exceptions import (ConnectTimeoutError, NameResolutionError,
                                NewConnectionError)

import vllm.envs as envs
from vllm.version import __version__ as VLLM_VERSION

_NAT64_PREFIX = ipaddress.IPv6Network("64:ff9b::/96")


class BlockedAddressError(OSError):
    """Raised when an outbound connection targets a non-public address."""


class ResponseTooLargeError(ValueError):
    """Raised when a response body exceeds the configured size limit."""


def is_public_address(address: str) -> bool:
    """Return whether `address` is a globally routable unicast IP."""
    try:
        ip = ipaddress.ip_address(address.split("%", 1)[0])
    except ValueError:
        return False

    if isinstance(ip, ipaddress.IPv6Address):
        embedded: Optional[ipaddress.IPv4Address] = (ip.ipv4_mapped
                                                     or ip.sixtofour)
        if embedded is None and ip.teredo is not None:
            embedded = ip.teredo[1]
        if embedded is None and ip in _NAT64_PREFIX:
            embedded = ipaddress.IPv4Address(int(ip) & 0xFFFFFFFF)
        if embedded is not None and not is_public_address(str(embedded)):
            return False

    return ip.is_global and not ip.is_multicast


def _check_address(address: str) -> None:
    if not is_public_address(address):
        raise BlockedAddressError(
            f"Refusing to connect to non-public address {address}. Set "
            "VLLM_MEDIA_URL_ALLOW_PRIVATE_NETWORK=1 to allow it.")


def _create_public_connection(
    address: tuple[str, int],
    timeout: Any,
    source_address: Optional[tuple[str, int]],
    socket_options: Any,
) -> socket.socket:
    """Resolve `address` once, require every result to be public, and
    connect to one of exactly those results."""
    host, port = address
    if host.startswith("["):
        host = host.strip("[]")

    infos = socket.getaddrinfo(host, port, 0, socket.SOCK_STREAM)
    if not infos:
        raise OSError(f"getaddrinfo returned no results for {host}")
    for *_, sockaddr in infos:
        _check_address(sockaddr[0])

    err: Optional[OSError] = None
    for family, socktype, proto, _, sockaddr in infos:
        sock = None
        try:
            sock = socket.socket(family, socktype, proto)
            for opt in socket_options or ():
                sock.setsockopt(*opt)
            if timeout is not socket._GLOBAL_DEFAULT_TIMEOUT:  # type: ignore[attr-defined]
                sock.settimeout(timeout)
            if source_address:
                sock.bind(source_address)
            sock.connect(sockaddr)
            return sock
        except OSError as e:
            err = e
            if sock is not None:
                sock.close()

    assert err is not None
    raise err


class _PublicConnectionMixin:

    def _new_conn(self) -> socket.socket:
        try:
            return _create_public_connection(
                (self._dns_host, self.port),  # type: ignore[attr-defined]
                self.timeout,  # type: ignore[attr-defined]
                self.source_address,  # type: ignore[attr-defined]
                self.socket_options,  # type: ignore[attr-defined]
            )
        except socket.gaierror as e:
            raise NameResolutionError(
                self.host,  # type: ignore[attr-defined]
                self,  # type: ignore[arg-type]
                e) from e
        except socket.timeout as e:
            raise ConnectTimeoutError(
                self, f"Connection to {self.host} timed out.") from e  # type: ignore[attr-defined]
        except OSError as e:
            raise NewConnectionError(
                self,  # type: ignore[arg-type]
                f"Failed to establish a new connection: {e}") from e


class _PublicHTTPConnection(_PublicConnectionMixin, _U3HTTPConnection):
    pass


class _PublicHTTPSConnection(_PublicConnectionMixin, _U3HTTPSConnection):
    pass


class _PublicHTTPConnectionPool(HTTPConnectionPool):
    ConnectionCls = _PublicHTTPConnection


class _PublicHTTPSConnectionPool(HTTPSConnectionPool):
    ConnectionCls = _PublicHTTPSConnection


_PUBLIC_POOL_CLASSES = {
    "http": _PublicHTTPConnectionPool,
    "https": _PublicHTTPSConnectionPool,
}


class _PublicHTTPAdapter(HTTPAdapter):
    """Adapter whose sockets may only connect to public addresses."""

    def init_poolmanager(self, *args, **kwargs) -> None:
        super().init_poolmanager(*args, **kwargs)
        self.poolmanager.pool_classes_by_scheme = _PUBLIC_POOL_CLASSES

    def proxy_manager_for(self, proxy, **proxy_kwargs):
        if proxy.lower().startswith("socks"):
            raise BlockedAddressError(
                "SOCKS proxies are not supported for media fetches unless "
                "VLLM_MEDIA_URL_ALLOW_PRIVATE_NETWORK=1 is set.")
        manager = super().proxy_manager_for(proxy, **proxy_kwargs)
        manager.pool_classes_by_scheme = _PUBLIC_POOL_CLASSES
        return manager


class _PublicTCPConnector(aiohttp.TCPConnector):
    """Connector that only connects to public addresses.

    `_resolve_host` returns the exact addresses the connector connects to,
    including for IP literals that bypass the resolver, so checking them
    here leaves no second lookup between the check and the connection.
    """

    async def _resolve_host(self, *args, **kwargs):
        hosts = await super()._resolve_host(*args, **kwargs)
        for host in hosts:
            _check_address(host["host"])
        return hosts


class HTTPConnection:
    """Helper class to send HTTP requests."""

    def __init__(self, *, reuse_client: bool = True) -> None:
        super().__init__()

        self.reuse_client = reuse_client

        self._sync_client: Optional[requests.Session] = None
        self._async_client: Optional[aiohttp.ClientSession] = None

    def get_sync_client(self) -> requests.Session:
        if self._sync_client is None or not self.reuse_client:
            session = requests.Session()
            if not envs.VLLM_MEDIA_URL_ALLOW_PRIVATE_NETWORK:
                adapter = _PublicHTTPAdapter()
                session.mount("http://", adapter)
                session.mount("https://", adapter)
            self._sync_client = session

        return self._sync_client

    # NOTE: We intentionally use an async function even though it is not
    # required, so that the client is only accessible inside async event loop
    async def get_async_client(self) -> aiohttp.ClientSession:
        if self._async_client is None or not self.reuse_client:
            connector = (None if envs.VLLM_MEDIA_URL_ALLOW_PRIVATE_NETWORK
                         else _PublicTCPConnector())
            self._async_client = aiohttp.ClientSession(connector=connector,
                                                       trust_env=True)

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
        timeout: Optional[float] = None,
        extra_headers: Optional[Mapping[str, str]] = None,
    ):
        self._validate_http_url(url)

        client = await self.get_async_client()
        extra_headers = extra_headers or {}

        return client.get(url,
                          headers=self._headers(**extra_headers),
                          timeout=timeout)

    @staticmethod
    def _check_content_length(headers: Mapping[str, str],
                              max_bytes: Optional[int]) -> None:
        if max_bytes is None:
            return
        content_length = headers.get("Content-Length")
        if content_length is not None and content_length.isdigit() \
                and int(content_length) > max_bytes:
            raise ResponseTooLargeError(
                f"Response size {content_length} exceeds the limit of "
                f"{max_bytes} bytes.")

    @staticmethod
    def _too_large(max_bytes: int) -> ResponseTooLargeError:
        return ResponseTooLargeError(
            f"Response exceeds the limit of {max_bytes} bytes.")

    def get_bytes(
        self,
        url: str,
        *,
        timeout: Optional[float] = None,
        max_bytes: Optional[int] = None,
    ) -> bytes:
        with self.get_response(url, stream=max_bytes is not None,
                               timeout=timeout) as r:
            r.raise_for_status()

            if max_bytes is None:
                return r.content

            self._check_content_length(r.headers, max_bytes)
            data = bytearray()
            for chunk in r.iter_content(chunk_size=64 * 1024):
                data += chunk
                if len(data) > max_bytes:
                    raise self._too_large(max_bytes)
            return bytes(data)

    async def async_get_bytes(
        self,
        url: str,
        *,
        timeout: Optional[float] = None,
        max_bytes: Optional[int] = None,
    ) -> bytes:
        async with await self.get_async_response(url, timeout=timeout) as r:
            r.raise_for_status()

            if max_bytes is None:
                return await r.read()

            self._check_content_length(r.headers, max_bytes)
            data = bytearray()
            async for chunk in r.content.iter_chunked(64 * 1024):
                data += chunk
                if len(data) > max_bytes:
                    raise self._too_large(max_bytes)
            return bytes(data)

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

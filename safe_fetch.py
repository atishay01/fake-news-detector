"""Fetch a user-supplied URL without becoming a server-side request forgery proxy.

The app lets visitors paste an article URL and the *server* downloads it. Unchecked,
that lets anyone make the host request ``http://169.254.169.254/...`` (cloud
metadata), ``http://localhost:...`` or other internal services. This module:

* allows only http/https;
* resolves the hostname and refuses private, loopback, link-local, multicast,
  reserved and unspecified addresses (IPv4 and IPv6, including decimal/octal
  IP spellings, which the resolver normalises);
* follows redirects by hand, re-validating every hop (a public page may redirect
  to an internal address);
* caps the download size and requires an HTML/text content type.

Residual risk, documented rather than hidden: the name is resolved once here and
again by ``requests`` when connecting, so a DNS-rebinding attacker with control of
a domain could in theory still win the race. For strong isolation, run the app
without access to internal networks.
"""
from __future__ import annotations

import ipaddress
import socket
from urllib.parse import urljoin, urlparse

import requests

MAX_BYTES = 2_000_000
MAX_REDIRECTS = 5
ALLOWED_SCHEMES = {"http", "https"}
ALLOWED_CONTENT_TYPES = ("text/html", "application/xhtml+xml", "text/plain")


class UnsafeURLError(ValueError):
    """The URL is not allowed to be fetched by the server."""


def validate_public_url(url: str) -> str:
    """Return ``url`` if it points at a public host, else raise UnsafeURLError."""
    candidate = (url or "").strip()
    if not candidate:
        raise UnsafeURLError("Enter a URL.")
    if "://" not in candidate:
        candidate = "https://" + candidate  # people paste "reuters.com/..."
    parsed = urlparse(candidate)
    if parsed.scheme.lower() not in ALLOWED_SCHEMES:
        raise UnsafeURLError("Only http:// and https:// URLs are allowed.")
    host = parsed.hostname
    if not host:
        raise UnsafeURLError("The URL has no host name.")
    try:
        port = parsed.port
    except ValueError as exc:
        raise UnsafeURLError("The URL has an invalid port.") from exc
    try:
        infos = socket.getaddrinfo(host, port or (443 if parsed.scheme == "https" else 80),
                                   type=socket.SOCK_STREAM)
    except socket.gaierror as exc:
        raise UnsafeURLError(f"Could not resolve host {host!r}.") from exc
    if not infos:
        raise UnsafeURLError(f"Could not resolve host {host!r}.")
    for info in infos:
        addr = ipaddress.ip_address(info[4][0].split("%")[0])
        if getattr(addr, "ipv4_mapped", None):  # ::ffff:127.0.0.1
            addr = addr.ipv4_mapped
        if not addr.is_global:
            raise UnsafeURLError("That address is not a public web host, so it will not be fetched.")
    return candidate


def fetch_public_html(
    url: str,
    *,
    headers: dict | None = None,
    timeout: float = 15,
    max_bytes: int = MAX_BYTES,
    max_redirects: int = MAX_REDIRECTS,
    session: requests.Session | None = None,
) -> str:
    """GET ``url`` safely and return the decoded body (see module docstring)."""
    http = session or requests
    current = validate_public_url(url)
    for _ in range(max_redirects + 1):
        resp = http.get(current, headers=headers, timeout=timeout, stream=True,
                        allow_redirects=False)
        try:
            if resp.is_redirect or resp.status_code in (301, 302, 303, 307, 308):
                location = resp.headers.get("Location")
                if not location:
                    raise UnsafeURLError("Redirect without a Location header.")
                current = validate_public_url(urljoin(current, location))
                continue
            resp.raise_for_status()
            ctype = resp.headers.get("Content-Type", "").split(";")[0].strip().lower()
            if ctype and not ctype.startswith(ALLOWED_CONTENT_TYPES):
                raise UnsafeURLError(f"Unsupported content type: {ctype}.")
            body = bytearray()
            for chunk in resp.iter_content(chunk_size=65_536):
                body.extend(chunk)
                if len(body) > max_bytes:
                    raise UnsafeURLError(f"The page is larger than {max_bytes // 1_000_000} MB.")
            encoding = resp.encoding or "utf-8"
            return bytes(body).decode(encoding, errors="replace")
        finally:
            resp.close()
    raise UnsafeURLError("Too many redirects.")

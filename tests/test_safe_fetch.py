"""SSRF protection for the article-URL fetcher. All offline."""
from __future__ import annotations

import socket

import pytest
import safe_fetch as sf


@pytest.mark.parametrize(
    "url",
    [
        "http://127.0.0.1/",
        "http://127.0.0.1:8501/admin",
        "http://localhost/",
        "http://169.254.169.254/latest/meta-data/",  # cloud metadata
        "http://[::1]/",
        "http://10.0.0.5/",
        "http://192.168.1.1/",
        "http://172.16.0.9/",
        "http://0.0.0.0/",
        "http://2130706433/",  # decimal spelling of 127.0.0.1
        "http://0x7f000001/",  # hex spelling
        "http://[::ffff:127.0.0.1]/",  # IPv4-mapped IPv6
        "http://100.64.0.1/",  # carrier-grade NAT
    ],
)
def test_internal_addresses_are_refused(url) -> None:
    with pytest.raises(sf.UnsafeURLError):
        sf.validate_public_url(url)


@pytest.mark.parametrize("url", ["file:///etc/passwd", "ftp://example.com/x", "gopher://x", "javascript:alert(1)", ""])
def test_non_http_schemes_are_refused(url) -> None:
    with pytest.raises(sf.UnsafeURLError):
        sf.validate_public_url(url)


def test_public_address_is_accepted(monkeypatch) -> None:
    monkeypatch.setattr(socket, "getaddrinfo", lambda *a, **k: [(2, 1, 6, "", ("93.184.216.34", 443))])
    assert sf.validate_public_url("example.com/a").startswith("https://example.com")


def test_a_hostname_that_resolves_to_a_private_ip_is_refused(monkeypatch) -> None:
    monkeypatch.setattr(socket, "getaddrinfo", lambda *a, **k: [(2, 1, 6, "", ("10.1.2.3", 80))])
    with pytest.raises(sf.UnsafeURLError):
        sf.validate_public_url("http://looks-public.example/")


def test_one_private_record_among_public_ones_is_enough_to_refuse(monkeypatch) -> None:
    records = [(2, 1, 6, "", ("93.184.216.34", 80)), (2, 1, 6, "", ("127.0.0.1", 80))]
    monkeypatch.setattr(socket, "getaddrinfo", lambda *a, **k: records)
    with pytest.raises(sf.UnsafeURLError):
        sf.validate_public_url("http://mixed.example/")


def test_unresolvable_host_is_a_clean_error(monkeypatch) -> None:
    def boom(*a, **k):
        raise socket.gaierror("nope")

    monkeypatch.setattr(socket, "getaddrinfo", boom)
    with pytest.raises(sf.UnsafeURLError, match="resolve"):
        sf.validate_public_url("http://nonexistent.invalid/")


# ---- fetch_public_html with a fake HTTP session ---------------------------------
class FakeResp:
    def __init__(self, status=200, headers=None, body=b"<html>ok</html>", encoding="utf-8"):
        self.status_code = status
        self.headers = headers or {"Content-Type": "text/html; charset=utf-8"}
        self._body = body
        self.encoding = encoding
        self.is_redirect = status in (301, 302, 303, 307, 308)
        self.closed = False

    def raise_for_status(self):
        if self.status_code >= 400:
            raise RuntimeError(f"HTTP {self.status_code}")

    def iter_content(self, chunk_size=1):
        for i in range(0, len(self._body), chunk_size):
            yield self._body[i : i + chunk_size]

    def close(self):
        self.closed = True


class FakeSession:
    def __init__(self, routes):
        self.routes, self.calls = routes, []

    def get(self, url, **kwargs):
        self.calls.append((url, kwargs))
        return self.routes[url]


@pytest.fixture(autouse=True)
def public_dns(monkeypatch):
    """Resolve every name to a public IP unless a test says otherwise."""
    real = socket.getaddrinfo

    def fake(host, port, *a, **k):
        if host in {"internal.example"}:
            return [(2, 1, 6, "", ("192.168.0.9", port))]
        if host.replace(".", "").isdigit() or ":" in host or host == "localhost" or host.startswith("0x"):
            return real(host, port, *a, **k)
        return [(2, 1, 6, "", ("93.184.216.34", port))]

    monkeypatch.setattr(socket, "getaddrinfo", fake)


def test_fetch_returns_the_body_and_never_lets_requests_follow_redirects() -> None:
    s = FakeSession({"https://news.example/a": FakeResp(body=b"<p>hello</p>")})
    assert sf.fetch_public_html("https://news.example/a", session=s) == "<p>hello</p>"
    assert s.calls[0][1]["allow_redirects"] is False
    assert s.calls[0][1]["stream"] is True


def test_redirects_are_followed_and_revalidated() -> None:
    s = FakeSession({
        "https://a.example/": FakeResp(302, {"Location": "/final"}),
        "https://a.example/final": FakeResp(body=b"done"),
    })
    assert sf.fetch_public_html("https://a.example/", session=s) == "done"


def test_a_redirect_to_an_internal_host_is_blocked() -> None:
    s = FakeSession({
        "https://a.example/": FakeResp(302, {"Location": "http://internal.example/secret"}),
    })
    with pytest.raises(sf.UnsafeURLError):
        sf.fetch_public_html("https://a.example/", session=s)
    assert len(s.calls) == 1  # the internal URL was never requested


def test_a_redirect_to_cloud_metadata_is_blocked() -> None:
    s = FakeSession({"https://a.example/": FakeResp(302, {"Location": "http://169.254.169.254/"})})
    with pytest.raises(sf.UnsafeURLError):
        sf.fetch_public_html("https://a.example/", session=s)


def test_redirect_loops_are_cut_off() -> None:
    s = FakeSession({"https://a.example/": FakeResp(302, {"Location": "https://a.example/"})})
    with pytest.raises(sf.UnsafeURLError, match="redirect"):
        sf.fetch_public_html("https://a.example/", session=s, max_redirects=3)


def test_oversized_pages_are_rejected() -> None:
    s = FakeSession({"https://big.example/": FakeResp(body=b"x" * 5000)})
    with pytest.raises(sf.UnsafeURLError, match="larger"):
        sf.fetch_public_html("https://big.example/", session=s, max_bytes=1000)


@pytest.mark.parametrize("ctype", ["application/pdf", "image/png", "application/octet-stream"])
def test_non_text_content_types_are_rejected(ctype) -> None:
    s = FakeSession({"https://f.example/": FakeResp(headers={"Content-Type": ctype})})
    with pytest.raises(sf.UnsafeURLError, match="content type"):
        sf.fetch_public_html("https://f.example/", session=s)


def test_http_errors_propagate() -> None:
    s = FakeSession({"https://e.example/": FakeResp(status=404)})
    with pytest.raises(RuntimeError):
        sf.fetch_public_html("https://e.example/", session=s)


def test_connections_are_closed() -> None:
    r = FakeResp()
    sf.fetch_public_html("https://c.example/", session=FakeSession({"https://c.example/": r}))
    assert r.closed

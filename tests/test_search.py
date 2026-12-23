import asyncio

import pytest

from src.backend import search
from src.backend.helpers import filter_search_results


@pytest.mark.parametrize("url", [
    "http://127.0.0.1:8080/", "http://localhost/", "http://169.254.169.254/latest/meta-data/",
    "http://10.0.0.5/", "http://[::1]/", "file:///etc/passwd", "ftp://example.org/", "http:///x",
])
async def test_private_and_non_http_urls_are_refused(url):
    assert not await search._is_public_url(url)


async def test_public_address_is_allowed():
    assert await search._is_public_url("http://8.8.8.8/")


async def test_redirect_to_a_private_address_is_refused(monkeypatch):
    class Response:
        status = 302
        headers = {"Location": "http://127.0.0.1/admin"}

        async def __aenter__(self):
            return self

        async def __aexit__(self, *_):
            return None

    class Session:
        requested = []

        def get(self, url, **_):
            self.requested.append(url)
            return Response()

    async def _session():
        return Session()

    monkeypatch.setattr(search, "_get_http_session", _session)
    with pytest.raises(search._PageUnusableError):
        await search._download("http://8.8.8.8/")
    assert Session.requested == ["http://8.8.8.8/"]


async def test_cache_shares_one_call_and_forgets_failures():
    cache, calls = search.RunCache(), []

    async def load():
        calls.append(1)
        await asyncio.sleep(0)
        if len(calls) == 1:
            raise ValueError("first try fails")
        return "page"

    with pytest.raises(ValueError):
        await cache.get("k", load)
    assert await asyncio.gather(*(cache.get("k", load) for _ in range(3))) == ["page"] * 3
    assert len(calls) == 2


def test_blocked_domains_match_whole_names_only():
    def hit(host):
        return {"url": f"https://{host}/p", "title": "linux kernel release", "description": "linux"}

    kept = filter_search_results([hit("linux.com"), hit("x.com"), hit("m.facebook.com")], "linux")
    assert [r["url"] for r in kept] == ["https://linux.com/p"]

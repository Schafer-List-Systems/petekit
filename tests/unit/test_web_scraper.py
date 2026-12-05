"""Unit tests for WebScraper -- web fetching, rendering, and scraping into buffers."""

from __future__ import annotations

import asyncio
import shutil
import sys

import pytest
from fastapi.responses import PlainTextResponse

sys.path.insert(0, "/home/frygge/projects/AIOS/peteos-kit")
sys.path.insert(0, "/home/frygge/projects/AIOS/private/petekit/src/peteos/peteos")

from petekit.connectivity.web_server import create_server, get_server, unregister_server
from petekit.connectivity.web_scraper import WebScraper

SAMPLE_HTML = "<html><body><a href='http://x'>link text</a><div>hello</div></body></html>"


def _chrome_available() -> bool:
    return any(shutil.which(binary) for binary in ("google-chrome", "chromium-browser", "chromium"))


@pytest.fixture
def scraper():
    return WebScraper()


@pytest.fixture
def html_buffer(scraper):
    """A buffer holding sample HTML, as web_load_raw would produce."""

    async def create(name: str = "web:raw#http://test") -> str:
        await scraper.create_buffer(name, text=SAMPLE_HTML)
        return name

    return create


class TestWebLoadRaw:
    async def test_rejects_url_without_scheme(self, scraper):
        result = await scraper.web_load_raw("example.com")

        assert not result["ok"]
        assert "http://" in result["error"]

    async def test_fetch_error_propagates(self, scraper, monkeypatch):
        monkeypatch.setattr(
            "petekit.connectivity.web_scraper._fetch_html",
            lambda url, timeout=15: "Error: connection refused",
        )

        result = await scraper.web_load_raw("http://dead.example")

        assert not result["ok"]
        assert "Error" in result["error"]

    async def test_load_stores_formatted_buffer_keyed_by_url(self, scraper, monkeypatch):
        monkeypatch.setattr(
            "petekit.connectivity.web_scraper._fetch_html",
            lambda url, timeout=15: SAMPLE_HTML,
        )
        monkeypatch.setattr(
            "petekit.connectivity.web_scraper._format_for_buffer",
            lambda html: "formatted: " + html,
        )

        result = await scraper.web_load_raw("http://test.example")

        assert result["ok"]
        assert result["buffer"] == "web:raw#http://test.example"
        buf = scraper.get_buffer("web:raw#http://test.example")
        assert buf is not None
        assert "formatted: " in buf.get_text()


class TestWebRender:
    async def test_rejects_url_without_scheme(self, scraper):
        result = await scraper.web_render("example.com")

        assert not result["ok"]
        assert "http://" in result["error"]

    async def test_render_stores_buffer_keyed_by_url(self, scraper, monkeypatch):
        monkeypatch.setattr(
            "petekit.connectivity.web_scraper._render_chrome",
            lambda url, timeout=30: SAMPLE_HTML,
        )
        monkeypatch.setattr(
            "petekit.connectivity.web_scraper._format_for_buffer",
            lambda html: "rendered: " + html,
        )

        result = await scraper.web_render("https://test.example")

        assert result["ok"]
        assert result["buffer"] == "web:render#https://test.example"


class TestWebScrape:
    async def test_unknown_buffer_is_error(self, scraper):
        result = await scraper.web_scrape("web:raw#missing", "a")

        assert not result["ok"]
        assert "no buffer named" in result["error"]

    async def test_empty_tag_is_error(self, scraper, html_buffer):
        name = await html_buffer()

        result = await scraper.web_scrape(name, "   ")

        assert not result["ok"]
        assert "tag must not be empty" in result["error"]

    async def test_extracts_tag_attribute_into_derived_buffer(self, scraper, html_buffer):
        name = await html_buffer()

        result = await scraper.web_scrape(name, "a", "href")

        assert result["ok"]
        assert result["count"] == 1
        key = "web:scrape:a#" + name
        derived = scraper.get_buffer(key)
        assert derived is not None
        assert "http://x" in derived.get_text()

    async def test_no_matches_reports_found_false(self, scraper, html_buffer):
        name = await html_buffer()

        result = await scraper.web_scrape(name, "table")

        assert result["ok"]
        assert result["found"] is False
        assert scraper.get_buffer("web:scrape:table#" + name) is None


class TestWebSelectCss:
    async def test_unknown_buffer_is_error(self, scraper):
        result = await scraper.web_select_css("web:raw#missing", "a")

        assert not result["ok"]
        assert "no buffer named" in result["error"]

    async def test_empty_selector_is_error(self, scraper, html_buffer):
        name = await html_buffer()

        result = await scraper.web_select_css(name, "  ")

        assert not result["ok"]
        assert "selector must not be empty" in result["error"]

    async def test_selects_by_css_with_attribute_list(self, scraper, html_buffer):
        name = await html_buffer()

        result = await scraper.web_select_css(name, "a[href]", ["href"])

        assert result["ok"]
        assert result["count"] == 1
        key = "web:selector:a[href]#" + name
        derived = scraper.get_buffer(key)
        assert derived is not None
        assert "http://x" in derived.get_text()

    async def test_no_attr_extracts_text(self, scraper, html_buffer):
        name = await html_buffer()

        result = await scraper.web_select_css(name, "div")

        assert result["ok"]
        key = "web:selector:div#" + name
        assert "hello" in scraper.get_buffer(key).get_text()

    async def test_invalid_selector_is_error(self, scraper, html_buffer):
        name = await html_buffer()

        result = await scraper.web_select_css(name, "a[")

        assert not result["ok"]
        assert "invalid CSS selector" in result["error"]

    async def test_no_matches_reports_found_false(self, scraper, html_buffer):
        name = await html_buffer()

        result = await scraper.web_select_css(name, "table")

        assert result["ok"]
        assert result["found"] is False


class TestHttpStatusSurfacing:
    """HTTP error statuses reach the agent as errors -- for the fetch via
    httpx and, via the DevTools Protocol, for the render through Chrome."""

    @pytest.fixture
    async def test_server(self):
        result = await create_server(name="scraper-status-test", port=0, host="127.0.0.1")
        assert result is None
        web = get_server("scraper-status-test")
        port = web.config.server.servers[0].sockets[0].getsockname()[1]

        async def ok_page() -> PlainTextResponse:
            return PlainTextResponse("<html><body><p>scraper-ok-marker</p></body></html>", media_type="text/html")

        async def unauthorized() -> PlainTextResponse:
            return PlainTextResponse("<html><body>please log in</body></html>", status_code=401)

        async def forbidden() -> PlainTextResponse:
            return PlainTextResponse("<html><body>forbidden</body></html>", status_code=403)

        async def auth_challenge() -> PlainTextResponse:
            # A 401 with a WWW-Authenticate challenge -- headless Chrome
            # stalls in its auth-required state instead of completing.
            return PlainTextResponse(
                "<html><body>credentials required</body></html>",
                status_code=401,
                headers={"WWW-Authenticate": 'Basic realm="scraper-test"'},
            )

        assert await web.mount_get("/ok", ok_page) is None
        assert await web.mount_get("/unauthorized", unauthorized) is None
        assert await web.mount_get("/forbidden", forbidden) is None
        assert await web.mount_get("/auth-challenge", auth_challenge) is None

        yield port

        stop_error = await web.stop()
        assert stop_error is None
        await unregister_server("scraper-status-test")

    async def test_load_raw_reports_http_error_status(self, scraper, test_server):
        url = f"http://127.0.0.1:{test_server}/unauthorized"

        # The tool runs its blocking fetch off the event loop -- the same loop
        # this test server lives on -- so the request can be answered at all.
        result = await scraper.web_load_raw(url, timeout=15)

        assert not result["ok"]
        assert "401" in result["error"]

    async def test_render_reports_http_error_status(self, scraper, test_server):
        if not _chrome_available():
            pytest.skip("no Chrome binary available")

        url = f"http://127.0.0.1:{test_server}/unauthorized"

        result = await scraper.web_render(url, timeout=60)

        assert not result["ok"]
        assert "401" in result["error"]
        assert scraper.get_buffer(f"web:render#{url}") is None

    async def test_render_reports_forbidden_status(self, scraper, test_server):
        if not _chrome_available():
            pytest.skip("no Chrome binary available")

        url = f"http://127.0.0.1:{test_server}/forbidden"

        result = await scraper.web_render(url, timeout=60)

        assert not result["ok"]
        assert "403" in result["error"]

    async def test_render_reports_auth_challenge(self, scraper, test_server):
        """A 401 auth challenge stalls headless Chrome -- it must surface as
        the server's rejection, not as a timeout."""
        if not _chrome_available():
            pytest.skip("no Chrome binary available")

        url = f"http://127.0.0.1:{test_server}/auth-challenge"

        result = await scraper.web_render(url, timeout=60)

        assert not result["ok"]
        assert "401" in result["error"]
        assert "authentication" in result["error"]
        assert scraper.get_buffer(f"web:render#{url}") is None

    async def test_render_success_stores_page(self, scraper, test_server):
        if not _chrome_available():
            pytest.skip("no Chrome binary available")

        url = f"http://127.0.0.1:{test_server}/ok"

        result = await scraper.web_render(url, timeout=60)

        assert result["ok"]
        buf = scraper.get_buffer(f"web:render#{url}")
        assert buf is not None
        assert "scraper-ok-marker" in buf.get_text()

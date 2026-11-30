"""Unit tests for WebScraper -- web fetching, rendering, and scraping into buffers."""

from __future__ import annotations

import sys

import pytest

sys.path.insert(0, "/home/frygge/projects/AIOS/peteos-kit")
sys.path.insert(0, "/home/frygge/projects/AIOS/private/petekit/src/peteos/peteos")

from petekit.text.web_scraper import WebScraper

SAMPLE_HTML = "<html><body><a href='http://x'>link text</a><div>hello</div></body></html>"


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
            "petekit.text.web_scraper._fetch_html",
            lambda url, timeout=15: "Error: connection refused",
        )

        result = await scraper.web_load_raw("http://dead.example")

        assert not result["ok"]
        assert "Error" in result["error"]

    async def test_load_stores_formatted_buffer_keyed_by_url(self, scraper, monkeypatch):
        monkeypatch.setattr(
            "petekit.text.web_scraper._fetch_html",
            lambda url, timeout=15: SAMPLE_HTML,
        )
        monkeypatch.setattr(
            "petekit.text.web_scraper._format_for_buffer",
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
            "petekit.text.web_scraper._render_chrome",
            lambda url, timeout=30: SAMPLE_HTML,
        )
        monkeypatch.setattr(
            "petekit.text.web_scraper._format_for_buffer",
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

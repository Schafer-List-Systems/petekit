"""Unit tests for WebScraper -- buffer-native web fetching and scraping."""

from __future__ import annotations

import asyncio
import json
import sys
import time
import warnings

import pytest

sys.path.insert(0, "/home/frygge/projects/AIOS/peteos-kit")
sys.path.insert(0, "/home/frygge/projects/AIOS/private/petekit/src/peteos/peteos")

from petekit.connectivity.web_scraper import WebScraper

SAMPLE_HTML = "<html><body><a href='http://x'>link text</a><div>hello</div></body></html>"

ORIGIN = "web/example"
OPTION = f"{ORIGIN}[web]"
STATUS = f"{ORIGIN}:status"


@pytest.fixture
def scraper():
    return WebScraper()


async def _create_origin(scraper):
    """Create the empty origin buffer, as the agent would."""
    result = await scraper.create_buffer(ORIGIN, text="")
    assert result.get("ok")


async def _create_option(scraper, config: dict, overwrite: bool = False):
    """Create (or rewrite) the option buffer with the given declaration."""
    return await scraper.create_buffer(OPTION, text=json.dumps(config), overwrite=overwrite)


class TestValidation:
    async def test_rejects_url_without_scheme(self, scraper):
        await _create_origin(scraper)

        result = await _create_option(scraper, {"url": "example.com", "mode": "raw"})

        assert not result.get("ok")
        assert "url" in result["error"]
        assert scraper.get_buffer(STATUS) is None

    async def test_rejects_unknown_mode(self, scraper):
        await _create_origin(scraper)

        result = await _create_option(scraper, {"url": "http://test.example", "mode": "crawl"})

        assert not result.get("ok")
        assert "unknown mode" in result["error"]

    async def test_rejects_scrape_without_selector(self, scraper):
        await _create_origin(scraper)

        result = await _create_option(scraper, {"url": "http://test.example", "mode": "scrape"})

        assert not result.get("ok")
        assert "selector" in result["error"]

    async def test_rejects_invalid_json(self, scraper):
        await _create_origin(scraper)

        result = await scraper.create_buffer(OPTION, text="not json")

        assert not result.get("ok")
        assert "not valid JSON" in result["error"]

    async def test_rejects_non_object_json(self, scraper):
        await _create_origin(scraper)

        result = await scraper.create_buffer(OPTION, text="[]")

        assert not result.get("ok")
        assert "JSON object" in result["error"]

    async def test_rejects_non_boolean_sync(self, scraper):
        await _create_origin(scraper)

        result = await _create_option(scraper, {"url": "http://test.example", "sync": "yes"})

        assert not result.get("ok")
        assert "sync" in result["error"]

    async def test_rejects_invalid_timeout(self, scraper):
        await _create_origin(scraper)

        result = await _create_option(scraper, {"url": "http://test.example", "timeout": -5})

        assert not result.get("ok")
        assert "timeout" in result["error"]

    async def test_rejected_option_leaves_origin_untouched(self, scraper, monkeypatch):
        await _create_origin(scraper)
        monkeypatch.setattr("petekit.connectivity.web_scraper._fetch_html", lambda url, timeout=15: SAMPLE_HTML)
        await _create_option(scraper, {"url": "http://test.example", "mode": "raw"})
        origin_before = scraper.get_buffer(ORIGIN).get_text()

        result = await _create_option(scraper, {"url": "example.com", "mode": "raw"}, overwrite=True)

        assert not result.get("ok")
        assert scraper.get_buffer(ORIGIN).get_text() == origin_before


class TestSyncFetch:
    async def test_raw_fetch_fills_origin_and_status(self, scraper, monkeypatch):
        await _create_origin(scraper)
        monkeypatch.setattr("petekit.connectivity.web_scraper._fetch_html", lambda url, timeout=15: SAMPLE_HTML)
        monkeypatch.setattr("petekit.connectivity.web_scraper._format_for_buffer", lambda html: (html, []))

        result = await _create_option(scraper, {"url": "http://test.example", "mode": "raw"})

        assert result.get("ok")
        assert "link text" in scraper.get_buffer(ORIGIN).get_text()
        status = json.loads(scraper.get_buffer(STATUS).get_text())
        assert status["status"] == "done"
        assert status["url"] == "http://test.example"
        assert status["error"] is None
        assert status["finished_at"] is not None

    async def test_fetch_error_lands_in_status_not_origin(self, scraper, monkeypatch):
        await _create_origin(scraper)
        monkeypatch.setattr(
            "petekit.connectivity.web_scraper._fetch_html",
            lambda url, timeout=15: "Error: 401 unauthorized",
        )

        await _create_option(scraper, {"url": "http://test.example", "mode": "raw"})

        origin = scraper.get_buffer(ORIGIN)
        assert origin is not None and origin.get_text() == ""
        status = json.loads(scraper.get_buffer(STATUS).get_text())
        assert status["status"] == "error"
        assert "401" in status["error"]

    async def test_render_mode_uses_chrome(self, scraper, monkeypatch):
        await _create_origin(scraper)
        monkeypatch.setattr("petekit.connectivity.web_scraper._render_chrome", lambda url, timeout=15: SAMPLE_HTML)
        monkeypatch.setattr("petekit.connectivity.web_scraper._format_for_buffer", lambda html: (html, []))

        result = await _create_option(scraper, {"url": "http://test.example", "mode": "render"})

        assert result.get("ok")
        assert "link text" in scraper.get_buffer(ORIGIN).get_text()

    async def test_scrape_extracts_selector_records(self, scraper, monkeypatch):
        await _create_origin(scraper)
        monkeypatch.setattr("petekit.connectivity.web_scraper._fetch_html", lambda url, timeout=15: SAMPLE_HTML)

        result = await _create_option(
            scraper, {"url": "http://test.example", "mode": "scrape", "selector": "a[href]", "attr": ["href"]}
        )

        assert result.get("ok")
        records = json.loads(scraper.get_buffer(ORIGIN).get_text())
        assert records[0]["href"] == "http://x"

    async def test_scrape_without_attr_extracts_text(self, scraper, monkeypatch):
        await _create_origin(scraper)
        monkeypatch.setattr("petekit.connectivity.web_scraper._fetch_html", lambda url, timeout=15: SAMPLE_HTML)

        await _create_option(scraper, {"url": "http://test.example", "mode": "scrape", "selector": "div"})

        records = json.loads(scraper.get_buffer(ORIGIN).get_text())
        assert records[0]["text"] == "hello"

    async def test_scrape_reports_invalid_selector_in_status(self, scraper, monkeypatch):
        await _create_origin(scraper)
        monkeypatch.setattr("petekit.connectivity.web_scraper._fetch_html", lambda url, timeout=15: SAMPLE_HTML)

        await _create_option(scraper, {"url": "http://test.example", "mode": "scrape", "selector": "a["})

        status = json.loads(scraper.get_buffer(STATUS).get_text())
        assert status["status"] == "error"
        assert "invalid CSS selector" in status["error"]

    async def test_scrape_with_single_attr_string(self, scraper, monkeypatch):
        await _create_origin(scraper)
        monkeypatch.setattr("petekit.connectivity.web_scraper._fetch_html", lambda url, timeout=15: SAMPLE_HTML)

        await _create_option(scraper, {"url": "http://test.example", "mode": "scrape", "selector": "a[href]", "attr": "href"})

        records = json.loads(scraper.get_buffer(ORIGIN).get_text())
        assert records[0] == {"href": "http://x"}

    async def test_scrape_zero_matches_writes_empty_result(self, scraper, monkeypatch):
        await _create_origin(scraper)
        monkeypatch.setattr("petekit.connectivity.web_scraper._fetch_html", lambda url, timeout=15: SAMPLE_HTML)

        await _create_option(scraper, {"url": "http://test.example", "mode": "scrape", "selector": "table"})

        status = json.loads(scraper.get_buffer(STATUS).get_text())
        assert status["status"] == "done"

    async def test_origins_are_independent(self, scraper, monkeypatch):
        await scraper.create_buffer("web/first", text="")
        await scraper.create_buffer("web/second", text="")

        def fetch_by_url(url, timeout=15):
            return SAMPLE_HTML if "first" in url else "<html><body><div>second page</div></body></html>"

        monkeypatch.setattr("petekit.connectivity.web_scraper._fetch_html", fetch_by_url)
        await scraper.create_buffer("web/first[web]", text=json.dumps({"url": "http://first.example", "mode": "raw"}))
        await scraper.create_buffer("web/second[web]", text=json.dumps({"url": "http://second.example", "mode": "raw"}))

        first = scraper.get_buffer("web/first").get_text()
        second = scraper.get_buffer("web/second").get_text()
        assert "link text" in first and "second page" in second
        assert "second page" not in first

    async def test_origin_name_with_slashes(self, scraper, monkeypatch):
        origin = "web/docs/page"
        await scraper.create_buffer(origin, text="")
        monkeypatch.setattr("petekit.connectivity.web_scraper._fetch_html", lambda url, timeout=15: SAMPLE_HTML)

        result = await scraper.create_buffer(
            f"{origin}[web]", text=json.dumps({"url": "http://test.example", "mode": "raw"})
        )

        assert result.get("ok")
        assert "link text" in scraper.get_buffer(origin).get_text()
        status = json.loads(scraper.get_buffer(f"{origin}:status").get_text())
        assert status["status"] == "done"

    async def test_rewriting_option_reruns_request(self, scraper, monkeypatch):
        await _create_origin(scraper)
        monkeypatch.setattr("petekit.connectivity.web_scraper._fetch_html", lambda url, timeout=15: SAMPLE_HTML)
        await _create_option(scraper, {"url": "http://test.example", "mode": "raw"})

        await _create_option(scraper, {"url": "http://other.example", "mode": "raw"}, overwrite=True)

        status = json.loads(scraper.get_buffer(STATUS).get_text())
        assert status["url"] == "http://other.example"

    async def test_scrape_parses_rss_feed_as_xml(self, scraper, monkeypatch):
        """XML documents (RSS feeds) parse with the XML parser -- the
        declared records come out of the feed."""
        await _create_origin(scraper)
        rss = (
            '<?xml version="1.0" encoding="UTF-8"?>'
            "<rss><channel><item><title>first post</title></item>"
            "<item><title>second post</title></item></channel></rss>"
        )
        monkeypatch.setattr("petekit.connectivity.web_scraper._fetch_html", lambda url, timeout=15: rss)

        await _create_option(scraper, {"url": "http://test.example", "mode": "scrape", "selector": "item > title"})

        records = json.loads(scraper.get_buffer(ORIGIN).get_text())
        assert [record["text"] for record in records] == ["first post", "second post"]

    async def test_parser_warnings_route_to_the_log_channel(self, scraper, monkeypatch):
        """A parser warning lands in log/web_scraper -- the agent sees why
        the content may not match the declaration."""
        await _create_origin(scraper)

        class _WarnFakeSoup:
            def select(self, selector):
                return []

        def fake_beautifulsoup(content, parser):
            warnings.warn("fake parser warning: XML parsed as HTML", stacklevel=1)
            return _WarnFakeSoup()

        monkeypatch.setattr("petekit.connectivity.web_scraper._fetch_html", lambda url, timeout=15: SAMPLE_HTML)
        monkeypatch.setattr("petekit.utils.web_utils.BeautifulSoup", fake_beautifulsoup)

        await _create_option(scraper, {"url": "http://test.example", "mode": "scrape", "selector": "a[href]"})

        log_buffer = scraper.get_buffer("log/web_scraper")
        assert log_buffer is not None
        assert "fake parser warning" in log_buffer.get_text()


class TestAsyncFetch:
    async def test_write_returns_immediately_and_status_signals_completion(self, scraper, monkeypatch):
        await _create_origin(scraper)

        def slow_fetch(url, timeout=15):
            time.sleep(0.2)
            return SAMPLE_HTML

        monkeypatch.setattr("petekit.connectivity.web_scraper._fetch_html", slow_fetch)
        monkeypatch.setattr("petekit.connectivity.web_scraper._format_for_buffer", lambda html: (html, []))

        result = await _create_option(scraper, {"url": "http://test.example", "mode": "raw", "sync": False})

        assert result.get("ok")
        status = json.loads(scraper.get_buffer(STATUS).get_text())
        assert status["status"] == "running"
        assert status["finished_at"] is None

        # The background task completes and fills origin and status.
        await asyncio.gather(*scraper._web_tasks)
        assert "link text" in scraper.get_buffer(ORIGIN).get_text()
        status = json.loads(scraper.get_buffer(STATUS).get_text())
        assert status["status"] == "done"

    async def test_async_fetch_error_lands_in_status(self, scraper, monkeypatch):
        await _create_origin(scraper)
        monkeypatch.setattr(
            "petekit.connectivity.web_scraper._fetch_html",
            lambda url, timeout=15: "Error: connection refused",
        )

        await _create_option(scraper, {"url": "http://dead.example", "mode": "raw", "sync": False})
        await asyncio.gather(*scraper._web_tasks)

        status = json.loads(scraper.get_buffer(STATUS).get_text())
        assert status["status"] == "error"
        assert "connection refused" in status["error"]

    async def test_async_fetch_discards_result_when_option_dropped(self, scraper, monkeypatch):
        """Dropping the option mid-flight deregisters the job -- the late
        result is discarded and the dropped status buffer is not resurrected."""
        await _create_origin(scraper)

        def slow_fetch(url, timeout=15):
            time.sleep(0.3)
            return SAMPLE_HTML

        monkeypatch.setattr("petekit.connectivity.web_scraper._fetch_html", slow_fetch)
        await _create_option(scraper, {"url": "http://test.example", "mode": "raw", "sync": False})

        await scraper.drop_buffer(OPTION)
        await asyncio.gather(*scraper._web_tasks)

        assert scraper.get_buffer(STATUS) is None
        assert scraper.get_buffer(ORIGIN).get_text() == ""

    async def test_async_fetch_discards_result_when_origin_dropped(self, scraper, monkeypatch):
        """A publish cannot resurrect a dropped origin."""
        await _create_origin(scraper)

        def slow_fetch(url, timeout=15):
            time.sleep(0.3)
            return SAMPLE_HTML

        monkeypatch.setattr("petekit.connectivity.web_scraper._fetch_html", slow_fetch)
        await _create_option(scraper, {"url": "http://test.example", "mode": "raw", "sync": False})

        await scraper.drop_buffer(ORIGIN)
        await asyncio.gather(*scraper._web_tasks)

        assert scraper.get_buffer(ORIGIN) is None


class TestLifecycle:
    async def test_dropping_option_drops_status(self, scraper, monkeypatch):
        await _create_origin(scraper)
        monkeypatch.setattr("petekit.connectivity.web_scraper._fetch_html", lambda url, timeout=15: SAMPLE_HTML)
        await _create_option(scraper, {"url": "http://test.example", "mode": "raw"})
        assert scraper.get_buffer(STATUS) is not None

        drop_result = await scraper.drop_buffer(OPTION)

        assert drop_result.get("ok")
        assert scraper.get_buffer(STATUS) is None
        assert scraper.get_buffer(ORIGIN) is not None

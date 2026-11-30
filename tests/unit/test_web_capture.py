"""Unit tests for WebCapture -- headless Chrome snapshots and HTTP image loading."""

from __future__ import annotations

import cv2
import json
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, "/home/frygge/projects/AIOS/peteos-kit")
sys.path.insert(0, "/home/frygge/projects/AIOS/private/petekit/src/peteos/peteos")

from petekit.image.web_capture import WebCapture


@pytest.fixture
def capture():
    return WebCapture()


def _png_bytes(array: np.ndarray) -> bytes:
    ok, encoded = cv2.imencode(".png", array)
    assert ok
    return encoded.tobytes()


class TestWebSnapshot:
    async def test_rejects_url_without_scheme(self, capture):
        result = await capture.web_snapshot("example.com")

        assert "Error: URL must start with" in result

    async def test_snapshot_stores_screenshot_in_image_buffer(self, capture, monkeypatch):
        def fake_run(cmd, **kwargs):
            # Materialize the screenshot file Chrome would have written.
            out = next(arg for arg in cmd if arg.startswith("--screenshot="))
            cv2.imwrite(out.split("=", 1)[1], np.zeros((5, 7, 3), dtype=np.uint8))
            return SimpleNamespace(returncode=0, stderr="")

        monkeypatch.setattr("petekit.image.web_capture.subprocess.run", fake_run)

        result = await capture.web_snapshot("http://test.example")

        assert result == "Stored screenshot for 'http://test.example' in image buffer 'image:snapshot:http://test.example'. Use read_np_buffer to view it."
        assert capture._get_np_buffer("image:snapshot:http://test.example").shape == (5, 7, 3)

    async def test_chrome_failure_reports_stderr(self, capture, monkeypatch):
        monkeypatch.setattr(
            "petekit.image.web_capture.subprocess.run",
            lambda cmd, **kwargs: SimpleNamespace(returncode=1, stderr="chrome boom"),
        )

        result = await capture.web_snapshot("http://test.example")

        assert "Error capturing screenshot" in result
        assert "chrome boom" in result

    async def test_timeout_reports_timeout(self, capture, monkeypatch):
        def slow_run(cmd, **kwargs):
            raise subprocess.TimeoutExpired(cmd="chrome", timeout=30)

        monkeypatch.setattr("petekit.image.web_capture.subprocess.run", slow_run)

        result = await capture.web_snapshot("http://test.example", timeout=30)

        assert "timed out after 30 seconds" in result

    async def test_snapshot_passes_viewport_and_url_to_chrome(self, capture, monkeypatch):
        recorded = {}

        def fake_run(cmd, **kwargs):
            recorded["cmd"] = cmd
            out = next(arg for arg in cmd if arg.startswith("--screenshot="))
            cv2.imwrite(out.split("=", 1)[1], np.zeros((2, 2, 3), dtype=np.uint8))
            return SimpleNamespace(returncode=0, stderr="")

        monkeypatch.setattr("petekit.image.web_capture.subprocess.run", fake_run)
        await capture.web_snapshot("http://test.example", width=800, height=600, timeout=5)

        cmd = recorded["cmd"]
        assert "--window-size=800,600" in cmd
        assert "--timeout-ms=5000" in cmd
        assert cmd[-1] == "http://test.example"


class TestWebLoadImage:
    async def test_rejects_url_without_scheme(self, capture):
        result = await capture.web_load_image("example.com/img.png", runner=None)

        assert "Error: URL must start with" in result

    async def test_fetch_failure_is_error(self, capture, monkeypatch):
        def broken_get(url, timeout=None):
            raise ConnectionError("no route to host")

        monkeypatch.setattr("httpx.get", broken_get)

        result = await capture.web_load_image("http://test.example/img.png", runner=None)

        assert "failed to fetch" in result

    async def test_load_stores_decoded_image(self, capture, monkeypatch):
        payload = _png_bytes(np.zeros((4, 6, 3), dtype=np.uint8))
        monkeypatch.setattr(
            "httpx.get",
            lambda url, timeout=None: SimpleNamespace(content=payload, raise_for_status=lambda: None),
        )

        result = await capture.web_load_image("http://test.example/img.png", runner=None)

        assert result == "Loaded image from 'http://test.example/img.png' (6x4) into buffer 'image:url:http://test.example/img.png'. Use read_np_buffer to view it."
        assert capture._get_np_buffer("image:url:http://test.example/img.png").shape == (4, 6, 3)

    async def test_undecodable_payload_is_error(self, capture, monkeypatch):
        monkeypatch.setattr(
            "httpx.get",
            lambda url, timeout=None: SimpleNamespace(content=b"garbage", raise_for_status=lambda: None),
        )

        result = await capture.web_load_image("http://test.example/img.png", runner=None)

        assert "failed to decode image" in result

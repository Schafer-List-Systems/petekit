"""Unit tests for ImageBufferManager -- reading image-like numpy buffers to the LLM."""

from __future__ import annotations

import sys
from types import SimpleNamespace
from unittest.mock import AsyncMock

import cv2
import numpy as np
import pytest

sys.path.insert(0, "/home/frygge/projects/AIOS/peteos-kit")
sys.path.insert(0, "/home/frygge/projects/AIOS/private/petekit/src/peteos/peteos")

from petekit.image.image_buffer_manager import ImageBufferManager, ImageRegion


@pytest.fixture
def imb():
    return ImageBufferManager()


@pytest.fixture
def media(imb, monkeypatch):
    """Replace _send_media with an AsyncMock; returns the mock and a runner stub."""
    runner = SimpleNamespace()
    mock = AsyncMock()
    monkeypatch.setattr(imb, "_send_media", mock)
    return mock, runner


def _decode(png_bytes: bytes) -> np.ndarray:
    result = cv2.imdecode(np.frombuffer(png_bytes, np.uint8), cv2.IMREAD_UNCHANGED)
    assert result is not None
    return result


class TestReadNpBuffer:
    async def test_unknown_buffer_returns_error_hint(self, imb, media):
        result = await imb.read_np_buffer("missing", runner=None)

        assert "Error" in result
        assert "no buffer named 'missing'" in result
        media[0].assert_not_called()

    async def test_non_image_ndim_rejected(self, imb, media):
        imb._store_np_buffer("flat", np.zeros(16))

        result = await imb.read_np_buffer("flat", runner=media[1])

        assert "Error" in result
        assert "1 dimensions" in result
        media[0].assert_not_called()

    async def test_full_image_read_sends_png(self, imb, media):
        mock, runner = media
        imb._store_np_buffer("img", np.zeros((10, 10), dtype=np.uint8))

        result = await imb.read_np_buffer("img", runner=runner)

        assert result == "Buffer 'img' (10x10, no zoom applied) sent to LLM for reasoning."
        mock.assert_awaited_once()
        kwargs = mock.await_args.kwargs
        assert kwargs["mime_type"] == "image/png"
        assert _decode(kwargs["data"]).shape == (10, 10)

    async def test_region_crop_is_inclusive(self, imb, media):
        mock, runner = media
        array = np.zeros((10, 10), dtype=np.uint8)
        array[1:4, 1:4] = 7
        imb._store_np_buffer("img", array)
        region = ImageRegion(x1=1, y1=1, x2=3, y2=3)

        result = await imb.read_np_buffer("img", runner=runner, region=region)

        assert "3x3" in result
        decoded = _decode(mock.await_args.kwargs["data"])
        assert decoded.shape == (3, 3)
        assert (decoded == 7).all()

    async def test_inverted_region_rejected(self, imb, media):
        imb._store_np_buffer("img", np.zeros((10, 10), dtype=np.uint8))
        region = ImageRegion(x1=3, y1=0, x2=1, y2=5)

        result = await imb.read_np_buffer("img", runner=media[1], region=region)

        assert "Error" in result
        assert "x1=3 > x2=1" in result
        media[0].assert_not_called()

    async def test_negative_coordinates_rejected(self, imb, media):
        imb._store_np_buffer("img", np.zeros((10, 10), dtype=np.uint8))
        region = ImageRegion(x1=-1, y1=0, x2=5, y2=5)

        result = await imb.read_np_buffer("img", runner=media[1], region=region)

        assert "Error" in result
        assert "non-negative" in result

    async def test_out_of_bounds_region_rejected(self, imb, media):
        imb._store_np_buffer("img", np.zeros((10, 10), dtype=np.uint8))
        region = ImageRegion(x1=0, y1=0, x2=10, y2=9)

        result = await imb.read_np_buffer("img", runner=media[1], region=region)

        assert "Error" in result
        assert "exceeds buffer shape" in result


class TestPixelBudget:
    async def test_oversized_without_auto_zoom_rejected(self, imb, media):
        imb._store_np_buffer("big", np.zeros((2160, 3840), dtype=np.uint8))

        result = await imb.read_np_buffer("big", runner=media[1], auto_zoom=False)

        # The rejection is a guidance hint, not an error string.
        assert "pixel limit" in result
        assert "3840x2160" in result
        assert "Use a smaller ImageRegion or enable auto_zoom" in result
        media[0].assert_not_called()

    async def test_auto_zoom_downscales_to_budget(self, imb, media):
        mock, runner = media
        # 3840x2160 = 4x the 1920x1080 pixel budget -- a clean 0.5x zoom.
        imb._store_np_buffer("big", np.zeros((2160, 3840), dtype=np.uint8))

        result = await imb.read_np_buffer("big", runner=runner)

        assert "zoom=0.50x" in result
        decoded = _decode(mock.await_args.kwargs["data"])
        assert decoded.shape == (1080, 1920)

    async def test_within_budget_never_zooms(self, imb, media):
        imb._store_np_buffer("img", np.zeros((1080, 1920), dtype=np.uint8))

        result = await imb.read_np_buffer("img", runner=media[1])

        assert "no zoom applied" in result

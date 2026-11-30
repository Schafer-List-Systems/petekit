"""Unit tests for Screenshooter -- screen capture into image buffers."""

from __future__ import annotations

import sys

import numpy as np
import pytest

sys.path.insert(0, "/home/frygge/projects/AIOS/peteos-kit")
sys.path.insert(0, "/home/frygge/projects/AIOS/private/petekit/src/peteos/peteos")

from petekit.image.screenshooter import Screenshooter


class FakeMSS:
    """mss double: grab returns a fixed BGRA frame and records the requested monitor."""

    monitors = [{"left": 0, "top": 0}]

    def __init__(self):
        self.grabbed = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def grab(self, monitor):
        self.grabbed = monitor
        return np.zeros((100, 200, 4), dtype=np.uint8)


@pytest.fixture
def fake_mss(monkeypatch):
    fake = FakeMSS()
    monkeypatch.setattr("petekit.image.screenshooter.mss.MSS", lambda: fake)
    return fake


@pytest.fixture
def shooter():
    return Screenshooter()


class TestTakeScreenshot:
    async def test_full_screen_stored_with_image_prefix(self, shooter, fake_mss):
        result = await shooter.take_screenshot("shot")

        assert result == "Screenshot stored in buffer 'image:shot' (200x100 pixels). Use read_np_buffer to send it to the LLM."
        assert shooter._get_np_buffer("image:shot").shape == (100, 200, 3)

    async def test_existing_image_prefix_not_doubled(self, shooter, fake_mss):
        result = await shooter.take_screenshot("image:shot")

        assert "'image:shot'" in result
        assert "image:image:" not in result

    async def test_full_screen_grabs_monitor_zero(self, shooter, fake_mss):
        await shooter.take_screenshot("shot")

        assert fake_mss.grabbed == FakeMSS.monitors[0]

    async def test_region_grabs_requested_monitor_rectangle(self, shooter, fake_mss):
        from petekit.image.image_buffer_manager import ImageRegion

        region = ImageRegion(x1=10, y1=20, x2=110, y2=80)
        await shooter.take_screenshot("shot", region=region)

        assert fake_mss.grabbed == (10, 20, 110, 80)

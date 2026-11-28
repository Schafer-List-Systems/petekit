"""Unit tests for CameraObserver -- webcam access via an injectable CameraDriver."""

from __future__ import annotations

import sys

import numpy as np
import pytest

sys.path.insert(0, "/home/frygge/projects/AIOS/peteos-kit")
sys.path.insert(0, "/home/frygge/projects/AIOS/private/petekit/src/peteos/peteos")

from petekit.image.camera_observer import CameraObserver


class FakeDriver:
    """Camera driver double with configurable behavior."""

    driver_name = "fake"

    def __init__(self, frame=None):
        self.cameras = [(0, "Fake Cam"), (1, "Other Cam")]
        self.open_ok = True
        self.grab_ok = True
        self.frame = frame if frame is not None else np.zeros((48, 64, 3), dtype=np.uint8)
        self.opened: int | None = None
        self.closed = False

    def list_cameras(self):
        return self.cameras

    def open(self, camera_id: int):
        self.opened = camera_id
        return self.open_ok

    def grab_frame(self):
        return self.grab_ok, self.frame, (64, 48)

    def close(self):
        self.closed = True


@pytest.fixture
def driver():
    return FakeDriver()


@pytest.fixture
def observer(driver):
    return CameraObserver(driver=driver)


class TestListCameras:
    def test_no_cameras(self, observer, driver):
        driver.cameras = []
        assert observer.list_cameras() == "No cameras found."

    def test_lists_cameras_with_driver_name(self, observer):
        result = observer.list_cameras()
        assert "Available cameras:" in result
        assert "Camera ID: 0" in result
        assert "fake" in result


class TestOpenClose:
    def test_open_success_grabs_warmup_frame(self, observer, driver):
        result = observer.open_camera(0)

        assert result == "OK: Camera 0 (driver: fake) opened."
        assert driver.opened == 0
        assert observer._active_camera_id == 0

    def test_open_rejects_second_camera(self, observer):
        observer.open_camera(0)

        result = observer.open_camera(1)

        assert "already open" in result

    def test_open_failure_reports_error(self, observer, driver):
        driver.open_ok = False

        result = observer.open_camera(3)

        assert "could not be opened" in result
        assert observer._active_camera_id is None

    def test_open_warmup_failure_closes_camera(self, observer, driver):
        driver.grab_ok = False

        result = observer.open_camera(0)

        assert "warm-up failed" in result
        assert driver.closed is True
        assert observer._active_camera_id is None

    def test_close_without_camera(self, observer):
        assert observer.close_camera() == "No camera is currently open."

    def test_close_closes_driver(self, observer, driver):
        observer.open_camera(0)

        result = observer.close_camera()

        assert result == "OK: Camera closed."
        assert driver.closed is True
        assert observer._active_camera_id is None


class TestGrabImage:
    async def test_grab_without_camera_is_error(self, observer):
        result = await observer.grab_image()

        assert "No camera is open" in result

    async def test_grab_failure_is_error(self, observer, driver):
        observer.open_camera(0)
        driver.grab_ok = False

        result = await observer.grab_image()

        assert "Failed to capture image" in result

    async def test_grab_stores_frame_under_default_name(self, observer):
        observer.open_camera(0)

        result = await observer.grab_image()

        assert result == "OK: Image captured (64x48), stored as 'image:camera:0'."
        assert observer._get_np_buffer("image:camera:0").shape == (48, 64, 3)

    async def test_grab_honors_buffer_name_override(self, observer):
        observer.open_camera(0)

        result = await observer.grab_image(buffer_name="image:custom")

        assert "stored as 'image:custom'" in result
        assert observer._get_np_buffer("image:custom") is not None

    async def test_grap_resizes_to_scaling(self, driver):
        observer = CameraObserver(driver=driver, scaling=32)
        observer.open_camera(0)

        result = await observer.grab_image()

        # Landscape frame 64x48 scaled to width 32 -> 32x24.
        assert "32x24" in result
        assert observer._get_np_buffer("image:camera:0").shape == (24, 32, 3)

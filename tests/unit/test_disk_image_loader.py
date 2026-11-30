"""Unit tests for DiskImageLoader -- loading and saving image files via cv2."""

from __future__ import annotations

import sys

import cv2
import numpy as np
import pytest

sys.path.insert(0, "/home/frygge/projects/AIOS/peteos-kit")
sys.path.insert(0, "/home/frygge/projects/AIOS/private/petekit/src/peteos/peteos")

from petekit.image.disk_image_loader import DiskImageLoader


@pytest.fixture
def loader():
    return DiskImageLoader()


@pytest.fixture
def png_file(tmp_path):
    path = tmp_path / "picture.png"
    cv2.imwrite(str(path), np.zeros((6, 8, 3), dtype=np.uint8))
    return path


class TestLoadImage:
    async def test_missing_file_is_error(self, loader, tmp_path):
        result = await loader.load_image(str(tmp_path / "missing.png"), "img")

        assert "file not found" in result

    async def test_unsupported_extension_is_error(self, loader, tmp_path):
        path = tmp_path / "picture.txt"
        path.write_text("not an image")

        result = await loader.load_image(str(path), "img")

        assert "unsupported format" in result

    async def test_corrupt_image_is_error(self, loader, tmp_path):
        path = tmp_path / "broken.png"
        path.write_bytes(b"garbage")

        result = await loader.load_image(str(path), "img")

        assert "failed to read image" in result

    async def test_load_stores_array_and_reports_dimensions(self, loader, png_file):
        result = await loader.load_image(str(png_file), "img")

        assert result == "OK: loaded '{}' (8x6) into buffer 'img'.".format(png_file)
        assert loader._get_np_buffer("img").shape == (6, 8, 3)


class TestSaveImage:
    async def test_save_unknown_buffer_is_error(self, loader, tmp_path):
        result = loader.save_image("missing", str(tmp_path / "out.png"))

        assert "no buffer named 'missing'" in result

    async def test_save_unsupported_extension_is_error(self, loader, png_file, tmp_path):
        await loader.load_image(str(png_file), "img")

        # save_image is a sync tool -- no await.
        result = loader.save_image("img", str(tmp_path / "out.txt"))

        assert "unsupported format" in result

    async def test_save_roundtrips_to_disk(self, loader, png_file, tmp_path):
        await loader.load_image(str(png_file), "img")
        target = tmp_path / "saved.png"

        result = loader.save_image("img", str(target))

        assert "saved to" in result
        assert target.is_file()
        assert cv2.imread(str(target)).shape == (6, 8, 3)

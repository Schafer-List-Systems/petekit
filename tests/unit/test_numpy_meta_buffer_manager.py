"""Unit tests for NumPyMetaBufferManager -- numpy buffers mirrored as JSON metadata text buffers."""

from __future__ import annotations

import json
import sys

import numpy as np
import pytest

sys.path.insert(0, "/home/frygge/projects/AIOS/peteos-kit")
sys.path.insert(0, "/home/frygge/projects/AIOS/private/petekit/src/peteos/peteos")

from petekit.numpy_meta_buffer_manager import NumPyMetaBufferManager


@pytest.fixture
def mgr():
    return NumPyMetaBufferManager()


class TestConstruction:
    def test_doc_buffer_seeded(self, mgr):
        assert mgr.get_buffer("doc/numpy_meta_buffers") is not None


class TestStoreMirror:
    async def test_store_creates_metadata_text_buffer(self, mgr):
        await mgr._store_np_buffer("img", np.zeros((3, 4)))

        meta = mgr.get_buffer("img")
        assert meta is not None
        obj = json.loads(meta.get_text())
        assert obj["shape"] == [3, 4]
        assert obj["created_at"] > 0
        assert obj["modified_at"] >= obj["created_at"]

    async def test_store_update_overwrites_metadata(self, mgr):
        await mgr._store_np_buffer("img", np.zeros((3, 4)))
        await mgr._store_np_buffer("img", np.ones((5, 5)))

        obj = json.loads(mgr.get_buffer("img").get_text())
        assert obj["shape"] == [5, 5]

    async def test_store_does_not_overwrite_unrelated_text_buffer(self, mgr):
        # A text buffer with the target name that predates the numpy buffer blocks the mirror.
        await mgr.create_buffer("data", text="unrelated content")

        await mgr._store_np_buffer("data", np.zeros(3))

        # The numpy array is stored -- the source of truth -- but the text buffer is untouched.
        assert mgr._get_np_buffer("data") is not None
        assert mgr.get_buffer("data").get_text() == "unrelated content"


class TestCopyMirror:
    async def test_copy_mirrors_target_metadata(self, mgr):
        await mgr._store_np_buffer("src", np.zeros((2, 5)))

        result = await mgr.copy_np_buffer("src", "dst")

        assert "Copied buffer 'src' to 'dst'" in result
        obj = json.loads(mgr.get_buffer("dst").get_text())
        assert obj["shape"] == [2, 5]

    async def test_copy_failure_keeps_metadata_namespace_untouched(self, mgr):
        result = await mgr.copy_np_buffer("missing", "dst")

        assert "no buffer named 'missing'" in result
        assert mgr.get_buffer("dst") is None


class TestDropMirror:
    async def test_drop_drops_metadata_buffer(self, mgr):
        await mgr._store_np_buffer("img", np.zeros((3, 4)))

        result = await mgr.drop_np_buffer("img")

        assert "dropped" in result
        assert mgr.get_buffer("img") is None

    async def test_drop_unknown_keeps_metadata_namespace_untouched(self, mgr):
        result = await mgr.drop_np_buffer("missing")

        assert "no buffer named 'missing'" in result

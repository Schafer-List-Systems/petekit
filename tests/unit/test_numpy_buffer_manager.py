"""Unit tests for NumPyBufferManager -- named in-memory NumPy array buffers."""

from __future__ import annotations

import sys

import numpy as np
import pytest

sys.path.insert(0, "/home/frygge/projects/AIOS/peteos-kit")
sys.path.insert(0, "/home/frygge/projects/AIOS/private/petekit/src/peteos/peteos")

from petekit.numpy_buffer_manager import NumPyBufferManager


@pytest.fixture
def mgr():
    return NumPyBufferManager()


class TestStoreAndGet:
    def test_empty_manager_lists_nothing(self, mgr):
        assert mgr.list_np_buffers() == {}

    def test_store_and_list_roundtrip(self, mgr):
        mgr._store_np_buffer("img", np.zeros((3, 4)))

        assert mgr.list_np_buffers() == {"img": (3, 4)}

    def test_store_copies_by_value(self, mgr):
        array = np.arange(6)

        mgr._store_np_buffer("data", array)
        array[0] = 99  # mutate the caller's array after the store

        assert mgr._get_np_buffer("data")[0] == 0

    def test_store_overwrites_previous_array(self, mgr):
        mgr._store_np_buffer("data", np.zeros(3))
        mgr._store_np_buffer("data", np.ones(3))

        assert (mgr._get_np_buffer("data") == 1).all()

    def test_store_stamps_timestamps(self, mgr):
        mgr._store_np_buffer("data", np.zeros(3))
        buf = mgr._numpy_buffers["data"]

        assert buf.created_at > 0
        assert buf.modified_at >= buf.created_at


class TestGet:
    def test_get_unknown_returns_none(self, mgr):
        assert mgr._get_np_buffer("missing") is None

    def test_get_returns_read_only_array(self, mgr):
        mgr._store_np_buffer("data", np.arange(3))

        array = mgr._get_np_buffer("data")

        assert array.flags.writeable is False

    def test_read_only_flag_blocks_mutation(self, mgr):
        mgr._store_np_buffer("data", np.arange(3))

        array = mgr._get_np_buffer("data")

        with pytest.raises(ValueError):
            array[0] = 99


class TestDrop:
    def test_drop_removes_buffer(self, mgr):
        mgr._store_np_buffer("data", np.zeros(3))

        result = mgr.drop_np_buffer("data")

        assert result == "Buffer 'data' dropped."
        assert mgr.list_np_buffers() == {}

    def test_drop_unknown_is_error(self, mgr):
        result = mgr.drop_np_buffer("missing")

        assert "no buffer named 'missing'" in result


class TestCopy:
    def test_copy_creates_independent_copy(self, mgr):
        mgr._store_np_buffer("src", np.arange(3))

        result = mgr.copy_np_buffer("src", "dst")

        assert result == "Copied buffer 'src' to 'dst' (shape (3,))."
        mgr._numpy_buffers["src"].array[0] = 99
        assert mgr._get_np_buffer("dst")[0] == 0

    def test_copy_lists_both_shapes(self, mgr):
        mgr._store_np_buffer("src", np.zeros((2, 5)))

        mgr.copy_np_buffer("src", "dst")

        assert mgr.list_np_buffers() == {"src": (2, 5), "dst": (2, 5)}

    def test_copy_unknown_source_is_error(self, mgr):
        result = mgr.copy_np_buffer("missing", "dst")

        assert "no buffer named 'missing'" in result

    def test_copy_rejects_taken_target(self, mgr):
        mgr._store_np_buffer("src", np.zeros(3))
        mgr._store_np_buffer("dst", np.ones(3))

        result = mgr.copy_np_buffer("src", "dst")

        assert "already exists" in result
        # The target keeps its original content -- no silent overwrite.
        assert (mgr._get_np_buffer("dst") == 1).all()

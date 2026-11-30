"""Unit tests for TextEditor -- file editing backed by a multi-file buffer manager."""

from __future__ import annotations

import os
import sys

import pytest

sys.path.insert(0, "/home/frygge/projects/AIOS/peteos-kit")
sys.path.insert(0, "/home/frygge/projects/AIOS/private/petekit/src/peteos/peteos")

from petekit.text.text_editor import TextEditor

DIFF_PREFIX = "diff:"


@pytest.fixture
def editor():
    return TextEditor()


@pytest.fixture
def doc(tmp_path):
    """A file on disk with three lines; returns (path, abs_path, buffer_key)."""
    path = tmp_path / "doc.txt"
    path.write_text("line1\nline2\nline3\n")
    abs_path = str(path)
    return path, abs_path, f"file:{abs_path}"


def _bump_mtime(path, by: float = 100.0) -> None:
    """Force the file's mtime strictly into the future -- the external-modification signal."""
    future = os.path.getmtime(str(path)) + by
    os.utime(str(path), (future, future))


class TestLoadText:
    async def test_load_nonexistent_file_is_error(self, editor, tmp_path):
        result = await editor.load_text(str(tmp_path / "missing.txt"))

        assert not result["ok"]
        assert "does not exist" in result["error"]

    async def test_load_creates_buffer_keyed_by_abs_path(self, editor, doc):
        path, abs_path, key = doc

        result = await editor.load_text(str(path))

        assert result["ok"]
        assert result["buffer"] == key
        # The line count includes the trailing in-progress line.
        assert result["lines"] == 4
        assert editor.get_buffer(key) is not None

    async def test_load_records_expected_file_state(self, editor, doc):
        path, abs_path, key = doc

        await editor.load_text(str(path))

        state = editor.expected_file_state[abs_path]
        assert state.content == ["line1", "line2", "line3", ""]
        assert state.mtime == os.path.getmtime(abs_path)

    async def test_reload_without_overwrite_is_error(self, editor, doc):
        path, abs_path, key = doc

        await editor.load_text(str(path))
        result = await editor.load_text(str(path))

        assert not result["ok"]

    async def test_reload_with_overwrite_succeeds(self, editor, doc):
        path, abs_path, key = doc

        await editor.load_text(str(path))
        result = await editor.load_text(str(path), overwrite_internal_buffer=True)

        assert result["ok"]


class TestStoreText:
    async def test_store_writes_buffer_to_disk(self, editor, doc):
        path, abs_path, key = doc

        await editor.load_text(str(path))
        await editor.edit_buffer(key, old_string="line2", new_string="line2-edited")
        result = await editor.store_text(key, str(path))

        assert result["ok"]
        assert path.read_text() == "line1\nline2-edited\nline3\n"

    async def test_store_refreshes_expected_state(self, editor, doc):
        path, abs_path, key = doc

        await editor.load_text(str(path))
        await editor.edit_buffer(key, old_string="line2", new_string="line2-edited")
        await editor.store_text(key, str(path))

        state = editor.expected_file_state[abs_path]
        assert state.content == ["line1", "line2-edited", "line3", ""]
        # A second store is allowed -- the guard rail tracks the last store.
        assert (await editor.store_text(key, str(path)))["ok"]

    async def test_store_unknown_buffer_is_error(self, editor, tmp_path):
        result = await editor.store_text("file:/nowhere", str(tmp_path / "out.txt"))

        assert not result["ok"]
        assert "No buffer named" in result["error"]

    async def test_store_blocks_when_file_modified_externally(self, editor, doc):
        path, abs_path, key = doc

        await editor.load_text(str(path))
        path.write_text("line1\nline2-external\nline3\n")
        _bump_mtime(path)

        result = await editor.store_text(key, str(path))

        assert not result["ok"]
        assert "modified externally" in result["error"]
        # The external change is intact -- nothing was written.
        assert "line2-external" in path.read_text()

    async def test_store_merge_combines_disjoint_changes(self, editor, doc):
        path, abs_path, key = doc

        await editor.load_text(str(path))
        path.write_text("line1\nline2-external\nline3\n")
        _bump_mtime(path)
        await editor.edit_buffer(key, old_string="line3", new_string="line3-mine")

        result = await editor.store_text(key, str(path), merge_changes=True)

        assert result["ok"]
        assert result["merged"] is True
        assert result["conflicts"] is False
        content = path.read_text()
        assert "line2-external" in content
        assert "line3-mine" in content

    async def test_store_creates_new_file(self, editor, doc, tmp_path):
        path, abs_path, key = doc
        target = tmp_path / "new.txt"

        await editor.load_text(str(path))
        result = await editor.store_text(key, str(target))

        assert result["ok"]
        assert target.read_text() == "line1\nline2\nline3\n"


class TestDiffText:
    async def test_diff_requires_loaded_buffer(self, editor, tmp_path):
        result = await editor.diff_text(str(tmp_path / "missing.txt"))

        assert not result["ok"]
        assert "no buffer named" in result["error"]

    async def test_diff_mine_shows_my_edits(self, editor, doc):
        path, abs_path, key = doc

        await editor.load_text(str(path))
        await editor.edit_buffer(key, old_string="line2", new_string="line2-edited")
        result = await editor.diff_text(str(path), scope="mine")

        assert result["ok"]
        diff_buf = editor.get_buffer(f"{DIFF_PREFIX}{abs_path}")
        assert diff_buf is not None
        assert "line2-edited" in diff_buf.get_text()

    async def test_diff_external_shows_disk_changes(self, editor, doc):
        path, abs_path, key = doc

        await editor.load_text(str(path))
        path.write_text("line1\nline2-external\nline3\n")
        result = await editor.diff_text(str(path), scope="external")

        assert result["ok"]
        diff_buf = editor.get_buffer(f"{DIFF_PREFIX}{abs_path}")
        assert "line2-external" in diff_buf.get_text()

    async def test_diff_identical_short_circuits(self, editor, doc):
        path, abs_path, key = doc

        await editor.load_text(str(path))
        result = await editor.diff_text(str(path), scope="mine")

        assert result["ok"]
        assert result["identical"] is True
        assert editor.get_buffer(f"{DIFF_PREFIX}{abs_path}") is None

    async def test_diff_refuses_to_overwrite_existing_diff_buffer(self, editor, doc):
        path, abs_path, key = doc

        await editor.load_text(str(path))
        await editor.edit_buffer(key, old_string="line2", new_string="line2-edited")
        first = await editor.diff_text(str(path), scope="mine")
        assert first["ok"]

        second = await editor.diff_text(str(path), scope="mine")

        assert not second["ok"]
        assert "already exists" in second["error"]

    async def test_diff_overwrite_flag_replaces_diff_buffer(self, editor, doc):
        path, abs_path, key = doc

        await editor.load_text(str(path))
        await editor.edit_buffer(key, old_string="line2", new_string="line2-edited")
        await editor.diff_text(str(path), scope="mine")
        await editor.edit_buffer(key, old_string="line2-edited", new_string="line2-final")

        result = await editor.diff_text(str(path), scope="mine", overwrite=True)

        assert result["ok"]
        assert "line2-final" in editor.get_buffer(f"{DIFF_PREFIX}{abs_path}").get_text()

    async def test_diff_buffer_disk_scope_shows_divergence(self, editor, doc):
        path, abs_path, key = doc

        await editor.load_text(str(path))
        await editor.edit_buffer(key, old_string="line2", new_string="line2-mine")
        path.write_text("line1\nline2-external\nline3\n")

        result = await editor.diff_text(str(path), scope="buffer_disk")

        assert result["ok"]
        diff_buf = editor.get_buffer(f"{DIFF_PREFIX}{abs_path}")
        assert "line2-mine" in diff_buf.get_text()
        assert "line2-external" in diff_buf.get_text()

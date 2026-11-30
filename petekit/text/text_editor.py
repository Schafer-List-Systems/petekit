"""TextEditor agentic object — file editing backed by a multi-file buffer manager."""

from __future__ import annotations

import difflib
from typing import Any
from ..utils.three_merge import merge
import os

from dataclasses import dataclass

from peteos.oap.agentic_object import AgenticObject
from peteos import tool

from .buffer_manager import BufferEntry, BufferManager, _DIFF_BUFFER_PREFIX


def _diff_text_buffer_name(abs_path: str) -> str:
    # Derive the diff buffer name for a file-backed buffer.
    return f"{_DIFF_BUFFER_PREFIX}{abs_path}"


@dataclass
class ExpectedFileData:
    """The file state the agent expects — mtime and content lines when loaded or last stored."""
    mtime: float
    content: list[str]


class TextEditor(BufferManager, AgenticObject):
    """You are a text editor. You load files into memory, edit them, and write them back.
    Workflow:
      1. load_text(file_path) — load a file into a buffer (keyed by its path)
      2. read_buffer(...) — read a line range
      3. edit_buffer(...) — make in-memory changes
      4. store_text(buffer_name, file_path) — write back to disk (refuses if file was modified externally)
    """

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.expected_file_state: dict[str, ExpectedFileData] = {}

    @tool(description="Load a file from disk into a buffer named 'file:<abs_path>'.")
    async def load_text(self, file_path: str, overwrite_internal_buffer: bool = False) -> dict[str, Any]:
        """Load a file. Creates it if it does not exist. Sets modified_at from the file's mtime."""
        # Preconditions: resolve the path and confirm the file exists on disk.
        abs_path = os.path.abspath(file_path)
        if not os.path.isfile(abs_path):
            return {"ok": False, "error": f"File '{abs_path}' does not exist. Cannot load a non-existent file."}

        try:
            # Read the file content and record its mtime atomically for the mtime guard rail.
            with open(abs_path, "r", encoding="utf-8") as f:
                content = f.read()
            mtime = os.path.getmtime(abs_path)
            # Side effect: stamp the expected state so store_text can enforce the mtime guard.
            self.expected_file_state[abs_path] = ExpectedFileData(mtime=mtime, content=content.split("\n"))

            # Create the buffer and return the buffer identity to the caller.
            key = f"file:{abs_path}"
            result = await self.create_buffer(key, text=content, overwrite=overwrite_internal_buffer)
            if not result.get("ok"):
                return result
            return {"ok": True, "buffer": key, "lines": result.get("lines", 0)}
        except Exception as e:
            return {"ok": False, "error": f"{type(e).__name__}: {e}"}

    @tool(description="Write a buffer to a file on disk. If merge_changes=True, attempts a 3-way merge when the file was modified externally.")
    async def store_text(self, buffer_name: str, file_path: str, merge_changes: bool = False) -> dict[str, Any]:
        """Store buffer to disk, checking mtime guard rail via expected_file_state."""
        # Preconditions: resolve the buffer and path.
        if buffer_name not in self._buffers:
            return {"ok": False, "error": f"No buffer named '{buffer_name}'. Use load_text first."}
        buf = self._buffers[buffer_name]
        abs_path = os.path.abspath(file_path)

        # If the file already exists, check whether it was modified externally since load.
        if os.path.isfile(abs_path):
            if abs_path not in self.expected_file_state:
                return {"ok": False, "error": f"No expected_file_state for '{abs_path}'. Use load_text first."}
            try:
                current_mtime = os.path.getmtime(abs_path)
            except FileNotFoundError:
                pass
            else:
                # External modification detected: block the write unless merge_changes is requested.
                if current_mtime > self.expected_file_state[abs_path].mtime:
                    if not merge_changes:
                        return {
                            "ok": False,
                            "error": (
                                f"File '{abs_path}' was modified externally. "
                                f"Your loaded mtime: {self.expected_file_state[abs_path].mtime}, current mtime: {current_mtime}. "
                                "Use diff_text to see the external changes, or pass merge_changes=True to store_text to attempt a 3-way merge."
                            ),
                        }
                    # Merge requested: read current disk content and perform 3-way merge.
                    try:
                        with open(abs_path, "r", encoding="utf-8") as f:
                            disk_content = f.read()
                        disk_lines = disk_content.split("\n")
                    except Exception:
                        pass
                    base = self.expected_file_state[abs_path].content
                    my_lines = [entry.data for entry in buf.lines]
                    merged_text, had_conflicts = merge("\n".join(disk_lines), "\n".join(my_lines), "\n".join(base))
                    try:
                        # Write merged content to disk and update buffer state to match.
                        with open(abs_path, "w", encoding="utf-8") as f:
                            f.write(merged_text)
                        new_mtime = os.path.getmtime(abs_path)
                        buf.modified_at = new_mtime
                        self.expected_file_state[abs_path] = ExpectedFileData(mtime=new_mtime, content=merged_text.splitlines())
                        merged_lines = merged_text.splitlines()
                        buf.lines = [BufferEntry(data=line, modified_at=new_mtime, object_at=new_mtime) for line in merged_lines]
                    except Exception as e:
                        return {"ok": False, "error": f"{type(e).__name__}: {e}"}
                    if not had_conflicts:
                        return {"ok": True, "file": abs_path, "merged": True, "conflicts": False, "lines": len(merged_lines)}
                    return {
                        "ok": True,
                        "file": abs_path,
                        "merged": True,
                        "conflicts": True,
                        "lines": len(merged_lines),
                        "error": "Unresolved conflicts detected. Use diff_text to locate and resolve them.",
                    }

        # No external modification: write buffer contents directly to disk.
        try:
            text = "\n".join(entry.data for entry in buf.lines)
            with open(abs_path, "w", encoding="utf-8") as f:
                f.write(text)
            new_mtime = os.path.getmtime(abs_path)
            buf.modified_at = new_mtime
            buf_content = [entry.data for entry in buf.lines]
            self.expected_file_state[abs_path] = ExpectedFileData(mtime=new_mtime, content=buf_content)
            return {"ok": True, "file": abs_path, "lines": len(buf.lines)}
        except Exception as e:
            return {"ok": False, "error": f"{type(e).__name__}: {e}"}

    @tool
    async def diff_text(self, file_path: str, scope: str = "external", overwrite: bool = False) -> dict[str, Any]:
        """
        Compare buffer and file states based on scope and store the unified diff in a buffer.

        The diff is computed between two of these three states:
          - buffer: the current in-memory buffer content
          - expected: the file content when it was loaded or last stored (your base)
          - disk: the actual file on disk right now

        scope selects which two are compared:
          - mine: expected vs buffer — what edits you made since loading the file.
          - external [DEFAULT]: expected vs disk — what changed externally since you loaded the file.
          - buffer_disk: buffer vs disk — what would change if you would overwrite external changes.

        The unified diff is stored in a buffer named 'diff:<abs_path>'.
        Use overwrite=True to overwrite an existing diff buffer.
        """
        # Preconditions: resolve the path and confirm the buffer exists.
        abs_path = os.path.abspath(file_path)
        key = f"file:{abs_path}"
        if key not in self._buffers:
            return {"ok": False, "error": f"no buffer named 'file:{abs_path}'. Use load_text first."}
        if scope != "buffer_disk":
            if abs_path not in self.expected_file_state:
                return {"ok": False, "error": f"no expected_file_state for '{abs_path}'. Use load_text first."}
        if scope != "mine":
            if not os.path.isfile(abs_path):
                return {"ok": False, "error": f"file '{abs_path}' no longer exists."}

        # Collect the lines for both sides of the comparison based on scope.
        buf = self._buffers[key]
        buf_data_lines = [entry.data for entry in buf.lines]
        base_lines = self.expected_file_state[abs_path].content if abs_path in self.expected_file_state else []
        disk_lines: list[str] = []
        if scope != "mine":
            try:
                with open(abs_path, "r", encoding="utf-8") as f:
                    disk_content = f.read()
                disk_lines = disk_content.split("\n")
            except Exception as e:
                return {"ok": False, "error": f"reading file: {type(e).__name__}: {e}"}

        # Select left/right based on scope and check whether anything changed.
        if scope == "mine":
            left_lines = base_lines
            right_lines = buf_data_lines
            scope_hint = f"[scope=mine: expected vs buffer — your edits from the original]"
        elif scope == "external":
            left_lines = base_lines
            right_lines = disk_lines
            scope_hint = f"[scope=external: expected vs disk — external changes since load]"
        else:
            left_lines = buf_data_lines
            right_lines = disk_lines
            scope_hint = f"[scope=buffer_disk: buffer vs disk — current divergence]"
        if left_lines == right_lines:
            return {"ok": True, "identical": True, "scope": scope, "scope_hint": scope_hint}

        # Guard against overwriting an existing diff buffer.
        diff_name = _diff_text_buffer_name(abs_path)
        if diff_name in self._buffers and not overwrite:
            return {
                "ok": False,
                "error": f"buffer '{diff_name}' already exists",
                "diff_buffer": diff_name,
                "hint": "call diff_text again with overwrite=True, or drop it first with drop_buffer",
            }

        # Compute the unified diff and persist it to the diff buffer for the caller.
        diff_lines = list(difflib.unified_diff(
            left_lines, right_lines,
            fromfile=abs_path, tofile=abs_path,
            lineterm="",
        ))
        diff_text = "\n".join(diff_lines)
        await self.create_buffer(diff_name, text=diff_text, overwrite=True)
        return {"ok": True, "diff_buffer": diff_name, "lines": len(diff_lines)}

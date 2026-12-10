from __future__ import annotations
import asyncio
import difflib
import json
import logging
import os
import re
import time
import uuid
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path
from typing import Any
from typing import Awaitable
from typing import Callable
from typing import Literal

from .buffer import (
    HookPoint,
    BeforeCreateBuffer,
    AfterCreateBuffer,
    BeforeUpdateBuffer,
    AfterUpdateBuffer,
    BeforeDropBuffer,
    AfterBufferDropped,
    AnyHook,
    BufferEntry,
    Buffer,
    _cluster_lines_to_ranges,
    _resolve_line_range,
    _resolve_line_number,
)


from .buffer_event_engine import BufferEventEngine

from peteos.oap.agentic_object import AgenticObject
from peteos import tool
from peteos.oap.decorators import sandbox
from peteos.utils.atomic import atomic_write_text
from petekit.utils.kahn import kahn_order_dependencies
from watchdog.events import FileDeletedEvent, FileMovedEvent
from peteos.engine import Runner
from peteos.utils import get_logger
from peteos.utils.watchdog import Watchdog
from peteos.utils.watchdog import FileSystemEvent

_logger = get_logger(__name__)


# --------------------------------------------------------------------------------------------------
# Constants
# --------------------------------------------------------------------------------------------------


# Managed buffer names — system:status: namespace and diff namespace
_STATUS_BUFFER = "system:status:buffers"
_DIFF_BUFFER_PREFIX = "diff:"

_NO_BUFFER_ = object()


# --------------------------------------------------------------------------------------------------
# Data classes
# --------------------------------------------------------------------------------------------------


@dataclass
class ReadBufferResult:
    """Result of _read_buffer. Signals which branch was taken and carries data for hint construction."""
    kind: Literal["content", "skip", "bucket", "error"]
    content: str | None = None
    start: int | None = None
    end: int | None = None
    total_chars: int = 0
    line_count: int = 0
    skip_lines: list[tuple[int, int]] | None = None  # (0-based line index, char count)
    bucket_info: list[tuple[int, int, int]] | None = None  # (start, end, chars)
    error: str | None = None


@dataclass
class GrepResult:
    """Result of Buffer.grep and _grep_buffer. Carries raw match data for downstream processing."""
    ok: bool
    matches: list[int] | None = None
    start: int | None = None
    end: int | None = None
    count: int = 0
    error: str | None = None


@dataclass
class PatternHook:
    """A single pattern-based hook registered on the registry.

    buffer_pattern is a regex; a buffer name matches when re.fullmatch(pattern, buffer_name) is true.
    callable is a hook of type AnyHook — callable signature depends on its hook point.
    """
    name: str
    buffer_pattern: str
    compiled_pattern: re.Pattern
    callable: AnyHook


@dataclass
class HookPointRegistry:
    """Registry of pattern-based hooks for one hook point.

    hooks_by_name maps a unique hook name to its PatternHook.
    """
    hooks_by_name: dict[str, PatternHook] = field(default_factory=dict)

    def _sort_hooks_for(self, buffer_name: str) -> list[PatternHook]:
        """Return the hooks whose buffer_pattern matches the given buffer name.

        Filters to hooks whose pattern fully matches the buffer name, then sorts
        alphanumerically — ordering is not semantically meaningful; use explicit
        priority fields when order matters.
        """
        # Filter to hooks whose pattern matches the buffer name in its entirety.
        matching_hooks = [
            hook for hook in self.hooks_by_name.values()
            if re.fullmatch(hook.compiled_pattern, buffer_name) is not None
        ]

        # Sort by buffer_pattern alphanumerically — deterministic tie-break only.
        matching_hooks.sort(key=lambda h: h.buffer_pattern)

        return matching_hooks


###############################################################################
# Buffers-buffer maintenance hooks
# Keep the system:status:buffers JSON listing consistent after any buffer mutation.
###############################################################################

async def _refresh_buffers_buffer_on_mutation(
    buffer_manager,
    old_buffer: Buffer | None,
    new_buffer: Buffer | None,
    args: dict[str, Any],
) -> None:
    """Keep the system:status:buffers registry current after any buffer structural change.

    Incremental update: patches the JSON listing in-place rather than rebuilding
    from scratch. Avoids the extra create_buffer call and its attendant hook storms.

    On AFTER_CREATE_BUFFER:  old_buffer is None, new_buffer is the freshly created buffer.
    On AFTER_DROP_BUFFER:    old_buffer is the dropped buffer, new_buffer is None.
    On AFTER_UPDATE_BUFFER:  old_buffer is pre-mutation (with prior line count),
                              new_buffer is post-mutation (with current line count).

    The handler never recurses: if the buffer being mutated is system:status:buffers
    itself, the refresh is a no-op to prevent the listing refresh from triggering itself.
    """
    # Guard: never recurse on the registry buffer itself.
    if (new_buffer is not None and new_buffer.name == _STATUS_BUFFER) or \
       (old_buffer is not None and old_buffer.name == _STATUS_BUFFER):
        return

    # Pull the current registry buffer — created at init so it must exist.
    status_buffer = buffer_manager.get_buffer(_STATUS_BUFFER)
    if status_buffer is None:
        logging.error(
            f"[buffers_buffer] system:status:buffers buffer not found in manager "
            f"after mutation hook — expected it to exist since it is created at init. "
            f"The status buffer may have been dropped or corrupted."
        )
        return

    # Parse the current JSON listing. An empty file is a valid start state.
    current_text = status_buffer.get_text()
    try:
        records = json.loads(current_text) if current_text.strip() else []
    except json.JSONDecodeError:
        records = []

    # Build a lookup dict for O(1) mutations without linear scan.
    records_by_name = {record["name"]: record for record in records}

    # Apply the incremental mutation based on which hook point fired.
    if new_buffer is not None:
        # AFTER_CREATE_BUFFER or AFTER_UPDATE_BUFFER — add or overwrite the entry.
        records_by_name[new_buffer.name] = {
            "name": new_buffer.name,
            "lines": len(new_buffer.lines),
        }

    elif old_buffer is not None:
        # AFTER_DROP_BUFFER — remove the dropped buffer's entry.
        records_by_name.pop(old_buffer.name, None)

    else:
        # Neither buffer changed — nothing to do.
        return

    # Sort for deterministic output and serialize back to text.
    sorted_records = sorted(records_by_name.values(), key=lambda r: r["name"])
    new_text = json.dumps(sorted_records, indent=2)

    # Write the updated listing to the status buffer. The AFTER_UPDATE_BUFFER hook on the
    # status buffer fires, but the recursion guard at the top of this handler returns
    # early since both new_buffer and old_buffer are the status buffer.
    result = await buffer_manager.create_buffer(_STATUS_BUFFER, text=new_text, overwrite=True)
    if not result.get("ok"):
        raise RuntimeError(
            f"failed to refresh buffer registry: "
            f"create_buffer failed: {result.get('error', 'unknown')}"
        )


def _diff_buffer_name(a: str, b: str) -> str:
    # Derive the canonical diff buffer name from two buffer identifiers.
    return f"{_DIFF_BUFFER_PREFIX}{a}→{b}"


def _sanitize_buffer_name(name: str) -> str:
    """Remove ASCII whitespace from a buffer name segment. Use this for any name derived from agent input."""
    return "".join(c for c in name if c not in " \t\n\r")


# --------------------------------------------------------------------------------------------------
# Utils
# --------------------------------------------------------------------------------------------------

def _manifest_path_from_buffer_path(buffer_path: Path) -> Path:
    """Given a buffer file path, return the path to its corresponding manifest (.json) file.

    The manifest uses a dot-prefix naming convention so it appears as a hidden file
    alongside the named buffer file on disk.
    """
    return buffer_path.with_name("." + buffer_path.name + ".json")


def _buffer_name_from_event_path(event_src_path: str, persist_dir: Path) -> str:
    """Return the buffer name extracted from a watchdog event src_path.

    Strips the persistence directory prefix from the full file path and returns
    the relative remainder as the buffer name. For example:
        event_src_path = '/persist_dir/foo'  -> 'foo'
        event_src_path = '/persist_dir/sub/bar' -> 'sub/bar'
    """
    return str(Path(event_src_path).relative_to(persist_dir))


def _try_read_manifest(bm: BufferManager, buffer_name: str) -> dict | None:
    """Return the manifest dict for a buffer from the in-memory manifest, or None.

    Returns None when the buffer has not been persisted yet.
    """
    return bm._buffer_manifest.get(buffer_name)


def _buffer_timestamps_from_disk(buffer_path: Path) -> dict[str, float]:
    """Return the buffer timestamps read from a file on disk.

    On Linux, st_ctime is the inode change time which is set to now on file creation,
    so it serves as the creation time proxy. On macOS, st_birth is the true creation time.
    """
    stat = buffer_path.stat()
    return {
        "created_at": getattr(stat, "st_birth", None) or stat.st_ctime,
        "modified_at": stat.st_mtime,
    }


def _read_buffer_file_text(buffer_path: Path) -> str | None:
    """Read a file as UTF-8 text, returning None when it cannot be read as text.

    Editors leave binary artifacts (e.g. vim swap files) inside the watched
    persistence directory; such files are rejected as buffers.
    """
    # Read the file as UTF-8 -- a decode failure marks a non-text file.
    try:
        return buffer_path.read_text()
    except UnicodeDecodeError:
        return None


# --------------------------------------------------------------------------------------------------
# Buffer persistence
# --------------------------------------------------------------------------------------------------

def _get_persistence_dir(bm: BufferManager) -> Path:
    """Return the BufferManager persistence directory inside the buffer manager's instance dir."""
    return bm.instance_dir / "buffer_manager"


def _get_persistence_manifest(bm: BufferManager) -> Path:
    """Return the path to the global manifest file for all buffer metadata.

    A single JSON file holds a dict keyed by buffer name, with each value being
    that buffer's created_at, modified_at, and line_count.
    """
    return bm.instance_dir / "buffer_manager.json"


async def _attempt_buffer_restore(
    bm: BufferManager,
    name: str,
    meta: dict[str, Any],
    tag: str,
) -> tuple[bool, dict[str, Any] | None]:
    """Attempt to restore one buffer from its manifest entry and content file.

    Returns (restored, failure) -- restored is True when the buffer exists in
    memory or was re-created, and failure is the create result when the
    attempt was rejected, else None. Rejections are logged here because both
    restore passes want the same loudness.
    """
    # Init-seeded buffers (docs, status, callables) are already in
    # memory -- the constructor's version is authoritative, and the
    # create would bounce off with 'already exists'.
    if name in bm._buffers:
        return True, None

    # Guard: skip if the content file is absent -- nothing to restore.
    content_path = _get_persistence_dir(bm) / name
    if not content_path.exists():
        return False, None

    # Register this buffer in the in-memory buffer manifest.
    bm._buffer_manifest[name] = meta

    # Load the raw buffer content from the corresponding content file.
    text = content_path.read_text()

    # Re-create the buffer with its original timestamps.
    created_at = meta.get("created_at")
    modified_at = meta.get("modified_at")
    metadata = {"created_at": created_at, "modified_at": modified_at or created_at}
    try:
        result = await _create_buffer_implementation(bm, name, text, False, metadata)
    except Exception as e:
        # Best-effort: non-critical restore -- log and continue.
        logging.warning(f"[{tag}] failed to restore buffer '{name}': {e}")
        return False, None

    # A guard rejection returns instead of raising -- log it at the same
    # loudness the watchdog handlers use, or the failure stays invisible.
    if isinstance(result, dict) and not result.get("ok", False):
        _logger.error(f"[{tag}] failed to restore buffer '{name}': {result.get('error', 'unknown')}")
        return False, result

    return True, None


async def _two_pass_processing(
    nodes: dict[str, dict[str, Any]],
    edges: dict[str, set[str]],
    attempt: Callable[[str, dict[str, Any]], Awaitable[tuple[bool, dict[str, Any] | None]]],
    tag: str,
    retry_note: str,
) -> int:
    """This function processes items in the order defined by the dependencies also provided to the function.

    Processing an item may fail because a dependency is missing or for other
    reasons -- and a failure may reveal dependencies that were not provided
    upfront, because they only become known while the items are being
    processed. That is what the second pass is for: failures that report
    their missing dependencies are attempted again once those dependencies
    have been processed.

    Returns the number of items that ended up successfully processed.
    """
    # Order by Kahn's algorithm -- a buffer is emitted once every declared dependency
    # has been emitted, and equal-timestamp ties resolve by manifest order like the
    # previous stable sort.
    order = kahn_order_dependencies(nodes, edges, tag)

    # Track the resolutions for the caller's summary.
    resolved_count = 0

    # Pass 1 -- attempt in dependency order, collecting rejections that reported a
    # requirement set; plain failures carry no ordering information.
    rejected: dict[str, list[str]] = {}
    for name, meta in order:
        resolved, failure = await attempt(name, meta)

        # Count the resolved attempts toward the caller's summary.
        if resolved:
            resolved_count += 1
            continue

        # Pass over skips and raised exceptions -- neither carries a report to queue.
        if failure is None:
            continue

        # Queue the rejection when it reported a requirement set.
        required = failure.get("required_dependencies")
        if isinstance(required, list) and required:
            rejected[name] = required

    # Re-attempt the rejected buffers once the first pass left some behind.
    if rejected:
        # Collect the rejected nodes for the second pass.
        rejected_nodes = {name: nodes[name] for name in rejected}

        # Keep only the edges among the rejected -- a dependency outside the set was
        # satisfied by pass 1 or never rejected.
        rejected_edges = {
            name: set(dependencies) & set(rejected)
            for name, dependencies in rejected.items()
        }

        # Announce the second pass -- the first pass left rejections behind.
        _logger.info(
            f"[{tag}] second pass: re-attempting {len(rejected)} rejected buffers "
            f"in reported-dependency order"
        )

        # Track the second-pass resolutions.
        resolved = 0

        # Re-attempt in rounds until a round resolves nothing -- resolving one buffer
        # can materialize another's requirement (a started dashboard server, a
        # registered function), so a buffer rejected in one round may resolve in the
        # next. The loop is bounded: pending shrinks with every productive round, so
        # at most len(rejected) rounds run.
        pending = set(rejected)
        rounds = 0
        while pending:
            # Order the pending re-attempts by the requirements that are still pending.
            round_order = kahn_order_dependencies(
                {name: rejected_nodes[name] for name in pending},
                {name: rejected_edges[name] & pending for name in pending},
                f"{tag}/second-pass",
            )
            rounds += 1

            # Re-attempt every pending buffer in reported-dependency order.
            round_resolved = 0
            for name, meta in round_order:
                resolved_attempt, _ = await attempt(name, meta)

                # Retire the buffer when it resolved -- it no longer pends.
                if resolved_attempt:
                    pending.discard(name)
                    resolved += 1
                    resolved_count += 1
                    round_resolved += 1

            # Stop when a round resolved nothing -- the remainder is blocked on state
            # the batch cannot create.
            if round_resolved == 0:
                break

        # Summarize the second pass and its rounds -- the note only tells the retry
        # story when a remainder exists; a full resolution must not claim one.
        remainder_note = f" -- {retry_note}" if resolved < len(rejected) else ""
        round_word = "round" if rounds == 1 else "rounds"
        _logger.info(
            f"[{tag}] second pass resolved {resolved}/{len(rejected)} rejected buffers "
            f"in {rounds} {round_word}{remainder_note}"
        )

    return resolved_count


async def _restore_create_buffers(self: BufferManager) -> None:
    """Restore hook: re-creates buffers from persisted state after instance restoration.

    Loads the global manifest, validates each entry, and re-creates the
    buffer with its original timestamps, oldest first.
    """
    # Ensure the persistence directory exists — nothing to restore if it was never persisted.
    dir = _get_persistence_dir(self)
    if not dir.exists():
        return

    # Load the global manifest JSON that holds all buffer metadata keyed by name.
    manifest_path = _get_persistence_manifest(self)
    if not manifest_path.exists():
        return

    # Parse the global manifest JSON -- reject when the file is not valid JSON.
    try:
        self._buffer_manifest = json.loads(manifest_path.read_text())
    except Exception as e:
        # Reject on corrupt manifest -- the persistence directory exists but the manifest is unreadable.
        _logger.error(f"[_restore_create_buffers] failed to parse global manifest at '{manifest_path}': {e}")
        return

    # Collect the restorable entries -- those with a created_at to order by.
    nodes = {
        name: meta
        for name, meta in self._buffer_manifest.items()
        if isinstance(meta, dict) and meta.get("created_at")
    }

    # Map each buffer to its declared dependencies -- only what classes declared, never derived from names.
    edges = {}
    for name, meta in nodes.items():
        declared = meta.get("depends_on")
        edges[name] = set(declared) if isinstance(declared, list) else set()

    # Restore each buffer from its manifest -- oldest first. The per-buffer persists
    # update the in-memory manifest; the file write is deferred to once after the
    # loops -- an O(n) manifest write per creation is O(n^2) overall.
    self._defer_manifest_write = True
    try:
        # Attempt the manifest entries in dependency order -- the two-pass driver re-attempts reported rejections once.
        restored_count = await _two_pass_processing(
            nodes,
            edges,
            partial(_attempt_buffer_restore, self, tag="_restore_create_buffers"),
            "_restore_create_buffers",
            "the remainder keep their manifest entries and retry on the next boot",
        )
        total_manifest_entries = len(nodes)
    finally:
        self._defer_manifest_write = False

    # Garbage-collect manifest entries that point at nothing: no content
    # file on disk and no buffer in memory. Init-seeded buffers carry no
    # content file until their first write -- the in-memory check keeps
    # them, and their next write re-registers the entry. Temporary
    # entries are runtime facts and stay out of scope.
    gc_names = [
        name
        for name, meta in self._buffer_manifest.items()
        if meta.get("kind") != "temporary"
        and name not in self._buffers
        and not (dir / name).exists()
    ]
    for name in gc_names:
        del self._buffer_manifest[name]
    if gc_names:
        logging.info(
            f"[_restore_create_buffers] dropped {len(gc_names)} stale manifest entries "
            f"-- no content file on disk and no buffer in memory"
        )

    # Flush the manifest once -- hooks fired during restoration may have created
    # or updated buffers, so the in-memory manifest is authoritative here.
    _write_manifest(self)

    logging.info(
        f"[_restore_create_buffers] restore complete: {restored_count}/{total_manifest_entries} buffers restored"
    )

    # Reconcile: the status buffer was created with an empty listing. Populate it once
    # after all buffers are restored, with an entry for every buffer in the manager.
    records = [{"name": n, "lines": len(b)} for n, b in self._buffers.items()]
    status_text = json.dumps(records, indent=2)
    result = self._create_buffer(_STATUS_BUFFER, text=status_text)
    if not result.get("ok"):
        raise RuntimeError(f"failed to seed status buffer: {result.get('error', 'unknown')}")

    # Route every persistence-dir watch through the event engine -- it batches
    # creation events behind their debounce window and trails the modified and
    # deleted events after the batch, so a directory copy restores in
    # dependency order instead of event-arrival order.

    # Set up a recursive watch on the persistence directory for created file events.
    await self._watchdog.watch(
        name="buffer_file_created",
        path=_get_persistence_dir(self),
        callback=self._event_engine.submit,
        events={"created"},
        recursive=True,
    )

    # Set up a recursive watch on the persistence directory for modified file events.
    await self._watchdog.watch(
        name="buffer_file_modified",
        path=_get_persistence_dir(self),
        callback=self._event_engine.submit,
        events={"modified"},
        recursive=True,
    )

    # Set up a recursive watch on the persistence directory for deleted file events.
    await self._watchdog.watch(
        name="buffer_file_deleted",
        path=_get_persistence_dir(self),
        callback=self._event_engine.submit,
        events={"deleted"},
        recursive=True,
    )

    # Set up a recursive watch on the persistence directory for moved file
    # events -- the moved event is the completion signal for an atomic write,
    # and the batch removes the tmp's temporary manifest entry.
    await self._watchdog.watch(
        name="buffer_file_moved",
        path=_get_persistence_dir(self),
        callback=self._event_engine.submit,
        events={"moved"},
        recursive=True,
    )


def _persist_buffer(bm: BufferManager, buffer: Buffer) -> None:
    """Write buffer content and metadata to disk for persistence.

    Updates the buffer manifest in memory. The global manifest on disk is
    rewritten only when this buffer is new -- an update changes nothing the
    manifest holds that is worth an O(n) rewrite, and dropping the buffer
    realizes itself on the next reload because the restore skips entries
    without a content file. The content file is always written -- it is the
    durable per-buffer data.
    """
    # Ensure the persistence directory for this buffer manager exists.
    dir = _get_persistence_dir(bm)
    dir.mkdir(parents=True, exist_ok=True)

    # Build the content file path for this buffer.
    buffer_path = dir / buffer.name

    # Register the buffer metadata in the in-memory buffer manifest.
    is_new = buffer.name not in bm._buffer_manifest
    previous = bm._buffer_manifest.get(buffer.name)
    entry = {
        "kind": "buffer",
        "name": buffer.name,
        "line_count": len(buffer.lines),
        "created_at": buffer.created_at,
        "modified_at": buffer.modified_at,
    }

    # Carry a declared depends_on over -- the persist layer must not discard ledger fields.
    if previous is not None and previous.get("depends_on"):
        entry["depends_on"] = previous["depends_on"]
    bm._buffer_manifest[buffer.name] = entry

    # Update the global manifest on disk -- only for new buffers, and deferred
    # while a bulk restore is in flight: the in-memory manifest is current, and
    # _restore_create_buffers flushes it once after the last buffer. Content
    # files are always written -- they are the durable per-buffer data.
    if is_new and not bm._defer_manifest_write:
        _write_manifest(bm)

    # Write content second
    buffer_path.parent.mkdir(parents=True, exist_ok=True)
    new_text = buffer.get_text()
    if buffer_path.exists():
        # If the file already exists, write only if the content actually changed.
        # This avoids triggering a watchdog loop with the notification system.
        old_text = buffer_path.read_text().replace("\r\n", "\n")
        new_text = new_text.replace("\r\n", "\n")
        if len(old_text) != len(new_text) or old_text != new_text:
            _atomic_write_buffer_file(bm, buffer_path, new_text)
    else:
        _atomic_write_buffer_file(bm, buffer_path, new_text)


def _atomic_write_buffer_file(bm: BufferManager, buffer_path: Path, text: str) -> None:
    """Write a buffer content file atomically.

    Generates a unique temporary file name with an extremely low likelihood
    of conflicting with an existing buffer file, registers it in the manifest
    with the kind that marks it temporary, and passes it to the atomic write.
    The watchdog handlers ignore events for temporary names; the moved event
    removes the entry once the swap is complete.
    """
    tmp_path = buffer_path.parent / f"{buffer_path.name}.{uuid.uuid4().hex}.tmp"
    # Register under the name the watchdog handlers derive -- the path
    # relative to the persistence directory -- so the filter matches.
    tmp_name = _buffer_name_from_event_path(str(tmp_path), _get_persistence_dir(bm))
    bm._buffer_manifest[tmp_name] = {"kind": "temporary"}
    atomic_write_text(buffer_path, text, tmp_path=tmp_path)


def _drop_persisted_buffer(bm: BufferManager, buffer_name: str) -> None:
    """Remove persisted content and metadata for the named buffer.

    Removes the buffer entry from the in-memory buffer manifest, writes the
    updated global manifest to disk, then deletes the content file. The manifest
    is updated first so that a watchdog seeing the content file deleted alone
    ignores the event — the buffer is no longer in the manifest.
    """
    dir = _get_persistence_dir(bm)

    # Remove the buffer entry from the in-memory buffer manifest.
    bm._buffer_manifest.pop(buffer_name, None)

    # Write the updated global manifest to disk — a watchdog seeing only the
    # content file deleted is a no-op since the buffer is no longer in the manifest.
    _write_manifest(bm)

    # Delete content second — the manifest entry is already gone, so this delete
    # event is ignored by the watchdog.
    (dir / buffer_name).unlink(missing_ok=True)


def _write_manifest(bm: BufferManager) -> None:
    """Serialize the in-memory manifest and write it to disk.

    A watchdog seeing only a content file is a no-op while the manifest is not
    yet written, so the manifest is always written before the content file.
    Temporary entries are runtime facts and are excluded from persistence.
    """
    manifest_path = _get_persistence_manifest(bm)
    persistable = {
        name: meta
        for name, meta in bm._buffer_manifest.items()
        if meta.get("kind") != "temporary"
    }
    atomic_write_text(manifest_path, json.dumps(persistable, indent=2))


def _make_persist_buffer_hook(bm: BufferManager) -> AfterUpdateBuffer:
    """Factory that returns a post-update hook that persists the buffer on every modification.

    Closes over bm so the hook can call _persist_buffer with the correct BufferManager.
    """
    def _persist_buffer_update_hook(
        buffer_manager: BufferManager,
        old_buffer: Buffer,
        new_buffer: Buffer,
        args: dict[str, Any],
    ) -> None:
        # Persist the buffer to disk — called after every successful mutation.
        _persist_buffer(buffer_manager, new_buffer)
    return _persist_buffer_update_hook


# Disk-originated buffer events -- handlers are filled in during later steps.
async def _handle_watchdog_created(bm: BufferManager, event: FileSystemEvent) -> None:
    """Recreate a buffer in memory when a new file appears on disk."""
    # Extract the file path from the event -- this is the buffer file that appeared.
    await _sync_file_to_buffer(bm, Path(event.src_path))


async def _sync_file_to_buffer(bm: BufferManager, buffer_path: Path) -> dict[str, Any] | None:
    """Create a buffer in memory from a file on disk.

    Skips when the buffer already exists in memory or a manifest entry exists
    for it. Tolerates a file that vanished between the event and this read --
    an in-flight artifact of an atomic write has nothing left to buffer.
    Rejects files that cannot be read as text -- editor artifacts such as vim
    swap files must not become buffers.

    Returns the create result, or None when the file was skipped -- a skip is
    not a rejection, so the creation batch's second pass never re-attempts it.
    """
    # Extract the buffer name from the file path -- the file name is the buffer name.
    buffer_name = _buffer_name_from_event_path(str(buffer_path), _get_persistence_dir(bm))

    # Skip when the buffer already exists in memory -- no need to recreate it.
    if buffer_name in bm._buffers:
        return None

    # Skip when a manifest already exists -- this file was likely recreated after
    # a failed create and is not a fresh disk-originated event.
    manifest = _try_read_manifest(bm, buffer_name)
    if manifest is not None:
        return None

    # Read the file content and timestamps from disk -- the file content becomes
    # the buffer text, the stat timestamps become the buffer created_at/modified_at.
    # A file that vanished between the event and this read was an in-flight
    # artifact of an atomic write -- there is nothing left to buffer.
    try:
        file_text = _read_buffer_file_text(buffer_path)
        metadata = _buffer_timestamps_from_disk(buffer_path)
    except FileNotFoundError:
        _logger.warning(
            f"[_handle_watchdog_created] file vanished before it could be buffered: {buffer_path}"
        )
        return None

    # Reject files that cannot be read as UTF-8 text -- editors leave binary
    # artifacts (e.g. vim swap files) in the persistence directory; these must
    # not become buffers.
    if file_text is None:
        _logger.warning(f"[_handle_watchdog_created] rejected non-text file: {buffer_path}")
        return None

    # Create the buffer in memory, passing the disk timestamps through.
    result = await _create_buffer_implementation(
        bm,
        buffer_name,
        file_text,
        False,
        metadata,
    )

    # Report the error when the create was rejected -- the manifest must not be
    # written so that a future fix to the file can succeed. The rejection result
    # travels back to the caller: the creation batch reads the reported
    # requirements from it for the second pass.
    if isinstance(result, dict) and not result.get("ok", False):
        _logger.error(
            f"[_handle_watchdog_created] failed to create buffer '{buffer_name}': "
            f"{result.get('error', 'unknown')}"
        )
        return result

    # Return the create result -- the creation batch's second pass reads a rejection's reported requirements from it.
    return result


async def _handle_watchdog_modified(bm: BufferManager, event: FileSystemEvent) -> None:
    """Update a buffer in memory when its file changes on disk."""
    # Extract the file path from the event -- this is the buffer file that changed.
    buffer_path = Path(event.src_path)

    # Skip manifest files -- they are a side-effect of persist_buffer, not a
    # separate buffer event to act on.
    # Extract the buffer name from the file path -- use the path relative to the
    # persistence directory so that subdirectory paths become part of the buffer name.
    buffer_name = _buffer_name_from_event_path(event.src_path, _get_persistence_dir(bm))

    # Route to the create handler when no manifest exists -- a prior create may
    # have been rejected, leaving the file on disk but no buffer in memory.
    manifest = _try_read_manifest(bm, buffer_name)
    if manifest is None:
        await _handle_watchdog_created(bm, event)
        return

    # A temporary entry marks the file as an in-flight artifact of an atomic
    # write -- the buffer manager wrote it itself, memory is current, and the
    # moved event removes the entry. Nothing to handle.
    if manifest.get("kind") == "temporary":
        return

    # Read the new content from the disk file -- this is what the buffer will be
    # updated to.
    disk_text = _read_buffer_file_text(buffer_path)

    # Reject files that cannot be read as UTF-8 text -- an editor artifact such
    # as a vim swap file must not update the buffer; memory keeps its state.
    if disk_text is None:
        _logger.warning(f"[_handle_watchdog_modified] rejected non-text file: {buffer_path}")
        return

    # Get the current buffer text from memory -- this is the original state that
    # the patch will be applied to.
    current_buffer = bm.get_buffer(buffer_name)

    # The manifest knows this buffer but memory lost it -- a failed or skipped
    # restore left the manifest entry behind. Re-create the buffer from the disk
    # file, carrying the manifest's own timestamps so the re-persisted manifest
    # entry stays identical and the restore ordering survives.
    if current_buffer is None:
        metadata = {
            "created_at": manifest.get("created_at"),
            "modified_at": manifest.get("modified_at") or manifest.get("created_at"),
        }
        result = await _create_buffer_implementation(
            bm, buffer_name, disk_text, False, metadata
        )
        if isinstance(result, dict) and not result.get("ok", False):
            _logger.error(
                f"[_handle_watchdog_modified] failed to re-create buffer '{buffer_name}': "
                f"{result.get('error', 'unknown')}"
            )
        return

    current_text = current_buffer.get_text() if current_buffer else ""

    # Skip when the buffer in memory already matches the file on disk -- the disk
    # event was likely triggered by our own persist write, not an external change.
    if current_text == disk_text:
        return

    # Build a unified diff from the current (old) text to the disk (new) text.
    # The diff format is understood by patch_buffer so it can be applied reliably.
    # Ensure both texts end with a newline so that splitlines(keepends=True) gives
    # a well-formed diff with proper line terminators on every hunk line.
    if not current_text.endswith("\n"):
        current_text += "\n"
    if not disk_text.endswith("\n"):
        disk_text += "\n"
    diff = list(difflib.unified_diff(
        current_text.splitlines(keepends=True),
        disk_text.splitlines(keepends=True),
        fromfile=buffer_name,
        tofile=buffer_name,
    ))
    patch_text = "".join(diff)

    # Apply the patch to the buffer -- the BEFORE_UPDATE_BUFFER hooks run as normal.
    # A rejection means the buffer state is protected and the disk content is stale.
    patch_result = await bm.patch_buffer(buffer_name, patch_text)

    # Report the error when the patch was rejected -- the disk file is now out of
    # sync with memory. No further action is taken; the file must be corrected on
    # disk and the event will fire again.
    if isinstance(patch_result, dict) and not patch_result.get("ok", False):
        _logger.error(
            f"[_handle_watchdog_modified] patch rejected for '{buffer_name}': "
            f"{patch_result.get('error', 'unknown')}"
        )


async def _handle_watchdog_deleted(bm: BufferManager, event: FileSystemEvent) -> None:
    """Drop a buffer from memory when its file is removed from disk."""
    # Extract the file path from the event -- this is the buffer file that disappeared.
    buffer_path = Path(event.src_path)

    # Skip manifest files -- they are a side-effect of persist_buffer, not a
    # separate buffer event to act on.
    # Extract the buffer name from the file path -- use the path relative to the
    # persistence directory so that subdirectory paths become part of the buffer name.
    buffer_name = _buffer_name_from_event_path(event.src_path, _get_persistence_dir(bm))

    # Skip when no manifest exists -- the buffer may have already been dropped or
    # this is not a buffer file at all.
    manifest = _try_read_manifest(bm, buffer_name)
    if manifest is None:
        return

    # Drop the buffer through the manager's full path: pre-drop hooks fire,
    # the manifest entry is removed, and the manifest flush carries the
    # removal onto disk.
    drop_result = await bm.drop_buffer(buffer_name)

    # When the drop failed, disk and memory have diverged and the file is
    # re-created from the buffer in memory. A drop fails for two reasons: a
    # pre-drop hook rejected it, or the buffer was never in memory -- a stale
    # manifest entry whose file is already gone. The hook case restores the
    # file; the stale case has nothing to restore and is left to the
    # boot-time garbage collection.
    if isinstance(drop_result, dict) and not drop_result.get("ok", False):
        buffer = bm.get_buffer(buffer_name)
        if buffer is None:
            _logger.error(
                f"[_handle_watchdog_deleted] '{buffer_name}' has a manifest entry but no buffer "
                f"in memory -- nothing to restore, the boot-time garbage collection cleans the entry"
            )
            return
        _logger.error(
            f"[_handle_watchdog_deleted] pre-drop hook rejected '{buffer_name}': "
            f"{drop_result.get('error', 'unknown')} -- restoring file on disk"
        )
        _atomic_write_buffer_file(bm, buffer_path, buffer.get_text())


def _drop_temporary_manifest_entry(bm: BufferManager, src_path: str) -> None:
    """Remove a temporary manifest entry for a moved source -- the artifact is gone.

    The moved event is the completion signal for an atomic write: the temporary
    entry marked the in-flight artifact and has served its purpose.
    """
    # Extract the source buffer name and drop its temporary entry.
    src_name = _buffer_name_from_event_path(src_path, _get_persistence_dir(bm))
    meta = bm._buffer_manifest.get(src_name)
    if meta is not None and meta.get("kind") == "temporary":
        bm._buffer_manifest.pop(src_name, None)


def _ignore_watchdog_event(bm: BufferManager, event: FileSystemEvent) -> bool:
    """Return True when the event targets a file the manifest marks temporary.

    The manifest is the single source of truth for what is temporary -- the
    file's name proves nothing. Moved events are never ignored: their source
    is the tmp name, but the moved event is the atomic write's completion
    signal that drops the temporary entry and delivers the content to the
    real buffer, so it is judged by its destination -- which carries no
    temporary entry and never matches.
    """
    # Moved events carry the destination -- ignoring them by their tmp source would swallow the completion signal.
    if isinstance(event, FileMovedEvent):
        return False

    # Look the source file up in the manifest -- the temporary marker decides.
    buffer_name = _buffer_name_from_event_path(event.src_path, _get_persistence_dir(bm))
    manifest = _try_read_manifest(bm, buffer_name)
    return manifest is not None and manifest.get("kind") == "temporary"


async def _process_creation_batch(bm: BufferManager, events: list[FileSystemEvent]) -> None:
    """Process one batch of creation-class events in dependency order.

    The engine hands over the creation events that accumulated behind its
    debounce window -- typically a directory copy. The candidates order by
    their declared dependencies with disk timestamps breaking ties, and the
    second pass re-attempts rejections that reported their requirement sets.
    """
    # Collect the creation candidates in arrival order -- created paths and moved destinations, deduped by buffer name.
    candidates: dict[str, Path] = {}
    for event in events:
        # A moved event completes an atomic write: its source was only ever a tmp file
        # -- the temporary manifest entry made the tmp's own events ignorable while it
        # was written -- so the entry is dropped now that the write is done, and the
        # event's relevant file is the destination, where the finished content sits.
        if isinstance(event, FileMovedEvent):
            _drop_temporary_manifest_entry(bm, event.src_path)
            path = Path(event.dest_path)
        else:
            path = Path(event.src_path)

        # Dedup by buffer name -- the first event for a name wins.
        buffer_name = _buffer_name_from_event_path(str(path), _get_persistence_dir(bm))
        candidates.setdefault(buffer_name, path)

    # Build the ordering nodes and edges -- disk timestamps order ties, and existing
    # manifest entries declare the only known edges.
    nodes: dict[str, dict[str, Any]] = {}
    edges: dict[str, set[str]] = {}
    for buffer_name, path in candidates.items():
        # Skip vanished files -- nothing to order and nothing to create.
        try:
            metadata = _buffer_timestamps_from_disk(path)
        except FileNotFoundError:
            continue

        # Declare the node with its disk timestamps -- the sync re-reads them when it attempts the create.
        nodes[buffer_name] = {**metadata, "path": path}

        # Declare the edges from an existing manifest entry -- a fresh copy carries no
        # entries, so its first pass orders by disk timestamps alone.
        manifest = _try_read_manifest(bm, buffer_name)
        declared = manifest.get("depends_on") if manifest is not None else None
        edges[buffer_name] = set(declared) if isinstance(declared, list) else set()

    # A dependency already satisfied in memory imposes no ordering. A fellow candidate
    # orders the batch, and a genuinely missing dependency keeps its edge -- the node
    # drains and the missing dependency stays visible.
    for buffer_name, edge_set in edges.items():
        satisfied = {dep for dep in edge_set if bm.get_buffer(dep) is not None}
        edge_set -= satisfied

    # Attempt the candidates through the sync path -- the two-pass driver re-attempts reported rejections once.
    await _two_pass_processing(
        nodes,
        edges,
        partial(_attempt_file_sync, bm),
        "_process_creation_batch",
        "the remainder keep their files on disk for a future retry",
    )


async def _attempt_file_sync(bm: BufferManager, name: str, meta: dict[str, Any]) -> tuple[bool, dict[str, Any] | None]:
    """Attempt one batch candidate through the sync path -- returns (resolved, failure).

    The name is derived inside the sync from the file path -- the parameter
    exists for the driver's uniform attempt shape. A skip -- already in memory,
    manifest exists, vanished, or non-text -- resolves with no failure: it is
    not a rejection, so the second pass never re-attempts it.
    """
    # Sync the file through the guards -- the sync path owns the skip semantics and their logging.
    result = await _sync_file_to_buffer(bm, meta["path"])

    # Map the sync outcome -- only a rejected create carries a failure for the second pass.
    if result is None or result.get("ok", False):
        return True, None
    return False, result


async def _process_other(bm: BufferManager, event: FileSystemEvent) -> None:
    """Process one other-class event -- a modified or deleted file event."""
    # Route by event class -- the engine guarantees modified and deleted here.
    if isinstance(event, FileDeletedEvent):
        await _handle_watchdog_deleted(bm, event)
        return

    # A modified event syncs the file into memory -- including the re-create
    # fallback for a buffer that a failed creation left unfixed.
    await _handle_watchdog_modified(bm, event)


# --------------------------------------------------------------------------------------------------
# Buffer hooks
# --------------------------------------------------------------------------------------------------


def _initialize_buffer_hooks(
    bm: BufferManager,
    buffer: Buffer,
    hook_point: HookPoint,
) -> None:
    """Initialize the buffer's _hooks from the registry for the given hook point.

    Queries the HookPointRegistry for all pattern-matching hooks and copies each into
    buffer._hooks under the same name. Mirroring is additive — existing hooks on the
    buffer are not overwritten; the registry is not modified.

    This runs after the buffer is in bm._buffers so that the buffer is eligible for
    update/drop hooks. After mirroring, all hook points on this buffer fire uniformly
    through buffer._fire_hooks — no more registry lookups for this buffer.
    """
    if hook_point not in bm._buffer_hooks:
        return
    registry = bm._buffer_hooks[hook_point]

    # Find all pattern-matching hooks for this buffer name.
    matching = registry._sort_hooks_for(buffer.name)
    if hook_point not in buffer._hooks:
        buffer._hooks[hook_point] = {}

    # Copy each matching hook into the buffer — additive, does not overwrite existing.
    for hook in matching:
        if hook.name not in buffer._hooks[hook_point]:
            buffer._hooks[hook_point][hook.name] = hook.callable


def _materialize_dependencies(bm: BufferManager, name: str, args: dict[str, Any]) -> None:
    """Replace the buffer's persisted depends_on with the dependencies declared during this operation."""
    # Read the buffer's manifest entry -- absent when the buffer was never persisted or was dropped mid-operation.
    entry = bm._buffer_manifest.get(name)
    if entry is None:
        return

    # Collect the dependencies the hook chain declared -- hooks append while the
    # chain executes, and the accumulated list is authoritative for the operation.
    declared = args.get("dependencies") or []

    # Skip when the declaration is unchanged -- an O(n) manifest rewrite per operation is O(n^2) overall.
    if declared == (entry.get("depends_on") or []):
        return

    # Replace the persisted declaration -- merging would make dependencies only grow, and an empty list clears it.
    if declared:
        entry["depends_on"] = list(declared)
    else:
        entry.pop("depends_on", None)

    # Flush the manifest -- deferred during a bulk restore, which flushes once after its last buffer.
    if not bm._defer_manifest_write:
        _write_manifest(bm)


def _rejection_result(args: dict[str, Any], rejection: Any) -> dict[str, Any]:
    """Build the failure result for a rejected operation, surfacing the reported required dependencies."""
    failure: dict[str, Any] = {"ok": False, "error": str(rejection)}
    if args.get("required_dependencies"):
        failure["required_dependencies"] = list(args["required_dependencies"])
    return failure


async def _create_buffer_implementation(
    bm: BufferManager,
    name: str,
    text: str | None = None,
    overwrite: bool = False,
    metadata: dict[str, Any] | None = None,
    dependencies: list[str] | None = None,
) -> dict[str, Any]:
    """Create a buffer with the given name, text, and timestamps.

    metadata must contain created_at and modified_at. Always called with metadata
    from the tool wrapper or from the restore hook.
    """
    existed = name in bm._buffers

    # Reject new creation if the name is already taken and overwrite is not requested.
    if existed and not overwrite:
        return {
            "ok": False,
            "error": f"Buffer '{name}' already exists. Use overwrite=True to replace it.",
        }

    # Compute timestamps from metadata when provided, otherwise use now for both.
    created_at = metadata.get("created_at", time.time()) if metadata else time.time()
    modified_at = metadata.get("modified_at", created_at) if metadata else created_at

    # Gate the creation or overwrite through pre-creation hooks; a rejection blocks the operation.
    create_args = {
        "_op": "create_buffer",
        "name": name,
        "text": text,
        "overwrite": overwrite,
        "metadata": metadata,
    }

    # Seed the declared dependencies -- the hooks accumulate into the same list, and
    # materialization replaces the entry's depends_on with it.
    if dependencies:
        create_args["dependencies"] = list(dependencies)

    # Compute the proposed new lines from the provided text.
    new_lines = [
        BufferEntry(data=line, modified_at=modified_at, object_at=modified_at)
        for line in (text or "").split("\n")
    ]

    # For existing buffers: behave as an update — gate through pre-update hooks, modify in place.
    if existed:
        buf = bm._buffers[name]

        # Build the proposed new state as an alias of the buffer with new content.
        # The pre-update hook sees what the buffer will become and can accept or reject.
        buffer_alias = buf.alias()
        buffer_alias.lines = new_lines

        # Gate the overwrite through pre-update hooks; a rejection blocks the replacement.
        update_args = {"_op": "create_buffer", "name": name, "text": text, "overwrite": overwrite}

        # Seed the declared dependencies -- the hooks accumulate into the same list, and
        # materialization replaces the entry's depends_on with it.
        if dependencies:
            update_args["dependencies"] = list(dependencies)

        pre_result = await buf._fire_hooks(bm, buffer_alias, HookPoint.BEFORE_UPDATE_BUFFER, update_args)
        if pre_result is not True and pre_result is not None:
            return _rejection_result(update_args, pre_result)

        # Overwrite the buffer's content in place — keep created_at, update modified_at and lines.
        buf.modified_at = modified_at
        buf.lines, buffer_alias.lines = buffer_alias.lines, buf.lines
        create_result = {"ok": True, "lines": len(buf.lines)}

        # Fire post-update hooks now that the overwrite is committed.
        await buffer_alias._fire_hooks(bm, buf, HookPoint.AFTER_UPDATE_BUFFER, update_args)

        # Materialize the dependencies the update hooks declared.
        _materialize_dependencies(bm, name, update_args)

    # For new buffers: behave as a creation — gate through pre-create hooks, then create the buffer.
    else:
        # Build a working buffer for pre-create hooks to inspect. The metadata's
        # modified_at must flow through -- dropping it breaks timestamp restoration.
        buf = Buffer(name=name, lines=new_lines, created_at=created_at, modified_at=modified_at)

        # Mirror all pattern-based hook points into the buffer before creation hooks fire.
        _initialize_buffer_hooks(bm, buf, HookPoint.BEFORE_CREATE_BUFFER)
        _initialize_buffer_hooks(bm, buf, HookPoint.AFTER_CREATE_BUFFER)
        _initialize_buffer_hooks(bm, buf, HookPoint.BEFORE_UPDATE_BUFFER)
        _initialize_buffer_hooks(bm, buf, HookPoint.AFTER_UPDATE_BUFFER)
        _initialize_buffer_hooks(bm, buf, HookPoint.BEFORE_DROP_BUFFER)
        _initialize_buffer_hooks(bm, buf, HookPoint.AFTER_DROP_BUFFER)
        _initialize_buffer_hooks(bm, buf, HookPoint.BEFORE_READ_BUFFER)
        _initialize_buffer_hooks(bm, buf, HookPoint.AFTER_READ_BUFFER)

        # Fire pre-create hooks — a rejection blocks the creation.
        pre_result = await buf._fire_hooks(bm, None, HookPoint.BEFORE_CREATE_BUFFER, create_args)
        if pre_result is not True and pre_result is not None:
            return _rejection_result(create_args, pre_result)

        # Add the buffer to the manager's dict.
        # Add the buffer to the manager's dict.
        bm._buffers[name] = buf

        # Create and register the persist hook on the buffer.
        persist_hook = _make_persist_buffer_hook(bm)
        buf.register_hook(HookPoint.AFTER_UPDATE_BUFFER, "persist_buffer", persist_hook)

        # Fire persist immediately for the fresh buffer.
        persist_hook(bm, buf, buf, create_args)

        # Commit and report success with the line count.
        create_result = {"ok": True, "lines": len(buf.lines)}

        # Fire post-creation hooks — a rejection is logged but does not block the committed buffer.
        post_result = await buf._fire_hooks(bm, None, HookPoint.AFTER_CREATE_BUFFER, create_args)
        if post_result is not True and post_result is not None:
            post_result = str(post_result)

        # Materialize the dependencies the creation hooks declared.
        _materialize_dependencies(bm, name, create_args)

    # Signal whether this was a fresh creation or an overwrite, and how many lines were written.
    return {"ok": True, "created": not existed, "overwritten": existed, "lines": create_result.get("lines", 0)}


def _lines_to_skip(segment: list[str], start_offset: int, max_chars: int) -> tuple[list[tuple[int, int]], int]:
    """Find the minimum set of longest lines whose removal makes the segment fit under max_chars.

    Sorts lines longest-first, then greedily removes them until the remaining total fits.
    Returns a list of (1-based line index, char_count) to skip, and the char count of
    what remains.
    """
    # Index each line with its absolute position and sort longest-first.
    lines_with_idx = [(start_offset + i, l) for i, l in enumerate(segment)]
    by_len = sorted(lines_with_idx, key=lambda x: len(x[1]), reverse=True)
    seg_total = sum(len(l) for l in segment) + len(segment)

    # Greedily skip longest lines until the segment fits under the threshold.
    skip = []
    skip_total_chars = 0
    for idx, line in by_len:
        if seg_total - skip_total_chars <= max_chars:
            break
        skip.append((idx, len(line)))
        skip_total_chars += len(line) + 1

    return (skip, seg_total - skip_total_chars)


def _make_buckets(segment: list[str], num_buckets: int, start_offset: int) -> list[tuple[int, int, int]]:
    """Divide a segment into num_buckets equal-size buckets.

    Each bucket is described by its start line index, end line index, and total char
    count. All indices are absolute (1-based relative to the full buffer).
    """
    n = len(segment)
    if n == 0:
        return []
    bucket_size = n // num_buckets

    # Partition the segment into equal-sized buckets, the last bucket absorbing any remainder.
    buckets = []
    for b in range(num_buckets):
        start = b * bucket_size
        end = n if b == num_buckets - 1 else start + bucket_size
        lines = segment[start:end]
        chars = sum(len(l) + 1 for l in lines)
        buckets.append((start_offset + start, start_offset + end - 1, chars))
    return buckets


def _over_size_hint(content: str, start: int, end: int, line_count: int) -> dict[str, Any]:
    """Build the reduced-view hint for an over-size read result.

    Splits the formatted content into lines and reports either the heaviest
    lines to skip (when few suffice) or the bucket distribution, prompting the
    caller to narrow the read range.
    """
    # Split the formatted content into lines for heavy-line detection; this segment reflects the
    # pre-formatted text (with line numbers and timestamps as applicable) and its total char
    # count is the authoritative measure used by the skip and bucket heuristics.
    segment = content.split("\n")
    if content.endswith("\n"):
        segment = segment[:-1]

    # The char count of the content is the authoritative measure for both hints.
    total_chars = len(content)

    # Check whether excluding the heaviest lines would bring the segment under the threshold.
    to_skip, _ = _lines_to_skip(segment, start, BufferManager._MAX_CHUNK_CHARS)
    if to_skip and len(to_skip) <= 10:
        skip_msg = ", ".join(f"line {idx}({cl} chars)" for idx, cl in to_skip)
        return {
            "ok": False,
            "error": (
                f"Range [{start}:{end}) is {total_chars} chars ({line_count} lines). "
                f"Heaviest lines ({len(to_skip)} totaling {sum(c for _, c in to_skip)} chars): {skip_msg}. "
                f"Consider re-reading with a narrower range to avoid them."
            ),
        }

    # Report bucket distribution and prompt the caller to narrow the range.
    buckets = _make_buckets(segment, 10, start)
    bucket_msgs = ", ".join(f"{sa}-{en}:{c}" for sa, en, c in buckets)
    return {
        "ok": False,
        "error": (
            f"Range [{start}:{end}) is {total_chars} chars ({line_count} lines) and exceeds the {BufferManager._MAX_CHUNK_CHARS}-char threshold. "
            f"Reduce the read range to stay under the limit. "
            f"Bucket distribution (start-end:chars): {bucket_msgs}."
        ),
    }


# --------------------------------------------------------------------------------------------------
# Main class
# --------------------------------------------------------------------------------------------------


class BufferManager(AgenticObject):
    """I am a buffer manager. I hold multiple named buffers, each a list of lines in memory.
    - I can `create`, insert/append (`write`), search (`grep`), `read` ranges from, and edit (`edit` and `patch`) any named buffer.
    - **Buffers are automatically persisted to disk** and survive a restart.
    - Read the "system:status:buffers" buffer to see what exists. Drop unused buffers when it becomes messy!
      Read it to get a JSON array of {name, lines} for each buffer.
    - Line indices are 0-based, just like Python array indexing.
      Example: buf[0] is the first line, buf[-1] is the last line, buf[0:5] is the first 5 lines.
    - Ranges use [start, end) semantics: start is included, end is excluded. Omit end to read to the end of the buffer.
    - Use (?i) at the start of a grep pattern for case-insensitive matching.
    - All timestamps are rounded to 6 decimals.
    - **Be efficient!** Read only as much as you need instead of the entire buffer!
    - **Be careful!** Read before you write! Don't delete managed buffers.
    """

    _MAX_CHUNK_CHARS = 8000
    _NUM_CLUSTERS = 5

    # Set while the restore hook bulk-restores buffers: the in-memory manifest is
    # current throughout, and the manifest file is flushed once after the last
    # buffer instead of once per buffer -- an O(n) write per creation is O(n^2) overall.
    _defer_manifest_write = False

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        # Named buffers — the primary store for all managed buffers.
        self._buffers: dict[str, Buffer] = {}

        # In-memory manifest of all persisted buffers — keyed by buffer name.
        # Seed from disk so that buffer creations during init do not overwrite the
        # manifest with an incomplete state -- the persist hook merges, not replaces.
        manifest_path = _get_persistence_manifest(self)
        if manifest_path.exists():
            try:
                self._buffer_manifest = json.loads(manifest_path.read_text())
            except Exception:
                self._buffer_manifest = {}
        else:
            self._buffer_manifest = {}

        # Pattern-based hook registries keyed by hook point.
        # Each registry holds creation hooks to be mirrored to a buffer on first creation.
        self._buffer_hooks: dict[HookPoint, HookPointRegistry] = {
            HookPoint.BEFORE_CREATE_BUFFER: HookPointRegistry(),
            HookPoint.AFTER_CREATE_BUFFER: HookPointRegistry(),
            HookPoint.BEFORE_UPDATE_BUFFER: HookPointRegistry(),
            HookPoint.AFTER_UPDATE_BUFFER: HookPointRegistry(),
            HookPoint.BEFORE_DROP_BUFFER: HookPointRegistry(),
            HookPoint.AFTER_DROP_BUFFER: HookPointRegistry(),
            HookPoint.BEFORE_READ_BUFFER: HookPointRegistry(),
            HookPoint.AFTER_READ_BUFFER: HookPointRegistry(),
        }

        # Bootstrap the system status buffer — this must exist before any agent runs.
        self._create_buffer(_STATUS_BUFFER, text="[]")

        # Register the buffers-buffer maintenance hooks as pattern hooks so every buffer
        # created from this point forward automatically participates in keeping the
        # registry current. apply_to_existing=True handles the status buffer right now.
        self.register_buffer_pattern_hook(
            HookPoint.AFTER_CREATE_BUFFER,
            "maintain_buffers_buffer",
            ".*",
            lambda buffer_manager, buffer, args: _refresh_buffers_buffer_on_mutation(
                buffer_manager, None, buffer, args
            ),
            apply_to_existing=True,
        )
        self.register_buffer_pattern_hook(
            HookPoint.AFTER_UPDATE_BUFFER,
            "maintain_buffers_buffer",
            ".*",
            _refresh_buffers_buffer_on_mutation,
            apply_to_existing=True,
        )
        self.register_buffer_pattern_hook(
            HookPoint.AFTER_DROP_BUFFER,
            "maintain_buffers_buffer",
            ".*",
            lambda buffer_manager, buffer, args: _refresh_buffers_buffer_on_mutation(
                buffer_manager, buffer, None, args
            ),
            apply_to_existing=True,
        )

        # Register the restore hook so persisted buffers survive instance restarts.
        self._register_restore_hook("create_buffers", _restore_create_buffers)

        # Own a Watchdog that watches the persistence directory for disk-originated
        # buffer events so the BufferManager can sync disk changes back into memory.
        # Named with the BufferManager's identity so logs are traceable.
        self._watchdog = Watchdog(name=f"BufferManager/{hex(id(self))}")

        # Own the event engine -- it batches creation events behind their debounce
        # window and trails the modified and deleted events after the batch, so a
        # directory copy restores in dependency order instead of event-arrival order.
        self._event_engine = BufferEventEngine(
            process_creation_batch=partial(_process_creation_batch, self),
            process_other=partial(_process_other, self),
            ignore=partial(_ignore_watchdog_event, self),
        )

    def list_buffers(self) -> dict[str, Buffer]:
        return self._buffers

    def get_buffer(self, name: str) -> Buffer | None:
        """Protected buffer lookup — returns the Buffer object or None if not found.

        Not agent-facing. Used by subclasses and internal code that needs direct
        buffer access without the dict-wrapping overhead of a tool response.
        """
        return self._buffers.get(name)

    def _create_buffer(self, name: str, text: str | None = None, metadata: dict[str, Any] | None = None) -> dict[str, Any]:
        """Protected buffer creation for initialization only.
        Always overwrites. Does not fire hooks.
        Used by __init__ and constructors — not for agent-facing operations.
        """
        if metadata is None:
            metadata = {}

        # Validate the buffer name contains no ASCII whitespace; unsanitized names corrupt storage and lookups.
        sanitized = _sanitize_buffer_name(name)
        if sanitized != name:
            return {
                "ok": False,
                "error": (
                    f"Buffer name '{name}' contains illegal whitespace characters. "
                    f"Buffer names must be continuous — no spaces, tabs, or newlines. "
                    f"Example of a valid name: '{sanitized}'"
                ),
            }

        created_at = metadata.get("created_at", time.time())
        modified_at = metadata.get("modified_at", created_at)
        buf = Buffer(name=name, lines=[], created_at=created_at, modified_at=modified_at)
        self._buffers[name] = buf
        lines = 0

        if text:
            buf.lines = [
                BufferEntry(
                    data=line,
                    modified_at=created_at,
                    object_at=created_at
                )
                for line in text.split("\n")
            ]
            lines = len(buf.lines)

        # Register the persist hook so every subsequent modification is written to disk.
        persist_buffer_hook = _make_persist_buffer_hook(self)
        buf.register_hook(HookPoint.AFTER_UPDATE_BUFFER, "persist_buffer", persist_buffer_hook)

        # Persist the freshly created buffer immediately.
        persist_buffer_hook(self, buf, buf, {"_op": "create_buffer", "name": name, "text": text})

        return {"ok": True, "lines": lines}

    @tool
    async def create_buffer(self, name: str, text: str | None = None, overwrite: bool = False) -> dict[str, Any]:
        """Create a new buffer with the given name.
        Optionally provide initial text.
        Use overwrite=True to replace an existing buffer.
        """
        ts = time.time()
        metadata = {"created_at": ts, "modified_at": ts}
        return await _create_buffer_implementation(self, name, text, overwrite, metadata)

    @tool
    async def copy_buffer(self, source_name: str, target_name: str, overwrite: bool = False) -> dict[str, Any]:
        """Copy a buffer to a new name.
        Copies all lines by value. Timestamps of individual lines are preserved.
        Set overwrite=True to replace an existing target buffer.
        """
        if source_name not in self._buffers:
            return {"ok": False, "error": f"No buffer named '{source_name}'."}
        if target_name in self._buffers and not overwrite:
            return {"ok": False, "error": f"Buffer '{target_name}' already exists. Use overwrite=True to replace it."}
        src = self._buffers[source_name]
        src_text = src.get_text()
        result = await self.create_buffer(target_name, text=src_text, overwrite=overwrite)
        if not result.get("ok"):
            return result
        return {"ok": True, "target": target_name, "source": source_name, "lines": result.get("lines", 0)}

    @tool
    async def write_buffer(self, name: str, text: str, pos: int | str = 'end') -> dict[str, Any]:
        """Write into an existing text buffer.
        Default: APPEND -- the first line of text continues the buffer's last
        line, and further lines become new entries. A trailing newline in the
        text starts a new empty line, while the final line without one merges
        into the line at the insertion point. An empty write therefore changes
        no content: it bumps the modification time and fires the write hooks.
        Set pos to an integer (0-based line index) to insert at that position.
        Negative indices are relative to the end (Python array style).
        The returned 'hint' names what the write actually did -- appended,
        inserted, or merged into an existing line -- so an intended full
        replacement that did not happen is visible in the result.
        """
        # Guard: reject unknown buffer names to keep write operations consistent.
        if name not in self._buffers:
            return {"ok": False, "error": f"No buffer named '{name}'. Use create_buffer first."}
        buf = self._buffers[name]

        # Resolve the line number range and validate it before any content is read.
        total = len(buf.lines)
        resolved = _resolve_line_number(total, pos)
        if isinstance(resolved, dict):
            return resolved
        pos = resolved

        # Capture the pre-write state the hint's wording depends on: whether the
        # buffer held visible content and whether the write lands past the end.
        was_empty = total == 0 or (total == 1 and buf.lines[0].data == "")
        appended = pos >= total

        # Produce the alias with the written content; propagate error dicts directly.
        write_result = buf.inserted_buffer(text, pos)
        if not write_result.get("ok"):
            return write_result
        alias = write_result["buffer"]
        count = write_result["count"]

        # Gate the write through pre-update hooks — rejection blocks the insertion.
        write_args = {"_op": "write_buffer", "name": name, "text": text, "pos": pos, "start": pos, "end": pos}
        hook_result = await buf._fire_hooks(
            self,
            alias,
            HookPoint.BEFORE_UPDATE_BUFFER,
            write_args,
        )
        if hook_result is not True and hook_result is not None:
            return {"ok": False, "error": str(hook_result)}

        # Swap the buffer contents in place — preserving the object reference for any callers holding it.
        buf.lines, alias.lines = alias.lines, buf.lines
        buf.modified_at, alias.modified_at = alias.modified_at, buf.modified_at

        # Fire post-update hooks: `alias` is the buffer that was updated,
        # `buf` now holds the new state and is passed as `new_buffer`.
        await alias._fire_hooks(
            self,
            buf,
            HookPoint.AFTER_UPDATE_BUFFER,
            write_args,
        )

        # Build the hint that names what the write actually did -- append/insert
        # is easy to misread as a full replacement, and the merge into an
        # existing line is silent. The hint is purely factual: it lets the
        # agent notice a mismatch against his own intention and correct it.
        plural = "s" if count - 1 != 1 else ""
        if not text:
            hint = "No content changed; the write only touched the buffer."
        elif was_empty:
            hint = "Filled the empty buffer with the written text."
        elif appended:
            if text.split("\n")[0]:
                if count > 1:
                    hint = f"Appended at the end; the first written line merged into the previous last line, {count - 1} new line{plural} added."
                else:
                    hint = "Appended at the end; the written text merged into the previous last line; no new lines added."
            else:
                hint = f"Appended {count - 1} new line{plural} at the end."
        else:
            if text.split("\n")[-1]:
                if count > 1:
                    hint = f"Inserted at position {pos}; the last written line merged into the existing line at position {pos}, {count - 1} new line{plural} added."
                else:
                    hint = f"Inserted at position {pos}; the written text merged into the existing line at position {pos}; no new lines added."
            else:
                hint = f"Inserted {count - 1} new line{plural} at position {pos}."

        return {"ok": True, "lines_written": count, "total_lines": len(buf.lines), "hint": hint}

    @tool
    async def drop_buffer(self, name: str) -> dict[str, Any]:
        """Drop (delete) a buffer by name.
        The buffer and its content are discarded.
        """
        # Guard: reject unknown buffer names to keep drop operations consistent.
        if name not in self._buffers:
            return {"ok": False, "error": f"No buffer named '{name}'."}
        buf = self._buffers[name]

        # Guard: the system listing buffer may not be dropped.
        if name == _STATUS_BUFFER:
            return {"ok": False, "error": f"Cannot drop the '{_STATUS_BUFFER}' buffer."}

        # Capture content before deletion — needed by BEFORE_DROP_BUFFER and AFTER_DROP_BUFFER.
        old_text = buf.get_text()

        # Fire pre-drop hooks — a rejection blocks the drop.
        drop_args = {"_op": "drop_buffer", "name": name, "start": 0, "end": len(buf.lines), "old_text": old_text}
        drop_guard = await buf._fire_hooks(
            self,
            None,
            HookPoint.BEFORE_DROP_BUFFER,
            drop_args,
        )
        if drop_guard is not True and drop_guard is not None:
            return {"ok": False, "error": str(drop_guard)}

        # Delete the buffer from the manager — it is now invisible to all code.
        del self._buffers[name]

        # Fire AFTER_DROP_BUFFER post-drop hooks — buffer is gone from the manager.
        # The buffer object itself is still alive for the duration of this call.
        await buf._fire_hooks(self, None, HookPoint.AFTER_DROP_BUFFER, drop_args)

        # Remove the persisted files for this buffer now that the drop has succeeded.
        _drop_persisted_buffer(self, name)

        return {"ok": True, "dropped": name}

    def register_buffer_pattern_hook(
        self,
        hook_point: HookPoint,
        hook_name: str,
        pattern: str,
        hook: (
            BeforeCreateBuffer
            | BeforeUpdateBuffer
            | BeforeDropBuffer
            | AfterCreateBuffer
            | AfterUpdateBuffer
            | AfterBufferDropped
        ),
        overwrite_existing: bool = False,
        apply_to_existing: bool = False,
    ) -> dict[str, Any]:
        """Register a hook by pattern on the BufferManager's HookPointRegistry.

        The pattern is always treated as a regex and matched with re.fullmatch against
        each buffer name. When a buffer matching the pattern is created, the hook is
        copied into that buffer's _hooks via _initialize_buffer_hooks. The pattern
        registry is never consulted at hook-fire time — only at buffer creation.

        If apply_to_existing is True, the hook is also immediately registered on all
        buffers that already exist and match the pattern. If overwrite_existing is
        also True, existing hooks with the same name are replaced rather than rejected.

        Rejects if hook_name already exists under this hook point in the registry.
        """
        # Reject if the hook point is not a known hook point with a registry.
        if hook_point not in self._buffer_hooks:
            return {
                "ok": False,
                "error": f"no registry for '{hook_point.value}' — hook point not recognised.",
            }
        registry = self._buffer_hooks[hook_point]

        # Check for duplicate hook names under this hook point in the registry.
        if hook_name in registry.hooks_by_name:
            if overwrite_existing:
                # Overwrite is requested — remove the existing entry and reregister.
                del registry.hooks_by_name[hook_name]
            else:
                return {
                    "ok": False,
                    "error": f"hook '{hook_name}' already registered under '{hook_point.value}'. Unregister first, or use overwrite_existing.",
                }

        # Compile and validate the pattern now — fail fast rather than silently never matching.
        try:
            compiled = re.compile(pattern)
        except re.error as e:
            return {"ok": False, "error": f"Invalid buffer regex '{pattern}': {e}."}

        # Store the pattern hook in the registry for future buffer creation events.
        registry.hooks_by_name[hook_name] = PatternHook(
            name=hook_name,
            buffer_pattern=pattern,
            compiled_pattern=compiled,
            callable=hook,
        )

        # Build the success return dict, extending it only when apply_to_existing populates extra data.
        result = {
            "ok": True,
            "hook_point": hook_point.value,
            "buffer_pattern": pattern,
            "hook": hook_name,
        }

        # If apply_to_existing is True, register the hook directly on all buffers that already exist and match the pattern.
        # Track how many matched and how many were actually registered.
        if apply_to_existing:
            matched_buffers = 0
            registered_on_buffers = 0
            for buf in self._buffers.values():
                if re.fullmatch(compiled, buf.name) is not None:
                    matched_buffers += 1
                    reg_result = buf.register_hook(hook_point, hook_name, hook, overwrite_existing=overwrite_existing)
                    if reg_result["ok"]:
                        registered_on_buffers += 1
            result["matched_buffers"] = matched_buffers
            result["registered_on_buffers"] = registered_on_buffers

        return result

    def unregister_buffer_pattern_hook(
        self,
        hook_point: HookPoint,
        hook_name: str,
        pattern: str,
        remove_from_existing: bool = False,
    ) -> dict[str, Any]:
        """Remove a named hook from the BufferManager's HookPointRegistry.

        If remove_from_existing is True, the hook is also removed from all buffers
        that currently exist and match the pattern. Buffets that do not have the
        hook are silently skipped.

        Rejects if the hook point is not recognised or the hook name is not found.
        """
        # Reject if the hook point is not a known hook point with a registry.
        if hook_point not in self._buffer_hooks:
            return {
                "ok": False,
                "error": f"no registry for '{hook_point.value}' — hook point not recognised.",
            }
        registry = self._buffer_hooks[hook_point]

        # Initialise the base result dict — extra keys added only when remove_from_existing applies.
        result = {
            "ok": True,
            "hook_point": hook_point.value,
            "pattern": pattern,
            "removed": hook_name,
        }

        # If remove_from_existing is True, unregister from all buffers that match the pattern.
        if remove_from_existing:
            # Initialise counters to track how many buffers matched and how many actually had the hook removed.
            matched_buffers = 0
            removed_from_buffers = 0

            # Compile the pattern once for fast per-buffer matching.
            compiled = re.compile(pattern)
            
            # Iterate all buffers, unregistering from each one that matches the pattern.
            for buf in self._buffers.values():
                # Skip buffers whose name does not match the pattern.
                if re.fullmatch(compiled, buf.name) is not None:
                    matched_buffers += 1
                    unreg_result = buf.unregister_hook(hook_point, hook_name)
                    # Only count successful removals — a buffer may not have the hook registered.
                    if unreg_result["ok"]:
                        removed_from_buffers += 1

            # Add the counters and flags to the result.
            result["from_buffers"] = removed_from_buffers > 0
            result["from_registry"] = False
            result["matched_buffers"] = matched_buffers
            result["removed_from_buffers"] = removed_from_buffers

        # Reject if the hook name is not registered under this hook point.
        if hook_name not in registry.hooks_by_name:
            if remove_from_existing and removed_from_buffers > 0:
                return result
            return {
                "ok": False,
                "error": f"no hook '{hook_name}' registered under '{hook_point.value}'.",
            }

        # Remove the hook from the registry.
        del registry.hooks_by_name[hook_name]

        # Complete the result dict — for full registry removal, from_buffers reflects the buffer-level outcome.
        # Only add the extra keys when remove_from_existing was set.
        if remove_from_existing:
            result["from_buffers"] = removed_from_buffers > 0
            result["from_registry"] = True

        return result

    @sandbox
    def _grep_buffer(self, name: str, pattern: str, start: int = 0, end: int | str = "end") -> dict[str, Any]:
        """Search a buffer for a regex pattern.
        Searches the full buffer by default, or a [start:end) range if provided.
        Returns a dict with ok/error or ok/matches.
        Use (?i) at the start for case-insensitive matching.
        """
        # Look up the named buffer and delegate grep to Buffer.grep, returning an error if the buffer is missing.
        if name not in self._buffers:
            return {"ok": False, "error": f"No buffer named '{name}'."}
        buf = self._buffers[name]
        result = buf.grep(pattern=pattern, start=start, end=end)
        if not result.ok:
            return {"ok": False, "error": result.error}
        return {
            "ok": True,
            "matches": result.matches,
            "start": result.start,
            "end": result.end,
            "count": result.count,
        }

    @tool
    async def grep_buffer(self, name: str, pattern: str, start: int = 0, end: int | str = "end") -> dict[str, Any]:
        """Search a buffer for a regex pattern.
        Searches the full buffer by default, or a [start:end) range if provided.
        Returns a dict with ok/error or ok/matches.
        Use (?i) at the start for case-insensitive matching.
        """
        # Guard: reject unknown buffer names to keep grep operations consistent.
        if name not in self._buffers:
            return {"ok": False, "error": f"No buffer named '{name}'."}
        buf = self._buffers[name]

        # Fire BEFORE_READ_BUFFER hooks — a rejection blocks the grep.
        read_args: dict[str, Any] = {"_op": "grep_buffer", "name": name, "pattern": pattern, "start": start, "end": end}
        pre_result = await buf._fire_hooks(self, None, HookPoint.BEFORE_READ_BUFFER, read_args)
        if pre_result is not True and pre_result is not None:
            return {"ok": False, "error": str(pre_result)}

        # Fire AFTER_READ_BUFFER hooks with an isolated buffer copy.
        # The hook can mutate the copy via set_text, and the subsequent grep reads the modified content.
        buf_copy = buf.clone()
        await buf_copy._fire_hooks(self, None, HookPoint.AFTER_READ_BUFFER, read_args)

        # Perform the grep on the buffer copy — uses content the AFTER hook may have modified.
        grep_result = buf_copy.grep(pattern=pattern, start=start, end=end)
        if not grep_result.ok:
            return {"ok": False, "error": grep_result.error}

        # Match path: for the agent context, cluster the match indices to keep
        # the response bounded; a Python caller receives every match unclustered.
        if Runner.returns_to_context():
            clusters = _cluster_lines_to_ranges(grep_result.matches, self._NUM_CLUSTERS)
            return {"ok": True, "matches": clusters, "count": grep_result.count}
        return {"ok": True, "matches": grep_result.matches, "count": grep_result.count}

    @sandbox
    def _read_buffer(self, name: str, start: int = 0, end: int | str = "end", show_timestamps: bool = False, show_line_numbers: bool = False) -> dict[str, Any]:
        """Read a range of lines from a buffer.
        Omit start to read from the beginning; omit end to read to the last line.
        Set show_timestamps=True to prefix each line with its unix timestamp.
        Set show_line_numbers=True (default) to prefix each line with its 0-based line index.
        Returns a dict with ok/error or ok/content on success.
        Set raw=True to get the raw string instead of a dict — errors always return dict."""
        # Look up the named buffer and delegate retrieval to Buffer.read, returning an error if the buffer is missing.
        if name not in self._buffers:
            return {"ok": False, "error": f"Error: no buffer named '{name}' found."}
        buf = self._buffers[name]
        result = buf.read(start=start, end=end, show_timestamps=show_timestamps, show_line_numbers=show_line_numbers)
        if result.kind == "error":
            return {"ok": False, "error": result.error}

        # Surface the full untruncated content with resolved range metadata.
        skipped_tail = len(buf.lines) - result.end
        resp = {
            "ok": True,
            "content": result.content,
            "start": result.start,
            "end": result.end,
            "total_chars": result.total_chars,
            "line_count": result.line_count,
        }
        if skipped_tail:
            resp["skipped_tail"] = skipped_tail
        return resp

    @tool
    async def read_buffer(
        self,
        name: str,
        start: int = 0,
        end: int | str = "end",
        show_timestamps: bool = False,
        show_line_numbers: bool = False,
        raw: bool = False,
    ) -> dict[str, Any] | str:
        """Read a range of lines from a buffer.
        Omit start to read from the beginning; omit end to read to the last line.
        Set show_timestamps=True to prefix each line with its unix timestamp.
        Set show_line_numbers=True (default) to prefix each line with its 0-based line index.
        Returns a dict with ok/error or ok/content on success.
        Set raw=True to get the raw string instead of a dict — errors always return dict."""
        # Guard: reject unknown buffer names to keep read operations consistent.
        if name not in self._buffers:
            return {"ok": False, "error": f"No buffer named '{name}'."}
        buf = self._buffers[name]

        # Fire BEFORE_READ_BUFFER hooks — a rejection blocks the read.
        read_args: dict[str, Any] = {"_op": "read_buffer", "name": name, "start": start, "end": end, "show_timestamps": show_timestamps, "show_line_numbers": show_line_numbers}
        pre_result = await buf._fire_hooks(self, None, HookPoint.BEFORE_READ_BUFFER, read_args)
        if pre_result is not True and pre_result is not None:
            return {"ok": False, "error": str(pre_result)}

        # Fire AFTER_READ_BUFFER hooks with an isolated buffer copy.
        # The hook populates the copy via set_text with the email content.
        buf_copy = buf.clone()
        await buf_copy._fire_hooks(self, None, HookPoint.AFTER_READ_BUFFER, read_args)

        # Read from the buffer copy — gets content the AFTER hook populated, or untouched buffer.
        read_result = buf_copy.read(start=start, end=end, show_timestamps=show_timestamps, show_line_numbers=show_line_numbers)
        if read_result.kind == "error":
            return {"ok": False, "error": read_result.error}
        result = {
            "ok": True,
            "content": read_result.content,
            "start": read_result.start,
            "end": read_result.end,
            "total_chars": read_result.total_chars,
            "line_count": read_result.line_count,
        }
        total_chars = result["total_chars"]

        # Classify the caller once — the content decision needs both the size
        # threshold and whether the return value flows into the agent context.
        returns_to_context = Runner.returns_to_context()

        # Over-size path: build the reduced-view hint prompting a narrower range.
        if total_chars > BufferManager._MAX_CHUNK_CHARS and returns_to_context:
            return _over_size_hint(result["content"], result["start"], result["end"], result["line_count"])

        # Content path: within the threshold, or a Python caller with no context
        # window to protect — hand the content over directly.
        if returns_to_context:
            # Mark entries as seen by the agent — only when content reaches the context.
            now = time.time()
            buf = self._buffers[name]
            for entry in buf.lines[result["start"]:result["end"]]:
                entry.agent_at = now

        # Return raw content directly
        if raw:
            return result["content"]

        # Otherwise, pack it inside a dictionary with additional information.
        resp = {"ok": True, "content": result["content"], "start": result["start"], "end": result["end"], "lines": result["line_count"]}
        if result.get("skipped_tail"):
            resp["skipped_tail"] = result["skipped_tail"]
        return resp

    @tool
    async def edit_buffer(self, name: str, old_string: str, new_string: str, start: int = 0, end: int | str = "end", replace_all: bool = False) -> dict[str, Any]:
        """Replace old_string with new_string in the buffer content within a [start:end) range.
        Both old_string and new_string can span multiple lines.
        To remove an entire line, remember to add the trailing new-line character '\n' at the end of `old_string`, i.e. `old_string="old line\n"`. Otherwise, you keep a blank line.
        Editing fails when old_string is found more than once. Set replace_all=True to replace ALL occurrences.
        """
        # Validate the named buffer exists.
        if name not in self._buffers:
            return {"ok": False, "error": f"No buffer named '{name}'. Use read_buffer on \"{_STATUS_BUFFER}\" to see available buffers."}
        if not old_string:
            return {"ok": False, "error": "old_string must not be empty."}
        buf = self._buffers[name]
        total = len(buf.lines)

        # Resolve start/end to absolute 0-based indices; return an error dict if out of range.
        resolved = _resolve_line_range(total, start, end)
        if isinstance(resolved, dict):
            return resolved
        lo, hi = resolved

        # Guard: empty range — agent requested a range that resolves to no lines.
        if lo == hi:
            return {"ok": False, "error": f"The range you specified is empty (start=end={lo}). Nothing was replaced."}

        # Produce the alias with the edited content; propagate error dicts directly.
        edit_result = buf.edited_buffer(old_string, new_string, start, end, replace_all)
        if not edit_result.get("ok"):
            return edit_result
        alias = edit_result["buffer"]
        count = edit_result["count"]

        # Build hook args with the full edit context for downstream hooks to inspect.
        edit_args = {
            "_op": "edit_buffer",
            "name": name,
            "old_string": old_string,
            "new_string": new_string,
            "start": lo,
            "end": hi,
            "replace_all": replace_all,
        }

        # Gate the edit through pre-update hooks — rejection blocks the replacement.
        # The pre-hook receives `alias` as `new_buffer` so it can inspect the proposed state.
        hook_result = await buf._fire_hooks(
            self,
            alias,
            HookPoint.BEFORE_UPDATE_BUFFER,
            edit_args,
        )
        if hook_result is not True and hook_result is not None:
            return {"ok": False, "error": str(hook_result)}

        # Swap the buffer contents in place — preserving the object reference for any callers holding it.
        buf.lines, alias.lines = alias.lines, buf.lines
        buf.modified_at, alias.modified_at = alias.modified_at, buf.modified_at

        # Fire post-update hooks with roles swapped: `alias` is the buffer that was updated,
        # `buf` now holds the new state and is passed as `new_buffer` for post-hooks to inspect.
        await alias._fire_hooks(
            self,
            buf,
            HookPoint.AFTER_UPDATE_BUFFER,
            edit_args,
        )

        return {"ok": True, "count": count, "old_string": old_string}

    @tool
    async def patch_buffer(self, name: str, patch_text: str) -> dict[str, Any]:
        """Apply a unified diff to the buffer content.

        The patch_text must be a structurally valid unified diff. Lines starting with '-' are removed;
        lines starting with '+' are added; context lines (prefixed with space) are used for
        alignment. The buffer content is used as the "original" state that the patch is applied to.

        The diff is applied fuzzily: context lines are NOT verified against the current buffer
        content. A patch written against an outdated read applies at the closest match or is
        appended to the buffer -- with ok=True either way. If the buffer might have changed
        since it was read, read_buffer first and regenerate the diff from the fresh content.
        """
        # Validate the named buffer exists.
        if name not in self._buffers:
            return {"ok": False, "error": f"No buffer named '{name}'. Use read_buffer on \"{_STATUS_BUFFER}\" to see available buffers."}

        buf = self._buffers[name]

        # Produce the alias with the patched content; propagate error dicts directly.
        patch_result = buf.patched_buffer(patch_text)
        if not patch_result.get("ok"):
            return patch_result
        alias = patch_result["buffer"]
        count = patch_result["count"]

        # Gate the patch through pre-update hooks — rejection blocks the patch.
        patch_args = {"_op": "patch_buffer", "name": name, "patch_text": patch_text}
        hook_result = await buf._fire_hooks(
            self,
            alias,
            HookPoint.BEFORE_UPDATE_BUFFER,
            patch_args,
        )
        if hook_result is not True and hook_result is not None:
            return {"ok": False, "error": str(hook_result)}

        # Swap the buffer contents in place — preserving the object reference for any callers holding it.
        buf.lines, alias.lines = alias.lines, buf.lines
        buf.modified_at, alias.modified_at = alias.modified_at, buf.modified_at

        # Fire post-update hooks: `alias` is the buffer that was updated,
        # `buf` now holds the new state and is passed as `new_buffer`.
        await alias._fire_hooks(
            self,
            buf,
            HookPoint.AFTER_UPDATE_BUFFER,
            patch_args,
        )

        return {"ok": True, "count": count, "old_string": ""}

    @tool
    async def diff_buffers(self, a: str, b: str, overwrite: bool = False, raw: bool = False) -> dict[str, Any] | str:
        """Diff two buffers line-by-line using a unified diff.

        Returns the diff directly when it fits the context budget. When the
        diff is too large to return into the agent context, it is stored in a
        buffer named diff:a→b and only the pointer to it is returned. Use
        overwrite=True to replace an existing diff buffer. Set raw=True to get
        the raw string instead of a dict — errors always return dict.
        """
        # Validate both buffer names exist before proceeding.
        if a not in self._buffers:
            return {"ok": False, "error": f"No buffer named '{a}'."}
        if b not in self._buffers:
            return {"ok": False, "error": f"No buffer named '{b}'."}

        # Extract line data for the diff computation.
        buf_a = [e.data for e in self._buffers[a].lines]
        buf_b = [e.data for e in self._buffers[b].lines]
        if buf_a == buf_b:
            return {"ok": True, "identical": True, "a": a, "b": b}

        # Generate the unified diff text.
        import difflib
        diff_lines = list(difflib.unified_diff(
            buf_a, buf_b,
            fromfile=f"buffer:{a}", tofile=f"buffer:{b}",
            lineterm="",
        ))
        diff_text = "\n".join(diff_lines) + "\n"

        # Classify the caller once — the decision needs both the size threshold
        # and whether the return value flows into the agent context.
        returns_to_context = Runner.returns_to_context()

        # Content path: within the threshold, or a Python caller with no context
        # window to protect — return the diff directly.
        if len(diff_text) <= BufferManager._MAX_CHUNK_CHARS or not returns_to_context:
            if raw:
                return diff_text
            return {"ok": True, "diff": diff_text, "a": a, "b": b}

        # Over-size path: dump the diff into a buffer and return the pointer.
        diff_name = _diff_buffer_name(a, b)
        if diff_name in self._buffers and not overwrite:
            return {
                "ok": False,
                "error": (
                    f"Target buffer '{diff_name}' already exists. "
                    f"Use overwrite=True to replace it, or drop it first with drop_buffer."
                ),
            }
        create_result = await self.create_buffer(diff_name, text=diff_text, overwrite=True)
        if not create_result.get("ok"):
            return create_result
        return {"ok": True, "buffer": diff_name, "lines": create_result.get("lines", 0)}

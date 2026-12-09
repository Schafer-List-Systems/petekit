from __future__ import annotations

import logging
from typing import Any

from peteos.oap.agentic_object import AgenticObject


from petekit.text.buffer_manager import Buffer, HookPoint
from petekit.text.option_buffer_manager import OptionBufferManager
from petekit.stream.stream_buffer_manager import StreamBufferManager


_logger = logging.getLogger("changelog")


# -------------------------------------------------------------------------------------------------------------------- #
# Constants                                                                                                          #
# -------------------------------------------------------------------------------------------------------------------- #


_CHANGELOG_DOC_BUFFER = "doc/changelog"

_CHANGELOG_DOC = """\
## ChangeLogger

Track changes to a buffer by creating a [changelog] option buffer on it.
Every update to the buffer appends a one-line log entry to the configured
log buffer.

### Enable Change Logging

Create an option buffer named `<buffer>[changelog]` on the buffer to log.
The option buffer must hold a JSON object:

```json
{"log_buffer": "<buffer>.changelog", "no_ops": false, "detail": "full"}
```

### Configuration

- `log_buffer`  --  required; the name of the buffer to append log entries to.
- `no_ops`      --  optional, defaults to false; if true, log even when old and new content are identical.
- `detail`     --  optional, defaults to `brief`; `brief` shows counts only; `opcodes` appends the change opcode list as `[tag,i1,i2,j1,j2]...`; `full` appends the full unified diff (multiline)

After the [changelog] option buffer is created, every update to the
origin buffer appends a one-line log entry to the log buffer.

### Log Entry Shape

```
<buffer> updated +3 -1 ~2
<buffer> updated +3 -1 ~2[insert,5,5,5,6][replace,10,12,10,12]
--- buffer:<buffer>
+++ buffer:<buffer>
@@ -1,3 +1,4 @@
 old line
+new line
```

The first form is `brief`. The second is `detail=opcodes`. The third is
`detail=full` which appends the full unified diff.

`+N` = number of lines added, `-M` = number of lines removed,
`~C` = number of lines changed. When old and new content are identical
and `no_ops` is false, no log entry is written.

### Stop Change Logging

Drop the `<buffer>[changelog]` option buffer to remove the hook and stop
logging.
"""


# -------------------------------------------------------------------------------------------------------------------- #
# Utils                                                                                                             #
# -------------------------------------------------------------------------------------------------------------------- #


def _origin_name_from_changelog_option(option_buffer_name: str) -> str | None:
    """Derive the origin buffer name from a [changelog] option buffer name.

    Splits on the last '[changelog]' suffix and returns everything before it.
    Returns None if the buffer name does not end with '[changelog]'.
    """
    if not option_buffer_name.endswith("[changelog]"):
        return None
    return option_buffer_name.removesuffix("[changelog]")


def _get_log_buffer_name(changelog_buffer: Buffer) -> str | None:
    """Read the log buffer name from the changelog config.

    Returns the log buffer name on success, or None if absent or invalid.
    """
    text = changelog_buffer.get_text()
    if not text or not text.strip():
        return None

    try:
        import json
        config = json.loads(text)
    except json.JSONDecodeError:
        return None

    return config.get("log_buffer") or None


# -------------------------------------------------------------------------------------------------------------------- #
# Buffer hooks                                                                                                      #
# -------------------------------------------------------------------------------------------------------------------- #


def _before_create_changelog(
    bm: ChangeLogger,
    new_buffer: Buffer,
    args: dict[str, Any],
) -> str | None:
    """Guard the [changelog] option buffer against invalid JSON.

    The buffer must be a JSON object with a "log_buffer" key.
    """
    # Reject empty buffer content.
    text = new_buffer.get_text()
    if not text or not text.strip():
        return "changelog option buffer is empty  --  a 'log_buffer' field is required"

    # Reject non-JSON content.
    try:
        import json
        config = json.loads(text)
    except json.JSONDecodeError:
        return "changelog buffer is not valid JSON"

    # Reject non-dict content.
    if not isinstance(config, dict):
        return "changelog buffer must be a JSON object"

    # Reject a missing or empty log_buffer field.
    if not config.get("log_buffer"):
        return "changelog buffer requires a 'log_buffer' field"

    # Reject non-boolean no_ops field.
    if "no_ops" in config and not isinstance(config["no_ops"], bool):
        return "no_ops must be a boolean"

    # Reject unknown detail level.
    if "detail" in config:
        detail = config["detail"]
        if detail not in ("brief", "opcodes", "full"):
            return "detail must be 'brief', 'opcodes', or 'full'"

    return None


async def _after_create_changelog(
    changelog: ChangeLogger,
    option_buffer: Buffer,
    args: dict[str, Any],
) -> None:
    """Called after a [changelog] option buffer is created.

    Registers the AFTER_UPDATE hook on the origin buffer so every update
    appends a log entry to the configured target.
    """
    # Derive the origin buffer name from the option buffer name.
    origin = _origin_name_from_changelog_option(option_buffer.name)
    if origin is None:
        _logger.error(f"[ChangeLogger] cannot derive origin from '{option_buffer.name}'")
        return

    # Guard that the origin buffer exists so the hook can be registered.
    origin_buffer = changelog.get_buffer(origin)
    if origin_buffer is None:
        _logger.error(f"[ChangeLogger] origin buffer '{origin}' does not exist")
        return

    # Register the AFTER_UPDATE hook on the origin buffer so every update
    # appends a log entry to the target configured in the changelog option buffer.
    origin_buffer.register_hook(
        HookPoint.AFTER_UPDATE_BUFFER,
        "changelog_update_origin",
        _after_update_origin,
    )


async def _after_update_origin(
    changelog: ChangeLogger,
    old_buffer: Buffer | None,
    new_buffer: Buffer,
    args: dict[str, Any],
) -> None:
    """Called after the origin buffer is updated.

    Reads the changelog config, extracts the target buffer name, and appends
    a log entry to it.
    """
    # Read the changelog option buffer to get the target buffer name.
    changelog_option = changelog.get_buffer(f"{new_buffer.name}[changelog]")
    if changelog_option is None:
        _logger.error(f"[ChangeLogger] changelog option buffer for '{new_buffer.name}' is gone  --  discarding log entry")
        return

    log_buffer_name = _get_log_buffer_name(changelog_option)
    if log_buffer_name is None:
        _logger.error(f"[ChangeLogger] log_buffer name is absent or invalid in changelog for '{new_buffer.name}'  --  discarding log entry")
        return

    # Guard that the old and new content are not identical, unless no_ops is True.
    import json
    config = json.loads(changelog_option.get_text())
    old_text = (old_buffer.get_text() or "") if old_buffer else ""
    new_text = new_buffer.get_text() or ""
    if old_text == new_text and not config.get("no_ops", False):
        return

    # Compute the diff opcodes and summary counts.
    import difflib
    matcher = difflib.SequenceMatcher(None, old_text.splitlines(), new_text.splitlines())
    opcodes = list(matcher.get_opcodes())
    added = sum(j2 - j1 for tag, _, _, j1, j2 in opcodes if tag == "insert")
    removed = sum(i2 - i1 for tag, i1, i2, _, _ in opcodes if tag == "delete")
    changed = sum(min(i2 - i1, j2 - j1) for tag, i1, i2, j1, j2 in opcodes if tag == "replace")

    # Determine the configured detail level and format the log entry.
    detail = config.get("detail", "brief")

    # For opcodes: append the non-equal opcodes as [tag,i1,i2,j1,j2] tokens.
    if detail == "opcodes":
        opcode_parts = [
            ",".join(str(x) for x in op)
            for op in opcodes
            if op[0] != "equal"
        ]
        opcode_str = "".join(f"[{p}]" for p in opcode_parts)
        log_entry = f"{new_buffer.name} updated +{added} -{removed} ~{changed} opcodes: {opcode_str}\n"

    # For full: generate the unified diff and append it as the entry body.
    elif detail == "full":
        old_lines = old_text.splitlines()
        new_lines = new_text.splitlines()
        diff_lines = list(difflib.unified_diff(
            old_lines, new_lines,
            fromfile=f"buffer:{old_buffer.name}" if old_buffer else "buffer:?",
            tofile=f"buffer:{new_buffer.name}",
            lineterm="",
        ))
        log_entry = "\n".join(diff_lines) + "\n"

    # For brief: include only the delta counts summary.
    else:
        log_entry = f"{new_buffer.name} updated +{added} -{removed} ~{changed}\n"

    # Ensure the log buffer exists before writing to it -- the changelog option is declared as its dependency.
    if changelog.get_buffer(log_buffer_name) is None:
        await changelog.create_stream_buffer(log_buffer_name, dependencies=[changelog_option.name])

    # Write the log entry to the log buffer.
    write_result = await changelog.write_buffer(log_buffer_name, text=log_entry)
    if not write_result.get("ok"):
        _logger.error(f"[ChangeLogger] write to '{log_buffer_name}' failed: {write_result.get('error', 'unknown')}")


async def _after_drop_changelog(
    changelog: ChangeLogger,
    option_buffer: Buffer,
    args: dict[str, Any],
) -> None:
    """Called after the [changelog] option buffer is dropped.

    Unregisters the AFTER_UPDATE hook from the origin buffer so the
    changelog stops processing updates to the origin.
    """
    # Derive the origin buffer name from the dropped option buffer.
    origin = _origin_name_from_changelog_option(option_buffer.name)
    if origin is None:
        _logger.error(f"[ChangeLogger] cannot derive origin from '{option_buffer.name}'")
        return

    # Guard that the origin buffer still exists -- if it is gone, there is nothing to unregister from.
    origin_buffer = changelog.get_buffer(origin)
    if origin_buffer is None:
        _logger.debug(f"[ChangeLogger] origin '{origin}' is gone -- skipping hook unregister")
        return

    # Unregister the AFTER_UPDATE hook that was placed on the origin at changelog creation time.
    unregister_result = origin_buffer.unregister_hook(
        HookPoint.AFTER_UPDATE_BUFFER,
        "changelog_update_origin",
    )
    if not unregister_result.get("ok"):
        _logger.warning(f"[ChangeLogger] failed to unregister changelog hook from '{origin}': {unregister_result.get('error', 'unknown')}")
        return

    _logger.debug(f"[ChangeLogger] unregistered changelog hook from '{origin}'")


# -------------------------------------------------------------------------------------------------------------------- #
# ChangeLogger                                                                                                      #
# -------------------------------------------------------------------------------------------------------------------- #


class ChangeLogger(StreamBufferManager, OptionBufferManager, AgenticObject):
    """I append log entries to a target buffer whenever the origin buffer changes.

    The "doc/changelog" buffer holds the details.
    """

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)

        # Seed the doc buffer with the module documentation.
        self._create_buffer(_CHANGELOG_DOC_BUFFER, text=_CHANGELOG_DOC)

        # Guard the option buffer before creation so invalid JSON or missing log_buffer is rejected early.
        self.register_buffer_pattern_hook(
            HookPoint.BEFORE_CREATE_BUFFER,
            "changelog_requires_json",
            r"^.+\[changelog\]$",
            _before_create_changelog,
            apply_to_existing=True,
        )

        # After the option buffer is created, register AFTER_UPDATE on the origin buffer to start capturing changes.
        self.register_buffer_pattern_hook(
            HookPoint.AFTER_CREATE_BUFFER,
            "changelog_created",
            r"^.+\[changelog\]$",
            _after_create_changelog,
            apply_to_existing=True,
        )

        # When the option buffer is dropped, unregister the hook from the origin buffer to avoid stale references.
        self.register_buffer_pattern_hook(
            HookPoint.AFTER_DROP_BUFFER,
            "changelog_dropped",
            r"^.+\[changelog\]$",
            _after_drop_changelog,
            apply_to_existing=True,
        )

"""Basher — process execution agentic object with stream buffer support."""

from __future__ import annotations

import asyncio
import json
import logging
import os
import signal
import subprocess
import time
from dataclasses import dataclass
from datetime import datetime
from typing import Any

from peteos.oap.agentic_object import AgenticObject
from peteos import tool
from peteos.oap.decorators import sandbox
from .stream_buffer_manager import StreamBufferManager
from ..text.buffer_manager import Buffer, BufferManager, HookPoint
from ..text.option_buffer_manager import _origin_name_from_option_buffer_name


_BASH_PROCESSES_BUFFER = "system:status:bash"

# Output pipe read size -- one read grabs everything the pipe currently holds
# up to this many bytes, so a burst of output becomes one batched write.
_BASH_READ_CHUNK = 65536
_BASH_MANAGER_DOC_BUFFER = "doc/bash"

_logger = logging.getLogger("basher")

# Pattern matching agent-created bash buffers (not system buffers).
_BASH_PROCESS_PATTERN = r"^bash:[^:\[\]]+$"

# New-flow: arbitrary script buffer with [bash] option buffer trigger.
_BASH_SUFFIX = "[bash]"
_BASH_OPTION_BUFFER_PATTERN = rf".+\[{_BASH_SUFFIX[1:-1]}\]$"

# The [bash] option buffer config fields -- currently one option:
# append_streams (bool) keeps previous output on respawn below a separator.
_BASH_OPTION_VALID_FIELDS = {"append_streams"}

_BASH_MANAGER_DOC = f"""\
## Bash Process Manager

You can run bash commands and interact with their input and output as stream buffers.
The system manages process lifecycle — you work directly with the buffers.

### Start a process (two buffers)

**Step 1** — Create a script buffer with your bash code. The name is arbitrary:

```
buffer: my-script.sh
content: cd /tmp && ls -la
```

**Step 2** — Create the `[bash]` option buffer to start the process:

```
buffer: my-script.sh[bash]
content: {{}}
```

The system creates four stream buffers automatically:
- `my-script.sh:stdin` — write to this to send input to the process
- `my-script.sh:stdout` — read from this to see the process output
- `my-script.sh:stderr` — read from this to see error output
- `my-script.sh:status` — current status as JSON

The process starts as soon as the `[bash]` option buffer is created.
The origin buffer (`my-script.sh`) is left intact while the process runs.

The option buffer's JSON config currently supports one option:

- `append_streams` — optional, boolean (default `false`). Controls what a
  respawn does with the stdout and stderr buffers: by default they are
  overwritten from scratch. Set `{{"append_streams": true}}` to keep the
  previous run's output — new output appends below a `--- respawned ---`
  separator. Unknown config fields are rejected.

### Send input to a running process

Write to the `<origin>:stdin` buffer. Each line you write is forwarded to the
process's standard input. To simulate pressing Enter, write your input with a
trailing newline.

### Read output from a running process

Read from `<origin>:stdout` for normal output, or `<origin>:stderr` for
error output. Both are stream buffers — new output appears here as the process runs.
Output is written in batches: a burst of lines lands as a single update,
so per-update reactions fire once per batch, not once per line.

### Check if a process is still running

Read the `<origin>:status` buffer. It contains JSON:

```json
{{
    "pid": 42,
    "title": "my-script.sh",
    "running": true,
    "started": "2026-12-04T13:50:24",
    "stopped": null,
    "exit_code": null
}}
```

When the process exits, `running` becomes `false`, `exit_code` is set, and
`stopped` carries the exit time. `started` holds the process start time.

### Re-run a finished process

Touch the `<origin>[bash]` option buffer (e.g., do a no-op write to it) to
start a new run after the process finished. The script is re-read from the
origin buffer, so script edits take effect on the next run. Touching
while the process is still running is rejected.

By default the stdout and stderr buffers are overwritten from scratch on
respawn — the new run's output replaces the old. With `{{"append_streams":
true}}` in the option config, the previous output is kept and the new output
appends below a `--- respawned ---` separator. The stdin buffer is kept in
both modes.

### Stop a process

**Option 1** — Drop the option buffer `<origin>[bash]`. The process is terminated
and all four associated buffers (stdin, stdout, stderr, status) are removed.
The origin buffer is left intact.

**Option 2** — Drop the origin buffer `<origin>`. The process is terminated and all
buffers are cleaned up. The option buffer is also removed automatically.

A process cannot be stopped while it is in use.

### Monitor all running processes

Read the `system:status:bash` buffer. It lists every running bash process as JSON
with their process IDs, titles, commands, and working directories.

### Requirements

- The script buffer can have any name (e.g. `deploy.sh`, `build.sh`)
- The `[bash]` option buffer must be created after the script buffer exists
- Scripts run with `/bin/bash` in the current working directory
- Only one process can run per script buffer at a time
"""


# -------------------------------------------------------------------------------------------------------------------- #
# Data Classes                                                                                                         #
# -------------------------------------------------------------------------------------------------------------------- #


@dataclass
class BashHandle:
    """Holds the execution context for a tracked process."""
    title: str
    command: str
    origin: str = ""  # the script buffer that triggered this process
    cwd: str | None = None
    process: asyncio.subprocess.Process | None = None
    task: asyncio.Task | None = None
    stdin_buffer: str = ""
    stdout_buffer: str = ""
    stderr_buffer: str = ""
    status_buffer: str = ""
    closed: bool = False
    exit_code: int | None = None
    started: str | None = None
    stopped: str | None = None


# -------------------------------------------------------------------------------------------------------------------- #
# Utils                                                                                                                #
# -------------------------------------------------------------------------------------------------------------------- #


def _bash_title_from_name(buffer_name: str) -> str:
    """Parse the title from a bash:{title} buffer name.

    Strips the "bash:" prefix and returns the title. The caller is responsible
    for ensuring the buffer name matches the _BASH_PROCESS_PATTERN.
    """
    return buffer_name[len("bash:") :]


async def _bash_send_hook(basher, title: str, text: str = "", flush: bool = True, trailing_newline: bool = False) -> str:
    """Send text to a running process's stdin. Pass flush=True to drain the write buffer without closing. Pass trailing_newline=True to append a trailing newline (as if pressing Enter)."""
    if title not in basher.bash_processes:
        raise KeyError(f"No process with title '{title}'.")
    handle = basher.bash_processes[title]

    # Guard: reject sends to closed or exited processes.
    if handle.closed:
        raise ConnectionError(f"Process '{handle.title}' is not running (exit_code={handle.exit_code}).")
    if handle.process is None or handle.process.stdin is None:
        raise ConnectionError(f"Process '{handle.title}' has no stdin.")

    # Write: encode text and write to the subprocess stdin; optionally append a trailing newline.
    try:
        if text:
            data = text.encode("utf-8")
            handle.process.stdin.write(data)
            if trailing_newline:
                handle.process.stdin.write(b"\n")
        if flush:
            await handle.process.stdin.drain()
    except Exception as e:
        raise ConnectionError(f"Send error: {e}")

    return f"Sent {len(text)} chars to process '{handle.title}'."


async def _terminate_bash_process(handle: BashHandle, grace: float = 5.0) -> None:
    """Terminate a bash handle's whole process group and await its death.

    The process is spawned in its own session, so SIGTERM to the process group
    reaches the shell and every child the script spawned -- signalling only the
    shell would leave those children running as orphans. A process ignoring
    SIGTERM is escalated to SIGKILL for the group after the grace period, and
    death is awaited so no zombie lingers and the exit code is real. Children
    that escape the group by calling setsid themselves are not covered.
    """
    # Guard: nothing to terminate when the process is absent or already gone.
    process = handle.process
    if process is None or process.returncode is not None:
        handle.closed = True
        handle.exit_code = process.returncode if process is not None else None
        return

    # Signal the whole process group -- children spawned by the script die with it.
    pgid = None
    try:
        pgid = os.getpgid(process.pid)
    except ProcessLookupError:
        pass
    if pgid is not None:
        try:
            os.killpg(pgid, signal.SIGTERM)
        except ProcessLookupError:
            pass

    # Await death within the grace period; escalate to SIGKILL for the group.
    try:
        await asyncio.wait_for(process.wait(), timeout=grace)
    except asyncio.TimeoutError:
        if pgid is not None:
            try:
                os.killpg(pgid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        await process.wait()

    # Record the final state -- death is awaited, so the exit code is real.
    handle.closed = True
    handle.exit_code = process.returncode


async def _pump_stream(
    basher,
    stream: asyncio.StreamReader | None,
    buffer_name: str,
) -> None:
    """Drain one process output pipe into its buffer, batching complete lines.

    Each read grabs whatever the pipe currently holds (up to one chunk), so a
    burst of output becomes one batched write instead of one write per line --
    per-write hooks fire once per batch. The trailing partial line is carried
    as raw bytes, so a multi-byte character straddling chunk boundaries is not
    corrupted; it completes on a later newline or at EOF.
    """
    # Guard: no pipe means nothing to stream.
    if stream is None:
        return

    # We read the pipe in chunks, not lines -- a chunk ends wherever the
    # bytes end. The carry holds a line torn mid-chunk until a later chunk
    # or EOF completes it, so the buffer only ever receives whole lines.
    carry = bytearray()

    try:
        # Drain: pull one chunk at a time until EOF.
        while True:
            chunk = await stream.read(_BASH_READ_CHUNK)
            if not chunk:
                break
            carry += chunk

            # Split complete lines off the carry; the torn tail stays for the next round.
            parts = carry.split(b"\n")
            carry = bytearray(parts.pop())
            if not parts:
                continue

            # Append all complete lines in ONE write -- the buffer's append
            # semantics turn the batch into the same lines a per-line write
            # would have produced, with a single hook dispatch.
            batch = b"\n".join(parts) + b"\n"
            write_result = await basher.write_buffer(
                buffer_name, batch.decode("utf-8", errors="replace")
            )
            if not write_result.get("ok"):
                _logger.error(
                    f"[_pump_stream] failed to append batch to '{buffer_name}': "
                    f"{write_result.get('error')}"
                )

        # Flush: at EOF the carry holds the final, possibly unterminated line.
        if carry:
            write_result = await basher.write_buffer(
                buffer_name, carry.decode("utf-8", errors="replace")
            )
            if not write_result.get("ok"):
                _logger.error(
                    f"[_pump_stream] failed to append final line to '{buffer_name}': "
                    f"{write_result.get('error')}"
                )
    except asyncio.CancelledError:
        # Silently absorb cancellation — the caller drives cleanup via gather.
        pass


async def _bash_read_loop(basher, handle: BashHandle) -> None:
    """Continuously read stdout and stderr from the process using concurrent tasks."""
    stdout = handle.process.stdout
    stderr = handle.process.stderr

    # Stream: spin up two concurrent readers, one per pipe, each batching
    # complete lines into single buffer writes.
    out_task = asyncio.create_task(_pump_stream(basher, stdout, handle.stdout_buffer))
    err_task = asyncio.create_task(_pump_stream(basher, stderr, handle.stderr_buffer))
    try:
        # Wait: drive both stream readers to completion.
        await asyncio.gather(out_task, err_task)

    except asyncio.CancelledError:
        # Propagate: cancel both reader tasks before re-raising.
        out_task.cancel()
        err_task.cancel()
        raise

    finally:
        # Clean up: terminate the whole process group, reap the subprocess, refresh the listing.
        await _terminate_bash_process(handle)

        # Publish the final state to the status buffer so hooks can react to completion.
        # Skip when a respawn already replaced this handle -- the new run owns the status now.
        if basher.bash_processes.get(handle.title) is handle:
            status_content = json.dumps(
                {
                    "pid": handle.process.pid if handle.process else None,
                    "title": handle.title,
                    "running": False,
                    "started": handle.started,
                    "stopped": datetime.now().isoformat(timespec="seconds"),
                    "exit_code": handle.exit_code,
                },
                indent=2,
            ) + "\n"
            await basher.create_buffer(handle.status_buffer, text=status_content, overwrite=True)

        await _refresh_bash_processes_buffer(basher)


async def _refresh_bash_processes_buffer(basher) -> None:
    records = basher.list_bash_processes()
    import json
    text = json.dumps(records, indent=2)
    await basher.create_buffer(_BASH_PROCESSES_BUFFER, text=text, overwrite=True)


# -------------------------------------------------------------------------------------------------------------------- #
# Hooks                                                                                                                #
# -------------------------------------------------------------------------------------------------------------------- #


async def before_create_bash_buffer(
    basher: Basher,
    buffer: Buffer,
    args: dict[str, Any],
) -> str | None:
    """Guard: validate the proposed bash buffer before creation.

    Rejects empty command buffers. Returns None to allow creation, or an error
    string to block it. All side effects (process spawning, buffer creation) happen
    in the AFTER_CREATE_BUFFER hook.
    """
    # Guard: reject buffers with empty command content.
    content = buffer.get_text().strip()
    if not content:
        return "Empty bash buffer — cannot execute an empty command."

    # Guard: syntax-check the script without executing it.
    # Bash -n exits non-zero and prints the parse error on failure.
    proc = await asyncio.create_subprocess_exec(
        "/bin/bash", "-n", "-",
        stdin=asyncio.subprocess.PIPE,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    _, stderr_bytes = await proc.communicate(input=content.encode("utf-8"))

    # Interpret the result: non-zero exit means parse error.
    if proc.returncode != 0:
        stderr = stderr_bytes.decode("utf-8", errors="replace").splitlines()[0]
        return f"Bash syntax error: {stderr}"
    return None


async def after_create_bash_buffer(
    basher: Basher,
    buffer: Buffer,
    args: dict[str, Any],
) -> str | None:
    """Spawn a bash process when a bash:{title} buffer is created.

    Reads the command from the buffer text, forks the subprocess, creates the
    stdin/stdout/stderr/status buffers, and starts the read loop.
    """
    # Parse the title from the buffer name (e.g. "bash:my-script" → "my-script").
    title = _bash_title_from_name(buffer.name)

    # Read the command to execute from the buffer's text.
    command = buffer.get_text().strip()

    # Guard: do not spawn if a process for this title is already running.
    if title in basher.bash_processes:
        return f"A process for '{title}' is already running."

    # Provision: derive the four stream buffer names from the buffer name.
    stdin_name = f"{buffer.name}:stdin"
    stdout_name = f"{buffer.name}:stdout"
    stderr_name = f"{buffer.name}:stderr"
    status_name = f"{buffer.name}:status"
    await basher.create_stream_buffer(stdin_name)
    await basher.create_stream_buffer(stdout_name)
    await basher.create_stream_buffer(stderr_name)

    # Register: attach a hook on stdin so writes to that buffer forward text to the process.
    stdin_buf = basher.get_buffer(stdin_name)
    if stdin_buf is None:
        await basher.drop_buffer(stdin_name)
        await basher.drop_buffer(stdout_name)
        await basher.drop_buffer(stderr_name)
        return f"stdin buffer '{stdin_name}' not found after creation"

    # Register: attach a hook on stdin so writes to that buffer forward text to the process.
    async def _bash_forward(
        buffer_manager: BufferManager,
        old_buffer: Buffer,
        new_buffer: Buffer,
        inner_args: dict[str, Any],
    ) -> str | None:
        # Extract only the newly appended text: use the old line count as the start index.
        appended_text = new_buffer.get_text(start=len(old_buffer) - 1)
        return await _bash_send_hook(basher, title, appended_text)

    stdin_buf.register_hook(HookPoint.AFTER_UPDATE_BUFFER, "bash_send", _bash_forward)

    # Launch: fork the subprocess with connected stdin/stdout/stderr pipes.
    # The own session makes the process a group leader -- teardown can signal
    # the whole group, so children the script spawns die with it.
    process: asyncio.subprocess.Process | None = None
    try:
        process = await asyncio.create_subprocess_exec(
            "/bin/bash",
            "-c",
            command,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            cwd=None,
            start_new_session=True,
        )
    except Exception as e:
        return f"Failed to start process: {e}"

    # Register: store the handle, start the read loop, and refresh the processes listing.
    handle = BashHandle(
        title=title,
        command=command,
        cwd=None,
        process=process,
        stdin_buffer=stdin_name,
        stdout_buffer=stdout_name,
        stderr_buffer=stderr_name,
        status_buffer=status_name,
        started=datetime.now().isoformat(timespec="seconds"),
    )
    basher.bash_processes[title] = handle
    handle.task = asyncio.create_task(_bash_read_loop(basher, handle))

    # Seed the status buffer and refresh the system process list.
    status_content = json.dumps(
        {"pid": process.pid, "title": title, "command": command, "running": True,
         "started": handle.started, "stopped": None, "exit_code": None},
        indent=2,
    ) + "\n"
    await basher.create_buffer(status_name, text=status_content)
    await _refresh_bash_processes_buffer(basher)
    return None


async def after_drop_bash_buffer(
    basher: Basher,
    buffer: Buffer,
    args: dict[str, Any],
) -> None:
    """Terminate the bash process and drop its stream buffers when bash:{title} is dropped."""
    # Parse the title from the buffer name.
    title = _bash_title_from_name(buffer.name)

    # Guard: no active process for this title.
    # This means the buffer was created but the process was never registered —
    # the after_create hook must have failed partway through.
    if title not in basher.bash_processes:
        _logger.error(f"[after_drop_bash_buffer] no process for '{buffer.name}' — after_create must have failed partway through.")
        return
    handle = basher.bash_processes.pop(title)

    # Stop: cancel the read loop -- its cleanup terminates the whole process
    # group and awaits death -- then drop the four associated stream buffers.
    if handle.task:
        handle.task.cancel()
    await _terminate_bash_process(handle)
    if handle.task:
        try:
            await handle.task
        except asyncio.CancelledError:
            pass

    # Drop the four associated stream buffers.
    for buf_name in (
        handle.stdin_buffer,
        handle.stdout_buffer,
        handle.stderr_buffer,
        handle.status_buffer,
    ):
        if buf_name:
            await basher.drop_buffer(buf_name)

    # Refresh the system process list.
    await _refresh_bash_processes_buffer(basher)


# -------------------------------------------------------------------------------------------------------------------- #
# Option Buffer Flow -- [bash] suffix                                                                                                   #
# -------------------------------------------------------------------------------------------------------------------- #


def _validate_bash_option_config(config: dict) -> str | None:
    """Validate the [bash] option buffer config against the allowed fields.

    The config currently carries one option: append_streams (bool, default
    False) -- when True, a respawn appends the new run's output below a
    separator instead of overwriting the stdout/stderr buffers from scratch.
    Returns an error string on violation, None when the config is acceptable.
    """
    # Reject keys outside the allowlist -- typos must fail loudly.
    unknown = {key for key in config if key not in _BASH_OPTION_VALID_FIELDS}
    if unknown:
        return f"unknown config fields: {', '.join(sorted(unknown))}"

    # Reject a non-boolean append_streams -- silent coercion hides typos.
    append_streams = config.get("append_streams")
    if append_streams is not None and not isinstance(append_streams, bool):
        return f"append_streams must be a boolean -- got {type(append_streams).__name__}"

    return None


async def _before_create_bash_option(
    basher: Basher,
    buffer: Buffer,
    args: dict[str, Any],
) -> str | None:
    """BEFORE_CREATE_BUFFER hook for [bash] option buffers -- validate the origin buffer and config."""
    # Parse the JSON config from the option buffer.
    try:
        config = json.loads(buffer.get_text())
    except json.JSONDecodeError as e:
        return f"[_before_create_bash_option] option buffer is not valid JSON: {e}"

    # Validate the config fields before anything consumes them.
    error = _validate_bash_option_config(config)
    if error:
        return f"[_before_create_bash_option] {error}"

    # Derive the origin buffer name from the option buffer name.
    origin_name = _origin_name_from_option_buffer_name(buffer.name)
    if not origin_name:
        return f"[_before_create_bash_option] cannot derive origin from '{buffer.name}'"

    # The origin buffer must exist and hold a non-empty script.
    origin_buffer = basher.get_buffer(origin_name)
    if origin_buffer is None:
        return f"[_before_create_bash_option] origin buffer '{origin_name}' not found"

    # Reject when the origin buffer holds an empty script.
    script = origin_buffer.get_text()
    if not script.strip():
        return f"[_before_create_bash_option] script in '{origin_name}' is empty"

    # Syntax-check the script without executing it -- read-only, no side effects.
    proc = await asyncio.create_subprocess_exec(
        "/bin/bash", "-n", "-",
        stdin=asyncio.subprocess.PIPE,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    _, stderr_bytes = await proc.communicate(input=script.encode("utf-8"))

    # Reject when the script has a syntax error.
    if proc.returncode != 0:
        stderr = stderr_bytes.decode("utf-8", errors="replace").splitlines()[0]
        return f"[_before_create_bash_option] bash syntax error: {stderr}"

    return None


async def _spawn_bash_process(
    basher: Basher,
    origin_name: str,
    script: str,
    respawn: bool = False,
    append_streams: bool = False,
) -> str | None:
    """Fork the subprocess for an origin script and wire its stream buffers.

    Called from the AFTER_CREATE hook on first start and from the AFTER_UPDATE
    hook on respawn. By default the stdout/stderr buffers are overwritten from
    scratch so the new run owns them; with append_streams the previous run's
    output is kept and the new output appends below a separator line. The
    stdin buffer survives both modes -- it holds the input history.
    Returns an error string on failure, None on success.
    """
    # Guard: do not spawn if a process for this origin is already running.
    existing = basher.bash_processes.get(origin_name)
    if existing is not None and not existing.closed:
        return f"process for '{origin_name}' is already running"

    # Derive the four sub-buffer names from the origin buffer name.
    stdin_name = f"{origin_name}:stdin"
    stdout_name = f"{origin_name}:stdout"
    stderr_name = f"{origin_name}:stderr"
    status_name = f"{origin_name}:status"

    # Create the three stream buffers -- on respawn they exist and keep the previous run's output.
    for buf_name in (stdin_name, stdout_name, stderr_name):
        if basher.get_buffer(buf_name) is None:
            await basher.create_stream_buffer(buf_name)

    # Overwrite mode (default): the new run owns stdout/stderr from scratch --
    # previous output is dropped. Append mode keeps it below a separator line.
    if not append_streams:
        for buf_name in (stdout_name, stderr_name):
            # An empty overwrite is the sanctioned stream clear.
            clear_result = await basher.create_buffer(buf_name, text="", overwrite=True)
            if not clear_result.get("ok"):
                return f"failed to clear stream buffer '{buf_name}': {clear_result.get('error')}"
    elif respawn:
        await basher.write_buffer(stdout_name, "\n--- respawned ---\n")

    # Get the stdin buffer to attach the forward hook.
    stdin_buf = basher.get_buffer(stdin_name)
    if stdin_buf is None:
        await basher.drop_buffer(stdin_name)
        await basher.drop_buffer(stdout_name)
        await basher.drop_buffer(stderr_name)
        return f"stdin buffer '{stdin_name}' not found after creation"

    # Register: attach AFTER_UPDATE_BUFFER on stdin to forward writes to the process.
    async def _bash_forward(
        buffer_manager: BufferManager,
        old_buffer: Buffer,
        new_buffer: Buffer,
        inner_args: dict[str, Any],
    ) -> str | None:
        appended_text = new_buffer.get_text(start=len(old_buffer) - 1)
        return await _bash_send_hook(basher, origin_name, appended_text)

    # Register AFTER_UPDATE_BUFFER on stdin to forward writes to the process.
    stdin_buf.register_hook(HookPoint.AFTER_UPDATE_BUFFER, "bash_send", _bash_forward, overwrite_existing=True)

    # Launch the subprocess with connected stdin/stdout/stderr pipes. The own
    # session makes the process a group leader -- teardown can signal the
    # whole group, so children the script spawns die with it.
    process: asyncio.subprocess.Process | None = None
    try:
        process = await asyncio.create_subprocess_exec(
            "/bin/bash",
            "-c",
            script,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            cwd=None,
            start_new_session=True,
        )
    except Exception as e:
        return f"failed to start process: {e}"

    # Register: store the handle, start the read loop, and refresh the processes listing.
    handle = BashHandle(
        title=origin_name,
        command=script,
        origin=origin_name,
        process=process,
        stdin_buffer=stdin_name,
        stdout_buffer=stdout_name,
        stderr_buffer=stderr_name,
        status_buffer=status_name,
        started=datetime.now().isoformat(timespec="seconds"),
    )
    basher.bash_processes[origin_name] = handle
    handle.task = asyncio.create_task(_bash_read_loop(basher, handle))

    # Seed the status buffer with the new process state -- overwrite covers the respawn case.
    status_content = json.dumps(
        {"pid": process.pid, "title": origin_name, "running": True,
         "started": handle.started, "stopped": None, "exit_code": None},
        indent=2,
    ) + "\n"
    await basher.create_buffer(status_name, text=status_content, overwrite=True)
    await _refresh_bash_processes_buffer(basher)

    # Confirm successful registration.
    _logger.info(f"[>>] process '{origin_name}' started, stdin/stdout/stderr/status buffers created")
    return None


async def _after_create_bash_option(
    basher: Basher,
    buffer: Buffer,
    args: dict[str, Any],
) -> str | None:
    """AFTER_CREATE_BUFFER hook for [bash] option buffers -- spawn the process and wire hooks."""
    # Derive the origin buffer name from the option buffer name.
    origin_name = _origin_name_from_option_buffer_name(buffer.name)
    if not origin_name:
        _logger.error(f"[_after_create_bash_option] cannot derive origin from '{buffer.name}'")
        return None

    # Read the script from the origin buffer.
    origin_buffer = basher.get_buffer(origin_name)
    if origin_buffer is None:
        _logger.error(f"[_after_create_bash_option] origin buffer '{origin_name}' not found")
        return None

    # Read the run mode from the option config -- the before hook validated it.
    config = json.loads(buffer.get_text())
    append_streams = config.get("append_streams", False)

    # Extract the script and fork the process.
    script = origin_buffer.get_text().strip()
    error = await _spawn_bash_process(basher, origin_name, script, respawn=False, append_streams=append_streams)
    if error:
        return f"[_after_create_bash_option] {error}"
    return None


async def _before_update_bash_option(
    basher: Basher,
    old_buffer: Buffer | None,
    new_buffer: Buffer,
    args: dict[str, Any],
) -> str | None:
    """BEFORE_UPDATE_BUFFER hook for [bash] option buffers -- validate the touch.

    Rejects invalid JSON and blocks updates while the process is still running.
    A finished (or never-started) process passes -- the AFTER hook respawns it.
    """
    # Parse the JSON config from the option buffer.
    try:
        config = json.loads(new_buffer.get_text())
    except json.JSONDecodeError as e:
        return f"[_before_update_bash_option] option buffer is not valid JSON: {e}"

    # Validate the config fields before the running guard evaluates the touch.
    error = _validate_bash_option_config(config)
    if error:
        return f"[_before_update_bash_option] {error}"

    # Derive the origin buffer name from the option buffer name.
    origin_name = _origin_name_from_option_buffer_name(new_buffer.name)
    if not origin_name:
        return f"[_before_update_bash_option] cannot derive origin from '{new_buffer.name}'"

    # Guard: a running process blocks the update -- one process per script at a time.
    handle = basher.bash_processes.get(origin_name)
    if handle is not None and not handle.closed:
        return f"[_before_update_bash_option] process '{origin_name}' is still running -- drop the option buffer to stop it"

    return None


async def _after_update_bash_option(
    basher: Basher,
    old_buffer: Buffer | None,
    new_buffer: Buffer,
    args: dict[str, Any],
) -> str | None:
    """AFTER_UPDATE_BUFFER hook for [bash] option buffers -- respawn a finished process on touch.

    The script is re-read from the origin buffer, so script edits take effect on
    the next run. A running process is left alone -- the before hook blocks that
    path already.
    """
    # Derive the origin buffer name from the option buffer name.
    origin_name = _origin_name_from_option_buffer_name(new_buffer.name)
    if not origin_name:
        _logger.error(f"[_after_update_bash_option] cannot derive origin from '{new_buffer.name}'")
        return None

    # Guard: never touch a running process.
    handle = basher.bash_processes.get(origin_name)
    if handle is not None and not handle.closed:
        return None

    # Respawn: the process is finished or was never started -- re-read the script and fork anew.
    origin_buffer = basher.get_buffer(origin_name)
    if origin_buffer is None:
        _logger.error(f"[_after_update_bash_option] origin buffer '{origin_name}' not found")
        return None
    script = origin_buffer.get_text().strip()

    # Read the run mode from the option config -- the before hook validated it.
    config = json.loads(new_buffer.get_text())
    append_streams = config.get("append_streams", False)

    error = await _spawn_bash_process(
        basher, origin_name, script, respawn=handle is not None, append_streams=append_streams,
    )
    if error:
        _logger.error(f"[_after_update_bash_option] respawn failed for '{origin_name}': {error}")
    return None


async def _before_drop_bash_option(
    basher: Basher,
    buffer: Buffer,
    args: dict[str, Any],
) -> str | None:
    """BEFORE_DROP_BUFFER hook for [bash] option buffers -- allow the drop."""
    return None


async def _after_drop_bash_option(
    basher: Basher,
    buffer: Buffer,
    args: dict[str, Any],
) -> str | None:
    """AFTER_DROP_BUFFER hook for [bash] option buffers -- terminate the process and clean up sub-buffers."""
    # Derive the origin buffer name from the option buffer name.
    origin_name = _origin_name_from_option_buffer_name(buffer.name)
    if not origin_name:
        _logger.error(f"[_after_drop_bash_option] cannot derive origin from '{buffer.name}'")
        return None

    # Look up the handle for this origin.
    if origin_name not in basher.bash_processes:
        _logger.warning(f"[_after_drop_bash_option] no process for '{origin_name}'")
        return None

    # Remove the handle from the processes dictionary.
    handle = basher.bash_processes.pop(origin_name)

    # Stop: cancel the read loop -- its cleanup terminates the whole process
    # group and awaits death -- then drop the four associated sub-buffers.
    if handle.task:
        handle.task.cancel()
    await _terminate_bash_process(handle)
    if handle.task:
        try:
            await handle.task
        except asyncio.CancelledError:
            pass

    # Drop the four associated sub-buffers.
    for buf_name in (
        handle.stdin_buffer,
        handle.stdout_buffer,
        handle.stderr_buffer,
        handle.status_buffer,
    ):
        if buf_name:
            await basher.drop_buffer(buf_name)

    # Refresh the system process list.
    await _refresh_bash_processes_buffer(basher)

    # Confirm the cleanup is complete.
    _logger.info(f"[>>] process '{origin_name}' terminated, sub-buffers removed")


# -------------------------------------------------------------------------------------------------------------------- #
# Basher                                                                                                               #
# -------------------------------------------------------------------------------------------------------------------- #


class Basher(StreamBufferManager, AgenticObject):
    """I can run bash commands or scripts and interact with their input and output as stream buffers.
    "doc/bash" holds details.
    """

    def __init__(self, **kwargs) -> None:
        super().__init__(**kwargs)
        self.bash_processes: dict[str, BashHandle] = {}  # keyed by title (from buffer name)
        self._create_buffer(_BASH_PROCESSES_BUFFER, "[]\n")
        self._create_buffer(_BASH_MANAGER_DOC_BUFFER, text=_BASH_MANAGER_DOC)

        # Register buffer lifecycle hooks for bash:{title} buffers.
        self.register_buffer_pattern_hook(
            HookPoint.BEFORE_CREATE_BUFFER,
            "validate_bash_buffer",
            _BASH_PROCESS_PATTERN,
            before_create_bash_buffer,
        )
        self.register_buffer_pattern_hook(
            HookPoint.AFTER_CREATE_BUFFER,
            "spawn_bash_process",
            _BASH_PROCESS_PATTERN,
            after_create_bash_buffer,
        )
        self.register_buffer_pattern_hook(
            HookPoint.AFTER_DROP_BUFFER,
            "teardown_bash_process",
            _BASH_PROCESS_PATTERN,
            after_drop_bash_buffer,
        )

        # Validate the origin buffer and config before creating the [bash] option buffer.
        self.register_buffer_pattern_hook(
            HookPoint.BEFORE_CREATE_BUFFER,
            "bash_option:before_create",
            _BASH_OPTION_BUFFER_PATTERN,
            _before_create_bash_option,
            apply_to_existing=True,
        )

        # Block the option buffer drop when the process has active refs.
        self.register_buffer_pattern_hook(
            HookPoint.BEFORE_DROP_BUFFER,
            "bash_option:before_drop",
            _BASH_OPTION_BUFFER_PATTERN,
            _before_drop_bash_option,
            apply_to_existing=True,
        )

        # Terminate the process and remove sub-buffers after the option buffer is dropped.
        self.register_buffer_pattern_hook(
            HookPoint.AFTER_DROP_BUFFER,
            "bash_option:after_drop",
            _BASH_OPTION_BUFFER_PATTERN,
            _after_drop_bash_option,
            apply_to_existing=True,
        )

        # Spawn the process, create sub-buffers, and wire the stdin forward hook.
        self.register_buffer_pattern_hook(
            HookPoint.AFTER_CREATE_BUFFER,
            "bash_option:after_create",
            _BASH_OPTION_BUFFER_PATTERN,
            _after_create_bash_option,
            apply_to_existing=True,
        )

        # Guard option-buffer updates: validate JSON and block touches while the process runs.
        self.register_buffer_pattern_hook(
            HookPoint.BEFORE_UPDATE_BUFFER,
            "bash_option:before_update",
            _BASH_OPTION_BUFFER_PATTERN,
            _before_update_bash_option,
            apply_to_existing=True,
        )

        # Respawn a finished process when its option buffer is touched.
        self.register_buffer_pattern_hook(
            HookPoint.AFTER_UPDATE_BUFFER,
            "bash_option:after_update",
            _BASH_OPTION_BUFFER_PATTERN,
            _after_update_bash_option,
            apply_to_existing=True,
        )

    @sandbox
    def list_bash_processes(self) -> list[dict]:
        """List all running processes with their details."""
        return [
            {
                "pid": h.process.pid if h.process else None,
                "title": title,
                "command": h.command,
                "cwd": h.cwd,
                "running": not h.closed,
                "exit_code": h.exit_code,
            }
            for title, h in sorted(self.bash_processes.items())
        ]

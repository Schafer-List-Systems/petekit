"""Logohr - per-channel log streams with severity filtering, alerting, and terminal mirroring."""

from __future__ import annotations

import json
import logging
from typing import Any

from peteos.oap.agentic_object import AgenticObject

from petekit.stream.stream_buffer_manager import StreamBufferManager
from petekit.text.buffer_manager import Buffer, HookPoint

_logger = logging.getLogger("logohr")

_LOG_PREFIX = "log"
_LOG_OPTION_SUFFIX = "log"
_LOG_OPTION_PATTERN = r"^log/.+\[log\]$"
_LOGOHR_DOC_BUFFER = "doc/logohr"

# Ordered severity names -- the list index is the severity level.
_SEVERITIES = ("debug", "info", "warning", "error", "critical")
_SEVERITY_LEVELS = {name: level for level, name in enumerate(_SEVERITIES)}

# Stdlib logging levels for the terminal mirror, keyed by severity name.
_STDLIB_LEVELS = {
    "debug": logging.DEBUG,
    "info": logging.INFO,
    "warning": logging.WARNING,
    "error": logging.ERROR,
    "critical": logging.CRITICAL,
}

# Defaults for the [log] option buffer configuration -- layered under every
# channel's own config, so a key the buffer omits still governs.
_DEFAULT_CONFIG = {"severity": "warning", "alert": "error", "terminal": True}

_LOGOHR_DOC = """\
## Log Channels

Log channels are streams named log/CHANNEL. Each holds log entries written by
the system, one channel per emitting class (e.g. log/croner). Every entry is a
single line of the form SEVERITY: message, where the severity is one of DEBUG,
INFO, WARNING, ERROR, CRITICAL, and the entry's timestamp is recorded with it.

### Reading

Log channels are append-only streams: entries are never rewritten, so history
is trustworthy. Read them with time-based ranges, where negative float values
are relative to now -- read_buffer("log/croner", start=-3600.0) returns the
last hour of entries. Timestamps are shown automatically. Integer start/end
values read by line number instead.

### Configuration

The option buffer log/CHANNEL[log] holds a JSON object with optional keys:
severity  Minimum severity to record: debug, info, warning, error, critical.
          Entries below the threshold are dropped. Default: error.
alert     Severity threshold that notifies the agent when an entry at or above
          it is logged. The notification is delivered to the thread that caused
          the entry, or to 'thread' when configured. Default: error -- a
          recorded error notifies the agent that caused it.
thread    Optional persistent thread id that alerts are delivered to. Default:
          the thread that caused the entry.
terminal  When true, entries are also mirrored to the terminal. Default: false.

### Retention

The option buffer log/CHANNEL[stream] holds a JSON object with an optional
"window" entry (a positive integer) that caps the number of lines the stream
keeps: the oldest lines are cut when the cap is exceeded. Default: 1000 lines.
"""


def _log_buffer_name(channel: str) -> str:
    """Return the log buffer name for a channel."""
    return f"{_LOG_PREFIX}/{channel}"


def _log_config(buffer_manager: StreamBufferManager, channel: str) -> dict[str, Any]:
    """Return the channel's config layered over _DEFAULT_CONFIG.

    The buffer's own keys win -- an absent, empty, or invalid buffer means
    the defaults govern untouched.
    """
    # Locate the [log] option buffer -- an absent option means no configuration.
    option_buffer = buffer_manager.get_buffer(f"{_log_buffer_name(channel)}[{_LOG_OPTION_SUFFIX}]")
    if option_buffer is None:
        return dict(_DEFAULT_CONFIG)

    # Parse the content -- empty or invalid JSON means no configuration (all defaults).
    try:
        config = json.loads(option_buffer.get_text())
    except json.JSONDecodeError:
        return dict(_DEFAULT_CONFIG)

    # Non-object content cannot carry configuration -- treat it as absent.
    return {**_DEFAULT_CONFIG, **config} if isinstance(config, dict) else dict(_DEFAULT_CONFIG)


def _guard_log_option(
    buffer_manager: StreamBufferManager,
    buffer: Buffer,
    args: dict[str, Any],
) -> str | None:
    """Pre-create guard: validate the [log] option buffer's configuration.

    The content must be empty or a JSON object with only the known keys
    severity, alert, and terminal -- unknown keys are rejected to surface
    typos instead of silently ignoring them.
    """
    # Empty content is the all-defaults configuration.
    text = buffer.get_text()
    if not text.strip():
        return None

    # The content must parse as a JSON object.
    try:
        config = json.loads(text)
    except json.JSONDecodeError:
        return f"Log option buffer '{buffer.name}' must contain valid JSON."
    if not isinstance(config, dict):
        return f"Log option buffer '{buffer.name}' must contain a JSON object."

    # Reject unknown keys -- a typo would otherwise silently no-op.
    unknown = set(config) - {"severity", "alert", "terminal", "thread"}
    if unknown:
        return f"Log option buffer '{buffer.name}' has unknown keys: {', '.join(sorted(unknown))}."

    # The alert target must be a persistent thread id (a string) when present.
    thread = config.get("thread")
    if thread is not None and not isinstance(thread, str):
        return f"Log option buffer '{buffer.name}': 'thread' must be a string."

    # Severity and alert must be known severity names when present.
    for key in ("severity", "alert"):
        value = config.get(key)
        if value is not None and (not isinstance(value, str) or value.lower() not in _SEVERITY_LEVELS):
            return f"Log option buffer '{buffer.name}': '{key}' must be one of {', '.join(_SEVERITIES)}."

    # Terminal must be a boolean when present.
    terminal = config.get("terminal")
    if terminal is not None and not isinstance(terminal, bool):
        return f"Log option buffer '{buffer.name}': 'terminal' must be a boolean."

    return None


async def _create_log_buffers(buffer_manager: StreamBufferManager, channel: str) -> None:
    """Create the log buffer, its [log] option buffer, and its [stream] option buffer."""
    buffer_name = _log_buffer_name(channel)

    # The log buffer itself -- empty; entries are appended by log().
    result = await buffer_manager.create_buffer(buffer_name, text="")
    if not result.get("ok"):
        raise RuntimeError(
            f"failed to create log buffer '{buffer_name}': {result.get('error', 'unknown')}"
        )

    # The [log] option buffer -- empty JSON object: all defaults.
    result = await buffer_manager.create_buffer(f"{buffer_name}[{_LOG_OPTION_SUFFIX}]", text="{}")
    if not result.get("ok"):
        raise RuntimeError(
            f"failed to create log option buffer for '{channel}': {result.get('error', 'unknown')}"
        )

    # The [stream] option buffer -- marks the log as a stream: append-only
    # enforcement and the window cap come from the stream machinery. An empty
    # JSON object keeps the content consistent with create_stream_buffer.
    result = await buffer_manager.create_buffer(f"{buffer_name}[stream]", text="{}")
    if not result.get("ok"):
        raise RuntimeError(
            f"failed to create stream option buffer for '{channel}': {result.get('error', 'unknown')}"
        )


class Logohr(StreamBufferManager):
    # """I give inheriting classes a per-channel log(): entries land in bounded,
    # time-indexed log streams that agents can read directly.
    # `doc/logohr` holds details.
    # """

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)

        # Seed the documentation buffer.
        self._create_buffer(_LOGOHR_DOC_BUFFER, text=_LOGOHR_DOC)

        # Register the [log] option guards: the configuration is validated on
        # creation and on overwrite (the creation guard does not fire there).
        self.register_buffer_pattern_hook(
            HookPoint.BEFORE_CREATE_BUFFER,
            "log_option_guard",
            _LOG_OPTION_PATTERN,
            _guard_log_option,
        )
        self.register_buffer_pattern_hook(
            HookPoint.BEFORE_UPDATE_BUFFER,
            "log_option_guard_update",
            _LOG_OPTION_PATTERN,
            # The update guard routes to the creation guard with the proposed state.
            lambda bm, old, new, args: _guard_log_option(bm, new, args),
        )

    async def log(
        self,
        channel: str,
        severity: str,
        message: str,
        thread: str | None = None,
    ) -> None:
        """Append an entry to the channel's log stream, honoring its configuration.

        Creates the log buffer, its [log] option buffer, and its [stream] option
        buffer on first use. Entries below the configured severity threshold are
        dropped; entries at or above the alert threshold also notify the agent;
        with terminal enabled the entry is mirrored to the standard logging module.

        The `thread` argument names the owner of the process that produced the
        entry -- the alert target for it. Classes running background work pass
        the owner they captured at setup; callers inside a session omit it and
        the executing thread is used.
        """
        # Normalize the severity -- unknown names are a programming error.
        severity = severity.lower()
        if severity not in _SEVERITY_LEVELS:
            raise ValueError(
                f"Unknown severity '{severity}' -- expected one of {', '.join(_SEVERITIES)}."
            )

        # First use: create the log buffer and its option buffers.
        buffer_name = _log_buffer_name(channel)
        if self.get_buffer(buffer_name) is None:
            await _create_log_buffers(self, channel)

        # Read the channel configuration.
        config = _log_config(self, channel)

        # Resolve the severity threshold -- the default records errors and
        # above only. An unusable entry falls back to the default as well.
        severity_threshold = _SEVERITY_LEVELS.get(
            str(config.get("severity") or "error").lower(), _SEVERITY_LEVELS["error"]
        )

        # Severity filter: entries below the threshold never enter the buffer.
        if _SEVERITY_LEVELS[severity] < severity_threshold:
            return

        # Append the entry -- the stream's append-only hook allows pure appends.
        entry = f"{severity.upper()}: {message}\n"
        result = await self.write_buffer(buffer_name, entry)
        if not result.get("ok"):
            _logger.error(
                f"[log] failed to append to '{buffer_name}': {result.get('error', 'unknown')}"
            )
            return

        # Terminal mirror: emit to the standard logging module for the admin.
        if config.get("terminal"):
            logging.getLogger(f"logohr.{channel}").log(_STDLIB_LEVELS[severity], message)

        # Alert: the owner of the process that produced the entry is notified
        # when an entry at or above the alert threshold is recorded. The
        # threshold defaults to error, so a recorded error notifies the agent
        # that caused it. Anything that blocks the alert simply returns: this
        # is the last step of log().
        alert = config.get("alert") or "error"
        alert_level = _SEVERITY_LEVELS.get(str(alert).lower(), _SEVERITY_LEVELS["error"])
        if _SEVERITY_LEVELS[severity] < alert_level:
            return

        # The target is the owner of the message -- resolved here, where an
        # alert is actually going out. The per-call owner wins over the
        # channel default, and the executing thread is the last fallback.
        target = thread or config.get("thread") or self.get_current_thread_id()
        if target is None:
            _logger.error(
                f"[log] alert on channel '{channel}' has no resolvable thread -- not delivered: "
                f"{severity.upper()}: {message} -- the entry is recorded in '{buffer_name}'"
            )
            return

        # Deliver the alert -- a failing delivery is logged and never breaks
        # the caller.
        prompt = f"Log alert on channel '{channel}': {severity.upper()}: {message}"
        try:
            await self.notify_agent(prompt, persistent_thread_id=target)
        except Exception as e:
            _logger.error(f"[log] alert delivery failed for '{channel}': {e}")

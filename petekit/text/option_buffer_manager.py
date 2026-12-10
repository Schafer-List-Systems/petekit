from __future__ import annotations

import json
import logging
import re
from pathlib import Path
from typing import Any

from .buffer_manager import (
    Buffer,
    BufferManager,
    HookPoint,
)

_logger = logging.getLogger("option_buffer_manager")

_OPTION_BUFFER_PATTERN = re.compile(r"^(.+)\[(.+)\]$")
# Hook-registration pattern for option buffer names -- the bracket content must not contain brackets, or the name would split ambiguously into origin and option.
_OPTION_BUFFER_HOOK_PATTERN = r"^.+\[[^\[\]]+\]$"
_OPTION_BUFFER_DOC_BUFFER = "doc/option_buffers"
_OPTION_BUFFER_DOC = """\
## Option Buffers

Option buffers are subordinate buffers that exist only alongside an origin buffer.
Their names carry a trailing [...]: ORIGIN[option].

## Invariants

- An option buffer may only be created when its origin buffer already exists.
- Dropping an origin buffer automatically drops all its option buffers.

## System Buffers

system:status:buffers  — live listing of all buffers (including option buffers)
"""


# -------------------------------------------------------------------------------------------------------------------- #
# Utils                                                                                                                #
# -------------------------------------------------------------------------------------------------------------------- #


def _origin_name_from_option_buffer_name(name: str) -> str | None:
    """Return the origin buffer name if name is an option buffer (has [...]), else None."""
    match = _OPTION_BUFFER_PATTERN.fullmatch(name)
    if not match:
        return None
    return match.group(1)


def _option_type_from_option_buffer_name(name: str) -> str | None:
    """Return the option type (the content inside [...]) if name is an option buffer, else None."""
    match = _OPTION_BUFFER_PATTERN.fullmatch(name)
    if not match:
        return None
    return match.group(2)


def _read_option_buffer_config(option_buffer_manager: OptionBufferManager, option_buffer_name: str) -> dict[str, Any] | None:
    """Read and parse the JSON config from an option buffer.

    Returns the parsed config dict on success, or None if the buffer is absent,
    empty, or contains invalid JSON.
    """
    # Locate the option buffer by name.
    option_buffer = option_buffer_manager.get_buffer(option_buffer_name)
    if option_buffer is None:
        _logger.error(f"[OptionBufferManager] cannot locate {option_buffer_name}")
        return None

    # Extract the text from the option buffer.
    option_buffer_text = option_buffer.get_text()
    if not option_buffer_text:
        _logger.error(f"[OptionBufferManager] {option_buffer_name} is empty")
        return None

    # Parse the JSON config from the option buffer text.
    try:
        config = json.loads(option_buffer_text)
    except json.JSONDecodeError:
        _logger.error(f"[OptionBufferManager] {option_buffer_name} has invalid JSON")
        return None

    return config


# -------------------------------------------------------------------------------------------------------------------- #
# Hooks                                                                                                                #
# -------------------------------------------------------------------------------------------------------------------- #


def _reject_creation_if_origin_missing(
    buffer_manager: BufferManager,
    buffer: Buffer,
    args: dict[str, Any],
) -> str | None:
    """Pre-create guard: reject option buffer creation if the origin does not exist."""
    origin_name = _origin_name_from_option_buffer_name(buffer.name)
    if origin_name is None:
        return None  # Not an option buffer — allow creation to proceed.

    # Reject if the origin buffer does not exist in the manager.
    if buffer_manager.get_buffer(origin_name) is None:
        # The origin is the requirement: report it on the rejection channel so the
        # second pass re-attempts this option buffer once the origin exists.
        args.setdefault("required_dependencies", []).append(origin_name)
        return (
            f"Cannot create option buffer '{buffer.name}': "
            f"origin buffer '{origin_name}' does not exist."
        )
    return None  # Origin exists — allow creation.


def _register_origin_cascade_drop(
    buffer_manager: BufferManager,
    buffer: Buffer,
    args: dict[str, Any],
) -> None:
    """Post-create hook: register a cascade-drop hook on the origin buffer so the option is dropped when the origin is dropped."""
    origin_name = _origin_name_from_option_buffer_name(buffer.name)
    if origin_name is None:
        _logger.error(f"[_register_origin_cascade_drop] buffer '{buffer.name}' does not match the option buffer pattern — hook should not have been invoked")
        return None  # Not an option buffer — nothing to register.

    # Resolve the origin buffer — it must exist since the pre-create guard passed.
    origin = buffer_manager.get_buffer(origin_name)
    if origin is None:
        _logger.error(f"[_register_origin_cascade_drop] origin '{origin_name}' not found for option buffer '{buffer.name}'")
        return None

    # Capture the full option buffer name in the closure — this is what gets dropped.
    option_name = buffer.name

    async def _cascade_drop_option(
        hook_buffer_manager: BufferManager,
        origin_buffer: Buffer,
        args: dict[str, Any],
    ) -> None:
        """Drop the option buffer when the origin buffer is dropped."""
        if hook_buffer_manager.get_buffer(option_name) is not None:
            await hook_buffer_manager.drop_buffer(option_name)

    # Register the cascade-drop hook on the origin buffer's AFTER_DROP_BUFFER hook point.
    origin.register_hook(
        HookPoint.AFTER_DROP_BUFFER,
        f"option_cascade_{option_name}",
        _cascade_drop_option,
    )


def _declare_origin_dependency(
    buffer_manager: BufferManager,
    new_buffer: Buffer,
    args: dict[str, Any],
) -> None:
    """Post-create/post-update hook: declare the origin buffer as this option buffer's dependency, driving the restore's topological order."""
    origin_name = _origin_name_from_option_buffer_name(new_buffer.name)
    if origin_name is None:
        _logger.error(f"[_declare_origin_dependency] buffer '{new_buffer.name}' does not match the option buffer pattern — hook should not have been invoked")
        return None  # Not an option buffer — nothing to declare.

    # Declare the origin on the shared args -- the buffer manager materializes the accumulated list into the entry's depends_on.
    args.setdefault("dependencies", []).append(origin_name)


class OptionBufferManager(BufferManager):
    """Option buffers (named ORIGIN[option]) always require an existing origin buffer, and are dropped automatically when the origin is dropped. See doc/option_buffers for details."""

    def __init__(self, **kwargs: Any) -> None:
        # Initialize the base buffer manager.
        super().__init__(**kwargs)

        # Seed the schema documentation buffer.
        self._create_buffer(_OPTION_BUFFER_DOC_BUFFER, text=_OPTION_BUFFER_DOC)

        # Register the pattern hooks that enforce the option-buffer/origin invariant.
        self.register_buffer_pattern_hook(
            HookPoint.BEFORE_CREATE_BUFFER,
            "option_buffer_requires_origin",
            _OPTION_BUFFER_HOOK_PATTERN,
            _reject_creation_if_origin_missing,
        )
        self.register_buffer_pattern_hook(
            HookPoint.AFTER_CREATE_BUFFER,
            "option_buffer_cascade_drop",
            _OPTION_BUFFER_HOOK_PATTERN,
            _register_origin_cascade_drop,
        )

        # Declare the origin dependency on create and update for the restore's topological order.
        self.register_buffer_pattern_hook(
            HookPoint.AFTER_CREATE_BUFFER,
            "option_buffer_declare_origin",
            _OPTION_BUFFER_HOOK_PATTERN,
            lambda bm, buffer, args: _declare_origin_dependency(bm, buffer, args),
        )
        self.register_buffer_pattern_hook(
            HookPoint.AFTER_UPDATE_BUFFER,
            "option_buffer_declare_origin",
            _OPTION_BUFFER_HOOK_PATTERN,
            lambda bm, old_buffer, new_buffer, args: _declare_origin_dependency(bm, new_buffer, args),
        )

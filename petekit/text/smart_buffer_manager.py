from __future__ import annotations

import difflib
import functools
import json
import logging
import datetime
import time
from typing import Any
from typing import Callable

from .buffer_manager import (
    Buffer,
    BufferManager,
    HookPoint,
)
from .action import PERSISTENT_THREAD_ID_FIELD, action_dependencies, ensure_action_doc, fire_action, validate_and_prepare_action_config
from .option_buffer_manager import (
    OptionBufferManager,
    _origin_name_from_option_buffer_name,
    _option_type_from_option_buffer_name,
)

from petekit.function.function_caller import FunctionCaller
from petekit.function.function_manager import FunctionManager
from peteos.oap.agentic_object import AgenticObject

from petekit.log.logohr import Logohr

_logger = logging.getLogger("smart_buffer_manager")

_SMART_BUFFER_DOC_BUFFER = "doc/buffer_hooks"

_BEFORE_UPDATE_SUFFIX = "before_update"
_AFTER_UPDATE_SUFFIX = "after_update"
_BEFORE_DROP_SUFFIX = "before_drop"
_AFTER_DROP_SUFFIX = "after_drop"

_SMART_BUFFER_PREFIX = "smart_buffer_manager."

# The name of the reaction dispatch hook registered on the origin buffer.
_DISPATCH_HOOK_NAME = f"{_SMART_BUFFER_PREFIX}action_dispatch"
_SMART_BUFFER_MANAGER_HOOK_NAME = "smart_buffer_manager"
_SMART_BUFFER_HOOK_PATTERN = r"^.+\[(before_update|after_update|before_drop|after_drop)\]$"

_OPTION_TYPE_TO_HOOK_POINT: dict[str, HookPoint] = {
    _BEFORE_UPDATE_SUFFIX: HookPoint.BEFORE_UPDATE_BUFFER,
    _AFTER_UPDATE_SUFFIX: HookPoint.AFTER_UPDATE_BUFFER,
    _BEFORE_DROP_SUFFIX: HookPoint.BEFORE_DROP_BUFFER,
    _AFTER_DROP_SUFFIX: HookPoint.AFTER_DROP_BUFFER,
}


_SMART_BUFFER_DOC = f"""\
## Smart Buffer Manager

The action's shape -- built-in actions, custom functions, and their
creation-time verification -- is documented in `doc/actions`.

You can register reactions on update or drop events that fire on buffers.
Reactions execute before or after the event occurs.
A reaction can reject the event from happening.

You register a reaction by creating an option buffer on the origin buffer.
The four option buffers per origin are `ORIGIN[{_BEFORE_UPDATE_SUFFIX}]`,
`ORIGIN[{_AFTER_UPDATE_SUFFIX}]`, `ORIGIN[{_BEFORE_DROP_SUFFIX}]`, and `ORIGIN[{_AFTER_DROP_SUFFIX}]`.
Each holds a JSON dictionary with one mandatory `action` key: a single
action object or a list of them, fired in order when the event occurs.
The examples below show the shape in place.

### Reaction Types

A reaction is either a **hook function** or a **built-in action**.

#### Hook Function

A named function from the function manager, fired with the action's own
keys as its arguments plus the change context bound to declared
parameters:

```json
{{
  "action": {{
    "name": "my_listener"
  }}
}}
```

The function must be registered in the function manager before use.

#### Built-In Notification

The built-in action `!notify` delivers a prompt to you:

```json
{{
  "action": {{
    "name": "!notify",
    "prompt": "the origin buffer has changed",
    "include_diff": false
  }}
}}
```

- `prompt` -- the notification text delivered to you
- `include_diff` -- default `false`. When `true`, the old and new buffer
  content are diffed and the unified diff is appended to the prompt. The
  diff uses the standard `diff -u` format so additions and deletions are
  clearly visible. Use this when you need to see what exactly changed.
- `persistent_thread_id` -- if omitted, your current conversation receives
  the prompt automatically. Set this only if you know what you are doing --
  `null` redirects the prompt to a fresh ephemeral context; a thread ID
  string redirects it to that specific conversation instead.

#### Built-In Touch

The built-in action `!touch` fires the update hooks of another buffer
without changing its content:

```json
{{
  "action": {{
    "name": "!touch",
    "buffer": "OTHERBUFFER[after_update]"
  }}
}}
```

- `buffer` -- the name of the buffer to touch, defaulting to the origin.
  An empty write on the target fires its update hooks unchanged -- the
  target's own reactions run exactly as if the buffer had been edited.
  Only plain buffers can be touched; streams reject the empty write.

### Behaviour

`{_BEFORE_UPDATE_SUFFIX}` -- pre-update: fires before the origin buffer is updated.
A hook function can inspect the old and new buffers and reject the update.
To reject, the hook function returns an error string -- it is delivered as the
error to whoever attempted the operation, so make it explain why. Return
`None` to allow; a hook that does nothing allows the operation.
You cannot use `!notify` or `!touch` here -- neither has a way to block the event.

`{_AFTER_UPDATE_SUFFIX}`  -- post-update: fires after the origin buffer is updated.
You can use a hook function, `!notify`, or `!touch` here.

`{_BEFORE_DROP_SUFFIX}`   -- pre-drop: fires before the origin buffer is dropped.
A hook function can inspect the buffer and reject the drop.
To reject, the hook function returns an error string -- it is delivered as the
error to whoever attempted the operation, so make it explain why. Return
`None` to allow; a hook that does nothing allows the operation.
You cannot use `!notify` or `!touch` here -- neither has a way to block the event.

`{_AFTER_DROP_SUFFIX}`    -- post-drop: fires after the origin buffer is dropped.
You can use a hook function, `!notify`, or `!touch` here.

### Function Signatures (Hook Function Reactions)

A hook function is called with the action's own keys as its arguments.
The change context binds to declared parameters the action does not
already provide -- declare only what you need:

  - `origin` (`str`)   -- the origin buffer's name; always provided
  - `old_text` (`str`) -- the content before the update; update points only
  - `new_text` (`str`) -- the content after the update; update points only

Every config key in the action must be a declared argument of the
function, every required argument must be covered by the action or the
context, and a declared type hint must match what the machinery passes.
Functions are looked up via the function manager -- register your
function there before referencing it in an option buffer.

### Setup Example

Suppose you have a dashboard view that needs to stay in sync with `MYBUFFER`
and an audit log that must record every change to it.

1. Ensure `update_dashboard` and `log_change` exist in the function manager.
2. Create the option buffer `MYBUFFER[after_update]` with the actions to fire:

```json
{{
  "action": [
    {{"name": "update_dashboard"}},
    {{"name": "log_change"}}
  ]
}}
```

The system fires each action in order on every update of `MYBUFFER`.

You can also attach a notification reaction:

```json
{{
  "action": {{
    "name": "!notify",
    "prompt": "MYBUFFER was updated",
    "trigger_on_noop": false
  }}
}}
```

- `trigger_on_noop` -- default `false`. When `false`, the notification only fires when
  the origin buffer content actually changed. When `true`, the notification fires on
  every update, even if the new content is identical to the old.

To remove a reaction, remove its entry from the option buffer.

SmartBufferManager logs diagnostics to the log channel
`log/smart_buffer_manager` -- errors, warnings, and reaction lifecycle
events. The channel's behavior (severity threshold, agent alerts, terminal
mirror) is configured on `log/smart_buffer_manager[log]`; see `doc/logohr`.
"""


# -------------------------------------------------------------------------------------------------------------------- #
# Utils                                                                                                                #
# -------------------------------------------------------------------------------------------------------------------- #


def _compute_unified_diff(
    old_lines: list[str],
    new_lines: list[str],
    fromfile: str,
    tofile: str,
) -> list[str]:
    """Compute a unified diff between old_lines and new_lines."""
    # Produce the unified diff using difflib with the given file labels.
    result = list(difflib.unified_diff(old_lines, new_lines, fromfile=fromfile, tofile=tofile, lineterm=""))

    # Return the list of diff lines.
    return result


def _make_full_diff(
    diff_lines: list[str],
    max_chars: int,
    new_buffer_name: str,
) -> str | None:
    """Format diff_lines as a fenced diff block if it fits within max_chars."""
    # Guard against an empty diff.
    if not diff_lines:
        return None

    # Join the diff lines and check whether the result fits within max_chars.
    diff_text = "\n".join(diff_lines)
    if len(diff_text) <= max_chars:
        # The diff fits -- wrap it in a fenced Markdown diff block.
        return f"\n\n```diff\n{diff_text}\n```"

    # The diff exceeds the size threshold.
    return None


def _make_opcodes_diff(
    old_lines: list[str],
    new_lines: list[str],
    max_chars: int,
    new_buffer_name: str,
) -> str | None:
    """Format the diff as an opcodes summary if it fits within max_chars."""
    # Guard against empty input.
    if not old_lines or not new_lines:
        return None

    # Compute the sequence matcher opcodes and derive change counts.
    matcher = difflib.SequenceMatcher(None, old_lines, new_lines)
    opcodes = list(matcher.get_opcodes())
    added = sum(j2 - j1 for tag, _, _, j1, j2 in opcodes if tag == "insert")
    removed = sum(i2 - i1 for tag, i1, i2, _, _ in opcodes if tag == "delete")
    changed = sum(min(i2 - i1, j2 - j1) for tag, i1, i2, j1, j2 in opcodes if tag == "replace")

    # Encode only the non-equal opcodes into a compact string.
    opcode_parts = [
        ",".join(str(x) for x in op)
        for op in opcodes
        if op[0] != "equal"
    ]
    opcode_str = "".join(f"[{p}]" for p in opcode_parts)
    text = f"{new_buffer_name} updated +{added} -{removed} ~{changed} opcodes: {opcode_str}"

    # Return the compact form when it fits, or None when it exceeds max_chars.
    if len(text) <= max_chars:
        return f"\n\n{text}"
    return None


def _make_brief_diff(
    old_lines: list[str],
    new_lines: list[str],
    new_buffer_name: str,
) -> str:
    """Format a counts-only brief diff from old_lines and new_lines."""
    # Derive change counts from the sequence matcher opcodes.
    matcher = difflib.SequenceMatcher(None, old_lines, new_lines)
    opcodes = list(matcher.get_opcodes())
    added = sum(j2 - j1 for tag, _, _, j1, j2 in opcodes if tag == "insert")
    removed = sum(i2 - i1 for tag, i1, i2, _, _ in opcodes if tag == "delete")
    changed = sum(min(i2 - i1, j2 - j1) for tag, i1, i2, j1, j2 in opcodes if tag == "replace")

    # Return the brief counts-only summary as a fixed-width string.
    return f"\n\n{new_buffer_name} updated +{added} -{removed} ~{changed}"


def _make_dispatch_hook(option_buffer: Buffer, hook_point: HookPoint) -> Callable:
    """Factory that creates the reaction dispatch hook for a hook point.

    The returned closure matches the hook point's signature and reads the
    option buffer's `action` field fresh at fire time: !notify routes to the
    smart manager's own delivery, everything else through the shared machinery.
    A custom action's returned error string is propagated as the hook's own
    rejection at before hook points -- after hook points cannot reject.
    """
    is_update = hook_point in (HookPoint.BEFORE_UPDATE_BUFFER, HookPoint.AFTER_UPDATE_BUFFER)
    is_before = hook_point in (HookPoint.BEFORE_UPDATE_BUFFER, HookPoint.BEFORE_DROP_BUFFER)

    if is_update:
        async def dispatch_hook(smart_buffer_manager: Any, old_buffer: Buffer, new_buffer: Buffer, args: dict[str, Any]) -> str | None:
            rejection = await _dispatch_reaction(
                smart_buffer_manager,
                option_buffer,
                old_text=old_buffer.get_text() if old_buffer is not None else None,
                new_text=new_buffer.get_text() if new_buffer is not None else None,
            )
            if is_before and rejection:
                return rejection
            return None
    else:
        async def dispatch_hook(smart_buffer_manager: Any, buffer: Buffer, args: dict[str, Any]) -> str | None:
            rejection = await _dispatch_reaction(smart_buffer_manager, option_buffer, old_text=None, new_text=None)
            if is_before and rejection:
                return rejection
            return None

    return dispatch_hook


async def _dispatch_reaction(
    smart_buffer_manager: Any,
    option_buffer: Buffer,
    old_text: str | None,
    new_text: str | None,
) -> str | None:
    """Dispatch the option buffer's `action` field -- a single action or a list.

    !notify routes to the smart manager's own delivery: the include_diff
    change context is smart-manager specific and dies when the notification
    delivery consolidates into the action machinery. Every other action
    dispatches through the shared machinery, with the change context bound
    to the custom function's declared parameters. Returns a custom action's
    rejection string, so a before hook point can block the operation.
    """
    # Read the option buffer content fresh and parse it as JSON.
    try:
        config = json.loads(option_buffer.get_text())
    except json.JSONDecodeError as e:
        await smart_buffer_manager.log("smart_buffer_manager", "error", f"failed to parse option buffer '{option_buffer.name}' as JSON: {e}")
        return

    # Guard: the action field is mandatory -- the validation guarantees it.
    if "action" not in config:
        await smart_buffer_manager.log("smart_buffer_manager", "error", f"'{option_buffer.name}' carries no 'action' field -- nothing to dispatch")
        return
    actions = config["action"]
    if not isinstance(actions, list):
        actions = [actions]

    # The change context the smart manager provides to custom functions.
    origin_name = _origin_name_from_option_buffer_name(option_buffer.name)
    context: dict[str, Any] = {"origin": origin_name}
    if old_text is not None:
        context["old_text"] = old_text
    if new_text is not None:
        context["new_text"] = new_text

    # Dispatch in order: !notify routes to the smart delivery, everything
    # else through the shared machinery. A rejection stops the batch and
    # propagates to the hook point.
    for entry in actions:
        if isinstance(entry, dict) and entry.get("name") == "!notify":
            await _deliver_notify(smart_buffer_manager, entry, origin_name, old_text, new_text)
        else:
            rejection = await fire_action(smart_buffer_manager, entry, origin_name, context=context)
            if rejection:
                return rejection


async def _deliver_notify(
    smart_buffer_manager: Any,
    action: dict[str, Any],
    origin_name: str,
    old_text: str | None,
    new_text: str | None,
) -> None:
    """Deliver a `!notify` action with the smart manager's change context.

    The include_diff key appends a unified diff of the change to the prompt --
    a smart-manager-specific capability that dies when the notification
    delivery consolidates into the action machinery.
    """
    # Skip the notification when the origin buffer content is unchanged --
    # a no-change write carries no new information.
    trigger_on_noop = action.get("trigger_on_noop", False)
    if not trigger_on_noop and old_text is not None and new_text is not None and old_text == new_text:
        _logger.debug(f"[!notify] origin '{origin_name}' content unchanged -- skipping")
        return

    # Extract the prompt -- use a default hint if absent.
    prompt = action.get("prompt")
    if not prompt:
        now = datetime.datetime.now()
        prompt = f"buffer hook fired for [{origin_name}] at {now.strftime('%Y-%m-%d %H:%M:%S')}"

    # Append a unified diff to the prompt when include_diff is true and both
    # texts are available.
    if action.get("include_diff") and old_text is not None and new_text is not None:
        old_lines = old_text.splitlines()
        new_lines = new_text.splitlines()
        fromfile = f"buffer:{origin_name}"
        tofile = f"buffer:{origin_name}"

        # Compute the unified diff and cascade from full diff to opcodes to brief.
        diff_lines = _compute_unified_diff(old_lines, new_lines, fromfile, tofile)

        # Try the full unified diff first -- attach it to the prompt when it fits within the size threshold.
        diff_str = _make_full_diff(diff_lines, BufferManager._MAX_CHUNK_CHARS, origin_name)
        if diff_str is not None:
            prompt = f"{prompt}{diff_str}"
        else:
            # Fall back to the compact opcodes form when the full diff exceeds the threshold.
            opcodes_str = _make_opcodes_diff(old_lines, new_lines, BufferManager._MAX_CHUNK_CHARS, origin_name)
            if opcodes_str is not None:
                prompt = f"{prompt}{opcodes_str}"
            else:
                # Last resort: emit a counts-only brief diff that never exceeds the threshold.
                prompt = f"{prompt}{_make_brief_diff(old_lines, new_lines, origin_name)}"

    # Deliver to the configured conversation, or None if absent.
    try:
        await smart_buffer_manager.notify_agent(prompt, persistent_thread_id=action.get(PERSISTENT_THREAD_ID_FIELD))
    except Exception as exc:
        await smart_buffer_manager.log("smart_buffer_manager", "error", f"failed to notify agent: {exc}")


# -------------------------------------------------------------------------------------------------------------------- #
# Hooks                                                                                                                #
# -------------------------------------------------------------------------------------------------------------------- #


async def before_update_option_buffer(
    smart_buffer_manager: Any,
    old_option_buffer: Buffer | None,
    new_option_buffer: Buffer,
    args: dict[str, Any],
) -> str | None:
    """Validate an option buffer update before it is applied.

    The option buffer carries its action(s) under the `action` key -- a single
    action config or a list of them, validated and prepared by the action
    machinery (the persistent thread ID injection included). Returns an error
    message if validation fails (blocking the update), or None to allow the
    update to proceed.
    """
    # Read the new buffer content for validation.
    new_text = new_option_buffer.get_text()
    if not new_text:
        return  # Empty buffer -- allow.

    # Parse the JSON config.
    try:
        config = json.loads(new_text)
    except json.JSONDecodeError as e:
        return f"[{new_option_buffer.name}] contains malformed JSON: {e} -- rejecting update"

    # The `action` field is the one mandatory key -- the machinery validates
    # the action's shape, injects the persistent thread ID, and verifies the
    # custom function's signature against the context this hook point provides.
    if "action" not in config:
        return f"[{new_option_buffer.name}] action is required -- a single action config or a list of them"

    hook_point = _OPTION_TYPE_TO_HOOK_POINT[_option_type_from_option_buffer_name(new_option_buffer.name)]
    if hook_point in (HookPoint.BEFORE_UPDATE_BUFFER, HookPoint.AFTER_UPDATE_BUFFER):
        context_types = {"origin": "str", "old_text": "str", "new_text": "str"}
    else:
        context_types = {"origin": "str"}

    # A rejected hook reports its requirement set -- the action's function meta buffers.
    prepare_error = validate_and_prepare_action_config(smart_buffer_manager, new_option_buffer, config, config["action"], context_types)
    if prepare_error is not None:
        _declare_hook_dependencies(smart_buffer_manager, new_option_buffer, args, key="required_dependencies")
        return prepare_error
    return None


async def after_drop_origin_buffer(
    buffer_manager: BufferManager,
    origin_buffer: Buffer,
    args: dict[str, Any],
) -> None:
    # Clean up all option buffers.
    for suffix in (_BEFORE_UPDATE_SUFFIX, _AFTER_UPDATE_SUFFIX, _BEFORE_DROP_SUFFIX, _AFTER_DROP_SUFFIX):
        # Get the option buffer.
        option_name = f"{origin_buffer.name}{suffix}"
        option_buffer = buffer_manager.get_buffer(option_name)

        # Guard: skip this suffix if no option buffer exists for it.
        if option_buffer is None:
            await buffer_manager.log("smart_buffer_manager", "error", f"the option buffer '{option_name}' was not found -- skipping")
            continue

        # Unregister the dropped hook from the option buffer.
        # If the hook is still active, dropping the option buffer would trigger after_drop_option_buffer,
        # which in turn would try to update the already-dropped origin buffer -- causing a crash or silent failure.
        # Silencing the hook first breaks that cascade.
        option_buffer.unregister_hook(HookPoint.AFTER_DROP_BUFFER, _SMART_BUFFER_MANAGER_HOOK_NAME)

        # Drop the option buffer.
        buffer_manager.drop_buffer(option_name)


def _declare_hook_dependencies(
    smart_buffer_manager: Any,
    option_buffer: Buffer,
    args: dict[str, Any],
    key: str = "dependencies",
) -> None:
    """Declare the hook buffer's action function dependencies on the shared args -- the buffer manager materializes them into the entry's depends_on."""
    # Read the hook config from the passed buffer -- during create the buffer is not
    # yet in the manager, so a lookup by name would miss it and report nothing.
    try:
        config = json.loads(option_buffer.get_text())
    except json.JSONDecodeError:
        return
    if not isinstance(config, dict):
        return

    # Declare the meta buffers of the action's functions -- the guard resolves them by name, so their meta buffers must restore first.
    hook_action = config.get("action")
    if hook_action:
        args.setdefault(key, []).extend(action_dependencies(hook_action))


async def after_update_option_buffer(
    smart_buffer_manager: Any,
    old_option_buffer: Buffer | None,
    new_option_buffer: Buffer | None,
    args: dict[str, Any],
) -> None:
    """Register the reaction dispatch hook on the origin buffer.

    The dispatch hook reads the option buffer's `action` field fresh at fire
    time, so every creation or update simply overwrites the hook with a fresh
    closure -- no per-reaction diffing is needed.
    """
    # Guard -- validate this is actually a smart option buffer.
    option_buffer_name = (new_option_buffer.name if new_option_buffer is not None else old_option_buffer.name)
    option_type = _option_type_from_option_buffer_name(option_buffer_name)
    if option_type is None:
        await smart_buffer_manager.log("smart_buffer_manager", "error", f"'{option_buffer_name}' is not a smart option buffer")
        return

    # Declare the hook's action function dependencies -- a drop declares nothing, its entry dies with the buffer.
    if new_option_buffer is not None:
        _declare_hook_dependencies(smart_buffer_manager, new_option_buffer, args)

    # Resolve the origin name from the option buffer name.
    origin_name = _origin_name_from_option_buffer_name(option_buffer_name)
    if origin_name is None:
        await smart_buffer_manager.log("smart_buffer_manager", "error", f"cannot derive the origin buffer name from '{option_buffer_name}'")
        return

    # Retrieve the origin buffer -- it must exist for hooks to be registered on it.
    origin_buffer = smart_buffer_manager.get_buffer(origin_name)
    if origin_buffer is None:
        await smart_buffer_manager.log("smart_buffer_manager", "warning", f"the origin buffer '{origin_name}' was not found")
        return

    # Get the hook point on which to register / unregister the dispatch hook.
    hook_point = _OPTION_TYPE_TO_HOOK_POINT[option_type]

    # A dropped option buffer (new is None) unregisters the dispatch hook --
    # the origin must not fire reactions for a config that no longer exists.
    if new_option_buffer is None:
        origin_buffer.unregister_hook(hook_point, _DISPATCH_HOOK_NAME)
        return

    # Register the dispatch hook -- overwritten with a fresh closure on every
    # creation or update of the option buffer.
    origin_buffer.register_hook(
        hook_point,
        _DISPATCH_HOOK_NAME,
        _make_dispatch_hook(new_option_buffer, hook_point),
        overwrite_existing=True,
    )


# onBufferCreatedHook -- apply the new option buffer config to the origin immediately.
async def after_create_option_buffer(
    buffer_manager: BufferManager,
    option_buffer: Buffer,
    args: dict[str, Any],
) -> None:
    # Get the origin buffer to this option buffer.
    origin_name = _origin_name_from_option_buffer_name(option_buffer.name)
    origin_buffer = buffer_manager.get_buffer(origin_name)
    if origin_buffer is None:
        await buffer_manager.log("smart_buffer_manager", "error", f"the origin buffer '{origin_name}' was not found")
        return

    # Register dropped sentinel on origin buffer, which drops the option buffer too.
    origin_buffer.register_hook(
        HookPoint.AFTER_DROP_BUFFER,
        _SMART_BUFFER_MANAGER_HOOK_NAME,
        after_drop_origin_buffer,
    )

    # Seed the initial hooks from the option buffer -- the real args flow through, so the declaration channel reaches the create operation.
    await after_update_option_buffer(buffer_manager, None, option_buffer, args)


# -------------------------------------------------------------------------------------------------------------------- #
# Main Class                                                                                                           #
# -------------------------------------------------------------------------------------------------------------------- #


class SmartBufferManager(FunctionCaller, Logohr, OptionBufferManager, FunctionManager, AgenticObject):
    """I can register hooks (functions) on before or after changes to buffers..
    "doc/buffer_hooks" holds details."""

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)

        # Seed the schema documentation buffer.
        self._create_buffer(_SMART_BUFFER_DOC_BUFFER, text=_SMART_BUFFER_DOC)

        # Seed the canonical actions documentation -- idempotent across hosts.
        ensure_action_doc(self)

        # Register guard on create to validate before the buffer is created.
        self.register_buffer_pattern_hook(
            HookPoint.BEFORE_CREATE_BUFFER,
            _SMART_BUFFER_MANAGER_HOOK_NAME,
            _SMART_BUFFER_HOOK_PATTERN,
            lambda bm, buf, args: before_update_option_buffer(bm, None, buf, args),
            apply_to_existing=True,
        )

        # Register handler to seed and update hooks when the option buffer is created or changed.
        self.register_buffer_pattern_hook(
            HookPoint.AFTER_CREATE_BUFFER,
            _SMART_BUFFER_MANAGER_HOOK_NAME,
            _SMART_BUFFER_HOOK_PATTERN,
            after_create_option_buffer,
            apply_to_existing=True,
        )

        # Register update guard on the option buffer, which checks for valid option buffer schema and existing functions.
        self.register_buffer_pattern_hook(
            HookPoint.BEFORE_UPDATE_BUFFER,
            _SMART_BUFFER_MANAGER_HOOK_NAME,
            _SMART_BUFFER_HOOK_PATTERN,
            before_update_option_buffer,
            apply_to_existing=True,
        )

        # Register update hook on the option buffer, which updates the hooks on the origin buffer.
        self.register_buffer_pattern_hook(
            HookPoint.AFTER_UPDATE_BUFFER,
            _SMART_BUFFER_MANAGER_HOOK_NAME,
            _SMART_BUFFER_HOOK_PATTERN,
            after_update_option_buffer,
            apply_to_existing=True,
        )

        # Register dropped sentinel on the option buffer, which unregisters the hooks from the origin.
        self.register_buffer_pattern_hook(
            HookPoint.AFTER_DROP_BUFFER,
            _SMART_BUFFER_MANAGER_HOOK_NAME,
            _SMART_BUFFER_HOOK_PATTERN,
            lambda bm, buf, args: after_update_option_buffer(bm, buf, None, args),
            apply_to_existing=True,
        )

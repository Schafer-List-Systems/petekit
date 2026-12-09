"""Action machinery for option-buffer actions — one place for validation, preparation, and dispatch.

An action config is a JSON object with a `name` field: a built-in action
(!read, !touch, !notify, !drop) or a custom function known to the manager's
function manager. This module owns the semantics: `validate_and_prepare_action_config`
defines and prepares action configs at creation time, `fire_action` dispatches a
prepared action at fire time, and failures are routed to the owning agent's log
stream with the persistent thread ID targeting the entry.
"""

from __future__ import annotations

import datetime
import inspect
import json
import logging
from typing import TYPE_CHECKING, Any

from .buffer_manager import (
    Buffer,
    _over_size_hint,
)
from petekit.function.function_manager import _meta_buffer_name

if TYPE_CHECKING:
    from .buffer_manager import BufferManager
    from .option_buffer_manager import OptionBufferManager

_logger = logging.getLogger("action")

_ACTION_DOC_BUFFER = "doc/actions"

_ACTION_DOC = """\
## Actions

Actions are attached to buffers and fire when their trigger fires — a cron
schedule, a dashboard click, a graph transition, a buffer update. An action
is a flattened JSON object: `name` selects the built-in action or the
function to fire, the remaining keys are the action's own configuration.

A config carries either a single action or a list of actions — lists fire
in order, and a list is rejected at creation when any of its actions is
invalid.

### The Shape of an Action

Two keys are reserved by the machinery:

- `name` — the built-in action or the function to fire.
- `persistent_thread_id` — set automatically for log routing (see below).

Every other key belongs to the action itself.

### Built-In Actions

- `!read` — reads the origin buffer.
- `!touch` — writes an empty string to a buffer, firing its update hooks
  without changing content.
  - `buffer` — optional. The buffer to touch. Defaults to the origin.
- `!notify` — delivers a notification to the agent.
  - `prompt` — optional. The notification text. If omitted, a default hint
    naming the buffer, its content, and the current date and time is used.
- `!drop` — drops a buffer, running its normal drop hooks and guards.
  - `buffer` — optional. The buffer to drop. Defaults to the origin.

Examples:

```json
{"name": "!touch", "buffer": "other"}
{"name": "!notify", "prompt": "the deploy finished"}
{"name": "!drop"}
```

### Custom Actions

The `name` is a function name string from the FunctionManager. The function
is called with the action's own keys as its arguments — nothing is injected
implicitly. If the function needs context, pass it explicitly:

```json
{"name": "deploy", "buffer_name": "my-script", "verbose": true}
```

The action is verified at creation: every config key must be a declared
argument of the function, every required argument must be covered, and a
declared type hint must match what the machinery passes. Type hints are
optional — parameters without them are accepted as-is.

### Persistent Thread ID

When an action is created, the machinery records the conversation that
created it, so that failures and notifications reach the right agent when
the action fires later — possibly from a background thread. The ID lands at
the top level of the action dict:

- `!notify` requires the ID — a notification without a receiving agent is
  meaningless, so without a running session the update is rejected.
- Every other action skips the ID — the log entry then falls back to the
  executing thread.

### Failures

Action failures are routed to the owning agent's log stream — the alert
threshold notifies the agent, and the persistent thread ID targets the
entry when the action fires outside a session.
"""


def ensure_action_doc(manager: "BufferManager") -> None:
    """Seed the `doc/actions` buffer with the canonical actions documentation.

    Called from the constructor of every class that dispatches through this
    module -- the first construction creates the buffer, later ones skip, so
    the buffer exists as soon as one of the using classes is in the
    inheritance line. The seeding runs before the restore hooks, so the
    canonical text refreshes the persisted buffer on every start.
    """
    if manager.get_buffer(_ACTION_DOC_BUFFER) is None:
        manager._create_buffer(_ACTION_DOC_BUFFER, text=_ACTION_DOC)


# The field name the action machinery injects for log routing -- it lives at
# the top level of every action dict, beside `name`. Validators must accept it
# wherever the machinery produces it.
PERSISTENT_THREAD_ID_FIELD = "persistent_thread_id"

# The keys the machinery owns inside an action dict -- every other key belongs
# to the action itself and reaches a custom function as its arguments.
_RESERVED_ACTION_KEYS = frozenset({"name", PERSISTENT_THREAD_ID_FIELD})

# The built-in actions -- every other name selects a function from the
# manager's function manager and is verified against what the machinery passes.
BUILT_IN_ACTIONS = frozenset({"!read", "!touch", "!notify", "!drop"})


def inject_persistent_thread_id(
    option_buffer_manager: OptionBufferManager,
    config_buffer: Buffer,
    full_config: dict,
    target: dict,
) -> str | None:
    """Resolve the current thread ID, inject it into the target dict, and patch
    the config buffer text with the enriched full_config.

    The target is where the ID lands: the action config itself for custom
    actions (top level, log routing), the action_config for !notify, or the
    reaction config for buffer reactions. The full_config is the buffer's
    complete parsed config -- it contains the target as a nested part, and it
    is what the buffer text is patched with. Returns the injected ID, or None
    when no session is running -- callers keep their own semantics for that
    case (reject for !notify, silently skip elsewhere).
    """
    current_thread_id = option_buffer_manager.get_current_thread_id()
    if current_thread_id is None:
        return None

    # Inject and persist the enriched config before the update commits.
    target["persistent_thread_id"] = current_thread_id
    patched_text = json.dumps(full_config, indent=2) + "\n"
    config_buffer.set_text(patched_text)
    return current_thread_id


def _annotation_name(annotation: Any) -> str | None:
    """Return an annotation's type name, or None when it cannot be interpreted."""
    if isinstance(annotation, str):
        return annotation
    return getattr(annotation, "__name__", None)


def verify_action_signature(
    option_buffer_manager: OptionBufferManager,
    action: dict | list[dict],
    context_types: dict[str, str] | None = None,
) -> str | None:
    """Verify that custom actions can be called with what the host provides.

    Built-in actions are skipped -- the machinery dispatches them itself. For
    every custom action the function must be registered, every config key must
    be a declared argument, every required argument must be covered by the
    config keys or the context, and a declared type hint must match what the
    machinery passes: the context key's declared type, or the type of the
    config value. Unannotated parameters and annotations that cannot be
    interpreted are accepted. Returns None when everything verifies, or an
    error string naming the first violation.
    """
    context_types = context_types or {}

    if isinstance(action, list):
        for entry in action:
            error = verify_action_signature(option_buffer_manager, entry, context_types)
            if error:
                return error
        return None

    if not isinstance(action, dict):
        return f"action config must be a dictionary -- got {type(action).__name__}"

    action_name = action.get("name")
    if not isinstance(action_name, str) or not action_name:
        return f"action config is missing a 'name' field"

    # Built-in actions are dispatched by the machinery itself -- nothing to verify.
    if action_name in BUILT_IN_ACTIONS:
        return None

    # Resolve the function -- an unregistered name fails here instead of at
    # fire time. Managers that cannot resolve functions skip the verification.
    get_function = getattr(option_buffer_manager, "get_function", None)
    if get_function is None:
        return None
    resolved = get_function(action_name)
    if not isinstance(resolved, dict) or not resolved.get("ok"):
        return _error_of(resolved)

    declared = set(resolved["args"])
    required = set(resolved["required_args"])
    config_keys = {key for key in action if key not in _RESERVED_ACTION_KEYS}

    # Name-level: every config key must be declared by the function.
    for key in sorted(config_keys - declared):
        return f"Unknown argument '{key}' for '{action_name}'."

    # Name-level: every required argument must be covered by the config keys
    # or the context.
    provided = config_keys | (set(context_types) & declared)
    missing = required - provided
    if missing:
        return f"Missing required argument '{sorted(missing)[0]}' for '{action_name}'."

    # Type-level: a declared annotation must match what the machinery passes.
    signature = inspect.signature(resolved["callable"])
    for param_name, param in signature.parameters.items():
        if param_name not in action and param_name not in context_types:
            continue  # Not provided -- the required-argument check covers it.
        if param.annotation is inspect.Parameter.empty:
            continue  # Unannotated parameters are accepted as-is.
        annotation_name = _annotation_name(param.annotation)
        if annotation_name is None:
            continue  # Uninterpretable annotations are accepted.
        if param_name in action:
            expected = type(action[param_name]).__name__
        else:
            expected = context_types[param_name]
        if annotation_name != expected:
            return f"parameter '{param_name}' is annotated '{annotation_name}' -- the machinery provides '{expected}'"

    return None


def validate_and_prepare_action_config(
    option_buffer_manager: OptionBufferManager,
    config_buffer: Buffer,
    full_config: dict,
    action: dict | list[dict],
    context_types: dict[str, str] | None = None,
) -> str | None:
    """Validate and prepare an action -- or a list of actions -- for firing.

    An action is a flattened dictionary: `name` selects the built-in or the
    custom function, the remaining keys are the action's own configuration,
    and `persistent_thread_id` is reserved for log routing. The `config_buffer`
    holds the buffer's full config as JSON and `full_config` is its parsed
    form; `action` is a single action dict or a list of them. A list is
    processed in order -- one invalid action rejects the whole batch. When
    this function enriches actions, it writes `full_config` back to
    `config_buffer` to persist the change. Custom actions are verified against
    what the machinery passes -- see `verify_action_signature`; the
    `context_types` declare the context keys the host provides and their
    types.
    Returns None on success or an error string on failure.
    """
    # A list of actions is processed in order -- one invalid action rejects
    # the whole batch.
    if isinstance(action, list):
        for entry in action:
            error = validate_and_prepare_action_config(option_buffer_manager, config_buffer, full_config, entry, context_types)
            if error:
                return error
        return None

    # Reject anything that is not an action dict.
    if not isinstance(action, dict):
        return f"action config must be a dictionary -- got {type(action).__name__}"

    # The name is the one mandatory key -- it selects the built-in or the
    # custom function to fire.
    action_name = action.get("name")
    if not isinstance(action_name, str) or not action_name:
        return f"action config is missing a 'name' field"

    # Inject the persistent thread ID at the top level of the action for log
    # routing -- the action may fire from a background thread where the
    # executing thread cannot be resolved. (!notify requires the ID: a
    # notification without a receiving agent is meaningless. The other
    # actions skip -- their log entries fall back to the executing thread.)
    if PERSISTENT_THREAD_ID_FIELD not in action:
        injected = inject_persistent_thread_id(option_buffer_manager, config_buffer, full_config, action)
        if injected is None and action_name == "!notify":
            return f"[!notify] cannot determine current thread ID -- update rejected (not inside a running session?)"

    # Custom actions are verified against what the machinery passes.
    if action_name not in BUILT_IN_ACTIONS:
        return verify_action_signature(option_buffer_manager, action, context_types)

    return None


def action_dependencies(action: dict | list[dict]) -> list[str]:
    """Collect the meta buffer names of every custom function an action config references.

    Built-in actions depend on nothing beyond the config buffer they fire
    against -- only custom function references resolve to a dependency, by
    the FunctionManager's meta buffer naming convention. The result is
    deduplicated in encounter order.
    """
    # A list of actions is processed in order -- one dependency list per entry.
    if isinstance(action, list):
        dependencies: list[str] = []
        for entry in action:
            for name in action_dependencies(entry):
                if name not in dependencies:
                    dependencies.append(name)
        return dependencies

    # Anything that is not an action dict contributes nothing.
    if not isinstance(action, dict):
        return []

    # Built-in actions are dispatched by the machinery itself -- nothing to declare.
    action_name = action.get("name")
    if not isinstance(action_name, str) or action_name in BUILT_IN_ACTIONS:
        return []

    # Resolve the function reference to its meta buffer -- the buffer whose restoration registers the function.
    return [_meta_buffer_name(action_name)]


async def _do_notify(
    option_buffer_manager: OptionBufferManager,
    action: dict[str, Any],
    origin: str,
) -> str | None:
    """Fire the !notify action for the given flattened action dict.

    Extracts the prompt, resolves the persistent_thread_id, and delivers
    the notification via the option_buffer_manager. Returns an error
    string on failure, None on success.
    """
    # Extract the prompt -- use a default hint if absent.
    prompt = action.get("prompt")
    if not prompt:
        # Build the default: a timestamp header, then the buffer content --
        # full when it fits the max-chunk budget, otherwise a preview plus
        # the over-size guidance so the agent knows what the buffer is about
        # and how to read it in bounded ranges.
        now = datetime.datetime.now()
        timestamp = now.strftime("%Y-%m-%d %H:%M:%S")

        # Read the origin buffer to include its content in the notification.
        buffer = option_buffer_manager.get_buffer(origin)
        if buffer is not None:
            content = buffer.get_text() or ""
        else:
            _logger.error(f"[_do_notify] origin buffer '{origin}' not found")
            content = ""

        header = f"[notification] fired at {timestamp} on buffer '{origin}'"

        # Over budget: a preview plus the buffer manager's own over-size hint
        # -- heaviest lines when few suffice, bucket distribution otherwise.
        if len(content) > option_buffer_manager._MAX_CHUNK_CHARS:
            line_count = len(content.splitlines())
            hint = _over_size_hint(content, 0, line_count, line_count)["error"]
            prompt = (
                f"{header}\n\n"
                f"The buffer content ({len(content)} chars) exceeds the "
                f"{option_buffer_manager._MAX_CHUNK_CHARS}-char budget. Preview:\n\n"
                f"{content[:500]}...\n\n"
                f"Chunk info (help for planning a partial read):\n"
                f"{hint}"
            )
        else:
            prompt = f"{header}\n\n{content}"

    # Extract the persistent_thread_id -- may already be injected.
    persistent_thread_id = action.get(PERSISTENT_THREAD_ID_FIELD)

    # Deliver the notification via the option_buffer_manager.
    try:
        await option_buffer_manager.notify_agent(prompt, persistent_thread_id=persistent_thread_id)
    except Exception as e:
        return f"[!notify] failed to deliver notification: {e}"

    return None


def _error_of(result: Any) -> str:
    """Extract the error message from a tool result dict, or a fallback."""
    return result.get("error", "unknown error") if isinstance(result, dict) else "unknown error"


async def log_agent_error(
    option_buffer_manager: OptionBufferManager,
    message: str,
    thread: str | None = None,
) -> None:
    """Route an agent-caused error to the manager's Logohr channel.

    The manager is a Logohr in every real composition, so the entry lands in
    the log stream and the alert threshold notifies the owning agent -- the
    persistent thread ID targets the entry when the action fires outside a
    session. Falls back to the standard logger for standalone instances.
    """
    # Dispatch to the log channel when the manager carries one.
    log = getattr(option_buffer_manager, "log", None)
    if log is None:
        _logger.error(message)
        return
    await log("option_buffer_manager", "error", message, thread=thread)


async def fire_action(
    option_buffer_manager: OptionBufferManager,
    action: dict[str, Any] | list[dict[str, Any]],
    origin: str,
    context: dict[str, Any] | None = None,
) -> str | None:
    """Fire an action -- or a list of actions, in order -- on the origin buffer.

    The action's `name` selects a built-in action (!read, !touch, !notify,
    !drop) or a custom function via the manager's function manager; the
    remaining keys are the action's own configuration. A custom function
    receives the action's own keys minus the reserved ones as its arguments,
    plus the host's `context` keys bound to declared parameters the config
    does not already cover. A list of actions is dispatched in order, and a
    returned rejection stops the batch. A custom action follows the hook
    contract: a return of None or True allows the operation, any other
    return -- False or an error string -- rejects it, and fire_action
    returns that rejection to the caller; at a before hook point the
    caller blocks the operation with it. Failures are routed to the
    manager's Logohr channel so the owning agent sees his error; the
    persistent thread ID targets the log entry when the action fires
    outside a session. Returns the rejection, or None.
    """
    # A list of actions is dispatched in order -- a rejection stops the
    # batch and propagates to the caller.
    if isinstance(action, list):
        for entry in action:
            rejection = await fire_action(option_buffer_manager, entry, origin, context)
            if rejection:
                return rejection
        return None

    # Route a malformed action config to the agent instead of crashing.
    if not isinstance(action, dict):
        await log_agent_error(option_buffer_manager, f"action config must be a dictionary -- got {type(action).__name__}")
        return

    # Guard against a missing or empty action name.
    action_name = action.get("name")
    if not action_name:
        await log_agent_error(option_buffer_manager, f"action config on '{origin}' has no action name", action.get(PERSISTENT_THREAD_ID_FIELD))
        return

    # Dispatch to a built-in action or treat the action as a custom function name.
    if action_name == "!read":
        result = await option_buffer_manager.read_buffer(origin)
        if not isinstance(result, dict) or not result.get("ok"):
            await log_agent_error(option_buffer_manager, f"!read failed for '{origin}': {_error_of(result)}", action.get(PERSISTENT_THREAD_ID_FIELD))

    elif action_name == "!touch":
        # The buffer to touch comes from the action, defaulting to the origin.
        target = action.get("buffer", origin)

        # Touch: an empty write fires the target's update hooks without changing content.
        result = await option_buffer_manager.write_buffer(target, text="")
        if not isinstance(result, dict) or not result.get("ok"):
            await log_agent_error(option_buffer_manager, f"!touch failed for '{target}': {_error_of(result)}", action.get(PERSISTENT_THREAD_ID_FIELD))

    elif action_name == "!notify":
        error = await _do_notify(option_buffer_manager, action, origin)
        if error:
            await log_agent_error(option_buffer_manager, f"!notify failed for '{origin}': {error}", action.get(PERSISTENT_THREAD_ID_FIELD))

    elif action_name == "!drop":
        # The buffer to drop comes from the action, defaulting to the origin.
        target = action.get("buffer", origin)

        # Drop the target buffer and route a failure to the agent's log stream.
        result = await option_buffer_manager.drop_buffer(target)
        if not isinstance(result, dict) or not result.get("ok"):
            await log_agent_error(option_buffer_manager, f"!drop failed for '{target}': {_error_of(result)}", action.get(PERSISTENT_THREAD_ID_FIELD))

    else:
        # The action's own keys -- minus the reserved ones -- are the custom
        # function's arguments. The host's context keys bind to the function's
        # declared parameters where the config does not already provide them.
        kwargs = {key: value for key, value in action.items() if key not in _RESERVED_ACTION_KEYS}
        if context:
            get_function = getattr(option_buffer_manager, "get_function", None)
            if get_function is not None:
                resolved = get_function(action_name)
                if isinstance(resolved, dict) and resolved.get("ok"):
                    declared = set(resolved["args"])
                    kwargs.update({key: value for key, value in context.items() if key in declared and key not in kwargs})

        # Call the custom action and route a failure to the agent's log stream.
        result = await option_buffer_manager.call_function(action_name, kwargs)
        if not isinstance(result, dict) or not result.get("ok"):
            await log_agent_error(option_buffer_manager, f"custom action '{action_name}' failed for '{origin}': {_error_of(result)}", action.get(PERSISTENT_THREAD_ID_FIELD))
            return None

        # A custom action rejects per the hook contract: any return that is
        # neither None nor True denies the operation -- True and None allow
        # it. The caller decides whether its hook point can block.
        returned = result.get("result")
        if returned is not None and returned is not True:
            return str(returned)
        return None

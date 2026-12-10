from __future__ import annotations

import asyncio
import datetime
import json
import logging
from dataclasses import dataclass
from typing import Any
from typing import Callable

from croniter.croniter import croniter

from peteos.oap.agentic_object import AgenticObject


from petekit.function.function_caller import FunctionCaller
from petekit.text.buffer_manager import Buffer, HookPoint
from petekit.log.logohr import Logohr
from petekit.text.action import (
    action_dependencies,
    ensure_action_doc,
    fire_action,
    validate_and_prepare_action_config,
)
from petekit.text.option_buffer_manager import (
    _origin_name_from_option_buffer_name,
    _read_option_buffer_config,
)


_logger = logging.getLogger("croner")


# -------------------------------------------------------------------------------------------------------------------- #
# Constants                                                                                                          #
# -------------------------------------------------------------------------------------------------------------------- #


_CRONER_DOC_BUFFER = "doc/cron"

_CRONER_DOC = f"""\
## Croner

The Croner attaches time-based actions to any buffer via [timer], [alarm],
[schedule], and [event] option buffers. Create `<buffer-name>[timer]`, `[alarm]`,
`[schedule]`, or `[event]` to schedule a timed action on that buffer. Only one
option buffer per trigger type is allowed per origin buffer.
The action's shape -- built-in actions, custom functions, and their
creation-time verification -- is documented in `doc/actions`.

### Buffer Naming

- `<buffer-name>[timer]`  --  a recurring or one-shot timer
- `<buffer-name>[alarm]`  --  a wall-clock alarm
- `<buffer-name>[schedule]`  --  a crontab-style schedule
- `<buffer-name>[event]`  --  a one-shot event at a date and time

### Creating a Scheduled Action

Create the option buffer on the target buffer to enable the trigger.
The target buffer must exist first. The option buffer holds a flat JSON object
with an `action` -- a single action config or a list of them -- and one trigger
specifier (`timer`, `alarm`, `schedule`, or `event`).

### Trigger Types

`timer`  --  Relative time in seconds. The value is the number of seconds until
the job fires. By default the job fires once and is removed. Set `repeat: true`
to make it a recurring timer:

```json
{{"action": {{"name": "!read"}}, "timer": 60, "repeat": true}}
```

**Warning** -- timers are not persisted across system restarts. When the system
restarts, the timer starts fresh from its original duration -- the intended fire
time is lost. If the exact fire time matters, use `alarm` or `schedule` instead.

`alarm`  --  Wall-clock alarm. The `time` is in 24h format (HH:MM:SS). The alarm
fires daily at that time:

```json
{{"action": {{"name": "!read"}}, "time": "08:00:00"}}
```

`schedule`  --  Crontab-style field matching. Fire when the current datetime matches
all specified fields. **All six fields are required**: `second`, `minute`, `hour`,
`day`, `month`, `weekday`. Each supports: a plain value, `*` (any), `1,3,5` (list),
`1-5` (range), `*/5` (step). `weekday 0 = Sunday`.

```json
{{"action": {{"name": "!read"}}, "second": 0, "minute": 0, "hour": 9, "day": "*", "month": "*", "weekday": 1}}
```

Examples:
- `second: 0, minute: 5`  --  every hour at minute 5, second 0
- `minute: "*/5"`  --  every 5 minutes
- `minute: "1,3,5"`  --  at minute 1, 3, and 5
- `hour: "1-5"`  --  between hours 1 and 5 (inclusive)
- `weekday: 0`  --  Sunday only
- `weekday: 1`  --  Monday only
- `minute: 0, hour: "9-17", weekday: "1-5"`  --  weekdays 9am-5pm, on the hour

`event`  --  Point-in-time event. The `date` (YYYY-MM-DD) and `time` (HH:MM:SS)
are both required. The event fires once at that datetime and the [event] option
buffer is dropped afterwards. The datetime must lie in the future:

```json
{{"action": {{"name": "!notify", "prompt": "it is time"}}, "date": "2026-12-24", "time": "18:00:00"}}
```

### Built-In Actions

The action's `name` can be the name of a custom function from the
FunctionManager, or one of the built-in actions:

- `!read`  --  reads the origin buffer, discarding the result but triggering the read hooks
- `!touch`  --  writes an empty string to the origin buffer, triggering the update hooks
- `!notify`  --  delivers a notification to you -- see `!notify` below
- `!drop`  --  drops a buffer -- see `!drop` below

#### Built-In Action: !notify

Set the action's `name` to `!notify` and provide the notification text via
`prompt`:

```json
{{
  "action": {{
    "name": "!notify",
    "prompt": "the timer has fired",
    "description": "alerts me when the timer fires"
  }}
}}
```

**What it does** -- delivers the prompt text to you when the trigger fires.
If `prompt` was not configured, a default hint naming the buffer, the current
date and time, and the buffer content is used instead.

**Configure it** -- the action holds:

- `prompt` -- optional. The notification text delivered to you.
  If omitted, a default hint is used instead, naming the buffer and the
  current date and time.
- `description` -- optional. A hint explaining why this trigger exists.
- `persistent_thread_id` -- optional. If omitted, the current conversation
  thread is inferred automatically. Set this only if you know what you
  are doing -- a thread ID string redirects the notification to that
  specific conversation instead.

#### Built-In Action: !drop

Set the action's `name` to `!drop` to drop a buffer when the trigger fires:

```json
{{
  "action": {{
    "name": "!drop",
    "buffer": "the buffer to drop"
  }}
}}
```

**What it does** -- calls `drop_buffer` on the target buffer when the
trigger fires, running the normal drop hooks and guards.

**Configure it** -- the action holds:

- `buffer` -- optional. The name of the buffer to drop.
  If omitted, the origin buffer is dropped.

### Custom Action Signature

The action's `name` is a function name string from the FunctionManager. The
function is called with the action's own keys as its arguments -- nothing is
injected implicitly. If the function needs to know which buffer the trigger
is attached to, pass the name explicitly:

```json
{{"action": {{"name": "my_action", "buffer_name": "my-script"}}, "timer": 60}}
```

### Multiple Actions

The `action` field accepts a list of action configs -- they fire in order
when the trigger fires:

```json
{{
  "action": [
    {{"name": "!touch", "buffer": "other"}},
    {{"name": "!notify", "prompt": "done"}}
  ],
  "timer": 60
}}
```

### Deleting a Scheduled Action

Drop the option buffer (`[timer]`, `[alarm]`, or `[schedule]`) to remove the trigger.

### Constraints

- The target buffer must exist before the [timer], [alarm], or [schedule] option buffer can be created.
- Dropping the target buffer automatically drops its option buffers.
- Exactly one trigger key (`timer`, `alarm`, or `schedule`) is required in the JSON.
- The action's `name` must be a function known to the FunctionManager or a built-in action (!notify, !read, !touch, !drop).

Croner logs diagnostics to the log channel `log/croner` -- errors, warnings,
and lifecycle events. The channel's behavior (severity threshold, agent
alerts, terminal mirror) is configured on `log/croner[log]`; see `doc/logohr`.
"""


# -------------------------------------------------------------------------------------------------------------------- #
# Data Classes                                                                                                       #
# -------------------------------------------------------------------------------------------------------------------- #


@dataclass
class _Timer:
    origin: str
    timeout: float | None = None
    repeat: bool = True
    task: asyncio.Task | None = None


@dataclass
class _Alarm:
    origin: str
    timeout: float | None = None
    task: asyncio.Task | None = None


@dataclass
class _Schedule:
    origin: str
    timeout: float | None = None
    task: asyncio.Task | None = None


@dataclass
class _Event:
    origin: str
    timeout: float | None = None
    task: asyncio.Task | None = None


# -------------------------------------------------------------------------------------------------------------------- #
# Utils                                                                                                             #
# -------------------------------------------------------------------------------------------------------------------- #


def _get_timer_timeout(
    config: dict[str, Any],
) -> float | str:
    """Extract the timer interval from the config.

    Returns the interval in seconds on success, or an error string if
    the value is absent or not a positive number.
    """
    # Read the interval from the config.
    interval = config.get("timer", None)

    # Guard against a missing interval.
    if interval is None:
        return "[Croner] timer interval is missing from config"

    # Guard against a non-numeric or non-positive value.
    if not isinstance(interval, (int, float)) or interval <= 0:
        return f"[Croner] timer interval must be a positive number, got {interval!r}"

    # Return the interval as a float.
    return float(interval)


def _get_alarm_timeout(
    config: dict[str, Any],
    origin: str,
) -> float | str:
    """Compute the timeout in seconds until the next alarm fires.

    Reads the time field from the config, combines it with today's date,
    and returns the positive difference in seconds. Returns an error
    string on failure.
    """
    # Parse the wall-clock time from the alarm config -- strptime raises
    # TypeError for non-string values (e.g. JSON null), same rejection.
    time_str = config.get("time", "")
    try:
        fire_time = datetime.datetime.strptime(time_str, "%H:%M:%S").time()
    except (TypeError, ValueError):
        return f"[Croner] invalid time format in [alarm] for {origin}"

    # Compute the target datetime by combining today with the fire time.
    now = datetime.datetime.now()
    target = datetime.datetime.combine(now.date(), fire_time)

    # Compute the timeout as the difference from now to the target.
    timeout = (target - now).total_seconds()
    if timeout < 0:
        timeout += 86400

    return timeout


def _get_schedule_timeout(
    config: dict[str, Any],
    origin: str,
) -> float | str:
    """Compute the timeout in seconds until the next scheduled fire.

    Assembles the crontab fields into an expression, runs it through croniter,
    and returns the interval in seconds until the next match. Returns an
    error string on failure.
    """
    # Assemble the six crontab fields into a cron expression string for croniter.
    # Each field is required -- a missing field is a config error, not a silent default.
    fields = (
        config.get("second"),
        config.get("minute"),
        config.get("hour"),
        config.get("day"),
        config.get("month"),
        config.get("weekday"),
    )
    if None in fields:
        return f"[Croner] schedule config for {origin} is missing one or more required fields (second, minute, hour, day, month, weekday)"
    cron_expr = " ".join(str(f) for f in fields)

    # Use croniter to find the next occurrence from now and compute the timeout.
    try:
        cron = croniter(cron_expr, start_time=datetime.datetime.now(), second_at_beginning=True)
        next_fire = cron.get_next(datetime.datetime)
    except Exception as e:
        return f"[Croner] cannot parse or resolve schedule for {origin}  --  {e}"

    return (next_fire - datetime.datetime.now()).total_seconds()


def _get_event_timeout(
    config: dict[str, Any],
    origin: str,
) -> float | str:
    """Compute the timeout in seconds until the event fires.

    Reads the date (YYYY-MM-DD) and time (HH:MM:SS) fields from the config,
    combines them into the target datetime, and returns the difference in
    seconds from now. An event in the past is a config error. Returns an
    error string on failure.
    """
    # Parse the event date -- both fields are required for a point-in-time
    # event. strptime raises TypeError for non-string values (e.g. JSON null),
    # same rejection as a bad format.
    date_str = config.get("date", "")
    try:
        event_date = datetime.datetime.strptime(date_str, "%Y-%m-%d").date()
    except (TypeError, ValueError):
        return f"[Croner] invalid date format in [event] for {origin} -- expected YYYY-MM-DD"

    # Parse the event time.
    time_str = config.get("time", "")
    try:
        event_time = datetime.datetime.strptime(time_str, "%H:%M:%S").time()
    except (TypeError, ValueError):
        return f"[Croner] invalid time format in [event] for {origin} -- expected HH:MM:SS"

    # Combine into the target datetime and compute the timeout from now.
    target = datetime.datetime.combine(event_date, event_time)
    timeout = (target - datetime.datetime.now()).total_seconds()

    # An event in the past is a config error -- it can never fire.
    if timeout < 0:
        return f"[Croner] event datetime for {origin} is in the past ({target})"

    return timeout


async def _fire_job_action(croner: Croner, job: _Timer | _Alarm | _Schedule | _Event) -> None:
    """Fire the action configured on the job.

    Reads the option buffer config and delegates its `action` field -- a
    single action config or a list of them -- to the action machinery.
    One-shot jobs drop their option buffer afterwards.
    """
    # Determine the trigger type suffix and option buffer name.
    if isinstance(job, _Timer):
        suffix = "[timer]"
    elif isinstance(job, _Alarm):
        suffix = "[alarm]"
    elif isinstance(job, _Event):
        suffix = "[event]"
    else:
        suffix = "[schedule]"
    option_buffer_name = f"{job.origin}{suffix}"

    # Read the option buffer config to get the action.
    config = _read_option_buffer_config(croner, option_buffer_name)
    if config is None:
        return

    # Delegate the dispatch to the generic action machinery.
    await fire_action(croner, config.get("action"), job.origin)

    # Drop one-shot event buffers.
    if isinstance(job, _Timer) and not job.repeat:
        await croner.drop_buffer(f"{job.origin}[timer]")

    # An event fires once -- drop its option buffer so the job is removed.
    if isinstance(job, _Event):
        await croner.drop_buffer(f"{job.origin}[event]")

async def _wait_for(croner: Croner, job: _Timer | _Alarm | _Schedule | _Event) -> None:
    """The event loop for a timer, alarm, or schedule task.

    Sleeps for the job timeout, resets state on normal return, and rearms.
    On cancellation, resets state but does not rearm.
    """
    try:
        # Save the active task reference to guard the reset against race conditions.
        active_task = job.task

        # Sleep until the next fire time.
        await asyncio.sleep(job.timeout or 0)

        # Fire the action as a detached task so cancellation does not interrupt it.
        asyncio.create_task(_fire_job_action(croner, job))

        # On normal return: reset state and rearm.
        job.timeout = None
        job.task = None

        # An event is one-shot by nature -- its option buffer is dropped by
        # _fire_action and the AFTER_DROP hook removes the job.
        if isinstance(job, _Event):
            return

        # Rearm recurring events.
        if not isinstance(job, _Timer) or job.repeat:
            _dispatch_rearm(croner, job)

    except asyncio.CancelledError:
        # On cancellation: reset only if the job still holds the task we started with.
        if job.task is active_task:
            job.timeout = None
            job.task = None


def _start_job_task(croner: Croner, job: _Timer | _Alarm | _Schedule | _Event, timeout: float) -> None:
    """Cancel the job's sleeping task and start a fresh one with the given timeout.

    Cancelling first prevents orphaned tasks: an overwritten task keeps
    sleeping, fires at the stale time, and rearms itself into a duplicate
    that fires every period. The CancelledError guard in _wait_for skips the
    state reset when the cancelled task is no longer the tracked one.
    """
    # Cancel the sleeping task so it cannot fire at the stale time.
    if job.task is not None:
        job.task.cancel()

    # Assign the timeout and schedule the fresh event loop task.
    job.timeout = timeout
    job.task = asyncio.create_task(_wait_for(croner, job))


def _rearm_timer(
    croner: Croner,
    job: _Timer,
) -> str | None:
    """Rearm the timer task from the job object.

    Reads the [timer] config, sets the timeout on the job, and starts a new task.
    Returns an error string on failure, None on success.
    """
    # Read and parse the [timer] config, then abort if unavailable.
    config = _read_option_buffer_config(croner, f"{job.origin}[timer]")
    if config is None:
        return "[Croner] timer config not found"

    # Delegate the interval extraction to the dedicated helper.
    interval_or_error = _get_timer_timeout(config)
    if not isinstance(interval_or_error, float):
        return interval_or_error

    # Cancel any sleeping task and start a fresh one with the new interval.
    _start_job_task(croner, job, interval_or_error)


def _rearm_alarm(
    croner: Croner,
    job: _Alarm,
) -> str | None:
    """Rearm the alarm task from the job object.

    Reads the [alarm] config, computes the timeout until the next fire time, and
    starts a new asyncio task. Returns an error string on failure, None on success.
    """
    # Read and parse the [alarm] config, then abort if unavailable.
    config = _read_option_buffer_config(croner, f"{job.origin}[alarm]")
    if config is None:
        return "[Croner] alarm config not found"

    # Delegate the timeout computation to the dedicated helper.
    timeout_or_error = _get_alarm_timeout(config, job.origin)
    if not isinstance(timeout_or_error, float):
        return timeout_or_error

    # Cancel any sleeping task and start a fresh one with the new timeout.
    _start_job_task(croner, job, timeout_or_error)


def _rearm_schedule(
    croner: Croner,
    job: _Schedule,
) -> str | None:
    """Rearm the schedule task from the job object.

    Reads the [schedule] config, computes the timeout until the next fire time, and
    starts a new asyncio task. Returns an error string on failure, None on success.
    """
    # Read and parse the [schedule] config, then abort if unavailable.
    config = _read_option_buffer_config(croner, f"{job.origin}[schedule]")
    if config is None:
        return "[Croner] schedule config not found"

    # Delegate the timeout computation to the dedicated helper.
    timeout_or_error = _get_schedule_timeout(config, job.origin)
    if not isinstance(timeout_or_error, float):
        return timeout_or_error

    # Cancel any sleeping task and start a fresh one with the new timeout.
    _start_job_task(croner, job, timeout_or_error)


def _rearm_event(
    croner: Croner,
    job: _Event,
) -> str | None:
    """Rearm the event task from the job object.

    Reads the [event] config, computes the timeout until the fire datetime, and
    starts a new asyncio task. Returns an error string on failure, None on success.
    """
    # Read and parse the [event] config, then abort if unavailable.
    config = _read_option_buffer_config(croner, f"{job.origin}[event]")
    if config is None:
        return "[Croner] event config not found"

    # Delegate the timeout computation to the dedicated helper.
    timeout_or_error = _get_event_timeout(config, job.origin)
    if not isinstance(timeout_or_error, float):
        return timeout_or_error

    # Cancel any sleeping task and start a fresh one with the new timeout.
    _start_job_task(croner, job, timeout_or_error)


def _dispatch_rearm(
    croner: Croner,
    job: _Timer | _Alarm | _Schedule | _Event,
) -> str | None:
    """Dispatch to the correct rearm function based on the job type.

    Cancels any already-running task and replaces it with a fresh one.
    Returns an error string if the rearm failed, None on success.
    """
    # Route to the correct rearm function and return any error.
    if isinstance(job, _Timer):
        return _rearm_timer(croner, job)
    if isinstance(job, _Alarm):
        return _rearm_alarm(croner, job)
    if isinstance(job, _Event):
        return _rearm_event(croner, job)
    else:
        return _rearm_schedule(croner, job)


# -------------------------------------------------------------------------------------------------------------------- #
# Buffer hooks                                                                                                      #
# -------------------------------------------------------------------------------------------------------------------- #


async def _reject_job_config(croner: Croner, buffer_name: str, message: str) -> str:
    """Log a job-config rejection to the channel and return it as the guard error."""
    await croner.log("croner", "error", f"{buffer_name}: {message}")
    return message


async def _before_update_timer(
    croner: Croner,
    old_buffer: Buffer | None,
    new_buffer: Buffer,
    args: dict[str, Any],
) -> str | None:
    """Guard the [timer] option buffer against invalid JSON.

    Required: action (string), timer (positive int).
    Optional: repeat (bool).
    """
    # Accept empty buffer as a no-op.
    text = new_buffer.get_text()
    if not text or not text.strip():
        return None

    # Parse the JSON content.
    try:
        job = json.loads(text)
    except json.JSONDecodeError:
        return await _reject_job_config(croner, new_buffer.name, "timer buffer is not valid JSON")

    # Reject non-dict content.
    if not isinstance(job, dict):
        return await _reject_job_config(croner, new_buffer.name, "timer buffer must be a JSON object")

    # The job carries its action(s) under the `action` key -- a single action
    # config or a list of them, validated and prepared by the action machinery.
    if "action" not in job:
        return await _reject_job_config(croner, new_buffer.name, "action is required -- a single action config or a list of them")

    prepare_error = validate_and_prepare_action_config(croner, new_buffer, job, job["action"])
    if prepare_error:
        # A rejected job reports its requirement set -- the origin and the action's function meta buffers.
        _declare_job_dependencies(croner, new_buffer, args, key="required_dependencies")
        return prepare_error

    # Validate the timer interval using the dedicated helper.
    interval_or_error = _get_timer_timeout(job)
    if not isinstance(interval_or_error, float):
        return await _reject_job_config(croner, new_buffer.name, interval_or_error)

    # Reject non-boolean repeat value.
    if job.get("repeat") is not None and not isinstance(job["repeat"], bool):
        return "repeat must be a boolean"

    # Reject any unknown top-level key -- the trigger fields and the `action`
    # field are all the job owns; everything inside the action is the action
    # machinery's business.
    valid_fields = {"action", "timer", "repeat"}
    unknown = {k for k in job if k not in valid_fields}
    if unknown:
        return f"timer has unknown fields: {', '.join(sorted(unknown))}"

    return None


async def _before_update_alarm(
    croner: Croner,
    old_buffer: Buffer | None,
    new_buffer: Buffer,
    args: dict[str, Any],
) -> str | None:
    """Guard the [alarm] option buffer against invalid JSON.

    Required: action (string), time (string HH:MM:SS).
    """
    # Accept empty buffer as a no-op.
    text = new_buffer.get_text()
    if not text or not text.strip():
        return None

    # Parse the JSON content.
    try:
        job = json.loads(text)
    except json.JSONDecodeError:
        return await _reject_job_config(croner, new_buffer.name, "alarm buffer is not valid JSON")

    # Reject non-dict content.
    if not isinstance(job, dict):
        return await _reject_job_config(croner, new_buffer.name, "alarm buffer must be a JSON object")

    # The job carries its action(s) under the `action` key -- a single action
    # config or a list of them, validated and prepared by the action machinery.
    if "action" not in job:
        return await _reject_job_config(croner, new_buffer.name, "action is required -- a single action config or a list of them")

    prepare_error = validate_and_prepare_action_config(croner, new_buffer, job, job["action"])
    if prepare_error:
        # A rejected job reports its requirement set -- the origin and the action's function meta buffers.
        _declare_job_dependencies(croner, new_buffer, args, key="required_dependencies")
        return prepare_error

    # Validate the alarm time using the dedicated helper.
    origin = new_buffer.name.removesuffix("[alarm]")
    timeout_or_error = _get_alarm_timeout(job, origin)
    if not isinstance(timeout_or_error, float):
        return await _reject_job_config(croner, new_buffer.name, timeout_or_error)

    # Reject any unknown top-level key -- the trigger fields and the `action`
    # field are all the job owns; everything inside the action is the action
    # machinery's business.
    # A date field is deliberately absent: the alarm fires daily at its
    # wall-clock time -- a point-in-time fire is what [event] is for.
    valid_fields = {"action", "time"}
    unknown = {k for k in job if k not in valid_fields}
    if unknown:
        return f"alarm has unknown fields: {', '.join(sorted(unknown))}"

    return None


async def _before_update_schedule(
    croner: Croner,
    old_buffer: Buffer | None,
    new_buffer: Buffer,
    args: dict[str, Any],
) -> str | None:
    """Guard the [schedule] option buffer against invalid JSON.

    Required: action (string), crontab fields (second, minute, hour, day, month, weekday).
    All fields must be '*' or a non-negative integer.
    """
    # Accept empty buffer as a no-op.
    text = new_buffer.get_text()
    if not text or not text.strip():
        return None

    # Parse the JSON content.
    try:
        job = json.loads(text)
    except json.JSONDecodeError:
        return await _reject_job_config(croner, new_buffer.name, "schedule buffer is not valid JSON")

    # Reject non-dict content.
    if not isinstance(job, dict):
        return await _reject_job_config(croner, new_buffer.name, "schedule buffer must be a JSON object")

    # The job carries its action(s) under the `action` key -- a single action
    # config or a list of them, validated and prepared by the action machinery.
    if "action" not in job:
        return await _reject_job_config(croner, new_buffer.name, "action is required -- a single action config or a list of them")

    prepare_error = validate_and_prepare_action_config(croner, new_buffer, job, job["action"])
    if prepare_error:
        # A rejected job reports its requirement set -- the origin and the action's function meta buffers.
        _declare_job_dependencies(croner, new_buffer, args, key="required_dependencies")
        return prepare_error

    # Validate the crontab fields using the dedicated helper.
    origin = new_buffer.name.removesuffix("[schedule]")
    timeout_or_error = _get_schedule_timeout(job, origin)
    if not isinstance(timeout_or_error, float):
        return await _reject_job_config(croner, new_buffer.name, timeout_or_error)

    # Reject any unknown top-level key -- the trigger fields and the `action`
    # field are all the job owns; everything inside the action is the action
    # machinery's business.
    valid_fields = {"action", "second", "minute", "hour", "day", "month", "weekday"}
    unknown = {k for k in job if k not in valid_fields}
    if unknown:
        return f"schedule has unknown fields: {', '.join(sorted(unknown))}"

    return None


async def _before_update_event(
    croner: Croner,
    old_buffer: Buffer | None,
    new_buffer: Buffer,
    args: dict[str, Any],
) -> str | None:
    """Guard the [event] option buffer against invalid JSON.

    Required: action (string), date (string YYYY-MM-DD), time (string HH:MM:SS).
    The event datetime must lie in the future.
    """
    # Accept empty buffer as a no-op.
    text = new_buffer.get_text()
    if not text or not text.strip():
        return None

    # Parse the JSON content.
    try:
        job = json.loads(text)
    except json.JSONDecodeError:
        return await _reject_job_config(croner, new_buffer.name, "event buffer is not valid JSON")

    # Reject non-dict content.
    if not isinstance(job, dict):
        return await _reject_job_config(croner, new_buffer.name, "event buffer must be a JSON object")

    # The job carries its action(s) under the `action` key -- a single action
    # config or a list of them, validated and prepared by the action machinery.
    if "action" not in job:
        return await _reject_job_config(croner, new_buffer.name, "action is required -- a single action config or a list of them")

    prepare_error = validate_and_prepare_action_config(croner, new_buffer, job, job["action"])
    if prepare_error:
        # A rejected job reports its requirement set -- the origin and the action's function meta buffers.
        _declare_job_dependencies(croner, new_buffer, args, key="required_dependencies")
        return prepare_error

    # Validate the event datetime using the dedicated helper.
    origin = new_buffer.name.removesuffix("[event]")
    timeout_or_error = _get_event_timeout(job, origin)
    if not isinstance(timeout_or_error, float):
        return await _reject_job_config(croner, new_buffer.name, timeout_or_error)

    # Reject any unknown top-level key -- the trigger fields and the `action`
    # field are all the job owns; everything inside the action is the action
    # machinery's business.
    valid_fields = {"action", "date", "time"}
    unknown = {k for k in job if k not in valid_fields}
    if unknown:
        return f"event has unknown fields: {', '.join(sorted(unknown))}"

    return None


def _declare_job_dependencies(
    croner: Croner,
    option_buffer: Buffer,
    args: dict[str, Any],
    key: str = "dependencies",
) -> None:
    """Declare the job's origin and action function dependencies on the shared args -- the buffer manager materializes them into the entry's depends_on."""
    # Derive the origin buffer name from the job option buffer name -- the job's action fires against it.
    origin_name = _origin_name_from_option_buffer_name(option_buffer.name)
    if origin_name is None:
        _logger.error(f"[_declare_job_dependencies] buffer '{option_buffer.name}' does not match the option buffer pattern — hook should not have been invoked")
        return

    # Declare the origin -- the Croner is not an OptionBufferManager, so no other hook declares this edge.
    args.setdefault(key, []).append(origin_name)

    # Read the job config from the passed buffer -- during create the buffer is not
    # yet in the manager, so a lookup by name would miss it and report nothing.
    try:
        job_config = json.loads(option_buffer.get_text())
    except json.JSONDecodeError:
        return
    if not isinstance(job_config, dict):
        return

    # Declare the meta buffers of the action's functions -- the guard resolves them by name, so their meta buffers must restore first.
    job_action = job_config.get("action")
    if job_action:
        args.setdefault(key, []).extend(action_dependencies(job_action))


async def _after_update_timer(
    croner: Croner,
    old_buffer: Buffer | None,
    new_buffer: Buffer,
    args: dict[str, Any],
) -> None:
    """Called after a [timer] buffer is created or updated.

    Creates the job if absent, then rearms it.
    """
    # Declare the job's dependencies.
    _declare_job_dependencies(croner, new_buffer, args)

    # Derive the origin buffer name from the timer option buffer name.
    origin = new_buffer.name.removesuffix("[timer]")

    # Create the timer job if absent, or fetch the existing one.
    if origin not in croner._cron_timers:
        timer_job = _Timer(origin=origin)
        croner._cron_timers[origin] = timer_job
    else:
        timer_job = croner._cron_timers[origin]

    # Keep the job repeat flag in sync with the current buffer config.
    timer_config = _read_option_buffer_config(croner, new_buffer.name)
    if timer_config is None:
        return

    # Apply the repeat flag from the timer config to the job.
    timer_job.repeat = timer_config.get("repeat", False)

    # Rearm the timer job.
    error = _dispatch_rearm(croner, timer_job)
    if error:
        await croner.log("croner", "error", f"failed to rearm the job for '{origin}': {error}")


async def _after_update_alarm(
    croner: Croner,
    old_buffer: Buffer | None,
    new_buffer: Buffer,
    args: dict[str, Any],
) -> None:
    """Called after an [alarm] buffer is created or updated.

    Creates the job if absent, then rearms it.
    """
    # Declare the job's dependencies.
    _declare_job_dependencies(croner, new_buffer, args)

    # Derive the origin buffer name from the alarm option buffer name.
    origin = new_buffer.name.removesuffix("[alarm]")

    # Create the alarm job if it does not yet exist in the dictionary.
    if origin not in croner._cron_alarms:
        croner._cron_alarms[origin] = _Alarm(origin=origin)

    # Rearm the alarm job.
    error = _dispatch_rearm(croner, croner._cron_alarms[origin])
    if error:
        await croner.log("croner", "error", f"failed to rearm the job for '{origin}': {error}")


async def _after_update_schedule(
    croner: Croner,
    old_buffer: Buffer | None,
    new_buffer: Buffer,
    args: dict[str, Any],
) -> None:
    """Called after a [schedule] buffer is created or updated.

    Creates the job if absent, then rearms it.
    """
    # Declare the job's dependencies.
    _declare_job_dependencies(croner, new_buffer, args)

    # Derive the origin buffer name from the schedule option buffer name.
    origin = new_buffer.name.removesuffix("[schedule]")

    # Create the schedule job if it does not yet exist in the dictionary.
    if origin not in croner._cron_schedules:
        croner._cron_schedules[origin] = _Schedule(origin=origin)

    # Rearm the schedule job.
    error = _dispatch_rearm(croner, croner._cron_schedules[origin])
    if error:
        await croner.log("croner", "error", f"failed to rearm the job for '{origin}': {error}")


async def _after_update_event(
    croner: Croner,
    old_buffer: Buffer | None,
    new_buffer: Buffer,
    args: dict[str, Any],
) -> None:
    """Called after an [event] buffer is created or updated.

    Creates the job if absent, then rearms it.
    """
    # Declare the job's dependencies.
    _declare_job_dependencies(croner, new_buffer, args)

    # Derive the origin buffer name from the event option buffer name.
    origin = new_buffer.name.removesuffix("[event]")

    # Create the event job if it does not yet exist in the dictionary.
    if origin not in croner._cron_events:
        croner._cron_events[origin] = _Event(origin=origin)

    # Rearm the event job.
    error = _dispatch_rearm(croner, croner._cron_events[origin])
    if error:
        await croner.log("croner", "error", f"failed to rearm the job for '{origin}': {error}")


async def _after_drop_cron(
    croner: Croner,
    old_buffer: Buffer,
    args: dict[str, Any],
) -> None:
    """Cancel and remove the task when the option buffer is dropped.

    Extracts the trigger type from the dropped buffer name ([timer], [alarm], or
    [schedule]), looks up the corresponding task in the dictionaries, cancels it,
    and removes the entry.
    """
    # Determine which trigger type this is and select the correct task dictionary.
    if old_buffer.name.endswith("[timer]"):
        tasks = croner._cron_timers
    elif old_buffer.name.endswith("[alarm]"):
        tasks = croner._cron_alarms
    elif old_buffer.name.endswith("[schedule]"):
        tasks = croner._cron_schedules
    elif old_buffer.name.endswith("[event]"):
        tasks = croner._cron_events
    else:
        return

    # Derive the origin buffer name by stripping the exact trigger suffix.
    if old_buffer.name.endswith("[timer]"):
        origin = old_buffer.name.removesuffix("[timer]")
    elif old_buffer.name.endswith("[alarm]"):
        origin = old_buffer.name.removesuffix("[alarm]")
    elif old_buffer.name.endswith("[event]"):
        origin = old_buffer.name.removesuffix("[event]")
    else:
        origin = old_buffer.name.removesuffix("[schedule]")

    # Cancel the running task and remove the entry from the dictionary.
    entry = tasks.get(origin)
    if entry is not None and entry.task is not None:
        entry.task.cancel()
    tasks.pop(origin, None)


# -------------------------------------------------------------------------------------------------------------------- #
# Croner                                                                                                              #
# -------------------------------------------------------------------------------------------------------------------- #


class Croner(FunctionCaller, Logohr, AgenticObject):
    """I can set up timers, alarms and schedule events on buffers.
    The doc/cron buffer holds the details."""

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)

        # Per-origin task dictionaries keyed by origin buffer name.
        self._cron_timers: dict[str, _Timer] = {}
        self._cron_alarms: dict[str, _Alarm] = {}
        self._cron_schedules: dict[str, _Schedule] = {}
        self._cron_events: dict[str, _Event] = {}

        # Seed the doc buffer with the module documentation.
        self._create_buffer(_CRONER_DOC_BUFFER, text=_CRONER_DOC)

        # Seed the canonical actions documentation -- idempotent across hosts.
        ensure_action_doc(self)

        # Register per-trigger validation hooks for update and create.
        # CREATE fires 3 args (bm, new_buffer, args) but UPDATE needs 4 (bm, old, new, args).
        # The lambda bridges the gap by inserting None for old_buffer.
        # First register the timer guard hooks on [timer] buffers.
        self.register_buffer_pattern_hook(
            HookPoint.BEFORE_UPDATE_BUFFER,
            "timer_guard",
            r"^.+\[timer\]$",
            _before_update_timer,
            apply_to_existing=True,
        )
        self.register_buffer_pattern_hook(
            HookPoint.BEFORE_CREATE_BUFFER,
            "timer_guard",
            r"^.+\[timer\]$",
            lambda bm, new_buffer, args: _before_update_timer(bm, None, new_buffer, args),
            apply_to_existing=True,
        )

        # Then register the alarm guard hooks on [alarm] buffers.
        self.register_buffer_pattern_hook(
            HookPoint.BEFORE_UPDATE_BUFFER,
            "alarm_guard",
            r"^.+\[alarm\]$",
            _before_update_alarm,
            apply_to_existing=True,
        )
        self.register_buffer_pattern_hook(
            HookPoint.BEFORE_CREATE_BUFFER,
            "alarm_guard",
            r"^.+\[alarm\]$",
            lambda bm, new_buffer, args: _before_update_alarm(bm, None, new_buffer, args),
            apply_to_existing=True,
        )

        # Finally register the schedule guard hooks on [schedule] buffers.
        self.register_buffer_pattern_hook(
            HookPoint.BEFORE_UPDATE_BUFFER,
            "schedule_guard",
            r"^.+\[schedule\]$",
            _before_update_schedule,
            apply_to_existing=True,
        )
        self.register_buffer_pattern_hook(
            HookPoint.BEFORE_CREATE_BUFFER,
            "schedule_guard",
            r"^.+\[schedule\]$",
            lambda bm, new_buffer, args: _before_update_schedule(bm, None, new_buffer, args),
            apply_to_existing=True,
        )

        # Then register the event guard hooks on [event] buffers.
        self.register_buffer_pattern_hook(
            HookPoint.BEFORE_UPDATE_BUFFER,
            "event_guard",
            r"^.+\[event\]$",
            _before_update_event,
            apply_to_existing=True,
        )
        self.register_buffer_pattern_hook(
            HookPoint.BEFORE_CREATE_BUFFER,
            "event_guard",
            r"^.+\[event\]$",
            lambda bm, new_buffer, args: _before_update_event(bm, None, new_buffer, args),
            apply_to_existing=True,
        )

        # Register the after-update hooks for timer, alarm, and schedule to start or
        # restart the respective tasks when the option buffer is written.
        # First register the timer after-update hooks.
        self.register_buffer_pattern_hook(
            HookPoint.AFTER_UPDATE_BUFFER,
            "after_timer",
            r"^.+\[timer\]$",
            _after_update_timer,
            apply_to_existing=True,
        )
        self.register_buffer_pattern_hook(
            HookPoint.AFTER_CREATE_BUFFER,
            "after_timer",
            r"^.+\[timer\]$",
            lambda bm, new_buffer, args: _after_update_timer(bm, None, new_buffer, args),
            apply_to_existing=True,
        )

        # Then register the alarm after-update hooks.
        self.register_buffer_pattern_hook(
            HookPoint.AFTER_UPDATE_BUFFER,
            "after_alarm",
            r"^.+\[alarm\]$",
            _after_update_alarm,
            apply_to_existing=True,
        )
        self.register_buffer_pattern_hook(
            HookPoint.AFTER_CREATE_BUFFER,
            "after_alarm",
            r"^.+\[alarm\]$",
            lambda bm, new_buffer, args: _after_update_alarm(bm, None, new_buffer, args),
            apply_to_existing=True,
        )

        # Finally register the schedule after-update hooks.
        self.register_buffer_pattern_hook(
            HookPoint.AFTER_UPDATE_BUFFER,
            "after_schedule",
            r"^.+\[schedule\]$",
            _after_update_schedule,
            apply_to_existing=True,
        )
        self.register_buffer_pattern_hook(
            HookPoint.AFTER_CREATE_BUFFER,
            "after_schedule",
            r"^.+\[schedule\]$",
            lambda bm, new_buffer, args: _after_update_schedule(bm, None, new_buffer, args),
            apply_to_existing=True,
        )

        # Then register the event after-update hooks.
        self.register_buffer_pattern_hook(
            HookPoint.AFTER_UPDATE_BUFFER,
            "after_event",
            r"^.+\[event\]$",
            _after_update_event,
            apply_to_existing=True,
        )
        self.register_buffer_pattern_hook(
            HookPoint.AFTER_CREATE_BUFFER,
            "after_event",
            r"^.+\[event\]$",
            lambda bm, new_buffer, args: _after_update_event(bm, None, new_buffer, args),
            apply_to_existing=True,
        )

        # Cancel and remove the task when the option buffer is dropped.
        # One shared hook inspects the buffer name to determine the trigger type.
        self.register_buffer_pattern_hook(
            HookPoint.AFTER_DROP_BUFFER,
            "after_drop_cron",
            r"^.+\[(timer|alarm|schedule|event)\]$",
            _after_drop_cron,
            apply_to_existing=True,
        )


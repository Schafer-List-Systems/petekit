"""Unit tests for OptionBufferManager."""

from __future__ import annotations

import json
import shutil
import uuid

import pytest
from unittest.mock import AsyncMock, MagicMock

from petekit.function.function_caller import FunctionCaller
from petekit.text.buffer_manager import Buffer, BufferEntry, HookPoint
from petekit.text.action import (
    _do_notify,
    fire_action,
)
from petekit.text.action import (
    _do_notify,
    fire_action,
    validate_and_prepare_action_config,
    verify_action_signature,
)
from petekit.text.option_buffer_manager import (
    OptionBufferManager,
    _option_type_from_option_buffer_name,
    _origin_name_from_option_buffer_name,
    _read_option_buffer_config,
    _reject_creation_if_origin_missing,
    _register_origin_cascade_drop,
)


class TestOriginNameFromOption:
    def test_returns_origin_for_valid_option_buffer(self):
        result = _origin_name_from_option_buffer_name("STREAM[notifications]")
        assert result == "STREAM"

    def test_returns_origin_with_special_characters(self):
        result = _origin_name_from_option_buffer_name("system:log[notes]")
        assert result == "system:log"

    def test_returns_origin_with_nested_brackets(self):
        result = _origin_name_from_option_buffer_name("STREAM[notifications][more]")
        assert result == "STREAM[notifications]"

    def test_returns_none_for_plain_buffer(self):
        result = _origin_name_from_option_buffer_name("STREAM")
        assert result is None

    def test_returns_none_for_empty_brackets(self):
        result = _origin_name_from_option_buffer_name("STREAM[]")
        # Empty brackets [] do not match the option buffer pattern (requires 1+ chars inside brackets).
        assert result is None


class TestOptionNameFromOption:
    def test_returns_option_name_for_valid_option_buffer(self):
        result = _option_type_from_option_buffer_name("STREAM[notifications]")
        assert result == "notifications"

    def test_returns_option_name_with_special_characters(self):
        result = _option_type_from_option_buffer_name("system:log[notes]")
        assert result == "notes"

    def test_returns_option_name_with_nested_brackets(self):
        result = _option_type_from_option_buffer_name("STREAM[notifications][more]")
        assert result == "more"

    def test_returns_none_for_plain_buffer(self):
        result = _option_type_from_option_buffer_name("STREAM")
        assert result is None

    def test_returns_none_for_empty_brackets(self):
        result = _option_type_from_option_buffer_name("STREAM[]")
        # Empty brackets [] do not match the option buffer pattern — returns None.
        assert result is None


class TestRejectCreationIfOriginMissing:
    def test_allows_creation_of_plain_buffer(self):
        buffer_manager = MagicMock()
        buffer = MagicMock()
        buffer.name = "STREAM"
        result = _reject_creation_if_origin_missing(buffer_manager, buffer, {})
        assert result is None  # None means allowed

    def test_blocks_creation_when_origin_does_not_exist(self):
        buffer_manager = MagicMock()
        buffer_manager.get_buffer.return_value = None
        buffer = MagicMock()
        buffer.name = "STREAM[notifications]"

        result = _reject_creation_if_origin_missing(buffer_manager, buffer, {})

        assert result is not None
        assert "origin buffer 'STREAM' does not exist" in result

    def test_allows_creation_when_origin_exists(self):
        buffer_manager = MagicMock()
        buffer_manager.get_buffer.return_value = MagicMock()  # Origin exists
        buffer = MagicMock()
        buffer.name = "STREAM[notifications]"

        result = _reject_creation_if_origin_missing(buffer_manager, buffer, {})

        assert result is None  # None means allowed

    def test_allows_chain_option_when_intermediate_option_exists(self):
        # STREAM[notifications] is the origin; STREAM[notifications][more] is the chain option.
        # When the pre-create guard fires for STREAM[notifications][more],
        # the origin STREAM[notifications] already exists in _buffers, so creation is allowed.
        buffer_manager = MagicMock()
        buffer_manager.get_buffer.return_value = MagicMock()  # STREAM[notifications] exists
        buffer = MagicMock()
        buffer.name = "STREAM[notifications][more]"

        result = _reject_creation_if_origin_missing(buffer_manager, buffer, {})

        # The origin "STREAM[notifications]" IS in _buffers (as an option buffer).
        # Therefore creation of STREAM[notifications][more] is allowed.
        assert result is None

    def test_blocks_chain_option_when_intermediate_option_missing(self):
        # STREAM[notifications][more] creation is proposed but STREAM[notifications] is gone.
        buffer_manager = MagicMock()
        buffer_manager.get_buffer.return_value = None  # Origin doesn't exist
        buffer = MagicMock()
        buffer.name = "STREAM[notifications][more]"

        result = _reject_creation_if_origin_missing(buffer_manager, buffer, {})

        assert result is not None
        assert "origin buffer 'STREAM[notifications]' does not exist" in result


class TestRegisterOriginCascadeDrop:
    def test_logs_error_when_buffer_name_not_option_buffer(self, monkeypatch):
        buffer_manager = MagicMock()
        buffer = MagicMock()
        buffer.name = "STREAM"  # Not an option buffer

        errors = []
        def capture_error(msg):
            errors.append(msg)
        import petekit.text.option_buffer_manager as obm_module
        monkeypatch.setattr(obm_module._logger, "error", capture_error)

        _register_origin_cascade_drop(buffer_manager, buffer, {})

        assert len(errors) == 1
        assert "does not match the option buffer pattern" in errors[0]

    def test_logs_error_when_origin_buffer_not_found(self, monkeypatch):
        buffer_manager = MagicMock()
        buffer_manager.get_buffer.return_value = None
        buffer = MagicMock()
        buffer.name = "STREAM[notifications]"

        errors = []
        def capture_error(msg):
            errors.append(msg)
        import petekit.text.option_buffer_manager as obm_module
        monkeypatch.setattr(obm_module._logger, "error", capture_error)

        _register_origin_cascade_drop(buffer_manager, buffer, {})

        assert len(errors) == 1
        assert "origin 'STREAM' not found" in errors[0]

    async def test_registers_cascade_drop_hook_on_origin(self):
        buffer_manager = MagicMock()
        origin_mock = MagicMock()
        buffer_manager.get_buffer.return_value = origin_mock
        buffer = MagicMock()
        buffer.name = "STREAM[notifications]"

        _register_origin_cascade_drop(buffer_manager, buffer, {})

        # Verify register_hook was called on the origin buffer.
        origin_mock.register_hook.assert_called_once()
        call_args = origin_mock.register_hook.call_args
        hook_point = call_args[0][0]
        hook_name = call_args[0][1]
        hook_fn = call_args[0][2]

        # Check the hook point is AFTER_DROP_BUFFER.
        assert hook_point == HookPoint.AFTER_DROP_BUFFER

        # Check the hook name embeds the option buffer name.
        assert "STREAM[notifications]" in hook_name

        # Invoke the registered hook -- it is async and must be awaited, and the
        # cascade drop itself is an awaitable call on the manager.
        buffer_manager.reset_mock()
        buffer_manager.get_buffer.side_effect = lambda name: (
            MagicMock() if name == "STREAM[notifications]" else None
        )
        buffer_manager.drop_buffer = AsyncMock()
        await hook_fn(buffer_manager, origin_mock, {})
        buffer_manager.drop_buffer.assert_awaited_once_with("STREAM[notifications]")

    def test_does_not_drop_when_option_buffer_already_gone(self):
        buffer_manager = MagicMock()
        origin_mock = MagicMock()
        buffer = MagicMock()
        buffer.name = "STREAM[notifications]"

        # Origin buffer "STREAM" is found, but the option buffer is already gone.
        # The side_effect makes get_buffer("STREAM[notifications]") return None (already dropped).
        def get_buffer_mock(name):
            if name == "STREAM":
                return origin_mock
            return None  # Option already gone
        buffer_manager.get_buffer.side_effect = get_buffer_mock

        _register_origin_cascade_drop(buffer_manager, buffer, {})

        registered_hook_fn = origin_mock.register_hook.call_args[0][2]
        buffer_manager.drop_buffer.reset_mock()
        registered_hook_fn(buffer_manager, origin_mock, {})

        # drop_buffer should not have been called since the option is already gone.
        buffer_manager.drop_buffer.assert_not_called()

    async def test_cascade_is_one_hop_not_recursive(self):
        # Verify that chain options (STREAM[notifications][more]) only cascade one level.
        # When STREAM[notifications] is dropped, STREAM[notifications][more] IS dropped.
        # But when STREAM is dropped, STREAM[notifications][more] is NOT dropped
        # (STREAM has no hook for STREAM[notifications][more] — only for STREAM[notifications]).
        buffer_manager = MagicMock()
        stream_mock = MagicMock()
        notifications_mock = MagicMock()
        # Only STREAM[notifications] is an origin buffer of another option.
        # STREAM[notifications][more] has its own origin (STREAM[notifications]) but
        # there is no hook on STREAM that drops STREAM[notifications][more].
        buffer_manager.get_buffer.side_effect = lambda name: (
            stream_mock if name == "STREAM"
            else notifications_mock if name == "STREAM[notifications]"
            else None
        )
        buffer_manager.drop_buffer = AsyncMock()

        # First register the cascade hook on STREAM (simulated via after_create).
        buffer_for_cascade = MagicMock()
        buffer_for_cascade.name = "STREAM[notifications]"
        _register_origin_cascade_drop(buffer_manager, buffer_for_cascade, {})

        # Now trigger the origin drop — STREAM is being dropped.
        drop_hook_fn = stream_mock.register_hook.call_args[0][2]
        await drop_hook_fn(buffer_manager, stream_mock, {})

        # STREAM[notifications] should be dropped -- and it is the only target:
        # the hook drops the direct option, not nested ones.
        dropped_names = [c.args[0] for c in buffer_manager.drop_buffer.await_args_list]
        assert dropped_names == ["STREAM[notifications]"]


# -------------------------------------------------------------------------------------------------- #
# Integration: the option-buffer invariant on a real manager
# -------------------------------------------------------------------------------------------------- #


@pytest.fixture
def obm():
    """A real OptionBufferManager with its own instance dir, cleaned up afterwards."""
    manager = OptionBufferManager(name=f"test-obm-{uuid.uuid4().hex[:8]}")
    yield manager
    manager._watchdog.stop()
    shutil.rmtree(manager.instance_dir, ignore_errors=True)


class TestOptionBufferInvariants:
    async def test_creation_requires_origin(self, obm):
        result = await obm.create_buffer("ghost[notes]", text="{}")
        assert not result["ok"]
        assert "does not exist" in result["error"]
        assert obm.get_buffer("ghost[notes]") is None

    async def test_creation_allowed_with_origin(self, obm):
        await obm.create_buffer("origin", text="data")
        result = await obm.create_buffer("origin[notes]", text="{}")
        assert result["ok"]
        assert obm.get_buffer("origin[notes]") is not None

    async def test_doc_buffer_seeded(self, obm):
        assert obm.get_buffer("doc/option_buffers") is not None

    async def test_cascade_drop_on_origin_drop(self, obm):
        await obm.create_buffer("origin", text="data")
        await obm.create_buffer("origin[notes]", text="{}")
        await obm.drop_buffer("origin")
        assert obm.get_buffer("origin") is None
        assert obm.get_buffer("origin[notes]") is None

    async def test_option_can_be_dropped_directly_and_origin_stays(self, obm):
        await obm.create_buffer("origin", text="data")
        await obm.create_buffer("origin[notes]", text="{}")
        result = await obm.drop_buffer("origin[notes]")
        assert result["ok"]
        assert obm.get_buffer("origin") is not None

    async def test_option_can_be_recreated_after_cascade(self, obm):
        # Dropping the origin cascade-drops the option; the stale cascade hook on
        # the (destroyed) origin must not break re-creation of either buffer.
        await obm.create_buffer("origin", text="data")
        await obm.create_buffer("origin[notes]", text="{}")
        await obm.drop_buffer("origin")
        await obm.create_buffer("origin", text="data2")
        result = await obm.create_buffer("origin[notes]", text="{}")
        assert result["ok"]
        await obm.drop_buffer("origin")
        assert obm.get_buffer("origin[notes]") is None

    async def test_chain_options_cascade_hop_by_hop(self, obm):
        await obm.create_buffer("origin", text="data")
        await obm.create_buffer("origin[notes]", text="{}")
        await obm.create_buffer("origin[notes][more]", text="{}")
        await obm.drop_buffer("origin")
        # Dropping the origin cascades to origin[notes], whose own drop cascades
        # to origin[notes][more] -- one hop per hook, chained.
        assert obm.get_buffer("origin[notes]") is None
        assert obm.get_buffer("origin[notes][more]") is None


class TestReadOptionBufferConfig:
    async def test_absent_option_returns_none(self, obm):
        assert _read_option_buffer_config(obm, "missing[notes]") is None

    async def test_empty_option_returns_none(self, obm):
        await obm.create_buffer("origin", text="data")
        await obm.create_buffer("origin[notes]", text="")
        assert _read_option_buffer_config(obm, "origin[notes]") is None

    async def test_invalid_json_returns_none(self, obm):
        await obm.create_buffer("origin", text="data")
        await obm.create_buffer("origin[notes]", text="not json")
        assert _read_option_buffer_config(obm, "origin[notes]") is None

    async def test_valid_json_returns_config(self, obm):
        await obm.create_buffer("origin", text="data")
        await obm.create_buffer("origin[notes]", text='{"key": "value"}')
        assert _read_option_buffer_config(obm, "origin[notes]") == {"key": "value"}


class TestValidateAndPrepareActionConfig:
    async def test_missing_name_rejected(self, obm):
        error = validate_and_prepare_action_config(obm, Buffer(name="b"), {}, {})
        assert "missing a 'name' field" in error

    async def test_notify_injects_thread_id_and_patches_buffer(self, obm, monkeypatch):
        monkeypatch.setattr(obm, "get_current_thread_id", lambda: "thread-1")
        await obm.create_buffer("origin", text="data")
        await obm.create_buffer("origin[notes]", text='{"on_click": {"name": "!notify"}}')
        option_buffer = obm.get_buffer("origin[notes]")
        buffer_config = json.loads(option_buffer.get_text())
        action = buffer_config["on_click"]

        error = validate_and_prepare_action_config(obm, option_buffer, buffer_config, action)

        assert error is None
        assert action["persistent_thread_id"] == "thread-1"
        # The enriched config was persisted back into the option buffer.
        patched = json.loads(option_buffer.get_text())
        assert patched["on_click"]["persistent_thread_id"] == "thread-1"

    async def test_notify_with_existing_thread_id_is_left_alone(self, obm):
        buffer_config = {"on_click": {"name": "!notify", "persistent_thread_id": "keep"}}
        option_buffer = Buffer(
            name="origin[notes]",
            lines=[BufferEntry(data=json.dumps(buffer_config), modified_at=1.0, object_at=1.0)],
            created_at=1.0,
            modified_at=1.0,
        )
        error = validate_and_prepare_action_config(obm, option_buffer, buffer_config, buffer_config["on_click"])
        assert error is None
        assert buffer_config["on_click"]["persistent_thread_id"] == "keep"

    async def test_notify_without_thread_id_rejected(self, obm, monkeypatch):
        monkeypatch.setattr(obm, "get_current_thread_id", lambda: None)
        error = validate_and_prepare_action_config(obm, Buffer(name="b"), {}, {"name": "!notify"})
        assert "cannot determine current thread ID" in error

    def test_non_notify_action_with_own_config_keys_allowed(self, obm):
        config = {"name": "my_action", "x": 1}
        assert validate_and_prepare_action_config(obm, Buffer(name="b"), {}, config) is None

    def test_non_string_name_rejected(self, obm):
        error = validate_and_prepare_action_config(obm, Buffer(name="b"), {}, {"name": 42})
        assert "missing a 'name' field" in error

    async def test_list_of_actions_all_enriched(self, obm, monkeypatch):
        monkeypatch.setattr(obm, "get_current_thread_id", lambda: "thread-1")
        actions = [{"name": "my_action"}, {"name": "my_action"}]

        error = validate_and_prepare_action_config(obm, Buffer(name="b"), {"actions": actions}, actions)

        assert error is None
        assert actions[0]["persistent_thread_id"] == "thread-1"
        assert actions[1]["persistent_thread_id"] == "thread-1"

    async def test_list_with_one_bad_action_rejects_the_batch(self, obm):
        actions = [{"name": "my_action"}, {"name": ""}]

        error = validate_and_prepare_action_config(obm, Buffer(name="b"), {}, actions)

        assert "missing a 'name' field" in error

    async def test_list_with_non_dict_entry_rejected(self, obm):
        error = validate_and_prepare_action_config(obm, Buffer(name="b"), {}, [{"name": "my_action"}, "nope"])

        assert "action config must be a dictionary" in error


class TestFireAction:
    async def test_read_action_runs(self, obm):
        await obm.create_buffer("origin", text="data")
        await fire_action(obm, {"name": "!read"}, "origin")

    async def test_touch_action_bumps_modified_at(self, obm):
        await obm.create_buffer("origin", text="data")
        before = obm.get_buffer("origin").modified_at
        await fire_action(obm, {"name": "!touch"}, "origin")
        assert obm.get_buffer("origin").modified_at > before

    async def test_touch_action_with_explicit_target(self, obm):
        # The action names the buffer to touch -- the origin is left alone.
        await obm.create_buffer("origin", text="data")
        await obm.create_buffer("other", text="x")
        origin_before = obm.get_buffer("origin").modified_at
        other_before = obm.get_buffer("other").modified_at

        await fire_action(obm, {"name": "!touch", "buffer": "other"}, "origin")

        assert obm.get_buffer("other").modified_at > other_before
        assert obm.get_buffer("origin").modified_at == origin_before

    async def test_list_of_actions_dispatched_in_order(self, obm, monkeypatch):
        sent: list = []

        async def fake_notify(prompt, persistent_thread_id=None):
            sent.append(prompt)

        monkeypatch.setattr(obm, "notify_agent", fake_notify)
        actions = [
            {"name": "!notify", "prompt": "first"},
            {"name": "!notify", "prompt": "second"},
        ]

        await fire_action(obm, actions, "origin")

        assert sent == ["first", "second"]

    async def test_empty_action_list_is_a_noop(self, obm):
        await fire_action(obm, [], "origin")


class TestVerifyActionSignature:
    async def test_declared_config_keys_verify(self, obm, monkeypatch):
        async def my_action(buffer_name: str = "") -> str:
            return "fired"

        monkeypatch.setattr(obm, "get_function", lambda name: {"ok": True, "args": ["buffer_name"], "required_args": [], "callable": my_action}, raising=False)

        assert verify_action_signature(obm, {"name": "my_action", "buffer_name": "origin"}) is None

    async def test_unknown_config_key_rejected(self, obm, monkeypatch):
        async def my_action() -> str:
            return "fired"

        monkeypatch.setattr(obm, "get_function", lambda name: {"ok": True, "args": [], "required_args": [], "callable": my_action}, raising=False)

        error = verify_action_signature(obm, {"name": "my_action", "buffer_name": "origin"})
        assert "Unknown argument 'buffer_name'" in error

    async def test_missing_required_argument_rejected(self, obm, monkeypatch):
        async def my_action(old_text: str, new_text: str) -> str:
            return "fired"

        monkeypatch.setattr(obm, "get_function", lambda name: {"ok": True, "args": ["old_text", "new_text"], "required_args": ["old_text", "new_text"], "callable": my_action}, raising=False)

        error = verify_action_signature(obm, {"name": "my_action"})
        # Several arguments are missing -- the error names one of them.
        assert "Missing required argument" in error
        assert ("'old_text'" in error or "'new_text'" in error)

    async def test_context_keys_cover_required_arguments(self, obm, monkeypatch):
        async def my_action(old_text: str, new_text: str) -> str:
            return "fired"

        monkeypatch.setattr(obm, "get_function", lambda name: {"ok": True, "args": ["old_text", "new_text"], "required_args": ["old_text", "new_text"], "callable": my_action}, raising=False)

        context_types = {"old_text": "str", "new_text": "str"}
        assert verify_action_signature(obm, {"name": "my_action"}, context_types) is None

    async def test_context_type_mismatch_rejected(self, obm, monkeypatch):
        async def my_action(old_text: int) -> str:
            return "fired"

        monkeypatch.setattr(obm, "get_function", lambda name: {"ok": True, "args": ["old_text"], "required_args": ["old_text"], "callable": my_action}, raising=False)

        error = verify_action_signature(obm, {"name": "my_action"}, {"old_text": "str"})
        assert "annotated 'int'" in error
        assert "provides 'str'" in error

    async def test_config_value_type_mismatch_rejected(self, obm, monkeypatch):
        async def my_action(count: int) -> str:
            return "fired"

        monkeypatch.setattr(obm, "get_function", lambda name: {"ok": True, "args": ["count"], "required_args": ["count"], "callable": my_action}, raising=False)

        error = verify_action_signature(obm, {"name": "my_action", "count": "5"})
        assert "annotated 'int'" in error
        assert "provides 'str'" in error

    async def test_unannotated_parameters_accepted(self, obm, monkeypatch):
        async def my_action(anything) -> str:
            return "fired"

        monkeypatch.setattr(obm, "get_function", lambda name: {"ok": True, "args": ["anything"], "required_args": [], "callable": my_action}, raising=False)

        assert verify_action_signature(obm, {"name": "my_action", "anything": "x"}) is None

    async def test_unregistered_function_rejected(self, obm, monkeypatch):
        monkeypatch.setattr(obm, "get_function", lambda name: {"ok": False, "error": "No function named 'no_such_fn'."}, raising=False)

        error = verify_action_signature(obm, {"name": "no_such_fn"})
        assert "No function named 'no_such_fn'" in error

    async def test_built_in_actions_are_skipped(self, obm):
        # Built-ins are dispatched by the machinery -- their extra keys are
        # none of the signature verification's business.
        assert verify_action_signature(obm, {"name": "!notify", "anything": 1}) is None

    async def test_notify_with_explicit_prompt(self, obm, monkeypatch):
        await obm.create_buffer("origin", text="data")
        sent = []

        async def fake_notify(prompt, persistent_thread_id=None):
            sent.append((prompt, persistent_thread_id))

        monkeypatch.setattr(obm, "notify_agent", fake_notify)
        await fire_action(obm, {"name": "!notify", "prompt": "hello"}, "origin")
        assert sent == [("hello", None)]

    async def test_notify_default_prompt_for_bare_action(self, obm, monkeypatch):
        await obm.create_buffer("origin", text="the payload")
        sent = []

        async def fake_notify(prompt, persistent_thread_id=None):
            sent.append(prompt)

        monkeypatch.setattr(obm, "notify_agent", fake_notify)
        await fire_action(obm, {"name": "!notify"}, "origin")
        assert len(sent) == 1
        assert "the payload" in sent[0]
        assert "fired at" in sent[0]

    async def test_notify_failure_is_contained(self, obm, monkeypatch):
        await obm.create_buffer("origin", text="data")

        async def failing_notify(prompt, persistent_thread_id=None):
            raise RuntimeError("backend down")

        monkeypatch.setattr(obm, "notify_agent", failing_notify)
        await fire_action(obm, {"name": "!notify", "prompt": "p"}, "origin")

    async def test_drop_action_drops_origin_by_default(self, obm):
        await obm.create_buffer("origin", text="data")
        await obm.create_buffer("origin[notes]", text="{}")
        await fire_action(obm, {"name": "!drop"}, "origin")
        assert obm.get_buffer("origin") is None
        # Dropping the origin cascades to the option buffer.
        assert obm.get_buffer("origin[notes]") is None

    async def test_drop_action_with_explicit_target(self, obm):
        await obm.create_buffer("origin", text="data")
        await obm.create_buffer("other", text="x")
        await fire_action(obm, {"name": "!drop", "buffer": "other"}, "origin")
        assert obm.get_buffer("other") is None
        assert obm.get_buffer("origin") is not None

    async def test_custom_action_receives_its_own_keys_as_arguments(self, obm, monkeypatch):
        calls = []

        async def fake_call(action, kwargs):
            calls.append((action, kwargs))
            return {"ok": True}

        # A plain OptionBufferManager has no call_function -- the stub stands in
        # for a FunctionCaller-derived manager.
        monkeypatch.setattr(obm, "call_function", fake_call, raising=False)
        await fire_action(obm, {"name": "my_action", "x": 1}, "origin")
        assert calls == [("my_action", {"x": 1})]

    async def test_custom_action_failure_is_contained(self, obm, monkeypatch):
        async def fake_call(action, kwargs):
            return {"ok": False, "error": "boom"}

        monkeypatch.setattr(obm, "call_function", fake_call, raising=False)
        await fire_action(obm, {"name": "my_action"}, "origin")

    async def test_custom_action_dispatches_through_function_caller(self):
        # The real integration: custom actions resolve through the function
        # manager, which is why action-capable managers combine in FunctionCaller.
        class ActionCapable(FunctionCaller, OptionBufferManager):
            pass

        mgr = ActionCapable(name=f"test-obm-{uuid.uuid4().hex[:8]}")
        try:
            calls = []

            async def my_action(x):
                calls.append(x)
                return "done"

            await mgr.register_function(my_action)
            await fire_action(mgr, {"name": "my_action", "x": 7}, "origin")
            assert calls == [7]
        finally:
            mgr._watchdog.stop()
            shutil.rmtree(mgr.instance_dir, ignore_errors=True)


class TestDoNotify:
    async def test_explicit_prompt_passthrough(self, obm, monkeypatch):
        sent = []

        async def fake_notify(prompt, persistent_thread_id=None):
            sent.append((prompt, persistent_thread_id))

        monkeypatch.setattr(obm, "notify_agent", fake_notify)
        error = await _do_notify(obm, {"prompt": "p", "persistent_thread_id": "t9"}, "origin")
        assert error is None
        assert sent == [("p", "t9")]

    async def test_default_prompt_includes_origin_content(self, obm, monkeypatch):
        await obm.create_buffer("origin", text="the payload")
        sent = []

        async def fake_notify(prompt, persistent_thread_id=None):
            sent.append(prompt)

        monkeypatch.setattr(obm, "notify_agent", fake_notify)
        await _do_notify(obm, {}, "origin")
        assert len(sent) == 1
        assert "the payload" in sent[0]
        assert "fired at" in sent[0]

    async def test_default_prompt_surrogate_for_large_content(self, obm, monkeypatch):
        # Over budget: a preview of the content head plus the over-size
        # guidance instead of the full content.
        await obm.create_buffer("origin", text="x" * (obm._MAX_CHUNK_CHARS + 1))
        sent = []

        async def fake_notify(prompt, persistent_thread_id=None):
            sent.append(prompt)

        monkeypatch.setattr(obm, "notify_agent", fake_notify)
        await _do_notify(obm, {}, "origin")
        assert len(sent) == 1
        assert "exceeds the 8000-char budget" in sent[0]
        assert "xxx" in sent[0]  # the preview shows the head of the content
        assert "Heaviest lines" in sent[0]  # single long line: heaviest-lines hint

    async def test_default_prompt_bucket_guidance_for_many_lines(self, obm, monkeypatch):
        # Many over-long lines: the heaviest-lines hint does not apply and the
        # bucket distribution guides a narrowed read instead.
        await obm.create_buffer("origin", text="\n".join(["x" * 500] * 30))
        sent = []

        async def fake_notify(prompt, persistent_thread_id=None):
            sent.append(prompt)

        monkeypatch.setattr(obm, "notify_agent", fake_notify)
        await _do_notify(obm, {}, "origin")
        assert len(sent) == 1
        assert "exceeds the 8000-char budget" in sent[0]
        assert "Bucket distribution" in sent[0]
        assert "xxx" in sent[0]

    async def test_notify_failure_returns_error_string(self, obm, monkeypatch):
        async def failing_notify(prompt, persistent_thread_id=None):
            raise RuntimeError("down")

        monkeypatch.setattr(obm, "notify_agent", failing_notify)
        error = await _do_notify(obm, {"prompt": "p"}, "origin")
        assert "failed to deliver notification" in error


class TestActionErrorLogRouting:
    """Action failures route to the manager's Logohr channel so the owning
    agent sees his error -- with the persistent thread ID targeting the entry
    when the action fires outside a session."""

    async def test_custom_action_failure_lands_in_logohr_channel(self):
        class ActionCapable(FunctionCaller, OptionBufferManager):
            pass

        mgr = ActionCapable(name=f"test-obm-{uuid.uuid4().hex[:8]}")
        try:
            # No function registered -- call_function fails with a clear error.
            await fire_action(mgr, {"name": "click_probe", "kwargs": {}}, "examples/chess/status.json")
            log_buffer = mgr.get_buffer("log/option_buffer_manager")
            assert log_buffer is not None
            assert "custom action 'click_probe' failed for 'examples/chess/status.json'" in log_buffer.get_text()
            assert "No function named 'click_probe'" in log_buffer.get_text()
        finally:
            mgr._watchdog.stop()
            shutil.rmtree(mgr.instance_dir, ignore_errors=True)

    async def test_failure_carries_persistent_thread_id(self, monkeypatch):
        class ActionCapable(FunctionCaller, OptionBufferManager):
            pass

        mgr = ActionCapable(name=f"test-obm-{uuid.uuid4().hex[:8]}")
        captured = {}

        async def fake_log(channel, severity, message, thread=None):
            captured["channel"] = channel
            captured["message"] = message
            captured["thread"] = thread

        monkeypatch.setattr(mgr, "log", fake_log)
        try:
            await fire_action(
                mgr,
                {"name": "click_probe", "kwargs": {}, "persistent_thread_id": "thread-9"},
                "examples/chess/status.json",
            )
        finally:
            mgr._watchdog.stop()
            shutil.rmtree(mgr.instance_dir, ignore_errors=True)

        assert captured["channel"] == "option_buffer_manager"
        assert "custom action 'click_probe' failed" in captured["message"]
        assert captured["thread"] == "thread-9"

    async def test_bare_manager_falls_back_to_stderr(self, obm, monkeypatch, caplog):
        # A standalone OptionBufferManager has no Logohr channel -- the error
        # degrades to the standard logger instead of being swallowed.
        async def failing_drop(target):
            return {"ok": False, "error": "drop refused"}

        monkeypatch.setattr(obm, "drop_buffer", failing_drop)
        with caplog.at_level("ERROR", logger="option_buffer_manager"):
            await fire_action(obm, {"name": "!drop", "buffer": "nope"}, "origin")
        assert "!drop failed for 'nope': drop refused" in caplog.text

    async def test_persistent_thread_id_injected_for_custom_actions(self, obm, monkeypatch):
        # Inside a session the thread is injected at the top level of the
        # action and persisted into the option buffer text.
        await obm.create_buffer("origin", text="data")
        await obm.create_buffer("origin[timer]", text='{"action": {"name": "my_action"}}')
        option_buffer = obm.get_buffer("origin[timer]")
        config = json.loads(option_buffer.get_text())

        monkeypatch.setattr(obm, "get_current_thread_id", lambda: "thread-42")
        error = validate_and_prepare_action_config(obm, option_buffer, config, config["action"])
        assert error is None
        assert config["action"]["persistent_thread_id"] == "thread-42"
        assert '"persistent_thread_id": "thread-42"' in option_buffer.get_text()

    async def test_persistent_thread_id_skipped_outside_session(self, obm):
        # Outside a session there is no thread to inject -- the config is
        # untouched and the update is not rejected.
        await obm.create_buffer("origin", text="data")
        await obm.create_buffer("origin[timer]", text='{"action": {"name": "my_action"}}')
        option_buffer = obm.get_buffer("origin[timer]")
        config = json.loads(option_buffer.get_text())

        error = validate_and_prepare_action_config(obm, option_buffer, config, config["action"])
        assert error is None
        assert "persistent_thread_id" not in config["action"]


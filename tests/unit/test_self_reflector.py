"""Unit tests for SelfReflector -- doc buffers cataloging callable self methods."""

from __future__ import annotations

import json
import sys
from types import SimpleNamespace

import pytest

sys.path.insert(0, "/home/frygge/projects/AIOS/peteos-kit")
sys.path.insert(0, "/home/frygge/projects/AIOS/private/petekit/src/peteos/peteos")

from peteos import AgenticObject, agentic_object
from petekit.reflection.self_reflector import SelfReflector


@agentic_object(define_functions=True)
class DynamicSelfReflector(SelfReflector, AgenticObject):
    """Test double with runtime function definition enabled.

    Re-declares AgenticObject as a direct base -- the OAP config collector
    only merges config from classes that directly inherit from it.
    """


def _tool_call(name: str, arguments: str = "{}") -> SimpleNamespace:
    """A minimal tool-call stub carrying name and JSON arguments."""
    return SimpleNamespace(name=name, arguments=arguments)


class TestConstruction:
    def test_sandbox_reflection_buffer_seeded(self):
        sr = SelfReflector()

        buf = sr.get_buffer("doc:reflect:sandbox")
        assert buf is not None
        assert buf.get_text().strip() != ""

    def test_no_dynamic_buffer_without_define_functions(self):
        sr = SelfReflector()

        assert sr.get_buffer("doc:reflect:dynamic") is None
        assert sr._self_reflection_catalog.dynamic_functions is False

    def test_dynamic_buffer_seeded_when_define_functions_enabled(self):
        sr = DynamicSelfReflector()

        assert sr._self_reflection_catalog.dynamic_functions is True
        buf = sr.get_buffer("doc:reflect:dynamic")
        assert buf is not None
        assert buf.get_text().strip() == "[]"


class TestToolExecutedCallback:
    async def test_define_function_appends_runtime_method(self, monkeypatch):
        sr = DynamicSelfReflector()
        monkeypatch.setattr(
            sr,
            "_describe_sandbox_methods",
            lambda: [{"name": "dyn_fn", "parameters": "()"}],
        )

        await sr._self_reflection_on_tool_executed(None, _tool_call("define_function"), None, True)

        assert [m["name"] for m in sr._self_reflection_catalog.runtime] == ["dyn_fn"]
        assert "dyn_fn" in sr.get_buffer("doc:reflect:dynamic").get_text()

    async def test_define_function_ignores_hardcoded_methods(self, monkeypatch):
        sr = DynamicSelfReflector()
        monkeypatch.setattr(
            sr,
            "_describe_sandbox_methods",
            lambda: [{"name": "already_hardcoded", "parameters": "()"}],
        )
        sr._self_reflection_catalog.hardcoded = [{"name": "already_hardcoded"}]

        await sr._self_reflection_on_tool_executed(None, _tool_call("define_function"), None, True)

        assert sr._self_reflection_catalog.runtime == []

    async def test_remove_function_drops_runtime_method(self, monkeypatch):
        sr = DynamicSelfReflector()
        monkeypatch.setattr(
            sr,
            "_describe_sandbox_methods",
            lambda: [{"name": "dyn_fn", "parameters": "()"}],
        )
        await sr._self_reflection_on_tool_executed(None, _tool_call("define_function"), None, True)

        arguments = json.dumps({"name": "dyn_fn"})
        await sr._self_reflection_on_tool_executed(None, _tool_call("remove_function", arguments), None, True)

        assert sr._self_reflection_catalog.runtime == []
        assert sr.get_buffer("doc:reflect:dynamic").get_text().strip() == "[]"

    async def test_other_tools_are_noop(self, monkeypatch):
        sr = DynamicSelfReflector()

        await sr._self_reflection_on_tool_executed(None, _tool_call("read_buffer"), None, True)

        assert sr._self_reflection_catalog.runtime == []

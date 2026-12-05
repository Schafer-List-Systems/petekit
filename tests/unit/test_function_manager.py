"""Unit tests for FunctionManager -- runtime Callable management built on BufferManager."""

from __future__ import annotations

import json
import sys

import pytest

sys.path.insert(0, "/home/frygge/projects/AIOS/peteos-kit")
sys.path.insert(0, "/home/frygge/projects/AIOS/private/petekit/src/peteos/peteos")

from petekit.function import FunctionManager
from petekit.function.function_manager import CallableRef, ManagedCallable

CALLABLES_LIST = "sys/callables.json"
DOC_BUFFER = "doc/function_manager"


@pytest.fixture
async def fm():
    return FunctionManager()


async def _read_callables_list(fm: FunctionManager) -> dict:
    """Parse the signed callables list buffer into its data payload."""
    content = await fm.read_buffer(CALLABLES_LIST, raw=True, show_line_numbers=False)
    return json.loads(content)


class TestFunctionManagerBasic:
    async def test_create_function_registers_name(self, fm):
        def greet(name: str) -> str:
            """Greet someone by name."""
            return f"hello {name}"

        result = await fm.create_function("greet", greet)
        assert result["ok"]
        assert fm.has_function("greet")

    async def test_create_function_stores_managed_callable(self, fm):
        def add(a: int, b: int) -> int:
            return a + b

        await fm.create_function("add", add)
        wrapper = fm._callables["add"]
        assert isinstance(wrapper, ManagedCallable)
        assert wrapper.__wrapped__ is add
        assert wrapper.__name__ == "add"

    async def test_create_function_long_description_becomes_docstring(self, fm):
        def documented(x: int) -> int:
            """Returns the input unchanged."""
            return x

        await fm.create_function("documented", documented, long_description="Full docs.")
        assert fm._callables["documented"].__doc__ == "Full docs."

    async def test_create_function_rejects_duplicate_name(self, fm):
        def one():
            pass

        def two():
            pass

        await fm.create_function("fn", one)
        result = await fm.create_function("fn", two)
        assert not result["ok"]
        assert "already registered" in result["error"]

    async def test_get_function_returns_metadata_and_wrapper(self, fm):
        def double(x: int) -> int:
            return x * 2

        await fm.create_function("double", double)
        result = fm.get_function("double")
        assert result["ok"]
        assert result["name"] == "double"
        assert result["args"] == ["x"]
        assert result["returns"] == "int"
        assert result["callable"].__wrapped__ is double

    async def test_get_function_wrapper_is_callable(self, fm):
        def double(x: int) -> int:
            return x * 2

        await fm.create_function("double", double)
        wrapper = fm.get_function("double")["callable"]
        assert await wrapper(21) == 42

    async def test_get_function_returns_error_for_unknown(self, fm):
        result = fm.get_function("unknown_func")
        assert not result["ok"]
        assert "No function named" in result["error"]

    async def test_drop_function_removes_from_namespace(self, fm):
        def dummy():
            pass

        await fm.create_function("dummy", dummy)
        result = await fm.drop_function("dummy")
        assert result["ok"]
        assert not fm.has_function("dummy")
        assert "dummy" not in fm._callables

    async def test_drop_function_removes_entry_from_callables_list(self, fm):
        def temp():
            pass

        await fm.create_function("temp", temp)
        await fm.drop_function("temp")
        obj = await _read_callables_list(fm)
        assert "temp" not in obj["data"]

    async def test_drop_unknown_is_error(self, fm):
        result = await fm.drop_function("does_not_exist")
        assert not result["ok"]
        assert "not registered" in result["error"]

    async def test_callables_list_buffer_contains_functions(self, fm):
        def fn1():
            pass

        def fn2():
            pass

        await fm.create_function("fn1", fn1)
        await fm.create_function("fn2", fn2)
        obj = await _read_callables_list(fm)
        names = [entry["name"] for entry in obj["data"].values()]
        assert "fn1" in names
        assert "fn2" in names
        assert obj["mac"]


class TestFunctionManagerProtection:
    async def test_callables_list_rejects_unsigned_edit(self, fm):
        def fn():
            pass

        await fm.create_function("fn", fn)
        result = await fm.edit_buffer(CALLABLES_LIST, old_string='"name": "fn"', new_string='"name": "evil"')
        assert not result["ok"]
        assert "protected" in result["error"]

    async def test_callables_list_refuses_drop(self, fm):
        result = await fm.drop_buffer(CALLABLES_LIST)
        assert not result["ok"]
        assert "protected" in result["error"]
        assert fm.get_buffer(CALLABLES_LIST) is not None

    async def test_doc_buffer_seeded(self, fm):
        assert fm.get_buffer(DOC_BUFFER) is not None


class TestManagedCallableUpdates:
    async def test_update_replaces_callable_transparently(self, fm):
        def v1(x):
            return "v1"

        def v2(x):
            return "v2"

        await fm.create_function("fn", v1)
        wrapper = fm.get_function("fn")["callable"]
        assert await wrapper("x") == "v1"

        result = await fm.update_registered_function(v2, "fn")
        assert result["ok"]

        # The wrapper object is stable -- existing holders see the recompiled behavior.
        assert fm.get_function("fn")["callable"] is wrapper
        assert await wrapper("x") == "v2"
        assert wrapper._version == 2

    async def test_update_unknown_function_is_error(self, fm):
        def fn():
            pass

        result = await fm.update_registered_function(fn, "missing")
        assert not result["ok"]
        assert "not registered" in result["error"]

    async def test_unregister_blocked_by_active_reference(self, fm):
        def fn():
            pass

        await fm.create_function("fn", fn)
        ref = fm.acquire_function("fn")
        assert isinstance(ref, CallableRef)
        assert fm._callables["fn"]._reference_count == 1

        result = await fm.unregister_function("fn")
        assert not result["ok"]
        assert "active references" in result["error"]

        # Releasing the reference unblocks the unregister.
        del ref
        result = await fm.unregister_function("fn")
        assert result["ok"]

    async def test_update_with_active_refs_requires_signature_compatibility(self, fm):
        def v1(a: int, b: int) -> int:
            return a + b

        def incompatible(a: int, b: int, c: int) -> int:
            return a + b + c

        def compatible(a: int, b: int) -> int:
            return a * b

        await fm.create_function("fn", v1)
        ref = fm.acquire_function("fn")

        result = await fm.update_registered_function(incompatible, "fn")
        assert not result["ok"]
        assert "signature incompatible" in result["error"]

        result = await fm.update_registered_function(compatible, "fn")
        assert result["ok"]
        assert await fm.get_function("fn")["callable"](3, 4) == 12

        del ref

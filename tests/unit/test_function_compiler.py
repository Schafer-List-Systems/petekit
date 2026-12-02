"""Unit tests for FunctionCompiler — compiles source-code strings into live sandboxed callables."""

from __future__ import annotations

import asyncio
import inspect
import json
import pytest
import sys

sys.path.insert(0, "/home/frygge/projects/AIOS/peteos-kit")
sys.path.insert(0, "/home/frygge/projects/private/petekit/src/peteos/peteos")

from petekit.function import FunctionCompiler


@pytest.fixture
async def fc():
    """FunctionCompiler test instance."""
    return FunctionCompiler()


class TestUnawaitedAsyncCallCheck:
    """The compiler rejects functions that call async owner methods bare --
    the coroutine would be silently discarded and the agent would never notice."""

    async def test_bare_async_call_rejected(self, fc):
        result = await fc.create_buffer(
            "system:code:broken",
            text="def broken(self):\n    self.create_buffer('notes', text='hi')\n    return 'done'\n",
        )
        assert not result["ok"]
        assert "without 'await'" in result["error"]
        assert "self.create_buffer" in result["error"]

    async def test_rejection_names_line_number(self, fc):
        result = await fc.create_buffer(
            "system:code:broken",
            text="def broken(self):\n    pass\n    self.read_buffer('notes')\n",
        )
        assert not result["ok"]
        assert "line 3" in result["error"]

    async def test_awaited_call_accepted(self, fc):
        result = await fc.create_buffer(
            "system:code:works",
            text="async def works(self):\n    await self.create_buffer('notes', text='hi')\n    return 'done'\n",
        )
        assert result["ok"] is True
        assert fc.has_function("works")

    async def test_sync_bare_call_accepted(self, fc):
        # A bare call of a sync method is a valid fire-and-forget statement.
        result = await fc.create_buffer(
            "system:code:syncok",
            text="def syncok(self):\n    self.list_buffers()\n    return 'done'\n",
        )
        assert result["ok"] is True
        assert fc.has_function("syncok")

    async def test_scheduled_task_accepted(self, fc):
        # The coroutine is consumed as an argument -- create_task scheduling is
        # a legitimate fire-and-forget pattern.
        result = await fc.create_buffer(
            "system:code:schedule",
            text=(
                "def schedule(self):\n"
                "    import asyncio\n"
                "    asyncio.create_task(self.log('function_compiler', 'info', 'hi'))\n"
                "    return 'done'\n"
            ),
        )
        assert result["ok"] is True
        assert fc.has_function("schedule")

    async def test_unknown_method_not_flagged(self, fc):
        # Names that do not resolve to an async owner method are not ours to judge.
        result = await fc.create_buffer(
            "system:code:unknown",
            text="def unknown(self):\n    self.no_such_method()\n    return 'done'\n",
        )
        assert result["ok"] is True


class TestCodeCheckConfiguration:
    """The [python] option buffer config enables/disables checks and sets
    their mode: "off" skips the check, "warning" tolerates the finding,
    "error" rejects the mutation."""

    async def test_config_off_disables_check(self, fc):
        await fc.create_buffer("mod.py", text="def broken(self):\n    self.create_buffer('notes')\n    return 'done'\n")
        result = await fc.create_buffer("mod.py[python]", text=json.dumps({"checks": {"unawaited_async_calls": "off"}}))
        assert result["ok"] is True
        assert fc.has_function("broken")

    async def test_config_warning_mode_accepts(self, fc):
        # Warnings are held back until the surfacing infrastructure exists --
        # the mutation goes through.
        await fc.create_buffer("mod.py", text="def broken(self):\n    self.create_buffer('notes')\n    return 'done'\n")
        result = await fc.create_buffer("mod.py[python]", text=json.dumps({"checks": {"unawaited_async_calls": "warning"}}))
        assert result["ok"] is True
        assert fc.has_function("broken")

    async def test_config_error_mode_rejects(self, fc):
        await fc.create_buffer("mod.py", text="def broken(self):\n    self.create_buffer('notes')\n    return 'done'\n")
        result = await fc.create_buffer("mod.py[python]", text=json.dumps({"checks": {"unawaited_async_calls": "error"}}))
        assert not result["ok"]
        assert "rejected with errors" in result["error"]
        assert "line 2" in result["error"]

    async def test_invalid_mode_rejected(self, fc):
        # A mode typo must not silently disable a check -- it is an error.
        await fc.create_buffer("mod.py", text="def f(self):\n    return 1\n")
        result = await fc.create_buffer("mod.py[python]", text=json.dumps({"checks": {"unawaited_async_calls": "warn"}}))
        assert not result["ok"]
        assert "invalid mode 'warn'" in result["error"]

    async def test_unknown_check_name_rejected(self, fc):
        await fc.create_buffer("mod.py", text="def f(self):\n    return 1\n")
        result = await fc.create_buffer("mod.py[python]", text=json.dumps({"checks": {"no_such_check": "error"}}))
        assert not result["ok"]
        assert "unknown check 'no_such_check'" in result["error"]

    async def test_default_mode_applies_when_unlisted(self, fc):
        # A config without the check entry leaves the built-in default: error.
        await fc.create_buffer("mod.py", text="def broken(self):\n    self.create_buffer('notes')\n    return 'done'\n")
        result = await fc.create_buffer("mod.py[python]", text="{}")
        assert not result["ok"]
        assert "rejected with errors" in result["error"]


class TestRecursionAndNestedFunctionChecks:
    """Recursion and nested function definitions are flagged as findings --
    default mode "warning" (the create goes through), "error" rejects."""

    async def test_recursion_warning_by_default(self, fc):
        # Default mode "warning": the create goes through, the finding is held back.
        result = await fc.create_buffer(
            "system:code:recur",
            text="def recur(self):\n    recur()\n    return 'done'\n",
        )
        assert result["ok"] is True
        assert fc.has_function("recur")

    async def test_recursion_error_mode_rejects(self, fc):
        await fc.create_buffer(
            "mod.py",
            text="def countdown(self, n):\n    countdown(n - 1)\n    return 'done'\n",
        )
        result = await fc.create_buffer("mod.py[python]", text=json.dumps({"checks": {"recursion": "error"}}))
        assert not result["ok"]
        assert "line 2" in result["error"]
        assert "countdown" in result["error"]

    async def test_recursion_in_await_also_flagged(self, fc):
        # The self-call hides behind an await -- still a self-call.
        await fc.create_buffer(
            "mod.py",
            text="async def walk(self, n):\n    await walk(n - 1)\n",
        )
        result = await fc.create_buffer("mod.py[python]", text=json.dumps({"checks": {"recursion": "error"}}))
        assert not result["ok"]

    async def test_nested_function_error_mode_rejects(self, fc):
        await fc.create_buffer(
            "mod.py",
            text="def outer(self):\n    def inner():\n        return 1\n    return inner()\n",
        )
        result = await fc.create_buffer("mod.py[python]", text=json.dumps({"checks": {"nested_functions": "error"}}))
        assert not result["ok"]
        assert "'inner'" in result["error"]
        assert "line 2" in result["error"]

    async def test_nested_function_warning_by_default(self, fc):
        result = await fc.create_buffer(
            "system:code:outer",
            text="def outer(self):\n    def inner():\n        return 1\n    return inner()\n",
        )
        assert result["ok"] is True
        assert fc.has_function("outer")


class TestFunctionCompilerBasic:
    """Basic compilation and callable behavior."""

    async def test_create_buffer_compiles_source_into_callable(self, fc):
        """Source code compiles and the callable is registered in the sandbox."""
        result = await fc.create_buffer(
            "system:code:add",
            text="def add(a: int, b: int) -> int:\n    return a + b\n",
        )
        assert result["ok"] is True

        entry = fc.get_function("add")
        assert entry["ok"] is True
        func = entry["callable"]
        result = await func(2, 3)
        assert result == 5

    async def test_callable_execution_returns_correct_value(self, fc):
        """The compiled callable executes and returns the expected value."""
        await fc.create_buffer(
            "system:code:add",
            text="def add(a: int, b: int) -> int:\n    return a + b\n",
        )
        entry = fc.get_function("add")
        assert entry["ok"] is True
        func = entry["callable"]
        result = await func(3, 5)
        assert result == 8

    async def test_signature_matches_source_function(self, fc):
        """inspect.signature on the callable shows the source function's signature."""
        await fc.create_buffer(
            "system:code:greet",
            text="def greet(name: str, loud: bool = False) -> str:\n    prefix = 'HELLO' if loud else 'Hello'\n    return f'{prefix} {name}'\n",
        )
        entry = fc.get_function("greet")
        func = entry["callable"]
        sig = inspect.signature(func)

        params = list(sig.parameters.keys())
        assert params == ["name", "loud"]
        loud_param = sig.parameters["loud"]
        assert loud_param.default is False

    async def test_multiple_functions_coexist(self, fc):
        """Multiple functions can be compiled and coexist in the sandbox."""
        await fc.create_buffer(
            "system:code:add",
            text="def add(a: int, b: int) -> int:\n    return a + b\n",
        )
        await fc.create_buffer(
            "system:code:mul",
            text="def mul(a: int, b: int) -> int:\n    return a * b\n",
        )

        add_entry = fc.get_function("add")
        mul_entry = fc.get_function("mul")

        assert await add_entry["callable"](2, 3) == 5
        assert await mul_entry["callable"](2, 3) == 6


class TestSignatureFreezeHint:
    """The signature-freeze rejection names the concrete recovery path."""

    async def test_incompatible_signature_error_carries_recovery_hint(self, fc):
        # An incompatible source update is rejected -- the error must guide
        # the agent through the teardown-and-rebuild recovery.
        await fc.create_buffer("calc.py", text="def calc(a, b):\n    return a + b\n")
        created = await fc.create_buffer("calc.py[python]", text="{}")
        assert created["ok"]

        changed = await fc.create_buffer(
            "calc.py", text="def calc(a, b, c):\n    return a + b + c\n", overwrite=True
        )

        assert not changed["ok"]
        assert "signature incompatible" in changed["error"]
        assert "drop the option buffer 'calc.py[python]'" in changed["error"]
        assert "recreate the option buffer" in changed["error"]
        assert "stale" in changed["error"]

        # The freeze still holds -- the old function is untouched.
        assert fc.has_function("calc")
        entry = fc.get_function("calc")
        assert len(inspect.signature(entry["callable"]).parameters) == 2

    async def test_rename_error_carries_recovery_hint(self, fc):
        # The rename rejection carries the same teardown-and-rebuild guidance.
        await fc.create_buffer("calc.py", text="def calc(a, b):\n    return a + b\n")
        created = await fc.create_buffer("calc.py[python]", text="{}")
        assert created["ok"]

        renamed = await fc.create_buffer(
            "calc.py", text="def calculate(a, b):\n    return a + b\n", overwrite=True
        )

        assert not renamed["ok"]
        assert "renaming functions is not allowed" in renamed["error"]
        assert "drop the option buffer 'calc.py[python]'" in renamed["error"]
        assert "recreate the option buffer" in renamed["error"]
        assert "stale" in renamed["error"]
        assert fc.has_function("calc")

    async def test_option_buffer_rename_error_carries_recovery_hint(self, fc):
        # The option-buffer update path rejects a rename the same way --
        # the source here bypassed the origin guard, the inconsistent state
        # a historical store can hold.
        await fc.create_buffer("calc.py", text="def calc(a, b):\n    return a + b\n")
        created = await fc.create_buffer("calc.py[python]", text="{}")
        assert created["ok"]

        fc._create_buffer("calc.py", text="def calculate(a, b):\n    return a + b\n")
        touched = await fc.create_buffer("calc.py[python]", text="{}", overwrite=True)

        assert not touched["ok"]
        assert "renaming functions is not allowed" in touched["error"]
        assert "drop the option buffer 'calc.py[python]'" in touched["error"]
        assert "recreate the option buffer" in touched["error"]
        assert "stale" in touched["error"]


class TestFunctionCompilerErrors:
    """Error handling for invalid source code."""

    async def test_rejects_syntax_error(self, fc):
        """Source with syntax errors returns an error result."""
        result = await fc.create_buffer(
            "system:code:bad",
            text="def bad(x) return x  # missing colon and invalid syntax\n",
        )
        assert result["ok"] is False
        assert "SyntaxError" in result["error"]

    async def test_rejects_non_functiondef(self, fc):
        """Source that is not exactly one FunctionDef returns an error."""
        result = await fc.create_buffer(
            "system:code:notfunc",
            text="x = 1 + 2  # not a function\n",
        )
        assert result["ok"] is False

    async def test_rejects_multiple_definitions(self, fc):
        """Source with multiple top-level definitions returns an error."""
        result = await fc.create_buffer(
            "system:code:multi",
            text="def foo(): pass\ndef bar(): pass\n",
        )
        assert result["ok"] is False


class TestFunctionCompilerDropFunction:
    """Dropping functions removes them from the sandbox."""

    async def test_drop_function_removes_from_functions(self, fc):
        """After drop, get_function returns not-found for that name."""
        await fc.create_buffer(
            "system:code:to_drop",
            text="def to_drop(): pass\n",
        )
        assert fc.get_function("to_drop")["ok"] is True

        await fc.drop_function("to_drop")
        assert fc.get_function("to_drop")["ok"] is False

    async def test_drop_function_keeps_code_buffer(self, fc):
        """Dropping the function unregisters it, but the source code buffer stays."""
        await fc.create_buffer(
            "system:code:with_code",
            text="def with_code(): pass\n",
        )
        assert fc.get_buffer("system:code:with_code") is not None

        await fc.drop_function("with_code")
        assert fc.get_buffer("system:code:with_code") is not None

    async def test_code_buffer_drop_cascades_to_function(self, fc):
        """Dropping the code buffer cascades: the callable is unregistered."""
        await fc.create_buffer(
            "system:code:cascaded",
            text="def cascaded(): pass\n",
        )
        assert fc.get_function("cascaded")["ok"] is True

        result = await fc.drop_buffer("system:code:cascaded")
        assert result["ok"] is True
        assert fc.get_function("cascaded")["ok"] is False


class TestFunctionCompilerStableWrapper:
    """The stable wrapper preserves callability and signature stability."""

    async def test_wrapper_preserves_signature_after_creation(self, fc):
        """The wrapper's signature is correct immediately after creation."""
        await fc.create_buffer(
            "system:code:fn",
            text="def fn(x: int, msg: str = 'hi') -> str:\n    return f'{msg}: {x}'\n",
        )
        entry = fc.get_function("fn")
        func = entry["callable"]

        sig = inspect.signature(func)
        params = list(sig.parameters.keys())
        assert params == ["x", "msg"]
        # Annotations may be strings when serialized, check both forms.
        assert sig.parameters["x"].annotation in (int, "int")
        assert sig.parameters["msg"].annotation in (str, "str")

    async def test_wrapper_is_same_object_on_repeated_get_function(self, fc):
        """Calling get_function returns the same wrapper object each time."""
        await fc.create_buffer(
            "system:code:stable",
            text="def stable(): pass\n",
        )

        entry1 = fc.get_function("stable")
        entry2 = fc.get_function("stable")

        # The callable wrapper should be the same object
        # (this is what "stable" means — same identity)
        assert entry1["callable"] is entry2["callable"]

    async def test_sandbox_proxy_has_actual_function(self, fc):
        """The compiled function actually exists as an attribute on the sandbox."""
        await fc.create_buffer(
            "system:code:in_sandbox",
            text="def in_sandbox(): return 42\n",
        )

        sandbox = fc._oap_sandbox_builder.get_sandbox(freeze_namespaces=False)
        compiled = getattr(sandbox, "in_sandbox")

        # The compiled function should be a plain function, not a bound method
        # or a lambda from __getattr__
        assert callable(compiled)
        assert compiled() == 42

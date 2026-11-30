"""Unit tests for SandboxedBasher -- guardrails, allowlist, and workspace lifecycle.

The execution path (bash_exec's delegation to super().bash_exec) is broken --
Basher defines no bash_exec method. Only the guardrail layer that runs before
the delegation is covered here.
"""

from __future__ import annotations

import os
import sys

import pytest

sys.path.insert(0, "/home/frygge/projects/AIOS/peteos-kit")
sys.path.insert(0, "/home/frygge/projects/AIOS/private/petekit/src/peteos/peteos")

from petekit.stream.sandboxed_basher import SandboxedBasher


@pytest.fixture
def sb():
    return SandboxedBasher()


class TestGuardrails:
    async def test_empty_command_rejected(self, sb):
        result = await sb.bash_exec("t", "   ")

        assert result == "Error: Empty command."

    async def test_path_traversal_rejected(self, sb):
        result = await sb.bash_exec("t", "cat ../secret.txt")

        assert result == "Error: Path traversal is not allowed."

    async def test_backtick_rejected(self, sb):
        result = await sb.bash_exec("t", "echo `whoami`")

        assert "not allowed" in result

    async def test_command_substitution_rejected(self, sb):
        result = await sb.bash_exec("t", "echo $(whoami)")

        assert "not allowed" in result

    async def test_disallowed_command_rejected(self, sb):
        result = await sb.bash_exec("t", "curl http://evil.example")

        assert "'curl' is not allowed in the sandbox" in result

    async def test_workspace_not_created_when_guard_rejects(self, sb):
        await sb.bash_exec("t", "curl http://evil.example")

        assert sb.workspace_dir is None


class TestAllowlist:
    def test_safe_commands_allowed(self, sb):
        assert sb._is_safe_command("echo hi") is True
        assert sb._is_safe_command("grep -r pattern .") is True
        assert sb._is_safe_command("/bin/sh -c 'echo hi'") is True
        assert sb._is_safe_command("sh") is True

    def test_unsafe_commands_blocked(self, sb):
        assert sb._is_safe_command("curl http://x") is False
        assert sb._is_safe_command("kill -9 1") is False
        assert sb._is_safe_command("") is False

    def test_basename_matching(self, sb):
        # Absolute paths match on the basename.
        assert sb._is_safe_command("/bin/echo hi") is True
        assert sb._is_safe_command("/usr/bin/curl x") is False


class TestWorkspace:
    def test_setup_creates_directory_and_sets_home(self, sb):
        ws = sb._setup_workspace()

        assert ws.is_dir()
        assert sb.workspace_dir == ws
        assert os.environ["HOME"] == str(ws)

    def test_setup_reuses_existing_workspace(self, sb):
        first = sb._setup_workspace()
        second = sb._setup_workspace()

        assert first == second
        sb._teardown_workspace()

    def test_teardown_removes_directory(self, sb):
        ws = sb._setup_workspace()
        sb._teardown_workspace()

        assert not ws.exists()
        assert sb.workspace_dir is None


class TestSandboxEnv:
    def test_minimal_env_with_workspace_home(self, sb):
        ws = sb._setup_workspace()

        env = sb._env

        assert env["HOME"] == str(ws)
        assert env["PATH"] == "/usr/bin:/bin"
        assert env["TMPDIR"] == "/tmp"
        sb._teardown_workspace()

    def test_no_workspace_uses_minimal_home(self, sb):
        env = sb._env

        assert env["HOME"] == "/tmp/bash_workspace_home"

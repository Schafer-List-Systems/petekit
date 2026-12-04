"""Unit tests for Basher -- process execution with stdin/stdout/stderr stream buffers."""

from __future__ import annotations

import asyncio
import json
import subprocess
import sys

import pytest

sys.path.insert(0, "/home/frygge/projects/AIOS/peteos-kit")
sys.path.insert(0, "/home/frygge/projects/AIOS/private/petekit/src/peteos/peteos")

from petekit.stream.basher import Basher

STATUS_BUFFER = "system:status:bash"


async def _wait_until(predicate, timeout: float = 5.0) -> None:
    loop = asyncio.get_running_loop()
    deadline = loop.time() + timeout
    while not predicate():
        if loop.time() > deadline:
            raise TimeoutError("condition not met in time")
        await asyncio.sleep(0.02)


@pytest.fixture
def basher():
    return Basher()


@pytest.fixture
async def started(basher):
    """A started process: script buffer + [bash] option buffer; yields the origin name."""
    await basher.create_buffer("script.sh", text="echo hello\n")
    result = await basher.create_buffer("script.sh[bash]", text="{}")
    assert result["ok"]
    return "script.sh"


class TestConstruction:
    def test_doc_and_status_buffers_seeded(self, basher):
        assert basher.get_buffer("doc:bash") is not None
        assert basher.get_buffer(STATUS_BUFFER) is not None


class TestOptionFlow:
    async def test_start_provisions_four_stream_buffers(self, basher, started):
        for suffix in ("stdin", "stdout", "stderr", "status"):
            assert basher.get_buffer(f"{started}:{suffix}") is not None

    async def test_stdout_streams_process_output(self, basher, started):
        await _wait_until(
            lambda: "hello" in basher.get_buffer(f"{started}:stdout").get_text()
        )

    async def test_status_buffer_seeded_with_running_process(self, basher, started):
        status = json.loads(basher.get_buffer(f"{started}:status").get_text())
        assert status["running"] is True
        assert isinstance(status["pid"], int)

    async def test_stdin_writes_forward_to_process(self, basher):
        await basher.create_buffer("reader.sh", text="while read line; do echo \"got:$line\"; done\n")
        await basher.create_buffer("reader.sh[bash]", text="{}")
        await _wait_until(
            lambda: basher.get_buffer("reader.sh:status") is not None
        )

        await basher.write_buffer("reader.sh:stdin", "hello\n")

        await _wait_until(
            lambda: "got:hello" in basher.get_buffer("reader.sh:stdout").get_text()
        )

    async def test_process_exit_marks_handle_closed(self, basher):
        await basher.create_buffer("quitter.sh", text="exit 0\n")
        await basher.create_buffer("quitter.sh[bash]", text="{}")

        handle = basher.bash_processes["quitter.sh"]
        await _wait_until(lambda: handle.closed)

        assert handle.exit_code == 0

    async def test_drop_option_buffer_terminates_and_cleans_up(self, basher, started):
        handle = basher.bash_processes[started]

        result = await basher.drop_buffer(f"{started}[bash]")

        assert result["ok"]
        assert started not in basher.bash_processes
        for suffix in ("stdin", "stdout", "stderr", "status"):
            assert basher.get_buffer(f"{started}:{suffix}") is None
        assert handle.closed is True
        assert json.loads(basher.get_buffer(STATUS_BUFFER).get_text()) == []

    async def test_option_creation_rejects_invalid_json(self, basher):
        await basher.create_buffer("script.sh", text="echo hi\n")

        result = await basher.create_buffer("script.sh[bash]", text="not json")

        assert not result["ok"]
        assert "not valid JSON" in result["error"]

    async def test_option_creation_rejects_missing_origin(self, basher):
        result = await basher.create_buffer("missing.sh[bash]", text="{}")

        assert not result["ok"]
        assert "not found" in result["error"]

    async def test_option_creation_rejects_empty_script(self, basher):
        await basher.create_buffer("empty.sh", text="   \n")

        result = await basher.create_buffer("empty.sh[bash]", text="{}")

        assert not result["ok"]
        assert "is empty" in result["error"]

    async def test_option_creation_rejects_syntax_error(self, basher):
        await basher.create_buffer("broken.sh", text="echo 'unterminated\n")

        result = await basher.create_buffer("broken.sh[bash]", text="{}")

        assert not result["ok"]
        assert "syntax error" in result["error"]

    async def test_option_creation_rejects_unknown_config_field(self, basher):
        await basher.create_buffer("script.sh", text="echo hi\n")

        result = await basher.create_buffer("script.sh[bash]", text='{"bogus": 1}')

        assert not result["ok"]
        assert "unknown config fields" in result["error"]

    async def test_option_creation_rejects_non_bool_append_streams(self, basher):
        await basher.create_buffer("script.sh", text="echo hi\n")

        result = await basher.create_buffer("script.sh[bash]", text='{"append_streams": "yes"}')

        assert not result["ok"]
        assert "append_streams must be a boolean" in result["error"]

    async def test_script_runs_with_bash_not_sh(self, basher):
        # The syntax gate and the executor must be the same interpreter: a
        # bashism passes the gate and must actually run under /bin/bash --
        # under /bin/sh (dash) the script would fail before echoing.
        await basher.create_buffer("bashism.sh", text="if [[ 1 == 1 ]]; then echo bash-ok; fi\n")
        result = await basher.create_buffer("bashism.sh[bash]", text="{}")
        assert result["ok"], result

        await _wait_until(
            lambda: "bash-ok" in basher.get_buffer("bashism.sh:stdout").get_text()
        )


class TestRespawnOnTouch:
    async def test_touch_while_running_rejected(self, basher):
        await basher.create_buffer("sleeper.sh", text="sleep 30\n")
        await basher.create_buffer("sleeper.sh[bash]", text="{}")

        result = await basher.edit_buffer("sleeper.sh[bash]", old_string="{}", new_string='{"append_streams": true}')

        assert not result["ok"]
        assert "still running" in result["error"]

        # Clean up the running process.
        await basher.drop_buffer("sleeper.sh[bash]")

    async def test_touch_invalid_json_rejected(self, basher, started):
        result = await basher.edit_buffer(f"{started}[bash]", old_string="{}", new_string="{broken")

        assert not result["ok"]
        assert "not valid JSON" in result["error"]

    async def test_touch_invalid_config_rejected(self, basher, started):
        old_handle = basher.bash_processes[started]
        await _wait_until(lambda: old_handle.closed)

        result = await basher.edit_buffer(f"{started}[bash]", old_string="{}", new_string='{"bogus": 1}')

        assert not result["ok"]
        assert "unknown config fields" in result["error"]

    async def test_touch_respawns_finished_process_append_mode(self, basher, started):
        old_handle = basher.bash_processes[started]
        await _wait_until(lambda: old_handle.closed)

        result = await basher.edit_buffer(f"{started}[bash]", old_string="{}", new_string='{"append_streams": true}')
        assert result["ok"]

        new_handle = basher.bash_processes[started]
        assert new_handle is not old_handle

        # The previous run's output stays readable above the separator; the new run appends below it.
        await _wait_until(
            lambda: basher.get_buffer(f"{started}:stdout").get_text().count("hello") == 2
        )
        stdout = basher.get_buffer(f"{started}:stdout").get_text()
        assert "--- respawned ---" in stdout

    async def test_respawn_overwrites_streams_by_default(self, basher, started):
        old_handle = basher.bash_processes[started]
        await _wait_until(lambda: old_handle.closed)

        # The default respawn overwrites the output streams from scratch --
        # the old run's output is gone, no separator is written.
        result = await basher.edit_buffer(f"{started}[bash]", old_string="{}", new_string="{}")
        assert result["ok"]

        # Wait for the NEW run to finish: its output must have replaced the old.
        new_handle = basher.bash_processes[started]
        assert new_handle is not old_handle
        await _wait_until(lambda: new_handle.closed)

        stdout = basher.get_buffer(f"{started}:stdout").get_text()
        assert stdout.count("hello") == 1
        assert "--- respawned ---" not in stdout

    async def test_respawn_reruns_edited_script(self, basher, started):
        old_handle = basher.bash_processes[started]
        await _wait_until(lambda: old_handle.closed)

        # The script is re-read on respawn -- the edit takes effect on the next run.
        await basher.edit_buffer(started, old_string="hello", new_string="world")
        await basher.edit_buffer(f"{started}[bash]", old_string="{}", new_string="{}")

        await _wait_until(
            lambda: "world" in basher.get_buffer(f"{started}:stdout").get_text()
        )

    async def test_status_buffer_updates_on_exit(self, basher, started):
        handle = basher.bash_processes[started]
        await _wait_until(lambda: handle.closed)

        await _wait_until(
            lambda: '"running": false' in basher.get_buffer(f"{started}:status").get_text()
        )
        status = json.loads(basher.get_buffer(f"{started}:status").get_text())
        assert status["exit_code"] == 0


class TestLegacyBashBufferFlow:
    async def test_bash_prefixed_buffer_spawns_process(self, basher):
        await basher.create_buffer("bash:legacy", text="echo hi\n")

        assert "legacy" in basher.bash_processes
        await _wait_until(
            lambda: "hi" in basher.get_buffer("bash:legacy:stdout").get_text()
        )

        await basher.drop_buffer("bash:legacy")
        assert "legacy" not in basher.bash_processes
        assert basher.get_buffer("bash:legacy:stdout") is None

    async def test_empty_bash_buffer_rejected(self, basher):
        result = await basher.create_buffer("bash:empty", text="   \n")

        assert not result["ok"]
        assert "Empty bash buffer" in result["error"]


class TestProcessGroupTermination:
    """Dropping the [bash] option terminates the whole process group -- children
    the script spawned die with the shell, and death is awaited, not assumed."""

    async def test_drop_option_terminates_child_processes(self, basher):
        await basher.create_buffer("leaker.sh", text="echo started; sleep 300.777\n")
        await basher.create_buffer("leaker.sh[bash]", text="{}")
        await _wait_until(lambda: basher.get_buffer("leaker.sh:status") is not None)

        await basher.drop_buffer("leaker.sh[bash]")

        # The child sleep died with the shell -- the process group was signalled.
        def child_gone() -> bool:
            return subprocess.run(["pgrep", "-f", "sleep 300.777"], capture_output=True).returncode != 0

        await _wait_until(child_gone, timeout=10.0)

    async def test_drop_escalates_to_sigkill_and_awaits_death(self, basher):
        """A script trapping SIGTERM is escalated to SIGKILL -- the drop returns
        after the process is really dead (exit code is real, no zombie lingers)."""
        await basher.create_buffer("stubborn.sh", text="trap '' TERM; echo started; sleep 300.778\n")
        await basher.create_buffer("stubborn.sh[bash]", text="{}")
        await _wait_until(lambda: basher.get_buffer("stubborn.sh:status") is not None)
        handle = basher.bash_processes["stubborn.sh"]

        await basher.drop_buffer("stubborn.sh[bash]")

        def group_gone() -> bool:
            return subprocess.run(["pgrep", "-f", "sleep 300.778"], capture_output=True).returncode != 0

        await _wait_until(group_gone, timeout=10.0)
        assert basher.get_buffer("stubborn.sh:status") is None
        assert handle.closed
        assert handle.exit_code is not None

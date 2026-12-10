"""Unit tests for the BufferEventEngine -- batching, windowing, and drain ordering."""

from __future__ import annotations

import asyncio
import time
from typing import Any, Callable

from watchdog.events import DirCreatedEvent, FileCreatedEvent, FileDeletedEvent, FileModifiedEvent, FileMovedEvent

from peteos.utils.watchdog import FileSystemEvent

from petekit.text.buffer_event_engine import BufferEventEngine


class _Recorder:
    """Collects the engine's dispatches -- a journal of batches and others plus batch timestamps."""

    def __init__(self) -> None:
        # Own the journal -- ('batch', events) and ('other', event) entries in dispatch order.
        self.journal: list[tuple[str, Any]] = []

        # Own the batch timestamps -- the timing assertions read them.
        self.batch_times: list[float] = []

        # Hold the drain gate -- when set, the first batch waits on it to simulate a slow drain.
        self.hold: asyncio.Event | None = None

        # Own the failure injection -- the batch processor raises once when set.
        self.fail_batch = False

    async def on_batch(self, events: list[FileSystemEvent]) -> None:
        # Journal the batch and its timestamp -- the timing assertions read the latter.
        self.journal.append(("batch", list(events)))
        self.batch_times.append(time.monotonic())

        # Inject the configured failure -- the engine must log it and keep draining.
        if self.fail_batch:
            self.fail_batch = False
            raise RuntimeError("injected batch failure")

        # Hold the drain open when the test asks for it -- mid-drain arrivals queue behind.
        if self.hold is not None and len(self.batches) == 1:
            await self.hold.wait()

    @property
    def batches(self) -> list[list[FileSystemEvent]]:
        # Return the batch dispatches in order -- extracted from the journal.
        return [events for kind, events in self.journal if kind == "batch"]

    @property
    def others(self) -> list[FileSystemEvent]:
        # Return the other-class dispatches in order -- extracted from the journal.
        return [event for kind, event in self.journal if kind == "other"]

    async def on_other(self, event: FileSystemEvent) -> None:
        # Journal the other-class dispatch.
        self.journal.append(("other", event))


def _engine(
    recorder: _Recorder,
    debounce: float = 0.05,
    ignore: Callable[[FileSystemEvent], bool] | None = None,
) -> BufferEventEngine:
    """Build an engine over the recorder with a test-sized debounce window."""
    return BufferEventEngine(recorder.on_batch, recorder.on_other, ignore=ignore, debounce=debounce, name="test-engine")


async def _await_idle(engine: BufferEventEngine, timeout: float = 5.0) -> None:
    """Wait until the engine task ends -- fails the test when it does not quiesce in time."""
    deadline = time.monotonic() + timeout
    while engine._task is not None:
        assert time.monotonic() < deadline, "engine did not quiesce in time"
        await asyncio.sleep(0.005)


class TestBatching:
    async def test_burst_of_creations_becomes_one_batch(self):
        recorder = _Recorder()
        engine = _engine(recorder)

        # Submit a burst of creations -- a directory copy lands one event per file.
        for i in range(10):
            engine.submit(FileCreatedEvent(f"/dir/buffer-{i}"))
        await _await_idle(engine)

        # The burst is one batch, in arrival order, with no others involved.
        assert len(recorder.batches) == 1
        assert [event.src_path for event in recorder.batches[0]] == [f"/dir/buffer-{i}" for i in range(10)]
        assert recorder.others == []

    async def test_moved_event_is_creation_class(self):
        recorder = _Recorder()
        engine = _engine(recorder)

        # Submit a creation and a move into the watched directory.
        engine.submit(FileCreatedEvent("/dir/a"))
        engine.submit(FileMovedEvent("/tmp/x", "/dir/b"))
        await _await_idle(engine)

        # Both land in the same batch -- a rename is a creation in disguise.
        assert len(recorder.batches) == 1
        assert len(recorder.batches[0]) == 2

    async def test_directory_events_are_dropped(self):
        recorder = _Recorder()
        engine = _engine(recorder)

        # Submit a directory event -- only files can correspond to buffers.
        engine.submit(DirCreatedEvent("/dir/sub"))

        # Nothing was queued and no task started.
        assert engine._task is None
        assert recorder.journal == []


class TestOrdering:
    async def test_modify_during_window_queues_behind_batch(self):
        recorder = _Recorder()
        engine = _engine(recorder)

        # Submit a creation and a modify for the same file -- a copy produces both.
        engine.submit(FileCreatedEvent("/dir/a"))
        engine.submit(FileModifiedEvent("/dir/a"))
        await _await_idle(engine)

        # The modify trailed the batch -- the batch carries the file's first content, the modify its final content.
        assert len(recorder.batches) == 1
        assert len(recorder.others) == 1
        assert [kind for kind, _ in recorder.journal] == ["batch", "other"]

    async def test_modify_while_idle_runs_alone(self):
        recorder = _Recorder()
        engine = _engine(recorder)

        # Submit a lone modify while the engine is idle -- the historical per-event behavior.
        engine.submit(FileModifiedEvent("/dir/a"))
        await _await_idle(engine)

        # The modify ran without batching and no creation batch happened.
        assert recorder.batches == []
        assert [event.src_path for event in recorder.others] == ["/dir/a"]

    async def test_delete_while_idle_runs_alone(self):
        recorder = _Recorder()
        engine = _engine(recorder)

        # Submit a lone delete while the engine is idle.
        engine.submit(FileDeletedEvent("/dir/a"))
        await _await_idle(engine)

        # The delete ran without batching.
        assert recorder.batches == []
        assert len(recorder.others) == 1

    async def test_creation_mid_drain_gets_a_fresh_window(self):
        debounce = 0.2
        recorder = _Recorder()
        recorder.hold = asyncio.Event()
        engine = _engine(recorder, debounce=debounce)

        # Submit a creation and wait until the first batch is inside the processor.
        engine.submit(FileCreatedEvent("/dir/a"))
        deadline = time.monotonic() + 5.0
        while not recorder.batches:
            assert time.monotonic() < deadline, "first batch never started"
            await asyncio.sleep(0.005)
        release_time = time.monotonic()

        # Submit a creation mid-drain and release the drain.
        engine.submit(FileCreatedEvent("/dir/b"))
        recorder.hold.set()
        await _await_idle(engine)

        # The mid-drain creation waited out a fresh window -- not the residual window instant.
        assert len(recorder.batches) == 2
        assert [event.src_path for event in recorder.batches[1]] == ["/dir/b"]
        assert recorder.batch_times[1] - release_time >= debounce * 0.8


class TestWindowing:
    async def test_modify_does_not_reset_the_window(self):
        debounce = 0.2
        recorder = _Recorder()
        engine = _engine(recorder, debounce=debounce)
        start = time.monotonic()

        # Submit a creation, then a modify mid-window -- updates must not extend the window.
        engine.submit(FileCreatedEvent("/dir/a"))
        await asyncio.sleep(debounce * 0.6)
        engine.submit(FileModifiedEvent("/dir/a"))
        await _await_idle(engine)

        # The batch fired at about the debounce -- a reset would push it past 1.5 windows.
        assert recorder.batch_times[0] - start < debounce * 1.5
        assert len(recorder.others) == 1


class TestResilience:
    async def test_failing_batch_processor_never_stalls_the_drain(self, caplog):
        recorder = _Recorder()
        engine = _engine(recorder)

        # Submit a creation and a modify, with the batch processor configured to fail once.
        recorder.fail_batch = True
        engine.submit(FileCreatedEvent("/dir/a"))
        engine.submit(FileModifiedEvent("/dir/a"))
        await _await_idle(engine)

        # The failing batch did not discard the queued modify, and the failure was logged loudly.
        assert len(recorder.others) == 1
        assert "creation batch processor failed" in caplog.text

        # The engine still works afterwards.
        engine.submit(FileCreatedEvent("/dir/b"))
        await _await_idle(engine)
        assert len(recorder.batches) == 2

    async def test_stop_mid_window_discards_queued_events(self, caplog):
        recorder = _Recorder()
        engine = _engine(recorder, debounce=0.5)

        # Submit events and let the task open its long window.
        engine.submit(FileCreatedEvent("/dir/a"))
        engine.submit(FileModifiedEvent("/dir/a"))
        await asyncio.sleep(0.05)
        await engine.stop()

        # Nothing was processed -- the window never closed -- and the discard is loud.
        assert recorder.journal == []
        assert engine._task is None
        assert "discarded" in caplog.text

    async def test_submit_after_stop_is_dropped(self, caplog):
        recorder = _Recorder()
        engine = _engine(recorder, debounce=0.5)
        await engine.stop()

        # Submit after stop -- the guard drops it loudly instead of starting a zombie task.
        engine.submit(FileCreatedEvent("/dir/a"))
        assert engine._task is None
        assert "submit after stop" in caplog.text


class TestIgnore:
    async def test_ignored_events_are_dropped_before_queuing(self):
        recorder = _Recorder()
        engine = _engine(recorder, ignore=lambda event: True)

        # Submit an event the owner marks irrelevant -- it never queues and no engine task starts.
        engine.submit(FileCreatedEvent("/dir/a"))
        assert engine._task is None
        assert recorder.journal == []

    async def test_ignore_is_applied_per_event(self):
        recorder = _Recorder()
        # The predicate ignores created events only -- moved events flow.
        engine = _engine(recorder, ignore=lambda event: isinstance(event, FileCreatedEvent))

        engine.submit(FileCreatedEvent("/dir/a"))
        engine.submit(FileMovedEvent("/dir/a.tmp", "/dir/b"))
        await _await_idle(engine)

        # The moved event was not swallowed by the created event's ignore.
        assert len(recorder.batches) == 1
        assert [event.dest_path for event in recorder.batches[0]] == ["/dir/b"]

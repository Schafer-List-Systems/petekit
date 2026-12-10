"""Buffer event engine -- batches watchdog file events for the buffer manager.

The engine sits between the file-watcher and the buffer manager's handlers.
Creation-class events (created, moved) accumulate behind a debounce window so
a burst of copied files is processed as one batch, and other-class events
(modified, deleted) queue behind that batch and run after it. When idle,
other-class events run at once, preserving the historical per-event behavior.
The engine owns when events run; the injected processors own what they mean.
"""

from __future__ import annotations

import asyncio
from typing import Awaitable, Callable

from watchdog.events import (
    FileCreatedEvent,
    FileMovedEvent,
)

from peteos.utils import get_logger
from peteos.utils.watchdog import FileSystemEvent

_logger = get_logger(__name__)


def _is_creation_event(event: FileSystemEvent) -> bool:
    """Return True when the event can introduce a buffer that did not exist before."""
    # A move into the watched directory is a creation in disguise -- it lands
    # through the same batch as the created files.
    return isinstance(event, (FileCreatedEvent, FileMovedEvent))


class BufferEventEngine:
    """Batches watchdog file events into debounced creation batches.

    Args:
        process_creation_batch: Called with the queued creation-class events
            of one drain round, in arrival order -- the callee owns the
            ordering semantics, such as the buffer manager's dependency-aware
            processing.
        process_other: Called once per queued other-class event, in arrival
            order, after the creation batch of the same round.
        ignore: Optional predicate consulted at submit time -- an event it
            rejects is dropped before queuing. The owner's knowledge of which
            files cannot correspond to buffers lives here, not in the engine.
        debounce: The window in seconds -- creation-class arrivals restart it,
            its expiry without an arrival closes it.
        name: Identifier for this engine's log lines.
    """

    def __init__(
        self,
        process_creation_batch: Callable[[list[FileSystemEvent]], Awaitable[None]],
        process_other: Callable[[FileSystemEvent], Awaitable[None]],
        ignore: Callable[[FileSystemEvent], bool] | None = None,
        debounce: float = 0.05,
        name: str = "BufferEventEngine",
    ) -> None:
        # Own the injected processors -- the engine times and orders events, the callee decides what an event means.
        self._process_creation_batch = process_creation_batch
        self._process_other = process_other

        # Own the ignore predicate -- events it rejects never reach the queue, and the
        # owner's knowledge of what cannot be a buffer lives here.
        self._ignore = ignore

        # Own the debounce window -- creation-class arrivals restart it, its expiry closes it.
        self._debounce = debounce

        # Own the log identity for this engine's lines.
        self._name = name

        # Hold the queued events in arrival order -- the queue is the source of truth,
        # the window event below is only a wake-up hint.
        self._queue: list[FileSystemEvent] = []

        # Signal the sleeping window that a creation arrived -- set by submit, cleared before every wait.
        self._window_event = asyncio.Event()

        # Own the stopped flag -- submissions after stop are dropped loudly.
        self._stopped = False

        # Hold the running engine task -- None means idle, and its absence is the idle state.
        self._task: asyncio.Task | None = None

    def submit(self, event: FileSystemEvent) -> None:
        """Hand one watchdog event to the engine -- called on the loop thread.

        Directory events and events the ignore predicate rejects are dropped;
        everything else is enqueued in arrival order. A creation-class event
        restarts an open window, and an idle engine starts its task.
        """
        # Guard: submissions after stop are dropped loudly -- the owner has shut the engine down.
        if self._stopped:
            _logger.warning(f"[{self._name}] submit after stop dropped '{event.src_path}'")
            return

        # Drop directory events -- only files can correspond to buffers.
        if event.is_directory:
            return

        # Drop events the owner marks irrelevant -- silent, because a dropped event is
        # the expected outcome for files that cannot be buffers.
        if self._ignore is not None and self._ignore(event):
            return

        # Enqueue the event -- the running task picks it up, or a new task starts below.
        self._queue.append(event)

        # Start the engine task when idle -- creations get their window, a lone other runs at once.
        if self._task is None:
            self._task = asyncio.create_task(self._run(), name=f"{self._name}/engine")
            return

        # Wake the sleeping window on a creation -- the clock restarts from this arrival.
        if _is_creation_event(event):
            self._window_event.set()

    async def stop(self) -> None:
        """Cancel the engine task and discard the queue -- shutdown drops deferred processing, loudly.

        Safe to call when idle or repeatedly.
        """
        # Mark the engine stopped -- later submissions are dropped by the guard above.
        self._stopped = True

        # Cancel the running engine task, if any -- the queue is not drained on stop.
        task = self._task
        if task is not None:
            task.cancel()
            try:
                await task
            except asyncio.CancelledError:
                # Cancellation is the expected outcome here -- the task unwinds at its await point.
                pass
            self._task = None

        # Discard whatever is queued -- shutdown prefers honesty over silent deferral.
        if self._queue:
            _logger.warning(f"[{self._name}] stopped -- {len(self._queue)} queued event(s) discarded")
            self._queue.clear()

    async def _run(self) -> None:
        """Drain the queue until it empties -- the engine task's whole life.

        Each round windows on pending creations and processes them as one
        batch, then processes the other-class events that trailed. Events
        arriving mid-round queue for the next round.
        """
        try:
            while self._queue:
                # Window on pending creations -- creations always get their debounce window, even mid-drain.
                if any(_is_creation_event(event) for event in self._queue):
                    await self._await_window()

                    # Take the creation-class events as one batch, in arrival order.
                    batch = [event for event in self._queue if _is_creation_event(event)]
                    self._queue = [event for event in self._queue if not _is_creation_event(event)]

                    # Dispatch the batch -- traced at debug level, since a batch fires on every buffer write.
                    _logger.debug(f"[{self._name}] processing {len(batch)} queued creation event(s) as one batch")
                    await self._safe_process_creation_batch(batch)

                # Take the other-class events -- they trail the creation batch in arrival order.
                others = [event for event in self._queue if not _is_creation_event(event)]
                self._queue = [event for event in self._queue if _is_creation_event(event)]
                for event in others:
                    await self._safe_process_other(event)
        except Exception:
            # An engine bug must not brick the engine -- log it and let the next event restart the task.
            _logger.exception(f"[{self._name}] engine task failed unexpectedly")
        finally:
            # Leave idle -- the task reference is the idle state, and no await intervenes above this line.
            self._task = None

    async def _await_window(self) -> None:
        """Wait out the debounce window -- a creation-class arrival restarts it.

        Returns once the window has elapsed without a creation-class arrival.
        The queue is the source of truth; the window event only wakes the sleeper.
        """
        # Restart the clock for every creation that arrives mid-window.
        while True:
            # Clear the hint -- only arrivals after this point count for this round.
            self._window_event.clear()

            # Wait for either the window to elapse or a creation to arrive.
            try:
                await asyncio.wait_for(self._window_event.wait(), timeout=self._debounce)
            except asyncio.TimeoutError:
                # The window elapsed without a creation -- it closes.
                return

            # A creation arrived mid-window -- loop and restart the clock.

    async def _safe_process_creation_batch(self, batch: list[FileSystemEvent]) -> None:
        """Dispatch one creation batch to the injected processor -- a raising processor never stalls the drain."""
        try:
            await self._process_creation_batch(batch)
        except Exception:
            # Log with full context and continue -- one bad batch must not discard the queue.
            _logger.exception(f"[{self._name}] creation batch processor failed ({len(batch)} event(s))")

    async def _safe_process_other(self, event: FileSystemEvent) -> None:
        """Dispatch one other-class event to the injected processor -- a raising processor never stalls the drain."""
        try:
            await self._process_other(event)
        except Exception:
            # Log with full context and continue -- one bad event must not discard the queue.
            _logger.exception(f"[{self._name}] other-event processor failed for '{event.src_path}'")

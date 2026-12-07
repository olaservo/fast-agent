"""Experimental Task Event Streams: follow a task's ``eventStream`` through MCP Events.

Draft extension to the SEP-2663 ``Task`` (modelcontextprotocol/ext-events PR 2),
plus an experimental ``eventStreams`` list. A task may name SEP-3415 event types
and arguments; the client subscribes with them while the task runs and ends the
subscriptions once the task reaches a terminal status. Task status is still
watched via ``tasks/get``.

In ``auto`` mode every offered stream is subscribed. In ``choice`` mode the
streams are offered to the model, which subscribes through the ``tasks`` tool.
"""

from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING, Any, Literal, Protocol

from fast_agent.core.logging.logger import get_logger
from fast_agent.mcp.events_extension import server_supports_mcp_events
from fast_agent.mcp.events_subscriptions import SubscriptionTask
from fast_agent.mcp.tasks_manager import redact_task_id

if TYPE_CHECKING:
    from mcp_types import ServerCapabilities

    from fast_agent.mcp.events_subscriptions import EventSubscription, EventSubscriptionManager
    from fast_agent.mcp.tasks_extension import TaskEventStream
    from fast_agent.mcp.tasks_manager import TaskEntry

logger = get_logger(__name__)

type TaskEventStreamsMode = Literal["auto", "choice", "off"]
# A local task handle and an event stream name.
type _StreamKey = tuple[str, str]


class TaskEventStreamHost(Protocol):
    """What ``TaskEventStreamLinks`` needs from the aggregator."""

    @property
    def events(self) -> EventSubscriptionManager: ...

    def cached_capabilities(self, server_name: str) -> ServerCapabilities | None: ...


class TaskEventStreamLinks:
    """Subscriptions opened for task event streams, keyed by local task handle and stream."""

    def __init__(self, host: TaskEventStreamHost, *, mode: TaskEventStreamsMode = "auto") -> None:
        self._host = host
        self.mode: TaskEventStreamsMode = mode
        self._subs: dict[_StreamKey, EventSubscription] = {}
        self._links: dict[str, SubscriptionTask] = {}
        self._subscribing: dict[_StreamKey, asyncio.Task[EventSubscription | None]] = {}
        self._finished: set[str] = set()
        self._dropped: set[str] = set()
        self._background: set[asyncio.Task[Any]] = set()

    def subscription_key(self, handle: str, name: str) -> str | None:
        """Return the event subscription key opened for ``handle``'s stream ``name``, if any."""
        subscription = self._subs.get((handle, name))
        return subscription.key if subscription is not None else None

    def accepts(self, entry: TaskEntry) -> bool:
        """Whether streams offered by ``entry``'s task can be followed."""
        if self.mode == "off":
            return False
        if not server_supports_mcp_events(self._host.cached_capabilities(entry.server_name)):
            logger.debug(f"Server for {entry.handle} lacks MCP Events; ignoring event streams")
            return False
        return True

    def offer(self, entry: TaskEntry, streams: list[TaskEventStream]) -> None:
        """Subscribe to followed streams that have no live subscription.

        ``auto`` follows every stream. ``choice`` follows the ones the model
        subscribed to, so they recover after their subscription failed.
        """
        for stream in streams:
            if self.mode == "auto" or (entry.handle, stream.name) in self._subs:
                self._attach(entry, stream)

    async def subscribe(self, entry: TaskEntry, name: str) -> EventSubscription:
        """Subscribe to the task's offered stream ``name`` and wait for the result."""
        stream = next((s for s in entry.event_streams if s.name == name), None)
        if stream is None:
            raise ValueError(f"Task '{entry.handle}' does not offer an event stream '{name}'.")
        if entry.is_terminal:
            raise ValueError(f"Task '{entry.handle}' has already finished.")
        key = (entry.handle, name)
        pending = self._attach(entry, stream) or self._subscribing.get(key)
        if pending is not None:
            await pending
        subscription = self._subs.get(key)
        current = (
            self._host.events.subscription(subscription.key) if subscription is not None else None
        )
        if current is None:
            raise LookupError(f"Task '{entry.handle}' is no longer tracked.")
        return current

    async def describe(self, entry: TaskEntry) -> list[tuple[str, str | None]]:
        """Return each offered stream's name and ``events/list`` description."""
        try:
            descriptors = await self._host.events.list_descriptors(entry.server_name)
        except Exception as exc:
            logger.warning(f"Could not list event types for {entry.handle}: {exc}")
            descriptors = []
        descriptions = {descriptor.name: descriptor.description for descriptor in descriptors}
        return [(stream.name, descriptions.get(stream.name)) for stream in entry.event_streams]

    def _attach(
        self, entry: TaskEntry, stream: TaskEventStream
    ) -> asyncio.Task[EventSubscription | None] | None:
        """Start subscribing in the background unless a live subscription exists.

        Resumes from the last cursor of an earlier subscription, otherwise from
        ``initialCursor``. A stream that ended normally is not resubscribed.
        """
        key = (entry.handle, stream.name)
        if key in self._subscribing or entry.handle in self._finished:
            return None
        cursor = stream.initial_cursor
        previous = self._subs.get(key)
        if previous is not None:
            current = self._host.events.subscription(previous.key)
            if current is not None and current.status != "terminated":
                return None
            if previous.cursor is not None:
                cursor = previous.cursor
        task = asyncio.create_task(
            self._subscribe(entry, stream, cursor),
            name=f"mcp-task-event-stream:{entry.handle}:{stream.name}",
        )
        task.add_done_callback(lambda done: _log_failure(entry, stream, done))
        self._subscribing[key] = task
        return task

    async def _subscribe(
        self, entry: TaskEntry, stream: TaskEventStream, cursor: str | None
    ) -> EventSubscription | None:
        handle = entry.handle
        link = SubscriptionTask(handle, entry.remote_task_id)
        try:
            subscription = await self._host.events.subscribe(
                entry.server_name,
                stream.name,
                stream.arguments,
                wake=True,
                origin="task",
                cursor=cursor,
                task=link,
            )
        finally:
            self._subscribing.pop((handle, stream.name), None)
            dropped = handle in self._dropped
            if dropped and not self._has_pending(handle):
                self._dropped.discard(handle)
        if dropped:
            await self._unsubscribe(handle, subscription.key)
            return None
        self._subs[(handle, stream.name)] = subscription
        self._links[handle] = link
        owner = subscription.task
        if subscription.origin == "task" and owner is not None and not self._follows(owner.handle):
            # The task that owned it no longer follows it, so this one carries it on.
            subscription.task = link
        if handle in self._finished:
            await self._complete(handle, subscription.key)
        return subscription

    def _has_pending(self, handle: str) -> bool:
        return any(key[0] == handle for key in self._subscribing)

    def _follows(self, handle: str) -> bool:
        """Whether ``handle``'s task still runs and follows a stream."""
        return handle not in self._finished and any(key[0] == handle for key in self._subs)

    def finish(self, handle: str) -> None:
        """End ``handle``'s subscriptions after its task reached a terminal status."""
        if handle in self._finished:
            return
        subscriptions = [sub for key, sub in self._subs.items() if key[0] == handle]
        if not subscriptions and not self._has_pending(handle):
            return
        self._finished.add(handle)
        for subscription in subscriptions:
            self._spawn(self._complete(handle, subscription.key))

    def drop(self, handle: str) -> None:
        """Remove ``handle``'s subscriptions after its task entry was removed."""
        self._finished.discard(handle)
        self._links.pop(handle, None)
        if self._has_pending(handle):
            self._dropped.add(handle)
        for key in [key for key in self._subs if key[0] == handle]:
            self._spawn(self._unsubscribe(handle, self._subs.pop(key).key))

    def _task_owned(self, key: str) -> bool:
        """Whether ``key`` is still a task subscription, not one the user or model made."""
        subscription = self._host.events.subscription(key)
        return subscription is not None and subscription.origin == "task"

    def _release(self, handle: str, key: str) -> bool:
        """Whether ``handle`` may end subscription ``key``.

        Only the task that owns a subscription ends it. When another running
        task follows the same stream, the subscription passes to that task.
        """
        subscription = self._host.events.subscription(key)
        if subscription is None or subscription.origin != "task":
            return False
        if subscription.task is None or subscription.task.handle != handle:
            return False
        for (other, _), followed in self._subs.items():
            if other != handle and followed.key == key and self._follows(other):
                subscription.task = self._links[other]
                return False
        return True

    async def _complete(self, handle: str, key: str) -> None:
        if self._release(handle, key):
            await self._host.events.complete(key, final_poll=True, task_handle=handle)

    async def _unsubscribe(self, handle: str, key: str) -> None:
        if self._release(handle, key):
            await self._host.events.unsubscribe(key)

    def _spawn(self, coro: Any) -> None:
        task = asyncio.create_task(coro)
        self._background.add(task)
        task.add_done_callback(self._background.discard)

    async def reset(self) -> None:
        """Unsubscribe every task subscription and forget all tasks."""
        keys = [subscription.key for subscription in self._subs.values()]
        await self.aclose()
        for key in keys:
            if self._task_owned(key):
                await self._host.events.unsubscribe(key)

    async def aclose(self) -> None:
        pending = [*self._subscribing.values(), *self._background]
        for task in pending:
            task.cancel()
        if pending:
            await asyncio.gather(*pending, return_exceptions=True)
        self._subscribing.clear()
        self._subs.clear()
        self._links.clear()
        self._finished.clear()
        self._dropped.clear()


def _log_failure(
    entry: TaskEntry,
    stream: TaskEventStream,
    task: asyncio.Task[EventSubscription | None],
) -> None:
    if task.cancelled() or (exc := task.exception()) is None:
        return
    reason = redact_task_id(
        str(exc) or type(exc).__name__,
        remote_task_id=entry.remote_task_id,
        handle=entry.handle,
    )
    logger.warning(f"Could not subscribe to {stream.name} for {entry.handle}: {reason}")

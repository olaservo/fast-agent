"""Experimental Task Event Sources: follow a task's ``eventSource`` through MCP Events.

Draft extension to SEP-2663 ``CreateTaskResult`` (modelcontextprotocol/ext-events
PR 2). A task may name an SEP-3415 event type and arguments; the client
subscribes with them while the task runs and ends the subscription once the
task reaches a terminal status. Task status is still watched via ``tasks/get``.
"""

from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING, Any, Callable, Protocol

from fast_agent.core.logging.logger import get_logger
from fast_agent.mcp.events_extension import server_supports_mcp_events
from fast_agent.mcp.events_subscriptions import SubscriptionTask
from fast_agent.mcp.tasks_manager import redact_task_id

if TYPE_CHECKING:
    from mcp_types import ServerCapabilities

    from fast_agent.mcp.events_subscriptions import EventSubscriptionManager
    from fast_agent.mcp.tasks_extension import TaskEventSource
    from fast_agent.mcp.tasks_manager import TaskEntry

logger = get_logger(__name__)


class TaskEventSourceHost(Protocol):
    """What ``TaskEventSourceLinks`` needs from the aggregator."""

    @property
    def events(self) -> EventSubscriptionManager: ...

    def cached_capabilities(self, server_name: str) -> ServerCapabilities | None: ...


class TaskEventSourceLinks:
    """Subscriptions opened for task event sources, keyed by local task handle."""

    def __init__(self, host: TaskEventSourceHost) -> None:
        self._host = host
        self._keys: dict[str, str] = {}
        self._subscribing: dict[str, asyncio.Task[None]] = {}
        self._finished: set[str] = set()
        self._dropped: set[str] = set()
        self._background: set[asyncio.Task[Any]] = set()
        self._listening = False
        self.on_event: Callable[[str], None] | None = None

    def subscription_key(self, handle: str) -> str | None:
        """Return the event subscription key opened for ``handle``, if any."""
        return self._keys.get(handle)

    def attach(self, entry: TaskEntry, source: TaskEventSource) -> bool:
        """Start subscribing to ``source`` for ``entry`` in the background.

        Returns False when the task's server does not support MCP Events.
        """
        if not server_supports_mcp_events(self._host.cached_capabilities(entry.server_name)):
            logger.debug(f"Server for {entry.handle} lacks MCP Events; ignoring eventSource")
            return False
        if entry.handle in self._keys or entry.handle in self._subscribing:
            return True
        if not self._listening:
            self._listening = True
            self._host.events.add_listener(self._note_item)
        task = asyncio.create_task(
            self._subscribe(entry, source), name=f"mcp-task-event-source:{entry.handle}"
        )
        self._subscribing[entry.handle] = task
        return True

    async def _subscribe(self, entry: TaskEntry, source: TaskEventSource) -> None:
        handle = entry.handle
        try:
            subscription = await self._host.events.subscribe(
                entry.server_name,
                source.name,
                source.arguments,
                wake=True,
                origin="task",
                cursor=source.initial_cursor,
                task=SubscriptionTask(handle, entry.remote_task_id),
            )
        except Exception as exc:
            reason = redact_task_id(
                str(exc) or type(exc).__name__,
                remote_task_id=entry.remote_task_id,
                handle=handle,
            )
            logger.warning(f"Could not subscribe to event source for {handle}: {reason}")
            self._dropped.discard(handle)
            return
        finally:
            self._subscribing.pop(handle, None)
        if handle in self._dropped:
            self._dropped.discard(handle)
            await self._host.events.unsubscribe(subscription.key)
            return
        self._keys[handle] = subscription.key
        if handle in self._finished:
            await self._host.events.complete(subscription.key, final_poll=True)

    def _note_item(self, item: Any) -> None:
        """Tell the task manager which task an incoming event belongs to."""
        if item.kind != "event" or self.on_event is None:
            return
        for handle, key in self._keys.items():
            if key == item.subscription_key:
                self.on_event(handle)
                return

    def finish(self, handle: str) -> None:
        """End ``handle``'s subscription after its task reached a terminal status."""
        if handle in self._finished:
            return
        if handle in self._subscribing:
            self._finished.add(handle)
            return
        key = self._keys.get(handle)
        if key is not None:
            self._finished.add(handle)
            self._spawn(self._host.events.complete(key, final_poll=True))

    def drop(self, handle: str) -> None:
        """Remove ``handle``'s subscription after its task entry was removed."""
        self._finished.discard(handle)
        if handle in self._subscribing:
            self._dropped.add(handle)
        key = self._keys.pop(handle, None)
        if key is not None:
            self._spawn(self._host.events.unsubscribe(key))

    def _spawn(self, coro: Any) -> None:
        task = asyncio.create_task(coro)
        self._background.add(task)
        task.add_done_callback(self._background.discard)

    async def reset(self) -> None:
        """Unsubscribe every task subscription and forget all tasks."""
        keys = list(self._keys.values())
        await self.aclose()
        for key in keys:
            await self._host.events.unsubscribe(key)

    async def aclose(self) -> None:
        pending = [*self._subscribing.values(), *self._background]
        for task in pending:
            task.cancel()
        if pending:
            await asyncio.gather(*pending, return_exceptions=True)
        self._subscribing.clear()
        self._keys.clear()
        self._finished.clear()
        self._dropped.clear()

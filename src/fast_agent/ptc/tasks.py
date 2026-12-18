"""Task objects for calls from code under ``ptc.nested_tasks: typed``.

A call to a tool of a server that declares the MCP tasks extension returns a ``Task`` instead
of the tool's value. A call the server answered at once is an already-completed ``Task``. The
object lives host-side and reaches the sandbox as a Monty class instance: ``task_id`` is sent
with it, ``status`` and ``status_message`` are read from the task manager's entry when code
asks for them, and the methods run through ``McpTaskManager``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from fast_agent.constants import FAST_AGENT_PTC_TASK
from fast_agent.ptc.values import ToolCallFailed, tool_result_to_value

if TYPE_CHECKING:
    from collections.abc import Mapping

    from mcp_types import CallToolResult
    from pydantic_monty import ClassInstance

    from fast_agent.mcp.tasks_manager import McpTaskManager, TaskEntry
    from fast_agent.ptc.values import MediaStore

GET_TASK_FUNCTION_NAME = "get_task"
TASK_STUBS = '''\
class Task[T]:
    """A tool call that may still be running on the server."""

    task_id: str | None
    """The server's task ID, or None when the server answered at once."""
    status: Literal["working", "input_required", "completed", "cancelled", "failed"]
    status_message: str | None

    async def poll(self) -> Task[T]:
        """Fetch the task's status from the server."""
        ...

    async def cancel(self) -> None:
        """Ask the server to cancel the task."""
        ...

    async def wait(self, timeout: float | None = None) -> T:
        """Wait for the task to end and return the tool's result. Raises if the task failed or
        was cancelled, and TimeoutError if it is still running after `timeout` seconds."""
        ...

def get_task(task_id: str) -> Task[Any]:
    """Return the Task with this `task_id`, such as one started in an earlier run."""
    ...
'''


@dataclass(frozen=True, slots=True)
class TaskOrigin:
    """The sandbox function whose call created a task, for naming errors and unwrapping."""

    name: str
    unwrap_result: bool = False


class Task:
    """Host side of a sandbox ``Task``: a tracked MCP task, or a result the server gave at once."""

    def __init__(
        self,
        origin: TaskOrigin,
        media: MediaStore,
        *,
        manager: McpTaskManager | None = None,
        entry: TaskEntry | None = None,
        result: CallToolResult | None = None,
    ) -> None:
        self._origin = origin
        self._media = media
        self._manager = manager
        self._entry = entry
        self._value: Any = None
        self._error: ToolCallFailed | None = None
        if entry is None and result is not None:
            try:
                self._value = self._convert(result)
            except ToolCallFailed as exc:
                self._error = exc
        from pydantic_monty import ClassInstance

        self.sandbox = ClassInstance(
            self,
            eager_attrs=("task_id",),
            lazy_attrs={"status", "status_message"},
            allowed_methods={"poll", "cancel", "wait"},
        )

    @property
    def task_id(self) -> str | None:
        return self._entry.remote_task_id if self._entry is not None else None

    @property
    def status(self) -> str:
        entry = self._entry
        if entry is None:
            return "failed" if self._error is not None else "completed"
        return "failed" if entry.expired else entry.status

    @property
    def status_message(self) -> str | None:
        entry = self._entry
        if entry is None:
            return str(self._error) if self._error is not None else None
        if entry.status_message is not None:
            return entry.status_message
        if entry.expired:
            return entry.last_poll_error
        return entry.error.message if entry.error is not None else None

    async def poll(self) -> ClassInstance:
        entry = self._entry
        if entry is not None and self._manager is not None and not entry.is_terminal:
            await self._manager.refresh_task(entry.handle, interactive=True)
        return self.sandbox

    async def cancel(self) -> None:
        entry = self._entry
        if entry is not None and self._manager is not None and not entry.is_terminal:
            await self._manager.cancel_task(entry.handle)

    async def wait(self, timeout: float | None = None) -> Any:
        if timeout is not None and (
            isinstance(timeout, bool) or not isinstance(timeout, int | float) or timeout < 0
        ):
            raise ValueError("timeout must be a non-negative number of seconds or None")
        entry = self._entry
        if entry is None:
            if self._error is not None:
                raise self._error
            return self._value
        if self._manager is not None:
            if entry.is_terminal:
                self._manager.acknowledge_terminal(entry.handle)
            else:
                await self._manager.wait_for_task(
                    entry.handle, wait_sec=math.inf if timeout is None else float(timeout)
                )
        if not entry.is_terminal:
            raise TimeoutError(
                f"{self._origin.name}: task still {entry.status} after {timeout} seconds"
            )
        return self._entry_result(entry)

    def _entry_result(self, entry: TaskEntry) -> Any:
        name = self._origin.name
        if entry.expired:
            raise ToolCallFailed(f"{name}: {entry.last_poll_error or 'task expired'}")
        if entry.status == "cancelled":
            raise ToolCallFailed(f"{name}: task was cancelled")
        if entry.error is not None:
            raise ToolCallFailed(f"{name}: {entry.error.message}")
        if entry.result is None:
            raise ToolCallFailed(f"{name}: task ended without a result")
        return self._convert(entry.result)

    def _convert(self, result: CallToolResult) -> Any:
        return tool_result_to_value(
            result,
            self._media,
            name=self._origin.name,
            unwrap_result=self._origin.unwrap_result,
        )

    def __repr__(self) -> str:
        return f"Task(task_id={self.task_id!r}, status={self.status!r})"


@dataclass(slots=True)
class TaskRegistry:
    """Tasks of one conversation's runtime: which function created each tracked task."""

    origins: dict[str, TaskOrigin] = field(default_factory=dict)

    def from_result(
        self,
        result: CallToolResult,
        origin: TaskOrigin,
        media: MediaStore,
        manager: McpTaskManager | None,
    ) -> Task:
        """The ``Task`` for a call's result: its tracked task, or an already-completed one."""
        handle = (result.meta or {}).get(FAST_AGENT_PTC_TASK)
        entry = (
            manager.get_entry(handle) if manager is not None and isinstance(handle, str) else None
        )
        if entry is None:
            return Task(origin, media, result=result)
        self.origins[entry.handle] = origin
        return Task(origin, media, manager=manager, entry=entry)

    def lookup(self, task_id: str, media: MediaStore, manager: McpTaskManager | None) -> Task:
        """The ``Task`` for a server task ID (or local handle) the manager still tracks."""
        entry = manager.find_entry(task_id) if manager is not None else None
        if entry is None:
            raise KeyError(f"{GET_TASK_FUNCTION_NAME}: no task with task_id {task_id!r}")
        origin = self.origins.get(entry.handle) or TaskOrigin(entry.tool_name)
        return Task(origin, media, manager=manager, entry=entry)

    def clear(self) -> None:
        self.origins.clear()


def get_task_argument(args: tuple[Any, ...], kwargs: Mapping[str, Any]) -> str:
    """The ``task_id`` argument of a ``get_task`` call."""
    if len(args) + len(kwargs) != 1 or (kwargs and "task_id" not in kwargs):
        raise TypeError(f"{GET_TASK_FUNCTION_NAME}() takes one argument, task_id")
    task_id = args[0] if args else kwargs["task_id"]
    if not isinstance(task_id, str):
        raise TypeError(f"{GET_TASK_FUNCTION_NAME}(): task_id must be a str")
    return task_id

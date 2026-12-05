"""A stdio MCP server whose tasks name a draft ``eventStream`` (Task Event Streams).

``run_ci`` returns a SEP-2663 task that emits one ``ci.stage_results`` event per
stage through MCP Events polling, then completes.
"""

from __future__ import annotations

import asyncio
import itertools
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any

from mcp.server.extension import Extension, MethodBinding
from mcp.server.mcpserver import MCPServer
from mcp.shared.exceptions import MCPError
from mcp_types import INVALID_PARAMS, CallToolRequestParams, PaginatedRequestParams

from fast_agent.mcp.events_extension import (
    EVENTS_EXTENSION,
    EVENTS_NOT_FOUND,
    EventDescriptor,
    EventOccurrence,
    ListEventsResult,
    PollEventsRequestParams,
    PollEventsResult,
)
from fast_agent.mcp.tasks_extension import TASKS_EXTENSION, GetTaskRequestParams

if TYPE_CHECKING:
    from mcp.server.context import CallNext, HandlerResult, ServerRequestContext

EVENT_NAME = "ci.stage_results"
STAGES = ("build", "lint", "test")
STAGE_SECONDS = 0.5


@dataclass
class _Task:
    task_id: str
    created_at: str
    status: str = "working"
    events: list[EventOccurrence] = field(default_factory=list)

    def wire(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "taskId": self.task_id,
            "status": self.status,
            "createdAt": self.created_at,
            "lastUpdatedAt": datetime.now(UTC).isoformat(),
            "ttlMs": 600_000,
            "pollIntervalMs": 100,
        }
        if self.status == "completed":
            text = f"CI finished for {self.task_id}"
            payload["result"] = {
                "content": [{"type": "text", "text": text}],
                "structuredContent": {"result": text},
                "resultType": "complete",
            }
        return payload


_tasks: dict[str, _Task] = {}
_ids = itertools.count(1)
_running: set[asyncio.Task[None]] = set()


async def _run(task: _Task) -> None:
    for stage in STAGES:
        await asyncio.sleep(STAGE_SECONDS)
        task.events.append(
            EventOccurrence(
                event_id=f"{task.task_id}:{stage}",
                name=EVENT_NAME,
                timestamp=datetime.now(UTC).isoformat(),
                data={"taskId": task.task_id, "stage": stage, "status": "passed"},
            )
        )
    task.status = "completed"


async def list_events(ctx: Any, params: PaginatedRequestParams) -> ListEventsResult:
    del ctx, params
    return ListEventsResult(
        events=[
            EventDescriptor(
                name=EVENT_NAME,
                description="Per-stage results from a CI task.",
                delivery=["poll"],
                input_schema={
                    "type": "object",
                    "properties": {"taskId": {"type": "string"}},
                    "required": ["taskId"],
                },
            )
        ]
    )


async def poll_events(ctx: Any, params: PollEventsRequestParams) -> PollEventsResult:
    del ctx
    if params.name != EVENT_NAME:
        raise MCPError(EVENTS_NOT_FOUND, "NotFound", {"kind": "event"})
    task = _tasks.get(str(params.arguments.get("taskId")))
    if task is None:
        raise MCPError(INVALID_PARAMS, "Unknown task")
    start = len(task.events) if params.cursor is None else int(params.cursor)
    return PollEventsResult(
        events=task.events[start:], cursor=str(len(task.events)), next_poll_ms=100
    )


async def get_task(ctx: Any, params: GetTaskRequestParams) -> dict[str, Any]:
    del ctx
    task = _tasks.get(params.task_id)
    if task is None:
        raise MCPError(INVALID_PARAMS, "Unknown task")
    return task.wire() | {"resultType": "complete"}


class CiEvents(Extension):
    identifier = EVENTS_EXTENSION

    def methods(self) -> list[MethodBinding]:
        return [
            MethodBinding("events/list", PaginatedRequestParams, list_events),
            MethodBinding("events/poll", PollEventsRequestParams, poll_events),
        ]


class CiTasks(Extension):
    identifier = TASKS_EXTENSION

    def methods(self) -> list[MethodBinding]:
        return [MethodBinding("tasks/get", GetTaskRequestParams, get_task)]

    async def intercept_tool_call(
        self,
        params: CallToolRequestParams,
        ctx: ServerRequestContext[Any, Any],
        call_next: CallNext,
    ) -> HandlerResult:
        if params.name != "run_ci":
            return await call_next(ctx)
        task = _Task(task_id=f"ci-secret-{next(_ids)}", created_at=datetime.now(UTC).isoformat())
        _tasks[task.task_id] = task
        runner = asyncio.create_task(_run(task))
        _running.add(runner)
        runner.add_done_callback(_running.discard)
        return task.wire() | {
            "resultType": "task",
            "eventStream": {
                "name": EVENT_NAME,
                "arguments": {"taskId": task.task_id},
                "initialCursor": "0",
            },
        }


server = MCPServer("ci", extensions=[CiTasks(), CiEvents()])


@server.tool()
def run_ci(branch: str) -> str:
    """Run CI for a branch as a background task."""
    return f"CI for {branch}"


if __name__ == "__main__":
    server.run(transport="stdio")

"""Contract tests for ``Task`` objects in a real Monty sandbox (``ptc.nested_tasks: typed``)."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from typing import Any

import pytest
import pytest_asyncio
from mcp_types import CallToolResult, TextContent, Tool

from fast_agent.config import ProgrammaticToolCallingSettings
from fast_agent.constants import FAST_AGENT_PTC_TASK
from fast_agent.mcp.tasks_extension import (
    CancelledTaskResult,
    CancelTaskResult,
    CompletedTaskResult,
    GetTaskResult,
    ModernCreateTaskResult,
)
from fast_agent.mcp.tasks_manager import McpTaskManager
from fast_agent.ptc import ProgrammaticToolRuntime

pytest.importorskip("pydantic_monty")

TOOLS = [
    Tool(
        name="jobs__run",
        description="Run a job.",
        input_schema={
            "type": "object",
            "properties": {"command": {"type": "string"}},
            "required": ["command"],
        },
        output_schema={
            "type": "object",
            "properties": {"outcome": {"type": "string"}},
            "required": ["outcome"],
        },
    ),
    Tool(
        name="jobs__ps",
        description="List jobs.",
        input_schema={"type": "object", "properties": {"fail": {"type": "boolean"}}},
    ),
    Tool(name="notes__read", description="Read notes.", input_schema={"type": "object"}),
]


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


class _Requests:
    """The server side of the task manager: queued ``tasks/get`` answers and recorded cancels."""

    def __init__(self) -> None:
        self.responses: list[GetTaskResult] = []
        self.cancelled: list[str] = []

    def server_display_name(self, server_name: str) -> str:
        return server_name

    def resolve_server_key(self, server_name: str) -> str:
        return server_name

    def server_identity(self, server_name: str) -> str | None:
        return None

    async def get_task(self, server_name: str, task_id: str, *, interactive: bool = True) -> Any:
        return self.responses.pop(0)

    async def update_task(self, server_name: str, task_id: str, input_responses: Any) -> Any:
        raise AssertionError("no input requests in these tests")

    async def cancel_task(self, server_name: str, task_id: str) -> CancelTaskResult:
        self.cancelled.append(task_id)
        return CancelTaskResult()

    async def fulfill_task_input_requests(self, server_name: str, input_requests: Any) -> Any:
        raise AssertionError("no input requests in these tests")

    async def validate_and_sanitize_task_tool_result(
        self, server_name: str, tool_name: str, result: CallToolResult, *, interactive: bool = False
    ) -> CallToolResult:
        return result


class _Dispatcher:
    """``jobs__run`` creates a server task and detaches, as the coordinator's dispatch does."""

    def __init__(self, manager: McpTaskManager) -> None:
        self.manager = manager
        self.started = 0

    async def __call__(self, name: str, arguments: dict[str, Any], call_id: str) -> CallToolResult:
        if name == "jobs__run":
            self.started += 1
            entry = self.manager.register_created(
                server_name="jobs",
                tool_name="run",
                created=ModernCreateTaskResult(
                    resultType="task",
                    taskId=f"ns/job{self.started}.sig",
                    status="working",
                    createdAt=_now(),
                    lastUpdatedAt=_now(),
                    ttlMs=None,
                    pollIntervalMs=100,
                ),
            )
            detached = json.dumps({"status": "detached", "task_id": entry.handle})
            return CallToolResult(
                content=[TextContent(type="text", text=detached)],
                meta={FAST_AGENT_PTC_TASK: entry.handle},
            )
        if name == "jobs__ps" and arguments.get("fail"):
            return CallToolResult(
                content=[TextContent(type="text", text="no access")], is_error=True
            )
        return CallToolResult(content=[TextContent(type="text", text=json.dumps({"tool": name}))])


def _completed(task_id: str, outcome: str) -> CompletedTaskResult:
    payload = {"outcome": outcome}
    return CompletedTaskResult(
        taskId=task_id,
        status="completed",
        createdAt=_now(),
        lastUpdatedAt=_now(),
        ttlMs=None,
        result=CallToolResult(
            content=[TextContent(type="text", text=json.dumps(payload))],
            structured_content=payload,
        ).model_dump(by_alias=True, exclude_none=True),
    )


@pytest_asyncio.fixture
async def typed():
    requests = _Requests()
    manager = McpTaskManager(requests, jitter=lambda: 0.0)
    runtime = ProgrammaticToolRuntime(ProgrammaticToolCallingSettings(enabled=True))
    runtime.model_tools(TOOLS, task_sources={"jobs"})
    dispatch = _Dispatcher(manager)

    async def run(code: str) -> str:
        result = await runtime.execute({"code": code}, dispatch, tasks=manager)
        block = result.content[0]
        assert isinstance(block, TextContent)
        return block.text

    yield run, requests, manager
    await manager.aclose()
    await runtime.close()


def test_task_sources_declare_the_task_type() -> None:
    runtime = ProgrammaticToolRuntime(ProgrammaticToolCallingSettings(enabled=True))
    description = runtime.model_tools(TOOLS, task_sources={"jobs"})[0].description or ""
    assert "class Task[T]:" in description
    assert "def get_task(task_id: str) -> Task[Any]:" in description
    assert "async def jobs__run(*, command: str) -> Task[dict[str, Any]]:" in description
    assert "Returns: Task; its wait() gives {outcome: str}" in description
    assert "async def jobs__ps(*, fail: bool = ...) -> Task[str | Any]:" in description
    assert "async def notes__read() -> str | Any:" in description

    plain = runtime.model_tools(TOOLS)[0].description or ""
    assert "Task" not in plain
    assert "async def jobs__run(*, command: str) -> dict[str, Any]:" in plain
    assert "Returns: {outcome: str}" in plain


@pytest.mark.asyncio
async def test_task_reads_server_id_and_cancels_through_the_manager(typed) -> None:
    run, requests, manager = typed
    requests.responses.append(
        CancelledTaskResult(
            taskId="ns/job1.sig",
            status="cancelled",
            createdAt=_now(),
            lastUpdatedAt=_now(),
            ttlMs=None,
        )
    )
    text = await run(
        't = await jobs__run(command="train")\n'
        "print(type(t).__name__, t.task_id, t.status)\n"
        "await t.cancel()\n"
        "print(t.status)"
    )
    assert "Task ns/job1.sig working\ncancelled" in text
    assert requests.cancelled == ["ns/job1.sig"]
    assert [entry.remote_task_id for entry in manager.entries()] == ["ns/job1.sig"]


@pytest.mark.asyncio
async def test_wait_returns_the_result_and_get_task_reconnects_in_a_later_run(typed) -> None:
    run, requests, _ = typed
    started = await run('t = await jobs__run(command="train")\nprint(t.task_id)')
    assert "ns/job1.sig" in started
    requests.responses.append(_completed("ns/job1.sig", "loss 0.1"))
    text = await run(
        't = get_task("ns/job1.sig")\nr = await t.wait()\nprint(t.status, r["outcome"])'
    )
    assert "completed loss 0.1" in text
    missing = await run('get_task("ns/other.sig")')
    assert "KeyError" in missing and "no task with task_id 'ns/other.sig'" in missing


@pytest.mark.asyncio
async def test_immediate_results_are_completed_tasks(typed) -> None:
    run, _, _ = typed
    text = await run(
        "t = await jobs__ps()\n"
        "print(t.task_id, t.status, await t.wait())\n"
        "f = await jobs__ps(fail=True)\n"
        "print(f.status, f.status_message)\n"
        "try:\n"
        "    await f.wait()\n"
        "except RuntimeError as e:\n"
        "    print('raised', e)\n"
        "n = await notes__read()\n"
        "print(n)"
    )
    assert "None completed {'tool': 'jobs__ps'}" in text
    assert "failed jobs__ps: no access\nraised jobs__ps: no access" in text
    assert "{'tool': 'notes__read'}" in text


@pytest.mark.asyncio
async def test_wait_timeout_leaves_the_task_running(typed) -> None:
    run, _, manager = typed
    text = await run(
        't = await jobs__run(command="train")\n'
        "try:\n"
        "    await t.wait(timeout=0)\n"
        "except TimeoutError as e:\n"
        "    print('timeout', e)\n"
        "print(t.status)"
    )
    assert "timeout jobs__run: task still working after 0 seconds\nworking" in text
    assert [entry.status for entry in manager.entries()] == ["working"]


@pytest.mark.asyncio
async def test_unknown_task_field_fails_when_the_code_reads_it(typed) -> None:
    run, _, _ = typed
    text = await run('t = await jobs__run(command="train")\nprint("started")\nprint(t.outcome)')
    assert "started" in text
    assert "AttributeError: 'Task' object has no attribute 'outcome'" in text

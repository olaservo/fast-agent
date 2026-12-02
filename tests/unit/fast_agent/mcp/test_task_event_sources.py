"""Experimental task event sources: a task's ``eventSource`` followed through MCP Events."""

from __future__ import annotations

import asyncio
import json
from datetime import datetime, timezone
from typing import TYPE_CHECKING, Any, cast

import pytest
from mcp.shared.exceptions import MCPError
from mcp_types import (
    INTERNAL_ERROR,
    INVALID_PARAMS,
    CallToolResult,
    ErrorData,
    InputRequests,
    InputResponses,
    ServerCapabilities,
    TextContent,
)

from fast_agent.commands.handlers.events import _render_status
from fast_agent.config import MCPClientSettings, MCPSettings, Settings
from fast_agent.context import Context
from fast_agent.mcp.client_callback_runtime import MCPClientCallbackRuntime
from fast_agent.mcp.events_extension import (
    EVENTS_EXTENSION,
    EventDescriptor,
    EventOccurrence,
    ListEventsResult,
    PollEventsResult,
)
from fast_agent.mcp.events_subscriptions import (
    EventSubscriptionManager,
    build_event_prompt_message,
)
from fast_agent.mcp.task_event_sources import TaskEventSourceLinks
from fast_agent.mcp.tasks_extension import (
    CancelledTaskResult,
    CompletedTaskResult,
    FailedTaskResult,
    GetTaskResult,
    ModernCreateTaskResult,
    UpdateTaskResult,
    WorkingTaskResult,
    parse_task_event_source,
)
from fast_agent.mcp.tasks_manager import McpTaskManager, TasksClientExtension
from fast_agent.tools.events_tool import execute_events_tool

if TYPE_CHECKING:
    from collections.abc import Callable

REMOTE_ID = "tsk_secret_bearer_42"
EVENT = "ci.stage_results"


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _created(event_source: dict[str, Any] | None = None) -> ModernCreateTaskResult:
    wire: dict[str, Any] = {
        "resultType": "task",
        "taskId": REMOTE_ID,
        "status": "working",
        "createdAt": _now(),
        "lastUpdatedAt": _now(),
        "ttlMs": 600_000,
        "pollIntervalMs": 100,
    }
    if event_source is not None:
        wire["eventSource"] = event_source
    return ModernCreateTaskResult.model_validate(wire)


def _source(**overrides: Any) -> dict[str, Any]:
    return {"name": EVENT, "input": {"taskId": REMOTE_ID}, **overrides}


def _occurrence(stage: str) -> EventOccurrence:
    return EventOccurrence(
        event_id=f"{REMOTE_ID}:{stage}",
        name=EVENT,
        timestamp="2026-11-29T00:00:00Z",
        data={"stage": stage, "taskId": REMOTE_ID},
    )


async def _until(condition: Callable[[], bool]) -> None:
    async with asyncio.timeout(5):
        while not condition():
            await asyncio.sleep(0.001)


class _EventsServer:
    """Events requests: one poll-only event type, scripted poll results."""

    def __init__(self) -> None:
        self.polls: list[tuple[str, dict[str, Any] | None, str | None]] = []
        self.queued: list[EventOccurrence] = []
        self.fail_with: Exception | None = None
        self.list_calls = 0

    async def list_events(self, server_name: str, cursor: str | None = None) -> ListEventsResult:
        del server_name, cursor
        self.list_calls += 1
        return ListEventsResult(events=[EventDescriptor(name=EVENT, delivery=["poll"])])

    async def poll_events(
        self,
        server_name: str,
        name: str,
        arguments: dict[str, Any] | None = None,
        *,
        cursor: str | None = None,
        max_age_ms: int | None = None,
        max_events: int | None = None,
    ) -> PollEventsResult:
        del server_name, max_age_ms, max_events
        if self.fail_with is not None:
            raise self.fail_with
        self.polls.append((name, arguments, cursor))
        events, self.queued = self.queued, []
        return PollEventsResult(events=events, cursor=f"c{len(self.polls)}", next_poll_ms=60_000)

    async def open_event_stream(self, *args: Any, **kwargs: Any) -> Any:
        raise AssertionError("poll-only event type")

    def can_hold_event_stream(self, server_name: str) -> bool:
        del server_name
        return True


class _TaskRequests:
    def __init__(self) -> None:
        self.responses: list[GetTaskResult | Exception] = []
        self.answered = asyncio.Event()

    def server_display_name(self, server_name: str) -> str:
        return server_name

    def resolve_server_key(self, server_name: str) -> str:
        return server_name

    def server_identity(self, server_name: str) -> str | None:
        del server_name
        return None

    async def get_task(
        self, server_name: str, task_id: str, *, interactive: bool = True
    ) -> GetTaskResult:
        del server_name, task_id, interactive
        if not self.responses:
            await asyncio.Event().wait()
        nxt = self.responses.pop(0)
        if isinstance(nxt, Exception):
            raise nxt
        return nxt

    async def update_task(
        self, server_name: str, task_id: str, input_responses: InputResponses
    ) -> UpdateTaskResult:
        raise AssertionError("not used")

    async def cancel_task(self, server_name: str, task_id: str) -> Any:
        raise AssertionError("not used")

    async def fulfill_task_input_requests(
        self, server_name: str, input_requests: InputRequests
    ) -> tuple[InputResponses, list[Any]]:
        raise AssertionError("not used")

    async def validate_and_sanitize_task_tool_result(
        self, server_name: str, tool_name: str, result: CallToolResult, *, interactive: bool = False
    ) -> CallToolResult:
        del server_name, tool_name, interactive
        return result


class _Host:
    """The aggregator surface used by task event sources and the tasks claim."""

    def __init__(self, *, events_capable: bool = True) -> None:
        self.server = _EventsServer()
        self.requests = _TaskRequests()
        self.events = EventSubscriptionManager(self.server)
        self.links = TaskEventSourceLinks(cast("Any", self))
        self.tasks = McpTaskManager(self.requests, jitter=lambda: 0.0, event_sources=self.links)
        self._events_capable = events_capable

    def cached_capabilities(self, server_name: str) -> ServerCapabilities:
        del server_name
        if self._events_capable:
            return ServerCapabilities(extensions={EVENTS_EXTENSION: {}})
        return ServerCapabilities()

    def holds_persistent_connection(self, server_name: str) -> bool:
        del server_name
        return True

    async def aclose(self) -> None:
        await self.tasks.aclose()
        await self.links.aclose()
        await self.events.aclose()


def _completed_result() -> CompletedTaskResult:
    return CompletedTaskResult(
        taskId=REMOTE_ID,
        status="completed",
        createdAt=_now(),
        lastUpdatedAt=_now(),
        ttlMs=600_000,
        result=CallToolResult(content=[TextContent(type="text", text="done")]).model_dump(
            by_alias=True, exclude_none=True
        ),
    )


class _CompletingSession:
    """A claim session whose first ``tasks/get`` reports the task completed."""

    async def send_request(self, request: Any, adapter: Any) -> Any:
        del request, adapter
        return _completed_result()

    async def validate_tool_result(self, tool_name: str, result: CallToolResult) -> None:
        del tool_name, result


class _ClaimCtx:
    def __init__(self) -> None:
        self.session = _CompletingSession()
        self.tool_name = "run_ci"


async def _resolve(host: _Host, created: ModernCreateTaskResult, *, enabled: bool = True) -> Any:
    context = Context(
        config=Settings(mcp=MCPSettings(client=MCPClientSettings(task_event_sources=enabled)))
    )
    extension = TasksClientExtension(
        MCPClientCallbackRuntime(
            server_name="ci",
            server_config=None,
            aggregator=cast("Any", host),
            context=context,
        )
    )
    return await extension._resolve_task(created, cast("Any", _ClaimCtx()))


def test_event_source_accepts_input_or_arguments_and_ignores_bad_shapes() -> None:
    parsed = parse_task_event_source(_created(_source(initialCursor="evt-cursor-0")))
    assert parsed is not None
    assert (parsed.name, parsed.arguments, parsed.initial_cursor) == (
        EVENT,
        {"taskId": REMOTE_ID},
        "evt-cursor-0",
    )

    alias = parse_task_event_source(_created({"name": EVENT, "arguments": {"taskId": REMOTE_ID}}))
    assert alias is not None
    assert alias.arguments == {"taskId": REMOTE_ID}
    assert alias.initial_cursor is None

    assert parse_task_event_source(_created()) is None
    assert parse_task_event_source(_created({"input": {}})) is None


@pytest.mark.asyncio
async def test_task_creation_subscribes_from_initial_cursor_and_ends_on_completion() -> None:
    host = _Host()
    try:
        result = await _resolve(host, _created(_source(initialCursor="evt-cursor-0")))
        assert isinstance(result.content[0], TextContent)
        assert result.content[0].text == "done"

        await _until(lambda: host.tasks.event_source_key("task-1") is not None)
        key = host.tasks.event_source_key("task-1")
        assert key is not None
        subscription = host.events.subscription(key)
        assert subscription is not None
        await _until(lambda: subscription.status == "completed")

        assert subscription.origin == "task"
        assert subscription.wake
        assert subscription.task is not None and subscription.task.handle == "task-1"
        assert subscription.arguments == {"taskId": REMOTE_ID}
        # The first poll resumes from initialCursor; the final poll follows on.
        assert host.server.polls[0] == (EVENT, {"taskId": REMOTE_ID}, "evt-cursor-0")
        assert host.server.polls[-1][2] == "c1"
        assert host.events.persistable_subscriptions() == []
    finally:
        await host.aclose()


@pytest.mark.asyncio
async def test_arguments_alias_is_used_as_subscription_arguments() -> None:
    host = _Host()
    try:
        await _resolve(host, _created({"name": EVENT, "arguments": {"taskId": REMOTE_ID}}))
        await _until(lambda: bool(host.server.polls))
        assert host.server.polls[0] == (EVENT, {"taskId": REMOTE_ID}, None)
    finally:
        await host.aclose()


def _terminal_response(status: str) -> GetTaskResult | Exception:
    common: dict[str, Any] = {
        "taskId": REMOTE_ID,
        "createdAt": _now(),
        "lastUpdatedAt": _now(),
        "ttlMs": 600_000,
    }
    if status == "completed":
        return _completed_result()
    if status == "failed":
        return FailedTaskResult(
            status="failed", error=ErrorData(code=INTERNAL_ERROR, message="boom"), **common
        )
    if status == "cancelled":
        return CancelledTaskResult(status="cancelled", **common)
    return MCPError(INVALID_PARAMS, "Unknown task")


@pytest.mark.asyncio
@pytest.mark.parametrize("status", ["completed", "failed", "cancelled", "expired"])
async def test_subscription_ends_when_background_task_reaches_terminal_status(
    status: str,
) -> None:
    host = _Host()
    try:
        entry = host.tasks.register_created(
            server_name="ci", tool_name="run_ci", created=_created()
        )
        source = parse_task_event_source(_created(_source()))
        assert source is not None
        assert host.tasks.attach_event_source(entry, source)
        await _until(lambda: host.tasks.event_source_key(entry.handle) is not None)
        key = host.tasks.event_source_key(entry.handle)
        assert key is not None
        subscription = host.events.subscription(key)
        assert subscription is not None and subscription.status == "active"

        host.server.queued.append(_occurrence("test"))
        host.requests.responses.append(_terminal_response(status))
        host.tasks.start_background_watcher(entry.handle)

        await _until(lambda: subscription.status == "completed")
        assert entry.is_terminal
        assert (entry.status if not entry.expired else "expired") == status
        # The final poll picked up the event emitted before the task ended.
        assert subscription.delivered == 1

        assert host.tasks.clear_terminal() == 1
        await _until(lambda: host.events.subscription(key) is None)
    finally:
        await host.aclose()


@pytest.mark.asyncio
async def test_subscribe_failure_leaves_the_task_untouched() -> None:
    host = _Host()
    host.server.fail_with = MCPError(INVALID_PARAMS, f"bad taskId {REMOTE_ID}")
    try:
        result = await _resolve(host, _created(_source()))
        assert isinstance(result.content[0], TextContent)
        assert result.content[0].text == "done"
        await _until(lambda: not host.links._subscribing)
        assert host.tasks.event_source_key("task-1") is None
        assert host.events.subscriptions() == []
    finally:
        await host.aclose()


@pytest.mark.asyncio
async def test_no_subscription_without_events_support_or_when_switched_off() -> None:
    no_events = _Host(events_capable=False)
    switched_off = _Host()
    try:
        await _resolve(no_events, _created(_source()))
        await _resolve(switched_off, _created(_source()), enabled=False)
        await asyncio.sleep(0.01)
        for host in (no_events, switched_off):
            assert host.server.list_calls == 0
            assert host.events.subscriptions() == []
            assert host.tasks.event_source_key("task-1") is None
    finally:
        await no_events.aclose()
        await switched_off.aclose()


@pytest.mark.asyncio
async def test_server_task_id_never_reaches_model_visible_output() -> None:
    host = _Host()
    host.server.queued.append(_occurrence("build"))
    try:
        entry = host.tasks.register_created(
            server_name="ci", tool_name="run_ci", created=_created()
        )
        source = parse_task_event_source(_created(_source()))
        assert source is not None
        host.tasks.attach_event_source(entry, source)
        await _until(lambda: host.events.pending_count == 1)

        message = build_event_prompt_message(host.events.take())
        text = message.first_text()
        assert REMOTE_ID not in text
        assert 'task="task-1"' in text
        assert '"taskId": "task-1"' in text

        status = await execute_events_tool(cast("Any", host), {"action": "status"})
        status_text = json.dumps(status.structured_content)
        assert REMOTE_ID not in status_text
        [listed] = (status.structured_content or {})["subscriptions"]
        assert listed["task"] == "task-1"
        assert listed["arguments"] == {"taskId": "task-1"}
        assert listed["origin"] == "task"

        rendered = _render_status(cast("Any", host))
        assert REMOTE_ID not in rendered
        assert "task task-1" in rendered

        with pytest.raises(ValueError, match="task-owned"):
            await host.events.unsubscribe(listed["id"], origin="model")
    finally:
        await host.aclose()


@pytest.mark.asyncio
async def test_task_reset_removes_task_subscriptions() -> None:
    host = _Host()
    try:
        entry = host.tasks.register_created(
            server_name="ci", tool_name="run_ci", created=_created()
        )
        source = parse_task_event_source(_created(_source()))
        assert source is not None
        host.tasks.attach_event_source(entry, source)
        await _until(lambda: host.tasks.event_source_key(entry.handle) is not None)

        await host.tasks.reset()
        assert host.events.subscriptions() == []
        assert host.tasks.event_source_key(entry.handle) is None
    finally:
        await host.aclose()


@pytest.mark.asyncio
async def test_tasks_wait_returns_early_when_the_event_source_delivers() -> None:
    host = _Host()
    try:
        entry = host.tasks.register_created(
            server_name="ci", tool_name="run_ci", created=_created()
        )
        source = parse_task_event_source(_created(_source()))
        assert source is not None
        assert host.tasks.attach_event_source(entry, source)
        await _until(lambda: host.tasks.event_source_key(entry.handle) is not None)
        working = WorkingTaskResult(
            taskId=REMOTE_ID,
            status="working",
            createdAt=_now(),
            lastUpdatedAt=_now(),
            ttlMs=600_000,
            pollIntervalMs=60_000,
        )
        host.requests.responses.extend([working] * 10)

        plain = asyncio.create_task(host.tasks.wait_for_task(entry.handle, wait_sec=0.3))
        host.server.queued.append(_occurrence("ignored by a plain wait"))
        key = host.tasks.event_source_key(entry.handle)
        assert key is not None
        assert host.events.poll_now(key)
        assert not (await plain).is_terminal

        waiting = asyncio.create_task(
            host.tasks.wait_for_task(entry.handle, wait_sec=30, return_on_events=True)
        )
        await asyncio.sleep(0.05)
        assert not waiting.done()
        host.server.queued.append(_occurrence("log line"))
        assert host.events.poll_now(key)
        async with asyncio.timeout(2):
            returned = await waiting
        assert returned.status == "working"
    finally:
        await host.aclose()

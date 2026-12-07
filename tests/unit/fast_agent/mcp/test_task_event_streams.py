"""Experimental task event streams: a task's ``eventStream`` followed through MCP Events."""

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
from fast_agent.mcp.task_event_streams import TaskEventStreamLinks, TaskEventStreamsMode
from fast_agent.mcp.tasks_extension import (
    CancelledTaskResult,
    CompletedTaskResult,
    FailedTaskResult,
    GetTaskResult,
    ModernCreateTaskResult,
    UpdateTaskResult,
    WorkingTaskResult,
    parse_task_event_streams,
)
from fast_agent.mcp.tasks_manager import (
    McpTaskManager,
    TasksClientExtension,
    build_detached_tool_result,
)
from fast_agent.tools.events_tool import execute_events_tool
from fast_agent.tools.tasks_tool import TasksToolRuntime, execute_tasks_tool

if TYPE_CHECKING:
    from collections.abc import Callable

REMOTE_ID = "tsk_secret_bearer_42"
OTHER_ID = "tsk_other_bearer_7"
EVENT = "ci.stage_results"
METRICS = "ci.metrics"
DESCRIPTIONS = {EVENT: "Every stage result.", METRICS: "Only metric lines."}


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _task_wire(**extra: Any) -> dict[str, Any]:
    return {
        "taskId": REMOTE_ID,
        "status": "working",
        "createdAt": _now(),
        "lastUpdatedAt": _now(),
        "ttlMs": 600_000,
        "pollIntervalMs": 100,
        **extra,
    }


def _created(**extra: Any) -> ModernCreateTaskResult:
    return ModernCreateTaskResult.model_validate(_task_wire(resultType="task", **extra))


def _working(**extra: Any) -> WorkingTaskResult:
    return WorkingTaskResult.model_validate(_task_wire(**extra))


def _stream(name: str = EVENT, **overrides: Any) -> dict[str, Any]:
    return {"name": name, "arguments": {"taskId": REMOTE_ID}, **overrides}


def _occurrence(stage: str, name: str = EVENT) -> EventOccurrence:
    return EventOccurrence(
        event_id=f"{REMOTE_ID}:{name}:{stage}",
        name=name,
        timestamp="2026-11-29T00:00:00Z",
        data={"stage": stage, "taskId": REMOTE_ID},
    )


async def _until(condition: Callable[[], bool]) -> None:
    async with asyncio.timeout(5):
        while not condition():
            await asyncio.sleep(0.001)


class _EventsServer:
    """Events requests: poll-only event types, scripted poll results."""

    def __init__(self) -> None:
        self.polls: list[tuple[str, dict[str, Any] | None, str | None]] = []
        self.queued: dict[str, list[EventOccurrence]] = {}
        self.terminate: set[str] = set()
        self.fail_with: Exception | None = None
        self.hold: asyncio.Event | None = None
        self.list_calls = 0

    async def list_events(self, server_name: str, cursor: str | None = None) -> ListEventsResult:
        del server_name, cursor
        self.list_calls += 1
        return ListEventsResult(
            events=[
                EventDescriptor(name=name, description=description, delivery=["poll"])
                for name, description in DESCRIPTIONS.items()
            ]
        )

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
        if self.hold is not None:
            await self.hold.wait()
        events = self.queued.pop(name, [])
        return PollEventsResult(
            events=events,
            cursor=f"c{len(self.polls)}",
            next_poll_ms=60_000,
            terminated=name in self.terminate,
        )

    async def open_event_stream(self, *args: Any, **kwargs: Any) -> Any:
        raise AssertionError("poll-only event type")

    def can_hold_event_stream(self, server_name: str) -> bool:
        del server_name
        return True


class _TaskRequests:
    def __init__(self) -> None:
        self.responses: list[GetTaskResult | Exception] = []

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
    """The aggregator surface used by task event streams, the tasks claim and the tasks tool."""

    def __init__(self, *, events_capable: bool = True, mode: TaskEventStreamsMode = "auto") -> None:
        self.server = _EventsServer()
        self.requests = _TaskRequests()
        self.events = EventSubscriptionManager(self.server)
        self.links = TaskEventStreamLinks(cast("Any", self), mode=mode)
        self.tasks = McpTaskManager(self.requests, jitter=lambda: 0.0, event_streams=self.links)
        self._events_capable = events_capable

    def cached_capabilities(self, server_name: str) -> ServerCapabilities:
        del server_name
        if self._events_capable:
            return ServerCapabilities(extensions={EVENTS_EXTENSION: {}})
        return ServerCapabilities()

    def holds_persistent_connection(self, server_name: str) -> bool:
        del server_name
        return True

    def tasks_capable_servers(self) -> frozenset[str]:
        return frozenset({"ci"})

    def has_tracked_tasks(self) -> bool:
        return self.tasks.has_entries()

    def server_display_name(self, server_name: str) -> str:
        return server_name

    def key(self, name: str = EVENT, handle: str = "task-1") -> str | None:
        return self.tasks.event_stream_key(handle, name)

    async def aclose(self) -> None:
        await self.tasks.aclose()
        await self.links.aclose()
        await self.events.aclose()


def _completed_result(task_id: str = REMOTE_ID) -> CompletedTaskResult:
    return CompletedTaskResult(
        taskId=task_id,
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


async def _resolve(host: _Host, created: ModernCreateTaskResult) -> Any:
    extension = TasksClientExtension(
        MCPClientCallbackRuntime(
            server_name="ci",
            server_config=None,
            aggregator=cast("Any", host),
        )
    )
    return await extension._resolve_task(created, cast("Any", _ClaimCtx()))


def _register(host: _Host, **extra: Any) -> Any:
    entry = host.tasks.register_created(
        server_name="ci", tool_name="run_ci", created=_created(**extra)
    )
    host.tasks.offer_event_streams(entry, parse_task_event_streams(_created(**extra)))
    return entry


def test_event_streams_parse_one_or_many_and_skip_bad_or_old_shapes() -> None:
    [single] = parse_task_event_streams(_created(eventStream=_stream(initialCursor="0")))
    assert (single.name, single.arguments, single.initial_cursor) == (
        EVENT,
        {"taskId": REMOTE_ID},
        "0",
    )

    many = parse_task_event_streams(
        _working(eventStreams=[_stream(), {"arguments": {}}, _stream(METRICS), _stream()])
    )
    assert [stream.name for stream in many] == [EVENT, METRICS]

    assert parse_task_event_streams(_created()) == []
    assert parse_task_event_streams(_created(eventSource=_stream())) == []
    assert parse_task_event_streams(_created(eventStreams=_stream())) == []
    [old_input] = parse_task_event_streams(
        _created(eventStream={"name": EVENT, "input": {"taskId": REMOTE_ID}})
    )
    assert old_input.arguments == {}


@pytest.mark.asyncio
async def test_task_creation_subscribes_from_initial_cursor_and_ends_on_completion() -> None:
    host = _Host()
    try:
        result = await _resolve(host, _created(eventStream=_stream(initialCursor="evt-cursor-0")))
        assert isinstance(result.content[0], TextContent)
        assert result.content[0].text == "done"

        await _until(lambda: host.key() is not None)
        key = host.key()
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
async def test_auto_mode_subscribes_to_every_offered_stream() -> None:
    host = _Host()
    try:
        _register(host, eventStreams=[_stream(), _stream(METRICS)])
        await _until(lambda: host.key(EVENT) is not None and host.key(METRICS) is not None)
        assert {poll[0] for poll in host.server.polls} == {EVENT, METRICS}
    finally:
        await host.aclose()


def _terminal_response(status: str, task_id: str = REMOTE_ID) -> GetTaskResult | Exception:
    common: dict[str, Any] = {
        "taskId": task_id,
        "createdAt": _now(),
        "lastUpdatedAt": _now(),
        "ttlMs": 600_000,
    }
    if status == "completed":
        return _completed_result(task_id)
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
        entry = _register(host, eventStream=_stream())
        await _until(lambda: host.key() is not None)
        key = host.key()
        assert key is not None
        subscription = host.events.subscription(key)
        assert subscription is not None and subscription.status == "active"

        host.server.queued[EVENT] = [_occurrence("test")]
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
async def test_tasks_get_recovers_a_missing_subscription_from_the_last_cursor() -> None:
    host = _Host()
    try:
        # A restored task: no subscription yet, so tasks/get starts one from initialCursor.
        entry = host.tasks.register_created(
            server_name="ci", tool_name="run_ci", created=_created()
        )
        host.requests.responses.append(_working(eventStream=_stream(initialCursor="0")))
        await host.tasks.refresh_task(entry.handle, interactive=False)
        await _until(lambda: host.key() is not None)
        assert host.server.polls == [(EVENT, {"taskId": REMOTE_ID}, "0")]

        # Unchanged while the subscription is live.
        host.requests.responses.append(_working(eventStream=_stream(initialCursor="0")))
        await host.tasks.refresh_task(entry.handle, interactive=False)
        await asyncio.sleep(0.01)
        assert len(host.server.polls) == 1

        key = host.key()
        assert key is not None
        await host.events.unsubscribe(key)
        host.requests.responses.append(_working(eventStream=_stream(initialCursor="0")))
        await host.tasks.refresh_task(entry.handle, interactive=False)
        await _until(lambda: len(host.server.polls) == 2)
        assert host.server.polls[1] == (EVENT, {"taskId": REMOTE_ID}, "c1")
        subscription = host.events.subscription(key)
        assert subscription is not None and subscription.status == "active"
    finally:
        await host.aclose()


@pytest.mark.asyncio
async def test_terminated_poll_delivers_events_and_ends_without_resubscribing() -> None:
    host = _Host()
    host.server.queued[EVENT] = [_occurrence("last")]
    host.server.terminate.add(EVENT)
    try:
        entry = _register(host, eventStream=_stream())
        await _until(lambda: host.key() is not None)
        key = host.key()
        assert key is not None
        subscription = host.events.subscription(key)
        assert subscription is not None
        assert subscription.status == "completed"
        assert subscription.last_error is None

        items = host.events.take()
        assert [item.kind for item in items] == ["event"]

        host.requests.responses.append(_working(eventStream=_stream()))
        await host.tasks.refresh_task(entry.handle, interactive=False)
        await asyncio.sleep(0.01)
        assert len(host.server.polls) == 1
        assert not entry.is_terminal
    finally:
        await host.aclose()


@pytest.mark.asyncio
async def test_subscribe_failure_leaves_the_task_untouched() -> None:
    host = _Host()
    host.server.fail_with = MCPError(INVALID_PARAMS, f"bad taskId {REMOTE_ID}")
    try:
        result = await _resolve(host, _created(eventStream=_stream()))
        assert isinstance(result.content[0], TextContent)
        assert result.content[0].text == "done"
        await _until(lambda: not host.links._subscribing)
        assert host.key() is None
        assert host.events.subscriptions() == []
    finally:
        await host.aclose()


@pytest.mark.asyncio
async def test_no_subscription_without_events_support_or_when_switched_off() -> None:
    no_events = _Host(events_capable=False)
    switched_off = _Host(mode="off")
    try:
        for host in (no_events, switched_off):
            entry = _register(host, eventStream=_stream())
            await asyncio.sleep(0.01)
            assert host.server.list_calls == 0
            assert host.events.subscriptions() == []
            assert host.key() is None
            assert entry.event_streams == []
    finally:
        await no_events.aclose()
        await switched_off.aclose()


@pytest.mark.asyncio
async def test_choice_mode_offers_streams_and_subscribes_on_request() -> None:
    host = _Host(mode="choice")
    try:
        entry = _register(host, eventStreams=[_stream(), _stream(METRICS)])
        await asyncio.sleep(0.01)
        assert host.events.subscriptions() == []

        detached = build_detached_tool_result(
            entry,
            display_server_name="ci",
            event_streams=await host.tasks.describe_event_streams(entry),
        )
        assert isinstance(detached.content[0], TextContent)
        payload = json.loads(detached.content[0].text)
        assert payload["event_streams"] == [
            {"name": name, "description": description} for name, description in DESCRIPTIONS.items()
        ]
        assert "tasks(action='subscribe', task_id='task-1'" in payload["message"]

        [tool] = TasksToolRuntime(cast("Any", host)).tools
        assert "subscribe" in tool.input_schema["properties"]["action"]["enum"]
        assert "stream" in tool.input_schema["properties"]

        missing = await execute_tasks_tool(
            cast("Any", host), {"action": "subscribe", "task_id": "task-1", "stream": "nope"}
        )
        assert missing.is_error

        result = await execute_tasks_tool(
            cast("Any", host), {"action": "subscribe", "task_id": "task-1", "stream": METRICS}
        )
        assert not result.is_error
        assert isinstance(result.content[0], TextContent)
        assert json.loads(result.content[0].text) == {
            "task_id": "task-1",
            "stream": METRICS,
            "subscription_status": "active",
        }
        key = host.key(METRICS)
        assert key is not None
        subscription = host.events.subscription(key)
        assert subscription is not None and subscription.wake and subscription.origin == "task"
        assert host.key(EVENT) is None

        # Recovery follows the chosen stream only.
        await host.events.unsubscribe(key)
        host.requests.responses.append(_working(eventStreams=[_stream(), _stream(METRICS)]))
        await host.tasks.refresh_task(entry.handle, interactive=False)
        await _until(lambda: host.events.subscription(key) is not None)
        assert [poll[0] for poll in host.server.polls] == [METRICS, METRICS]
    finally:
        await host.aclose()


@pytest.mark.asyncio
async def test_auto_mode_keeps_the_tasks_tool_and_detached_text_unchanged() -> None:
    host = _Host()
    try:
        entry = _register(host, eventStream=_stream())
        [tool] = TasksToolRuntime(cast("Any", host)).tools
        assert "subscribe" not in tool.input_schema["properties"]["action"]["enum"]
        assert "subscribe" not in (tool.description or "")
        assert await host.tasks.describe_event_streams(entry) == []
    finally:
        await host.aclose()


@pytest.mark.asyncio
async def test_server_task_id_never_reaches_model_visible_output() -> None:
    host = _Host()
    host.server.queued[EVENT] = [_occurrence("build")]
    try:
        _register(host, eventStream=_stream())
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
        _register(host, eventStreams=[_stream(), _stream(METRICS)])
        await _until(lambda: host.key(EVENT) is not None and host.key(METRICS) is not None)

        await host.tasks.reset()
        assert host.events.subscriptions() == []
        assert host.key() is None
    finally:
        await host.aclose()


async def _end_task(host: _Host, entry: Any) -> None:
    host.requests.responses.append(_terminal_response("completed", entry.remote_task_id))
    host.tasks.start_background_watcher(entry.handle)
    await _until(lambda: entry.is_terminal)
    await asyncio.sleep(0.01)


@pytest.mark.asyncio
@pytest.mark.parametrize("origin", ["user", "model"])
async def test_ending_a_task_keeps_a_subscription_made_before_it(origin: Any) -> None:
    host = _Host()
    try:
        mine = await host.events.subscribe(
            "ci", EVENT, {"taskId": REMOTE_ID}, origin=origin, min_poll_ms=5_000
        )
        entry = _register(host, eventStream=_stream(initialCursor="0"))
        await _until(lambda: host.key() is not None)

        assert host.events.subscription(mine.key) is mine
        assert (mine.origin, mine.wake, mine.min_poll_ms, mine.cursor) == (
            origin,
            False,
            5_000,
            "c1",
        )
        assert [poll[2] for poll in host.server.polls] == [None]

        await _end_task(host, entry)
        assert host.tasks.clear_terminal() == 1
        await asyncio.sleep(0.01)
        assert host.events.subscription(mine.key) is mine
        assert mine.status == "active"
    finally:
        await host.aclose()


@pytest.mark.asyncio
@pytest.mark.parametrize("origin", ["user", "model"])
async def test_ending_a_task_keeps_a_subscription_made_after_it(origin: Any) -> None:
    host = _Host()
    try:
        entry = _register(host, eventStream=_stream())
        await _until(lambda: host.key() is not None)

        mine = await host.events.subscribe(
            "ci", EVENT, {"taskId": REMOTE_ID}, origin=origin, min_poll_ms=5_000
        )
        assert mine.key == host.key()
        assert (mine.origin, mine.wake, mine.min_poll_ms, mine.task) == (
            origin,
            False,
            5_000,
            None,
        )

        await _end_task(host, entry)
        assert host.tasks.clear_terminal() == 1
        await asyncio.sleep(0.01)
        assert host.events.subscription(mine.key) is mine
        assert mine.status == "active"
    finally:
        await host.aclose()


@pytest.mark.asyncio
@pytest.mark.parametrize("initial_cursor", [None, "0"])
async def test_two_tasks_on_one_stream_share_it_until_the_last_one_ends(
    initial_cursor: str | None,
) -> None:
    host = _Host()
    cursor = {} if initial_cursor is None else {"initialCursor": initial_cursor}
    try:
        first = _register(host, eventStream=_stream(**cursor))
        await _until(lambda: host.key() is not None)
        key = host.key()
        assert key is not None
        shared = host.events.subscription(key)
        assert shared is not None
        host.server.queued[EVENT] = [_occurrence("build")]
        host.events.poll_now(key)
        await _until(lambda: host.events.pending_count == 1)

        second = _register(host, taskId=OTHER_ID, eventStream=_stream(**cursor))
        await _until(lambda: host.key(handle=second.handle) is not None)
        assert host.key(handle=second.handle) == key
        assert host.events.subscription(key) is shared
        assert host.events.pending_count == 1
        assert shared.task is not None and shared.task.handle == first.handle

        await _end_task(host, first)
        assert host.tasks.clear_terminal() == 1
        await asyncio.sleep(0.01)
        assert host.events.subscription(key) is shared
        assert shared.status == "active"
        assert shared.task is not None and shared.task.handle == second.handle

        await _end_task(host, second)
        await _until(lambda: shared.status == "completed")
    finally:
        await host.aclose()


@pytest.mark.asyncio
async def test_a_task_ending_leaves_another_tasks_subscription_to_the_same_stream() -> None:
    host = _Host()
    try:
        first = _register(host, eventStream=_stream())
        await _until(lambda: host.key() is not None)
        key = host.key()
        assert key is not None
        second = _register(host, taskId=OTHER_ID, eventStream=_stream())
        await _until(lambda: host.key(handle=second.handle) is not None)
        subscription = host.events.subscription(key)
        assert subscription is not None

        await _end_task(host, second)
        assert host.tasks.clear_terminal() == 1
        await asyncio.sleep(0.01)
        assert subscription.status == "active"
        assert subscription.task is not None and subscription.task.handle == first.handle
    finally:
        await host.aclose()


@pytest.mark.asyncio
async def test_subscribing_during_a_tasks_final_poll_keeps_the_new_subscription() -> None:
    host = _Host()
    try:
        entry = _register(host, eventStream=_stream())
        await _until(lambda: host.key() is not None)
        key = host.key()
        assert key is not None

        host.server.hold = asyncio.Event()
        host.requests.responses.append(_terminal_response("completed"))
        host.tasks.start_background_watcher(entry.handle)
        # The task's final poll is waiting on the server.
        await _until(lambda: len(host.server.polls) == 2)
        subscribing = asyncio.create_task(
            host.events.subscribe("ci", EVENT, {"taskId": REMOTE_ID}, origin="user")
        )
        await asyncio.sleep(0.01)
        host.server.hold.set()
        mine = await subscribing
        await asyncio.sleep(0.01)

        assert host.events.subscription(key) is mine
        assert (mine.origin, mine.task, mine.status) == ("user", None, "active")
    finally:
        await host.aclose()

from __future__ import annotations

import pytest
from mcp_types import Resource, ServerCapabilities, TextContent, Tool

from fast_agent.config import MCPServerSettings
from fast_agent.context import Context
from fast_agent.mcp.groups_extension import (
    GROUPS_EXTENSION,
    GetGroupResult,
    Group,
    ListGroupsResult,
    server_supports_groups,
)
from fast_agent.mcp.mcp_aggregator import MCPAggregator, NamespacedTool
from fast_agent.tools.groups_tool import (
    GET_GROUP_TOOL_NAME,
    build_get_group_tool,
    execute_get_group,
)

_CALENDAR = Tool(
    name="create_event", description="Create a calendar event.", input_schema={"type": "object"}
)


class _GroupsAggregator(MCPAggregator):
    """Answers groups/list in two pages and groups/get for two groups that share a tool."""

    def __init__(self, **kwargs) -> None:
        super().__init__(**kwargs)
        self.initialized = True
        self.calls: list[tuple[str, str, dict[str, str] | None]] = []

    def cached_capabilities(self, server_name: str) -> ServerCapabilities | None:
        extensions = {GROUPS_EXTENSION: {}} if server_name == "demo" else {}
        return ServerCapabilities.model_validate({"tools": {}, "extensions": extensions})

    async def _execute_on_server(
        self,
        server_name: str,
        operation_type: str,
        operation_name: str,
        method_name: str,
        method_args=None,
        error_factory=None,
        progress_callback=None,
    ):
        del operation_type, operation_name, error_factory, progress_callback
        self.calls.append((server_name, method_name, method_args))
        if method_name == "list_groups":
            if method_args is None:
                return ListGroupsResult(
                    groups=[Group(name="calendar", description="Scheduling and meetings.")],
                    next_cursor="page-2",
                )
            return ListGroupsResult(
                groups=[Group(name="docs", title="Docs", description="Reference documentation.")]
            )
        assert method_name == "get_group"
        if method_args == {"name": "calendar"}:
            return GetGroupResult(
                instructions="Check for conflicts before creating an event.",
                tools=[_CALENDAR],
                groups=[Group(name="calendar-admin", description="Shared calendars.")],
            )
        return GetGroupResult(
            tools=[_CALENDAR],
            resources=[Resource(uri="docs://handbook/ch01", name="ch01", title="Getting started")],
        )


def _aggregator() -> _GroupsAggregator:
    return _GroupsAggregator(
        server_names=["demo", "plain"], connection_persistence=False, context=Context()
    )


def test_server_supports_groups_reads_the_extensions_capability() -> None:
    assert server_supports_groups(
        ServerCapabilities.model_validate({"extensions": {GROUPS_EXTENSION: {}}})
    )
    assert not server_supports_groups(ServerCapabilities.model_validate({"tools": {}}))
    assert not server_supports_groups(None)


@pytest.mark.asyncio
async def test_list_groups_follows_cursors_once_per_attachment() -> None:
    aggregator = _aggregator()

    assert aggregator.groups_capable_servers() == ["demo"]
    first = await aggregator.list_groups("demo")
    second = await aggregator.list_groups("demo")

    assert [group.name for group in first] == ["calendar", "docs"]
    assert second == first
    assert aggregator.calls == [
        ("demo", "list_groups", None),
        ("demo", "list_groups", {"cursor": "page-2"}),
    ]


def test_groups_setting_off_keeps_a_groups_server_out() -> None:
    aggregator = _aggregator()
    aggregator._attachment_configs["demo"] = MCPServerSettings(
        name="demo", transport="http", url="http://127.0.0.1:1/mcp", groups=False
    )

    assert aggregator.groups_capable_servers() == []


@pytest.mark.asyncio
async def test_get_group_registers_a_shared_scoped_tool_once() -> None:
    aggregator = _aggregator()

    await aggregator.get_group("demo", "calendar")
    await aggregator.get_group("demo", "docs")

    namespaced = [tool.namespaced_tool_name for tool in aggregator._server_to_tool_map["demo"]]
    assert namespaced == ["demo__create_event"]
    assert aggregator._namespaced_tool_map["demo__create_event"].tool == _CALENDAR


@pytest.mark.asyncio
async def test_forget_disclosed_tools_drops_only_what_get_group_added() -> None:
    aggregator = _aggregator()
    listed = Tool(name="ping", description="Listed by tools/list.", input_schema={"type": "object"})
    ping = NamespacedTool(tool=listed, server_name="demo", namespaced_tool_name="demo__ping")
    aggregator._server_to_tool_map["demo"] = [ping]
    aggregator._namespaced_tool_map["demo__ping"] = ping

    await aggregator.get_group("demo", "calendar")
    aggregator.forget_disclosed_tools()

    assert [t.namespaced_tool_name for t in aggregator._server_to_tool_map["demo"]] == ["demo__ping"]
    assert "demo__create_event" not in aggregator._namespaced_tool_map
    assert aggregator._disclosed_tools == {}


@pytest.mark.asyncio
async def test_get_group_tool_lists_groups_and_renders_contents() -> None:
    aggregator = _aggregator()

    tool = await build_get_group_tool(aggregator)
    assert tool is not None
    assert tool.name == GET_GROUP_TOOL_NAME
    assert "- calendar: Scheduling and meetings." in (tool.description or "")
    assert "- docs: Docs. Reference documentation." in (tool.description or "")
    assert tool.input_schema["required"] == ["name"]

    result = await execute_get_group(aggregator, {"name": "calendar"})
    assert not result.is_error
    text = result.content[0]
    assert isinstance(text, TextContent)
    assert "Check for conflicts before creating an event." in text.text
    assert "- calendar-admin: Shared calendars." in text.text
    assert "- demo__create_event: Create a calendar event." in text.text

    docs = await execute_get_group(aggregator, {"name": "docs"})
    docs_text = docs.content[0]
    assert isinstance(docs_text, TextContent)
    assert "- `docs://handbook/ch01` Getting started" in docs_text.text


@pytest.mark.asyncio
async def test_get_group_tool_needs_a_name_and_a_groups_server() -> None:
    aggregator = _aggregator()

    missing = await execute_get_group(aggregator, {})
    wrong_server = await execute_get_group(aggregator, {"name": "calendar", "server": "plain"})

    assert missing.is_error
    assert wrong_server.is_error
    assert aggregator.calls == []


@pytest.mark.asyncio
async def test_get_group_lists_tools_as_sandbox_functions_in_code_mode() -> None:
    result = await execute_get_group(_aggregator(), {"name": "calendar"}, ptc=True)

    text = result.content[0]
    assert isinstance(text, TextContent)
    assert "Callable from your next step." in text.text
    assert "- async def demo__create_event(" in text.text
    assert text.text.rstrip().endswith("Create a calendar event.")


@pytest.mark.asyncio
async def test_announce_disclosed_tools_off_keeps_the_plain_list() -> None:
    aggregator = _aggregator()
    aggregator._attachment_configs["demo"] = MCPServerSettings(
        name="demo", transport="http", url="http://127.0.0.1:1/mcp", announce_disclosed_tools=False
    )

    result = await execute_get_group(aggregator, {"name": "calendar"}, ptc=True)

    text = result.content[0]
    assert isinstance(text, TextContent)
    assert "- demo__create_event: Create a calendar event." in text.text
    assert "async def" not in text.text

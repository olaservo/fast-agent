"""Model-controlled built-in tool for the draft MCP Groups extension.

``get_group`` lists each groups-capable server's top-level groups in its description and
fetches one group with ``groups/get``. Scoped tools in the result are registered with the
aggregator, so they are callable from the model's next step.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Final, Protocol

from mcp.shared.exceptions import MCPError
from mcp_types import CallToolResult, TextContent, Tool

from fast_agent.core.logging.logger import get_logger
from fast_agent.mcp.common import create_namespaced_name
from fast_agent.tools.disclosed_tools import render_disclosed_tools

if TYPE_CHECKING:
    from collections.abc import Mapping

    from fast_agent.mcp.groups_extension import GetGroupResult, Group

logger = get_logger(__name__)

GET_GROUP_TOOL_NAME: Final = "get_group"
GET_GROUP_TOOL_METADATA: Final[dict[str, Any]] = {"fast_agent": {"builtin": "harness"}}

_DESCRIPTION: Final = (
    "Fetch a group from an MCP server that discloses its tools, resources and prompts on "
    "demand. Returns the group's instructions and contents: groups inside it, resources to "
    "read by URI, and tools, which become callable from your next step. Pick a group by its "
    "description and fetch only the ones the task needs."
)


class GroupsAggregatorProtocol(Protocol):
    def groups_capable_servers(self) -> list[str]: ...

    def server_display_name(self, server_name: str) -> str: ...

    def announces_disclosed_tools(self, server_name: str) -> bool: ...

    async def list_groups(self, server_name: str) -> list[Group]: ...

    async def get_group(self, server_name: str, name: str) -> GetGroupResult: ...


async def build_get_group_tool(aggregator: GroupsAggregatorProtocol) -> Tool | None:
    """Build ``get_group`` with every groups-capable server's top-level groups, or None."""
    servers = aggregator.groups_capable_servers()
    if not servers:
        return None
    lines: list[str] = []
    for server_name in servers:
        try:
            groups = await aggregator.list_groups(server_name)
        except MCPError as exc:
            logger.warning(f"groups/list failed for server '{server_name}': {exc}")
            continue
        suffix = (
            f" (server {aggregator.server_display_name(server_name)})" if len(servers) > 1 else ""
        )
        lines.extend(f"- {group.name}{suffix}: {_label(group)}" for group in groups)
    properties: dict[str, Any] = {
        "name": {"type": "string", "description": "Name of the group to fetch."},
    }
    if len(servers) > 1:
        properties["server"] = {
            "type": "string",
            "enum": [aggregator.server_display_name(name) for name in servers],
            "description": "Server that offers the group.",
        }
    return Tool(
        name=GET_GROUP_TOOL_NAME,
        description=f"{_DESCRIPTION}\n\nGroups:\n" + "\n".join(lines),
        input_schema={
            "type": "object",
            "properties": properties,
            "required": ["name", "server"] if len(servers) > 1 else ["name"],
        },
        meta=GET_GROUP_TOOL_METADATA,
    )


def _error(message: str) -> CallToolResult:
    return CallToolResult(content=[TextContent(type="text", text=message)], is_error=True)


def _label(group: Group) -> str:
    """A group's title, when it has one, then its description."""
    if group.title and group.title not in group.description:
        return f"{group.title}. {group.description}"
    return group.description


def render_group(
    name: str, display_name: str, result: GetGroupResult, *, as_functions: bool | None = None
) -> str:
    """The text the model reads for a fetched group.

    ``as_functions`` lists tools as ``render_disclosed_tools`` does; None keeps names and descriptions.
    """
    parts = [f"# Group {name}"]
    if result.instructions:
        parts.append(result.instructions.strip())
    if result.groups:
        parts.append(
            "## Groups in this group\nFetch one with get_group.\n"
            + "\n".join(f"- {group.name}: {_label(group)}" for group in result.groups)
        )
    if result.tools and as_functions is not None:
        parts.append(
            render_disclosed_tools(display_name, result.tools, as_functions=as_functions)
        )
    elif result.tools:
        parts.append(
            "## Tools\nCallable from your next step.\n"
            + "\n".join(
                f"- {create_namespaced_name(display_name, tool.name)}: {tool.description or ''}".rstrip(
                    ": "
                )
                for tool in result.tools
            )
        )
    if result.resources:
        lines = []
        for resource in result.resources:
            label = resource.title or resource.name
            lines.append(
                f"- `{resource.uri}` {label}"
                + (f". {resource.description}" if resource.description else "")
            )
        parts.append("## Resources\nRead one by its URI.\n" + "\n".join(lines))
    if result.prompts:
        parts.append(
            "## Prompts\n"
            + "\n".join(
                f"- {prompt.name}: {prompt.description or ''}".rstrip(": ")
                for prompt in result.prompts
            )
        )
    return "\n\n".join(parts)


async def execute_get_group(
    aggregator: GroupsAggregatorProtocol,
    arguments: Mapping[str, Any] | None = None,
    *,
    ptc: bool = False,
) -> CallToolResult:
    """Execute the built-in ``get_group`` tool against ``aggregator``."""
    payload: Mapping[str, Any] = arguments or {}
    name = payload.get("name")
    if not isinstance(name, str) or not name.strip():
        return _error("Parameter 'name' is required and must be a non-empty string.")
    name = name.strip()
    servers = aggregator.groups_capable_servers()
    if not servers:
        return _error("No attached server supports the groups extension.")
    requested = payload.get("server")
    if isinstance(requested, str) and requested.strip():
        matches = [
            server
            for server in servers
            if requested.strip() in (server, aggregator.server_display_name(server))
        ]
        if not matches:
            return _error(f"Server '{requested}' is not attached or does not support groups.")
        server_name = matches[0]
    elif len(servers) == 1:
        server_name = servers[0]
    else:
        return _error("Parameter 'server' is required when several servers offer groups.")
    try:
        result = await aggregator.get_group(server_name, name)
    except MCPError as exc:
        return _error(str(exc) or type(exc).__name__)
    text = render_group(
        name,
        aggregator.server_display_name(server_name),
        result,
        as_functions=ptc if aggregator.announces_disclosed_tools(server_name) else None,
    )
    return CallToolResult(content=[TextContent(type="text", text=text)], is_error=False)

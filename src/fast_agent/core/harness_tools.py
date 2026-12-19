"""Opt-in model tools for inspecting the fast-agent harness."""

from __future__ import annotations

import base64
import os
from weakref import WeakKeyDictionary

from fastmcp.tools import ToolResult
from mcp_types import (
    BlobResourceContents,
    CallToolResult,
    ContentBlock,
    ImageContent,
    ReadResourceResult,
    TextResourceContents,
)

from fast_agent.agents.tool_agent import ToolAgent
from fast_agent.core.exceptions import AgentConfigError
from fast_agent.core.internal_resources import read_internal_resource
from fast_agent.mcp.helpers.content_helpers import get_text, text_content
from fast_agent.mcp.mime_utils import is_image_mime_type
from fast_agent.mcp.tool_result_spool import spool_tool_result
from fast_agent.ptc.vocabulary import PtcBuiltinNameReserver
from fast_agent.tools.function_tool_loader import build_default_function_tool
from fast_agent.tools.invocation_context import (
    get_local_tool_invocation_context,
    is_programmatic_tool_call,
)

SLASH_COMMAND_TOOL_NAME = "slash_command"
GET_RESOURCE_TOOL_NAME = "get_resource"
HARNESS_TOOL_NAMES = frozenset({SLASH_COMMAND_TOOL_NAME, GET_RESOURCE_TOOL_NAME})
RESOURCE_PAGE_CHARS = 4000
# Experiment only: unset keeps paging arguments on get_resource. A name such as "less" or
# "read_result" saves long results and adds one tool with that name to read on with.
READER_TOOL_NAME = os.environ.get("FAST_AGENT_READER_TOOL") or None
if READER_TOOL_NAME:
    HARNESS_TOOL_NAMES |= {READER_TOOL_NAME}
# This name takes a path and first and last lines, like the code sandbox helper it is named after.
SLICE_FILE = "slice_file"
HARNESS_TOOL_METADATA = {
    "fast_agent": {
        "builtin": "harness",
        "inherit_to_clone": False,
    }
}
# slash_command is control plane: it can change the agent's own tools, which programmatic tool
# calling code cannot see until its next run, so it stays directly callable under PTC.
_SLASH_COMMAND_METADATA = {
    "fast_agent": {
        **HARNESS_TOOL_METADATA["fast_agent"],
        "ptc": {"expose": "direct"},
    }
}
_HARNESS_METADATA = {
    SLASH_COMMAND_TOOL_NAME: _SLASH_COMMAND_METADATA,
    GET_RESOURCE_TOOL_NAME: HARNESS_TOOL_METADATA,
}
if READER_TOOL_NAME:
    _HARNESS_METADATA[READER_TOOL_NAME] = HARNESS_TOOL_METADATA


def _is_harness_tool(agent: ToolAgent, name: str) -> bool:
    tool = agent._execution_tools.get(name)
    return tool is not None and tool.meta == _HARNESS_METADATA[name]


def harness_tools_enabled(agent: object) -> bool:
    return isinstance(agent, ToolAgent) and all(
        _is_harness_tool(agent, name) for name in HARNESS_TOOL_NAMES
    )


def _resource_text(result: ReadResourceResult) -> str:
    lines: list[str] = []
    for index, content in enumerate(result.contents, start=1):
        if isinstance(content, TextResourceContents):
            lines.extend((f"[{index}] text ({content.mime_type or 'unknown'})", content.text))
        elif isinstance(content, BlobResourceContents):
            try:
                decoded = base64.b64decode(content.blob)
                preview = decoded[:400].decode("utf-8", errors="replace")
            except (ValueError, TypeError):
                preview = "<binary blob>"
            lines.extend(
                (
                    f"[{index}] blob ({content.mime_type or 'unknown'}, {len(content.blob)} b64 chars)",
                    preview,
                )
            )
        elif text := get_text(content):
            lines.extend((f"[{index}] content", text))
    return "\n".join(lines).strip()


def _resource_content(result: ReadResourceResult) -> list[ContentBlock]:
    """Return images as viewable media and everything else as a text rendering."""
    images: list[ContentBlock] = []
    others: list[TextResourceContents | BlobResourceContents] = []
    for content in result.contents:
        mime_type = content.mime_type
        if (
            isinstance(content, BlobResourceContents)
            and mime_type is not None
            and is_image_mime_type(mime_type)
        ):
            images.append(text_content(f"Image resource {content.uri} ({mime_type}):"))
            images.append(ImageContent(type="image", data=content.blob, mime_type=mime_type))
        else:
            others.append(content)
    if not others:
        return images
    rest = result.model_copy(update={"contents": others})
    return [text_content(_resource_text(rest)), *images]


async def _read_resource(
    agent: ToolAgent, uri: str, server_name: str | None = None
) -> list[ContentBlock]:
    if uri.startswith("internal://"):
        return [text_content(read_internal_resource(uri))]
    # Model reads honour the agent's resources: filter; host get_resource stays unfiltered.
    from fast_agent.agents.mcp_agent import McpAgent

    result = (
        await agent.get_model_resource(uri, server_name)
        if isinstance(agent, McpAgent)
        else await agent.get_resource(resource_uri=uri, namespace=server_name)
    )
    return _resource_content(result)


def _page_lines(text: str) -> list[str]:
    """Split text into lines, wrapping any line longer than a page."""
    lines: list[str] = []
    for line in text.split("\n"):
        if len(line) < RESOURCE_PAGE_CHARS:
            lines.append(line)
        else:
            lines.extend(line[i : i + 1000] for i in range(0, len(line), 1000))
    return lines


def _page_text(
    text: str, line: int | None, limit: int | None, handle: str | None = None
) -> tuple[str, bool]:
    """Return lines from ``line`` within RESOURCE_PAGE_CHARS, and whether lines remain."""
    lines = _page_lines(text)
    start = max(line or 1, 1)
    kind = "Result" if handle else "Resource"
    if start > len(lines):
        return f"[{kind} has {len(lines)} lines; line={start} is past the end.]", False
    window = lines[start - 1 :]
    if limit is not None:
        window = window[: max(limit, 1)]
    kept: list[str] = []
    used = 0
    for item in window:
        if kept and used + len(item) + 1 > RESOURCE_PAGE_CHARS:
            break
        kept.append(item)
        used += len(item) + 1
    end = start + len(kept) - 1
    if start == 1 and end == len(lines):
        return text, False
    more = end < len(lines)
    span = "line and limit"
    if handle and READER_TOOL_NAME == SLICE_FILE:
        go_on = f'Continue with {READER_TOOL_NAME}(path="{handle}", start={end + 1})'
        span = "start and end"
    elif handle:
        go_on = f'Continue with {READER_TOOL_NAME}(handle="{handle}", line={end + 1})'
    else:
        go_on = f"Continue with line={end + 1}"
    notice = (
        f"[{kind} truncated: showing lines {start}-{end} of {len(lines)} "
        f"({used} of {len(text)} characters). {go_on}, or pass {span} for a range.]"
        if more
        else f"[Showing lines {start}-{end} of {len(lines)}: end of {kind.lower()}.]"
    )
    return "\n".join(kept) + "\n" + notice, more


_SAVED_RESULTS: WeakKeyDictionary[ToolAgent, dict[str, str]] = WeakKeyDictionary()


def save_and_page(agent: ToolAgent, text: str) -> str:
    """Save a long result and return its first page, with the handle to read on with."""
    if len(text) <= RESOURCE_PAGE_CHARS:
        return text
    saved = _SAVED_RESULTS.setdefault(agent, {})
    handle = f"r{len(saved) + 1}"
    if READER_TOOL_NAME == SLICE_FILE:
        handle = f"results/{handle}.txt"
    saved[handle] = text
    return _page_text(text, None, None, handle)[0]


async def _paged_resource(
    agent: ToolAgent,
    content: list[ContentBlock],
    line: int | None,
    limit: int | None,
) -> list[ContentBlock]:
    """Page the text block for the model; spool the whole text when the first page is cut."""
    text = get_text(content[0]) if content else None
    if text is None:
        return content
    page, more = _page_text(text, line, limit)
    if more and line is None and (store := agent.transient_artifact_store()) is not None:
        whole = CallToolResult(content=[text_content(text)])
        try:
            notice = await spool_tool_result(store, whole, tool_name=GET_RESOURCE_TOOL_NAME)
        except Exception:  # a failed save must not lose the page
            notice = None
        if notice:
            page = f"{page}\n{notice}"
    return [text_content(page), *content[1:]]


def _is_programmatic_call() -> bool:
    invocation = get_local_tool_invocation_context()
    return invocation is not None and is_programmatic_tool_call(invocation.tool_use_id)


def set_harness_tools(agent: object, enabled: bool | None = None) -> bool:
    """Enable or disable built-in harness tools on a compatible agent."""
    if not isinstance(agent, ToolAgent):
        return False
    if enabled is None:
        enabled = agent.config.harness_tools

    if not enabled or agent.config.tool_only:
        agent.config.harness_tools = enabled
        for name in HARNESS_TOOL_NAMES:
            if _is_harness_tool(agent, name):
                agent.remove_tool(name)
        return False

    for name in HARNESS_TOOL_NAMES:
        existing = agent._execution_tools.get(name)
        if existing is not None and not _is_harness_tool(agent, name):
            if isinstance(agent, PtcBuiltinNameReserver) and agent.reserve_ptc_builtin_name(name):
                continue
            raise AgentConfigError(f"Tool name '{name}' is reserved by fast-agent")

    agent.config.harness_tools = True
    skill_source_overrides: dict[str, str] = {}

    async def slash_command(command: str) -> str:
        # Load command handlers only when used, keeping them off the startup path.
        from fast_agent.commands.harness import execute_harness_command

        return await execute_harness_command(
            agent,
            command,
            skill_source_overrides=skill_source_overrides,
        )

    async def get_resource(
        uri: str,
        server_name: str | None = None,
        line: int | None = None,
        limit: int | None = None,
    ) -> ToolResult:
        content = await _read_resource(agent, uri, server_name)
        # Bundled docs stay whole. Sandbox code filters text before printing, so it gets
        # the whole resource by default.
        if not uri.startswith("internal://") and (
            line is not None or limit is not None or not _is_programmatic_call()
        ):
            content = await _paged_resource(agent, content, line, limit)
        return ToolResult(content=content)

    async def get_resource_saved(uri: str, server_name: str | None = None) -> ToolResult:
        content = await _read_resource(agent, uri, server_name)
        text = get_text(content[0]) if content else None
        if text is not None and not uri.startswith("internal://"):
            content = [text_content(save_and_page(agent, text)), *content[1:]]
        return ToolResult(content=content)

    async def read_saved(handle: str, line: int = 1, limit: int | None = None) -> str:
        saved = _SAVED_RESULTS.get(agent, {})
        if handle not in saved:
            raise ValueError(f"No saved result {handle!r}. Saved: {', '.join(saved) or 'none'}.")
        return _page_text(saved[handle], line, limit, handle)[0]

    async def slice_saved(path: str, start: int = 1, end: int | None = None) -> str:
        return await read_saved(path, start, None if end is None else end - max(start, 1) + 1)

    if READER_TOOL_NAME and not _is_harness_tool(agent, READER_TOOL_NAME):
        sliced = READER_TOOL_NAME == SLICE_FILE
        agent.add_tool(
            build_default_function_tool(
                slice_saved if sliced else read_saved,
                name=READER_TOOL_NAME,
                description=(
                    "Read on in a result that was too long to show at once. Pass the "
                    + (
                        "`path` from its notice, `start` (1-based) and optionally `end`."
                        if sliced
                        else "`handle` from its notice, `line` (1-based) and optionally `limit`."
                    )
                ),
                metadata=HARNESS_TOOL_METADATA,
            )
        )
    if not _is_harness_tool(agent, SLASH_COMMAND_TOOL_NAME):
        agent.add_tool(
            build_default_function_tool(
                slash_command,
                name=SLASH_COMMAND_TOOL_NAME,
                description=(
                    "Execute an allow-listed fast-agent slash command, including model-managed "
                    "MCP servers and skills. "
                    "Use `/commands` for help or `/commands --json` for the machine-readable "
                    "command surface."
                ),
                metadata=_SLASH_COMMAND_METADATA,
            )
        )
    if not _is_harness_tool(agent, GET_RESOURCE_TOOL_NAME):
        agent.add_tool(
            build_default_function_tool(
                get_resource_saved if READER_TOOL_NAME else get_resource,
                name=GET_RESOURCE_TOOL_NAME,
                description=(
                    "Read a bundled `internal://` resource or an attached MCP resource by URI. "
                    "Image resources are returned as images. Long MCP resource text is returned "
                    + (
                        "a page at a time."
                        if READER_TOOL_NAME
                        else "a page at a time: pass `line` (1-based) and optionally `limit` "
                        "to read on."
                    )
                ),
                metadata=HARNESS_TOOL_METADATA,
            )
        )
    return True

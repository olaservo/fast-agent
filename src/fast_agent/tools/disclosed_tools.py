"""The text that tells the model which tools a fetched group or a read skill brought."""

from __future__ import annotations

from typing import TYPE_CHECKING

from fast_agent.mcp.common import create_namespaced_name
from fast_agent.ptc.stubs import build_functions

if TYPE_CHECKING:
    from collections.abc import Sequence

    from mcp_types import Tool

_HEADING = "## Tools\nCallable from your next step.\n"


def render_disclosed_tools(display_name: str, tools: Sequence[Tool], *, as_functions: bool) -> str:
    """List ``tools`` by the names the model calls: sandbox signatures in code mode, else tool names."""
    named = [
        tool.model_copy(update={"name": create_namespaced_name(display_name, tool.name)})
        for tool in tools
    ]
    if as_functions:
        lines = [
            f"- async def {function.signature()}: {_first_line(function.description)}"
            for function in build_functions(named).values()
        ]
    else:
        lines = [f"- {tool.name}: {_first_line(tool.description)}" for tool in named]
    return _HEADING + "\n".join(line.rstrip(": ") for line in lines)


def _first_line(text: str | None) -> str:
    return (text or "").strip().split("\n", 1)[0]

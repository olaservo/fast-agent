"""A detached MCP task whose draft ``eventStream`` delivers events through BackgroundWake."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import pytest
from mcp_types import TextContent

from fast_agent.config import MCPClientSettings, MCPServerSettings, MCPSettings, Settings
from fast_agent.context import Context
from fast_agent.mcp.mcp_aggregator import MCPAggregator
from fast_agent.mcp.tasks_manager import use_interactive_task_detach
from fast_agent.mcp_server_registry import ServerRegistry

SERVER = Path(__file__).resolve().parent / "task_events_server.py"
EVENT_NAME = "ci.stage_results"


@pytest.mark.integration
@pytest.mark.asyncio
async def test_task_event_stream_events_and_completion_wake_the_agent() -> None:
    settings = Settings(
        mcp=MCPSettings(
            client=MCPClientSettings(task_foreground_timeout_seconds=0.1),
            servers={
                "ci": MCPServerSettings(
                    name="ci",
                    transport="stdio",
                    command="uv",
                    args=["run", str(SERVER)],
                    protocol_mode="modern",
                )
            },
        )
    )
    context = Context(config=settings, server_registry=ServerRegistry(config=settings))
    aggregator = MCPAggregator(server_names=["ci"], connection_persistence=True, context=context)
    async with aggregator:
        with use_interactive_task_detach(aggregator):
            detached = await aggregator.call_tool("ci__run_ci", {"branch": "main"})
        assert isinstance(detached.content[0], TextContent)
        handle = json.loads(detached.content[0].text)["task_id"]
        assert handle == "task-1"

        wake = aggregator.background_wake
        texts: list[str] = []
        async with asyncio.timeout(20):
            while 'status="completed"' not in "".join(texts):
                await wake.wait_for_wake()
                texts.extend(message.first_text() for message in wake.take_wake_messages())
            key = aggregator.tasks.event_stream_key(handle, EVENT_NAME)
            assert key is not None
            subscription = aggregator.events.subscription(key)
            assert subscription is not None
            while subscription.status != "completed" or aggregator.events.pending_count:
                if aggregator.events.pending_count:
                    texts.extend(message.first_text() for message in wake.take_wake_messages())
                await asyncio.sleep(0.05)

        joined = "\n".join(texts)
        assert "ci-secret" not in joined
        assert joined.count(f'task="{handle}"') >= 4
        for stage in ("build", "lint", "test"):
            assert f'"stage": "{stage}"' in joined
        assert subscription.delivered == 3
        entry = aggregator.tasks.get_entry(handle)
        assert entry is not None and entry.status == "completed"

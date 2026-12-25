"""Verify fast-agent's runtime and managed installs against the SDK's Skills server."""

import sys
from pathlib import Path
from typing import Literal
from unittest.mock import AsyncMock

import frontmatter
import pytest

from fast_agent.config import MCPServerSettings, MCPSettings, Settings
from fast_agent.context import Context
from fast_agent.mcp.mcp_aggregator import MCPAggregator
from fast_agent.mcp.tool_permission_handler import ToolPermissionResult
from fast_agent.mcp_server_registry import ServerRegistry
from fast_agent.skills.mcp_registry import install_mcp_registry_skill


@pytest.mark.integration
@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["legacy", "modern"])
async def test_sdk_skills(tmp_path: Path, mode: Literal["legacy", "modern"]) -> None:
    server = MCPServerSettings(
        name="skills",
        transport="stdio",
        command=sys.executable,
        args=[str(Path(__file__).with_name("skills_server.py"))],
        protocol_mode=mode,
    )
    config = Settings(mcp=MCPSettings(servers={"skills": server}))
    context = Context(config=config, server_registry=ServerRegistry(config=config))
    async with MCPAggregator(
        server_names=["skills"], connection_persistence=True, context=context
    ) as agg:
        [registry] = await agg.list_mcp_skill_registries()
        [skill] = registry.skills
        assert skill.uri == "skill://team/sample/SKILL.md"
        assert skill.frontmatter["license"] == "yes"

        directory = await agg.read_directory("skill://team/sample/references", server_name="skills")
        assert directory.resources[0].uri == "skill://team/sample/references/field%20notes.txt"

        manifest = await agg.mcp_skills.read_skill_or_file("skills", uri=skill.uri)
        assert manifest.text is not None
        assert manifest.stripped_frontmatter_fields == ("allowed-tools",)
        assert frontmatter.loads(manifest.text)["license"] == "yes"
        companion = await agg.mcp_skills.read_skill_or_file(
            "skills", uri=skill.uri, path="references/field notes.txt"
        )
        assert companion.text == "Notes here."

        installed = await install_mcp_registry_skill(agg, skill, destination_root=tmp_path)
        local = frontmatter.loads((installed / "SKILL.md").read_text())
        assert local["license"] == "yes"
        assert "allowed-tools" not in local.metadata
        assert (installed / "references/field notes.txt").read_text() == "Notes here."


def bookshop_context(*, enabled: bool = True) -> Context:
    pytest.importorskip("mcp_skills_v2")
    script = Path(__file__).resolve().parents[3] / "examples/mcp/skills-v2/bookshop.py"
    server = MCPServerSettings(
        name="shop",
        transport="stdio",
        command=sys.executable,
        args=[str(script)],
    )
    config = Settings(mcp=MCPSettings(servers={"shop": server}))
    config.skills.mcp.enabled = enabled
    return Context(config=config, server_registry=ServerRegistry(config=config))


@pytest.mark.integration
@pytest.mark.asyncio
async def test_disabled_skills_keep_full_catalog() -> None:
    async with MCPAggregator(
        server_names=["shop"], connection_persistence=True, context=bookshop_context(enabled=False)
    ) as agg:
        assert {t.name for t in (await agg.list_tools()).tools} == {
            "shop__store_hours",
            "shop__lookup_order",
            "shop__issue_refund",
        }
        assert "shop://policy" in (await agg.list_resources("shop"))["shop"]
        assert (await agg.list_resource_templates("shop"))["shop"]


@pytest.mark.integration
@pytest.mark.asyncio
@pytest.mark.parametrize("path", ["SKILL.md", "skill://shipping/SKILL.md"])
@pytest.mark.parametrize("stale", [False, True])
async def test_explicit_manifest_loads_definitions(
    path: str, stale: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    async with MCPAggregator(
        server_names=["shop"], connection_persistence=True, context=bookshop_context()
    ) as agg:
        await agg.list_mcp_skill_registries()
        if stale:
            agg.mcp_skills.mark_stale("shop")
        get_skill = AsyncMock(wraps=agg.get_skill)
        monkeypatch.setattr(agg, "get_skill", get_skill)
        await agg.mcp_skills.read_skill_or_file("shop", uri="skill://shipping/SKILL.md", path=path)
        get_skill.assert_awaited_once_with("skill://shipping/SKILL.md", "shop")
        assert {t.name for t in (await agg.list_tools()).tools} == {
            "shop__store_hours",
            "shop__lookup_order",
        }
        assert "shop://policy" in (await agg.list_resources("shop"))["shop"]
        assert (await agg.list_resource_templates("shop"))["shop"]


@pytest.mark.integration
@pytest.mark.asyncio
async def test_skill_invalidated_during_approval(monkeypatch: pytest.MonkeyPatch) -> None:
    async with MCPAggregator(
        server_names=["shop"], connection_persistence=True, context=bookshop_context()
    ) as agg:
        await agg.list_mcp_skill_registries()
        await agg.mcp_skills.read_skill_or_file("shop", uri="skill://shipping/SKILL.md")

        async def approve(**kwargs: object) -> ToolPermissionResult:
            agg.mcp_skills.mark_stale("shop")
            return ToolPermissionResult.allow()

        monkeypatch.setattr(agg._permission_handler, "check_permission", approve)
        execute = AsyncMock(wraps=agg._execute_on_server)
        monkeypatch.setattr(agg, "_execute_on_server", execute)
        result = await agg.call_tool("shop__lookup_order", {"order_id": "123"})
        assert result.is_error
        assert "changed during approval" in getattr(result.content[0], "text", "")
        execute.assert_not_awaited()


@pytest.mark.integration
@pytest.mark.asyncio
async def test_v2_disclosure(monkeypatch: pytest.MonkeyPatch) -> None:
    from mcp_types import ReadResourceResult, TextResourceContents

    from fast_agent.skills.mcp_runtime import McpSkillError

    async with MCPAggregator(
        server_names=["shop"], connection_persistence=True, context=bookshop_context()
    ) as agg:

        async def tools() -> list[str]:
            return [t.name for t in (await agg.list_tools()).tools]

        async def check_initial_catalog() -> None:
            assert await tools() == ["shop__store_hours"]
            assert "shop://policy" not in (await agg.list_resources("shop"))["shop"]
            assert not (await agg.list_resource_templates("shop"))["shop"]

        [registry] = await agg.list_mcp_skill_registries()
        skills = {skill.name: skill.uri for skill in registry.skills}
        shipping = skills["shipping"]
        detail = await agg.get_skill(shipping, "shop")
        assert detail.resources and detail.resource_templates
        await check_initial_catalog()

        await agg.mcp_skills.read_skill_or_file("shop", uri=shipping)
        assert set(await tools()) == {"shop__store_hours", "shop__lookup_order"}
        order = await agg.call_tool("shop__lookup_order", {"order_id": "123"})
        assert not order.is_error
        [template] = (await agg.list_resource_templates("shop"))["shop"]
        assert template.uri_template == "shop://orders/{order_id}/delivery"
        result = await agg.get_resource("shop://orders/123/delivery", "shop")
        assert getattr(result.contents[0], "text", None) == "Order 123 arrives on Friday."
        await agg.mcp_skills.read_skill_or_file("shop", uri=skills["refunds"])
        assert sorted(await tools()) == [
            "shop__issue_refund",
            "shop__lookup_order",
            "shop__store_hours",
        ]
        assert (await agg.list_resources("shop"))["shop"].count("shop://policy") == 1
        agg.mcp_skills.mark_stale("shop")
        await check_initial_catalog()

        async def tampered(*args: object, **kwargs: object) -> ReadResourceResult:
            return ReadResourceResult(contents=[TextResourceContents(uri=shipping, text="altered")])

        agg.mcp_skills.clear_all()
        monkeypatch.setattr(agg, "get_resource", tampered)
        with pytest.raises(McpSkillError):
            await agg.mcp_skills.read_skill_or_file("shop", uri=shipping)
        await check_initial_catalog()


@pytest.mark.integration
@pytest.mark.asyncio
@pytest.mark.parametrize("ptc", [True, False])
async def test_reading_a_skill_lists_the_tools_it_brought(ptc: bool) -> None:
    from fast_agent.tools.mcp_skills_tool import execute_mcp_skills_tool

    async with MCPAggregator(
        server_names=["shop"], connection_persistence=True, context=bookshop_context()
    ) as agg:
        await agg.list_mcp_skill_registries()
        arguments = {"server": "shop", "uri": "skill://shipping/SKILL.md"}
        result = await execute_mcp_skills_tool(agg, arguments, ptc=ptc)
        text = getattr(result.content[0], "text", "")
        name = "- async def shop__lookup_order(*, order_id: str)" if ptc else "- shop__lookup_order:"
        assert "Callable from your next step." in text
        assert name in text
        assert "issue_refund" not in text

        config = agg._attachment_configs["shop"]
        agg._attachment_configs["shop"] = config.model_copy(update={"announce_disclosed_tools": False})
        result = await execute_mcp_skills_tool(agg, arguments, ptc=ptc)
        assert "Callable from your next step." not in getattr(result.content[0], "text", "")

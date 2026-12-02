"""Local wire models for the draft MCP Groups extension.

The extension is proposed in modelcontextprotocol/progressive-disclosure-wg#19. The pinned
MCP SDK does not provide its request/result types.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Final, Literal

from mcp_types import (
    CacheableResult,
    PaginatedRequestParams,
    PaginatedResult,
    Prompt,
    Request,
    RequestParams,
    Resource,
    ServerCapabilities,
    Tool,
)
from pydantic import BaseModel, ConfigDict, Field

GROUPS_EXTENSION: Final = "io.modelcontextprotocol/groups"


class Group(BaseModel):
    """A named bundle of primitives whose contents are fetched with ``groups/get``."""

    model_config = ConfigDict(populate_by_name=True)

    name: str = Field(alias="name")
    title: str | None = Field(default=None, alias="title")
    description: str = Field(alias="description")
    meta: dict[str, Any] | None = Field(default=None, alias="_meta")


class ListGroupsRequestParams(PaginatedRequestParams):
    """Parameters for the ``groups/list`` request."""


class ListGroupsRequest(Request[ListGroupsRequestParams, Literal["groups/list"]]):
    """Request for a server's top-level groups."""

    method: Literal["groups/list"] = "groups/list"
    params: ListGroupsRequestParams


class ListGroupsResult(PaginatedResult, CacheableResult):
    """The paginated, cacheable response to ``groups/list``."""

    groups: list[Group] = Field(alias="groups")
    result_type: Literal["complete"] = Field(default="complete", alias="resultType")


class GetGroupRequestParams(RequestParams):
    """Parameters for the ``groups/get`` request."""

    name: str = Field(alias="name")


class GetGroupRequest(Request[GetGroupRequestParams, Literal["groups/get"]]):
    """Request for one group's instructions and scoped primitives."""

    method: Literal["groups/get"] = "groups/get"
    params: GetGroupRequestParams


class GetGroupResult(CacheableResult):
    """The response to ``groups/get``."""

    instructions: str | None = Field(default=None, alias="instructions")
    tools: list[Tool] | None = Field(default=None, alias="tools")
    prompts: list[Prompt] | None = Field(default=None, alias="prompts")
    resources: list[Resource] | None = Field(default=None, alias="resources")
    groups: list[Group] | None = Field(default=None, alias="groups")
    result_type: Literal["complete"] = Field(default="complete", alias="resultType")


def server_supports_groups(capabilities: ServerCapabilities | None) -> bool:
    """Whether the server advertised the Groups extension."""
    if capabilities is None or capabilities.extensions is None:
        return False
    return isinstance(capabilities.extensions.get(GROUPS_EXTENSION), Mapping)

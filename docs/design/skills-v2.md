# Discover tools and resources through MCP skills

When fast-agent reads a skill, it can add the skill's tools, resources and
resource templates to the current conversation.

With the [`skills-v2` extra](https://github.com/modelcontextprotocol/progressive-disclosure-wg/tree/5b235ea8a2b659dbed58623c0ad90d8060e442f9/sdk/python),
fast-agent automatically negotiates [Skills revision 2](https://github.com/modelcontextprotocol/progressive-disclosure-wg/pull/26)
with servers that support it.

## Try [Bookshop](../../examples/mcp/skills-v2/bookshop.py)

```sh
uv sync --locked --extra skills-v2 --python 3.13
uv run --locked --extra skills-v2 pytest -q tests/integration/mcp_2026/test_sdk_skills.py -k v2_disclosure
```

With a model configured, try the same server interactively.

```sh
uv run --locked --extra skills-v2 fast-agent go --config-path examples/mcp/skills-v2/fastagent.config.yaml --servers shop
```

Ask “Use the shipping skill to find out when order 123 arrives.” The example
server returns Friday.

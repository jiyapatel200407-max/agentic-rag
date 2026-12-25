"""Connects the agent to our MCP server over stdio and exposes its tools."""
from __future__ import annotations

import json
import os
import sys
from contextlib import asynccontextmanager

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

from app import config

SERVER_SCRIPT = config.ROOT / "mcp_server" / "server.py"


def _clean_schema(schema: dict) -> dict:
    """Strip JSON-schema fields some providers (e.g. Gemini) reject."""
    if isinstance(schema, dict):
        return {k: _clean_schema(v) for k, v in schema.items() if k not in ("title", "additionalProperties", "default")}
    if isinstance(schema, list):
        return [_clean_schema(s) for s in schema]
    return schema


class MCPTools:
    def __init__(self, session: ClientSession, tools):
        self.session = session
        self.tools = tools

    def as_openai_tools(self) -> list[dict]:
        """Tool definitions in the format LangChain's bind_tools() accepts for any provider."""
        return [{"type": "function", "function": {
            "name": t.name, "description": t.description or "",
            "parameters": _clean_schema(t.inputSchema or {"type": "object", "properties": {}})}}
            for t in self.tools]

    async def call(self, name: str, args: dict) -> dict:
        result = await self.session.call_tool(name, args)
        text = "".join(getattr(c, "text", "") for c in result.content)
        if result.isError:
            return {"items": [], "error": text[:500]}
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            return {"items": [], "error": f"Non-JSON tool output: {text[:300]}"}


@asynccontextmanager
async def connect_mcp():
    params = StdioServerParameters(command=sys.executable, args=[str(SERVER_SCRIPT)],
                                   env={**os.environ})
    async with stdio_client(params) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            tools = (await session.list_tools()).tools
            yield MCPTools(session, tools)

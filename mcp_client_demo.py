"""Minimal FastMCP client that connects to the server over stdio and calls a tool."""
from __future__ import annotations

import asyncio
import json
import sys

from fastmcp import Client


async def main() -> None:
    tool = sys.argv[1] if len(sys.argv) > 1 else "mcp_list_categories"
    payload = json.loads(sys.argv[2]) if len(sys.argv) > 2 else {}

    # Launch the server as a subprocess via stdio.
    async with Client("mcp_server.py") as client:
        tools = await client.list_tools()
        print("Available MCP tools:", [t.name for t in tools])
        result = await client.call_tool(tool, payload)
        print(f"\nResult of {tool}({payload}):")
        for block in result.content:
            print(getattr(block, "text", block))


if __name__ == "__main__":
    asyncio.run(main())

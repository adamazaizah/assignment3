"""FastMCP server exposing a subset of the Bitext agent tools over MCP.

Run with::

    python mcp_server.py            # stdio transport (default)
    python mcp_server.py --http     # HTTP transport on 127.0.0.1:8765
"""
from __future__ import annotations

import argparse
from typing import Optional

from fastmcp import FastMCP

from bitext_agent.tools import (
    count_rows,
    intent_distribution,
    list_categories,
    list_intents,
    search_instructions,
    show_examples,
    summarize_subset,
)

mcp = FastMCP("bitext-agent")


@mcp.tool
def mcp_list_categories() -> str:
    """List every distinct category in the Bitext dataset."""
    return list_categories()


@mcp.tool
def mcp_list_intents(category: Optional[str] = None) -> str:
    """List every distinct intent, optionally scoped to one category."""
    return list_intents(category=category)


@mcp.tool
def mcp_count_rows(
    category: Optional[str] = None,
    intent: Optional[str] = None,
    query: Optional[str] = None,
) -> str:
    """Count rows matching any combination of category, intent, free-text query."""
    return count_rows(category=category, intent=intent, query=query)


@mcp.tool
def mcp_show_examples(
    category: Optional[str] = None,
    intent: Optional[str] = None,
    n: int = 3,
) -> str:
    """Return up to ``n`` sample rows, optionally filtered by category/intent."""
    return show_examples(category=category, intent=intent, n=n)


@mcp.tool
def mcp_search_instructions(query: str, max_results: int = 10) -> str:
    """Full-text search inside customer 'instruction' messages."""
    return search_instructions(query=query, max_results=max_results)


@mcp.tool
def mcp_intent_distribution(category: Optional[str] = None) -> str:
    """Return intent value counts, optionally restricted to one category."""
    return intent_distribution(category=category)


@mcp.tool
def mcp_summarize_subset(
    category: Optional[str] = None,
    intent: Optional[str] = None,
    focus: str = "instruction",
    sample_size: int = 25,
) -> str:
    """LLM-powered summary of customer messages or agent responses."""
    return summarize_subset(
        category=category, intent=intent, focus=focus, sample_size=sample_size
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--http",
        action="store_true",
        help="Serve over HTTP instead of stdio.",
    )
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()

    if args.http:
        mcp.run(transport="http", host=args.host, port=args.port)
    else:
        mcp.run()  # stdio transport


if __name__ == "__main__":
    main()

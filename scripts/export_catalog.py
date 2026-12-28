"""Regenerate the static site from the MCP client contract and tested examples.
Run from the repository root with uv run --extra dev python -m scripts.export_catalog.
"""

import asyncio
import json
import tomllib
from pathlib import Path

from fastmcp import Client

from aerospace_mcp.fastmcp_server import mcp
from aerospace_mcp.tools.tool_search import TOOL_REGISTRY
from tests.test_tool_smoke import CASES

ROOT = Path(__file__).resolve().parents[1]


async def catalog():
    async with Client(mcp) as client:
        tools = {t.name: t for t in await client.list_tools()}
    return {
        "version": tomllib.loads((ROOT / "pyproject.toml").read_text())["project"][
            "version"
        ],
        "tools": [
            {
                "name": t.name,
                "description": t.description,
                "domain": t.category,
                "keywords": t.keywords,
                "inputSchema": tools[t.name].inputSchema,
                "example": CASES[t.name],
            }
            for t in TOOL_REGISTRY
        ],
        "discovery": [
            {
                "name": name,
                "inputSchema": tools[name].inputSchema,
                "example": CASES[name],
            }
            for name in ("search_aerospace_tools", "list_tool_categories")
        ],
    }


if __name__ == "__main__":
    (ROOT / "assets/catalog.json").write_text(
        json.dumps(
            asyncio.run(catalog()), ensure_ascii=False, indent=2, allow_nan=False
        )
        + "\n"
    )

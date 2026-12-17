"""
Friday MCP Server — builds the FastMCP instance that holds every tool.

The voice agent loads this in-process (no second terminal needed).
You can also run it standalone over SSE so other MCP clients can use the tools:

    uv run friday          ->  http://127.0.0.1:8000/sse
"""

from mcp.server.fastmcp import FastMCP

from friday.config import config
from friday.prompts import register_all_prompts
from friday.resources import register_all_resources
from friday.tools import register_all_tools


def build_server() -> FastMCP:
    mcp = FastMCP(
        name=config.SERVER_NAME,
        instructions=(
            "You are Friday, a Tony Stark-style AI assistant. "
            "You have access to a set of tools to help the user. "
            "Be concise, accurate, and a little witty."
        ),
    )
    register_all_tools(mcp)
    register_all_prompts(mcp)
    register_all_resources(mcp)
    return mcp


def main() -> None:
    build_server().run(transport="sse")


if __name__ == "__main__":
    main()

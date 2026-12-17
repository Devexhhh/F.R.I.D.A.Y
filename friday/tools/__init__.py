"""
Tool registry — imports and registers all tool modules with the MCP server.
Add new tool modules here as you build them; the voice agent picks them up automatically.
"""

from friday.tools import pc, productivity, smart, system, web


def register_all_tools(mcp):
    """Register all tool groups onto the MCP server instance."""
    web.register(mcp)
    system.register(mcp)
    pc.register(mcp)
    productivity.register(mcp)
    smart.register(mcp)

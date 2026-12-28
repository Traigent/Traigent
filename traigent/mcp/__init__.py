"""Local MCP server support for the Traigent SDK."""

from __future__ import annotations

from traigent._site_imports import site_only_imports

# The server starts inside the user's project: nothing it imports may come from there.
with site_only_imports():
    from traigent.mcp.tools import V1_TOOL_NAMES

__all__ = ["V1_TOOL_NAMES"]

"""ACDSO Global MCP Server package (``acdso-discovery``)."""

from __future__ import annotations

from acdso.mcp.server import (
    MCP_SERVER_NAME,
    MCP_TOOL_NAMES,
    AcdsoDiscoveryTools,
    create_mcp_server,
    detect_mcp_backend,
    run_stdio_server,
)

__all__ = [
    "MCP_SERVER_NAME",
    "MCP_TOOL_NAMES",
    "AcdsoDiscoveryTools",
    "detect_mcp_backend",
    "create_mcp_server",
    "run_stdio_server",
]

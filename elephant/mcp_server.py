"""The elephant as MCP tools, so any MCP client can feel a room.

Built on the official SDK (the ``mcp`` extra), which speaks both the current
stateless protocol and the older handshake.
"""
from __future__ import annotations

from typing import Any, Dict, List, Union

from mcp.server import MCPServer

from . import __version__
from .connect import compare, read

Conversation = Union[str, List[Union[str, Dict[str, Any]]]]


def build_server() -> MCPServer:
    server = MCPServer("elephant", version=__version__)

    @server.tool()
    def read_room(conversation: Conversation, name: str = "room") -> Dict[str, Any]:
        """Read the mood of a conversation: warmth, panic, cynicism and more.

        `conversation` is a transcript ("anna: hello", one per line) or a list of
        messages with text/content, and ideally an author and a time. The dials
        count English keywords and pace. They are a hint about a room, not a
        judgement of a person.
        """
        return read(conversation, name=name)

    @server.tool()
    def compare_rooms(a: Conversation, b: Conversation) -> Dict[str, Any]:
        """How different two conversations feel, and how much warmer `a` is than `b`."""
        return compare(a, b)

    return server

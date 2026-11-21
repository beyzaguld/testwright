"""ToolBox that talks to the Testwright MCP server over stdio.

The agent code does not change: it calls ToolBox.call(...). This class keeps one MCP
session open in a background event loop and forwards each call as tools/call.
"""
from __future__ import annotations

import asyncio
import sys
import threading
from pathlib import Path

from mcp import Client
from mcp.client.stdio import StdioServerParameters

from .tools import ToolBox

ROOT = Path(__file__).resolve().parent.parent


class McpToolBox(ToolBox):
    transport = "mcp-stdio"

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._loop = asyncio.new_event_loop()
        self._thread = threading.Thread(target=self._loop.run_forever, daemon=True)
        self._thread.start()
        self._ready = threading.Event()
        self._stop: asyncio.Event | None = None
        self.client: Client | None = None
        self.tool_names: list[str] = []
        asyncio.run_coroutine_threadsafe(self._session(), self._loop)
        if not self._ready.wait(timeout=30):
            raise RuntimeError("MCP server did not start")

    async def _session(self):
        params = StdioServerParameters(command=sys.executable, args=["-m", "testwright.mcp_server"], cwd=str(ROOT))
        self._stop = asyncio.Event()
        async with Client(params) as client:
            self.client = client
            listed = await client.list_tools()
            self.tool_names = [t.name for t in listed.tools]
            self._ready.set()
            await self._stop.wait()

    def _invoke(self, name: str, args: dict) -> str:
        async def go():
            result = await self.client.call_tool(name, args)
            return "\n".join(getattr(c, "text", "") for c in result.content)
        return asyncio.run_coroutine_threadsafe(go(), self._loop).result(timeout=120)

    def read_resource(self, uri: str) -> str:
        async def go():
            result = await self.client.read_resource(uri)
            return "\n".join(getattr(c, "text", "") for c in result.contents)
        return asyncio.run_coroutine_threadsafe(go(), self._loop).result(timeout=60)

    def close(self) -> None:
        if self._stop is not None:
            self._loop.call_soon_threadsafe(self._stop.set)

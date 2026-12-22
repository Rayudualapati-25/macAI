"""Phase 3 — Custom Multi-Server MCP Client (async native + synchronous bridge for AgentEngine).

Connects over stdio to any or all local MCP servers in `mcp_hub/registry/servers.json`
using the official `mcp` Python SDK, discovers tools dynamically, and routes tool calls
cleanly with error isolation.
"""
from __future__ import annotations

import asyncio
import json
import os
import threading
from concurrent.futures import Future
from contextlib import AsyncExitStack
from typing import Any

from core.executor import ToolDispatcher
from mcp_hub.registry.tool_registry import MCPToolRegistry

OPEN_TIMEOUT_SECONDS = 60.0
CLOSE_TIMEOUT_SECONDS = 20.0


def _normalize_mcp_result(result: Any) -> Any:
    """Convert an official MCP CallToolResult into clean JSON-serializable Python data."""
    if hasattr(result, "model_dump"):
        dumped = result.model_dump(mode="json")
    elif isinstance(result, dict):
        dumped = result
    else:
        return {"raw": str(result)}

    if dumped.get("isError"):
        return {"error": dumped.get("content") or "MCP tool returned an error", "raw": dumped}

    if dumped.get("structuredContent") is not None:
        return dumped["structuredContent"]

    content_blocks = dumped.get("content") or []
    texts = [b.get("text", "") for b in content_blocks if isinstance(b, dict) and b.get("type") == "text"]
    if len(texts) == 1:
        try:
            return json.loads(texts[0])
        except (json.JSONDecodeError, TypeError):
            return texts[0]
    if texts:
        return "\n".join(texts)
    return dumped


class MCPClientManager:
    """Async multi-server stdio MCP client manager."""

    def __init__(
        self,
        registry: MCPToolRegistry | None = None,
        server_names: list[str] | None = None,
    ):
        self.registry = registry or MCPToolRegistry()
        self.requested_servers = set(server_names) if server_names else None
        self._stack = AsyncExitStack()
        self._sessions: dict[str, Any] = {}

    async def __aenter__(self) -> "MCPClientManager":
        try:
            from mcp import ClientSession, StdioServerParameters
            from mcp.client.stdio import stdio_client
        except ImportError as exc:
            raise RuntimeError(
                "Official `mcp` Python SDK is not installed yet. Run `make setup` (installs requirements.txt)."
            ) from exc

        try:
            await self._connect(ClientSession, StdioServerParameters, stdio_client)
        except BaseException:
            await self._stack.aclose()
            raise
        return self

    async def _connect(self, ClientSession: Any, StdioServerParameters: Any, stdio_client: Any) -> None:
        self.registry.clear_tools()
        for spec in self.registry.list_servers(only_enabled=True):
            if self.requested_servers is not None and spec.name not in self.requested_servers:
                continue

            env = {**os.environ, **spec.env}
            params = StdioServerParameters(
                command=spec.resolved_command(),
                args=list(spec.args),
                env=env,
            )
            read, write = await self._stack.enter_async_context(stdio_client(params))
            session = await self._stack.enter_async_context(ClientSession(read, write))
            await session.initialize()
            self._sessions[spec.name] = session

            discovered = (await session.list_tools()).tools
            for tool in discovered:
                self.registry.register_discovered_tool(
                    server_name=spec.name,
                    remote_name=tool.name,
                    description=tool.description or "",
                    input_schema=tool.inputSchema or {"type": "object", "properties": {}},
                )

    async def __aexit__(self, exc_type, exc, tb) -> None:
        await self._stack.aclose()
        self._sessions.clear()

    @property
    def connected_servers(self) -> list[str]:
        return sorted(self._sessions.keys())

    async def call_tool(self, exposed_name: str, arguments: dict[str, Any]) -> Any:
        entry = self.registry.get_tool(exposed_name)
        if entry is None:
            raise KeyError(f"Unknown MCP tool '{exposed_name}'.")
        session = self._sessions.get(entry.server_name)
        if session is None:
            raise RuntimeError(f"MCP server '{entry.server_name}' is not connected.")
        raw_result = await session.call_tool(entry.remote_name, arguments)
        if raw_result.isError:
            raise RuntimeError("\n".join(b.text for b in raw_result.content if b.type == "text") or "The tool failed.")
        return _normalize_mcp_result(raw_result)


class SyncMCPBridge:
    """Lets synchronous code use the async MCP servers, through a background event loop."""

    def __init__(
        self,
        registry: MCPToolRegistry | None = None,
        server_names: list[str] | None = None,
        call_timeout: float = 60.0,
    ):
        self.registry = registry or MCPToolRegistry()
        self.server_names = server_names
        self.call_timeout = call_timeout
        self._loop: asyncio.AbstractEventLoop | None = None
        self._thread: threading.Thread | None = None
        self._client: MCPClientManager | None = None
        self._stop: asyncio.Event | None = None
        self._servers_task: Future[None] | None = None
        self._servers_closed = threading.Event()

    async def _keep_servers_open(self, ready: Future[tuple[MCPClientManager, asyncio.Event]]) -> None:
        """Opens and closes the servers in one task, because anyio does not allow two."""
        stop = asyncio.Event()
        try:
            async with MCPClientManager(registry=self.registry, server_names=self.server_names) as client:
                ready.set_result((client, stop))
                await stop.wait()
        except Exception as exc:
            if ready.done():
                raise
            ready.set_exception(exc)
        finally:
            self._servers_closed.set()

    def __enter__(self) -> "SyncMCPBridge":
        self._loop = asyncio.new_event_loop()
        self._thread = threading.Thread(target=self._loop.run_forever, daemon=True, name="personal-ai-mcp-loop")
        self._thread.start()
        ready: Future[tuple[MCPClientManager, asyncio.Event]] = Future()
        self._servers_task = asyncio.run_coroutine_threadsafe(self._keep_servers_open(ready), self._loop)
        try:
            self._client, self._stop = ready.result(timeout=OPEN_TIMEOUT_SECONDS)
        except BaseException:
            self._servers_task.cancel()
            self._servers_closed.wait(CLOSE_TIMEOUT_SECONDS)  # stops the servers that did start
            self._shutdown_loop()
            raise
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        try:
            if self._loop is not None and self._stop is not None and self._servers_task is not None:
                self._loop.call_soon_threadsafe(self._stop.set)
                self._servers_task.result(timeout=CLOSE_TIMEOUT_SECONDS)
        finally:
            self._client = None
            self._shutdown_loop()

    def _shutdown_loop(self) -> None:
        if self._loop is None or self._thread is None:
            return
        self._loop.call_soon_threadsafe(self._loop.stop)
        self._thread.join(timeout=5.0)
        if not self._thread.is_alive():
            self._loop.close()
        self._loop = self._thread = None

    def call_tool(self, exposed_name: str, arguments: dict[str, Any]) -> Any:
        if self._client is None or self._loop is None:
            raise RuntimeError("SyncMCPBridge is not active. Use it inside a `with SyncMCPBridge():` block.")
        call = asyncio.run_coroutine_threadsafe(self._client.call_tool(exposed_name, arguments), self._loop)
        try:
            return call.result(timeout=self.call_timeout)
        except TimeoutError:
            call.cancel()
            raise TimeoutError(f"'{exposed_name}' did not finish within {self.call_timeout:.0f}s.") from None

    def register_into(self, dispatcher: ToolDispatcher) -> int:
        return self.registry.attach_to_dispatcher(dispatcher, self.call_tool)


async def smoke_test_servers(server_names: list[str] | None = None) -> dict[str, Any]:
    """Launch all enabled native MCP servers, verify tool discovery, and execute safe read-only calls."""
    async with MCPClientManager(server_names=server_names) as client:
        grouped = client.registry.tools_by_server()
        smoke_calls: dict[str, tuple[str, dict[str, Any]]] = {
            "filesystem_mcp": ("list_directory", {"subpath": "config", "max_depth": 1}),
            "terminal_mcp": ("list_allowed_commands", {}),
            "python_mcp": ("run_python_experiment", {"code": "print(sum([10, 20, 30]))"}),
            "research_mcp": (
                "build_bibtex",
                {"cite_key": "test2026ai", "title": "Local AI", "authors": ["Ada Lovelace"], "year": "2026"},
            ),
            "macos_mcp": ("get_system_status", {}),
            "memory_mcp": ("get_memory_overview", {}),
            "scheduler_mcp": ("list_available_workflows", {}),
            "git_mcp": ("list_repositories", {}),
            "document_mcp": ("list_documents", {}),
            "hardware_mcp": ("get_hardware_status", {}),
            "experiment_mcp": ("list_evaluations", {}),
        }
        checks: dict[str, bool] = {}
        details: dict[str, Any] = {}
        for server, (tool_name, args) in smoke_calls.items():
            if server not in client.connected_servers:
                continue
            if client.registry.get_tool(tool_name) is None:
                checks[server] = False
                details[server] = f"Expected tool '{tool_name}' not discovered"
                continue
            try:
                out = await client.call_tool(tool_name, args)
                ok = not (isinstance(out, dict) and "error" in out)
                if server == "python_mcp" and isinstance(out, dict):
                    ok = ok and out.get("ok") is True and "60" in str(out.get("stdout", ""))
                checks[server] = ok
                details[server] = "ok" if ok else out
            except Exception as exc:
                checks[server] = False
                details[server] = str(exc)

        return {
            "servers_connected": client.connected_servers,
            "total_tools": len(client.registry.list_tools()),
            "tools_by_server": grouped,
            "smoke_checks": checks,
            "details": details,
        }

"""Phase 3 — Declarative MCP Server & Tool Registry bridging into Phase 2's ToolDispatcher."""
from __future__ import annotations

import json
import os
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable

from core.executor import ToolDefinition, ToolDispatcher
from mcp_hub.servers.common import project_root

MUTATING_PREFIXES = ("write_", "edit_", "create_", "delete_", "run_approved_", "open_approved_", "save_")


@dataclass
class MCPServerSpec:
    name: str
    command: str
    args: list[str]
    env: dict[str, str] = field(default_factory=dict)
    transport: str = "stdio"
    enabled: bool = True
    description: str = ""

    def resolved_command(self, fallback_python: str | None = None) -> str:
        if self.command.endswith("/.venv/bin/python") and not os.path.exists(self.command):
            return fallback_python or sys.executable
        return self.command

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class MCPToolEntry:
    exposed_name: str
    server_name: str
    remote_name: str
    description: str
    input_schema: dict[str, Any]
    read_only: bool = True

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class MCPToolRegistry:
    """Loads configured MCP servers and catalogs tools discovered at runtime."""

    def __init__(self, manifest_path: Path | None = None):
        self.manifest_path = manifest_path or (project_root() / "mcp_hub" / "registry" / "servers.json")
        self._servers: dict[str, MCPServerSpec] = {}
        self._tools: dict[str, MCPToolEntry] = {}
        self.reload_servers()

    def reload_servers(self) -> None:
        raw = self.manifest_path.read_text(encoding="utf-8")
        root_str = str(project_root())
        data = json.loads(raw.replace("${ROOT}", root_str))
        self._servers.clear()
        for name, cfg in (data.get("servers") or {}).items():
            self._servers[name] = MCPServerSpec(
                name=name,
                command=str(cfg["command"]),
                args=[str(a) for a in cfg.get("args", [])],
                env={str(k): str(v) for k, v in (cfg.get("env") or {}).items()},
                transport=str(cfg.get("transport", "stdio")),
                enabled=bool(cfg.get("enabled", True)),
                description=str(cfg.get("description", "")),
            )

    def list_servers(self, *, only_enabled: bool = False) -> list[MCPServerSpec]:
        specs = list(self._servers.values())
        return [s for s in specs if s.enabled] if only_enabled else specs

    def get_server(self, name: str) -> MCPServerSpec:
        if name not in self._servers:
            raise KeyError(f"Unknown MCP server '{name}'. Configured: {sorted(self._servers)}")
        return self._servers[name]

    def clear_tools(self) -> None:
        self._tools.clear()

    def register_discovered_tool(
        self,
        *,
        server_name: str,
        remote_name: str,
        description: str,
        input_schema: dict[str, Any] | None = None,
    ) -> MCPToolEntry:
        exposed = remote_name if remote_name not in self._tools else f"{server_name}__{remote_name}"
        read_only = not any(remote_name.startswith(prefix) for prefix in MUTATING_PREFIXES)
        entry = MCPToolEntry(
            exposed_name=exposed,
            server_name=server_name,
            remote_name=remote_name,
            description=f"[{server_name}] {description}".strip(),
            input_schema=input_schema or {"type": "object", "properties": {}},
            read_only=read_only,
        )
        self._tools[exposed] = entry
        return entry

    def get_tool(self, exposed_name: str) -> MCPToolEntry | None:
        return self._tools.get(exposed_name)

    def list_tools(self, server_name: str | None = None) -> list[MCPToolEntry]:
        entries = list(self._tools.values())
        if server_name:
            return [e for e in entries if e.server_name == server_name]
        return entries

    def tools_by_server(self) -> dict[str, list[str]]:
        grouped: dict[str, list[str]] = {}
        for entry in self._tools.values():
            grouped.setdefault(entry.server_name, []).append(entry.exposed_name)
        return grouped

    def attach_to_dispatcher(
        self,
        dispatcher: ToolDispatcher,
        invoker: Callable[[str, dict[str, Any]], Any],
    ) -> int:
        """Register every discovered MCP tool directly into Phase 2's ToolDispatcher."""
        count = 0
        for entry in self._tools.values():
            tool_name = entry.exposed_name

            def _make_handler(name: str) -> Callable[[dict[str, Any]], Any]:
                return lambda arguments: invoker(name, arguments)

            dispatcher.register(
                ToolDefinition(
                    name=tool_name,
                    description=entry.description,
                    parameters=entry.input_schema,
                    handler=_make_handler(tool_name),
                    read_only=entry.read_only,
                    source=f"mcp:{entry.server_name}",
                )
            )
            count += 1
        return count

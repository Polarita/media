"""Lightweight synchronous MCP JSON-RPC 2.0 HTTP client for studio-director."""

from __future__ import annotations

import json
import uuid
from typing import Any, Optional

import httpx


class MCPClientError(RuntimeError):
    pass


class MCPClient:
    def __init__(self, base_url: str, timeout: float = 30.0) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout

    def health(self, timeout: float = 3.0) -> dict[str, Any]:
        with httpx.Client(timeout=timeout) as c:
            r = c.get(f"{self.base_url}/health")
            r.raise_for_status()
            return r.json()

    def list_tools(self, timeout: float = 5.0) -> list[dict[str, Any]]:
        payload = {"jsonrpc": "2.0", "id": uuid.uuid4().hex[:8], "method": "tools/list", "params": {}}
        with httpx.Client(timeout=timeout) as c:
            r = c.post(f"{self.base_url}/mcp", json=payload)
            r.raise_for_status()
            data = r.json()
        if "error" in data:
            raise MCPClientError(f"{self.base_url}: {data['error']}")
        return data.get("result", {}).get("tools", [])

    def call_tool(self, name: str, arguments: Optional[dict[str, Any]] = None, timeout: Optional[float] = None) -> Any:
        payload = {
            "jsonrpc": "2.0",
            "id": uuid.uuid4().hex[:8],
            "method": "tools/call",
            "params": {"name": name, "arguments": arguments or {}},
        }
        with httpx.Client(timeout=timeout or self.timeout) as c:
            r = c.post(f"{self.base_url}/mcp", json=payload)
            r.raise_for_status()
            data = r.json()
        if "error" in data:
            raise MCPClientError(f"{self.base_url} {name}: {data['error']}")
        result = data.get("result", {})
        if result.get("isError"):
            content = result.get("content") or []
            msg = content[0].get("text", "Tool error") if content else "Tool error"
            raise MCPClientError(f"{self.base_url} {name}: {msg}")
        if "structuredContent" in result and result["structuredContent"] is not None:
            return result["structuredContent"]
        content = result.get("content") or []
        if content and content[0].get("type") == "text":
            try:
                return json.loads(content[0]["text"])
            except Exception:
                return content[0]["text"]
        return result

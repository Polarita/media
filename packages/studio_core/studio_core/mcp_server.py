"""Minimal reusable MCP JSON-RPC 2.0 HTTP server router for FastAPI services."""

from __future__ import annotations

import inspect
import json
import traceback
from dataclasses import dataclass
from typing import Any, Callable

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse


@dataclass
class MCPTool:
    name: str
    description: str
    input_schema: dict[str, Any]
    handler: Callable[..., Any]


class MCPRegistry:
    def __init__(self, server_name: str, version: str = "0.1.0") -> None:
        self.server_name = server_name
        self.version = version
        self.tools: dict[str, MCPTool] = {}

    def register(
        self,
        name: str,
        description: str,
        input_schema: dict[str, Any],
    ) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
        def decorator(fn: Callable[..., Any]) -> Callable[..., Any]:
            self.tools[name] = MCPTool(
                name=name,
                description=description,
                input_schema=input_schema,
                handler=fn,
            )
            return fn

        return decorator

    def router(self) -> APIRouter:
        r = APIRouter()

        @r.post("/mcp")
        async def handle_mcp(request: Request) -> JSONResponse:
            try:
                body = await request.json()
            except Exception:
                return JSONResponse(
                    {"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": "Parse error"}},
                    status_code=400,
                )

            req_id = body.get("id")
            method = body.get("method")
            params = body.get("params") or {}

            if method == "notifications/initialized":
                return JSONResponse({"jsonrpc": "2.0", "id": req_id, "result": {}})

            if method == "initialize":
                return JSONResponse({
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {
                        "protocolVersion": "2024-11-05",
                        "serverInfo": {"name": self.server_name, "version": self.version},
                        "capabilities": {"tools": {"listChanged": False}},
                    },
                })

            if method == "tools/list":
                items = [
                    {
                        "name": t.name,
                        "description": t.description,
                        "inputSchema": t.input_schema,
                    }
                    for t in self.tools.values()
                ]
                return JSONResponse({"jsonrpc": "2.0", "id": req_id, "result": {"tools": items}})

            if method == "tools/call":
                tool_name = params.get("name")
                arguments = params.get("arguments") or {}
                tool = self.tools.get(tool_name)
                if tool is None:
                    return JSONResponse({
                        "jsonrpc": "2.0",
                        "id": req_id,
                        "error": {"code": -32601, "message": f"Unknown tool: {tool_name}"},
                    })
                try:
                    res = tool.handler(**arguments)
                    if inspect.isawaitable(res):
                        res = await res
                    text = json.dumps(res, ensure_ascii=False, default=str)
                    return JSONResponse({
                        "jsonrpc": "2.0",
                        "id": req_id,
                        "result": {
                            "content": [{"type": "text", "text": text}],
                            "structuredContent": res if isinstance(res, dict) else {"value": res},
                            "isError": False,
                        },
                    })
                except TypeError as exc:
                    return JSONResponse({
                        "jsonrpc": "2.0",
                        "id": req_id,
                        "error": {"code": -32602, "message": f"Invalid params: {exc}"},
                    })
                except Exception as exc:
                    tb = traceback.format_exc(limit=4)
                    return JSONResponse({
                        "jsonrpc": "2.0",
                        "id": req_id,
                        "result": {
                            "content": [{"type": "text", "text": json.dumps({"error": str(exc), "trace": tb}, ensure_ascii=False)}],
                            "isError": True,
                        },
                    })

            return JSONResponse({
                "jsonrpc": "2.0",
                "id": req_id,
                "error": {"code": -32601, "message": f"Method not found: {method}"},
            })

        return r

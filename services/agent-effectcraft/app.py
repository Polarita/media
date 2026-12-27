"""KinoLab Studio 2027 — agent-effectcraft (ArtCraft EffectCraft v0.27.0 headless VFX/motion MCP wrapper)."""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path
from typing import Any, Optional

from fastapi import FastAPI

from studio_core.mcp_server import MCPRegistry
from studio_core.schemas import validate_project_id
from studio_core.stdio_mcp import StdioMCPClient

ALLOWED_ROOTS = [Path("/studio/projects").resolve()]
CLI_BIN = "/usr/local/bin/effectcraft-cli"

for env_k in ("HOME", "XDG_CONFIG_HOME", "XDG_DATA_HOME", "XDG_CACHE_HOME"):
    Path(os.environ.get(env_k, f"/tmp/{env_k.lower()}")).mkdir(parents=True, exist_ok=True)

_engine = StdioMCPClient(
    [
        CLI_BIN, "mcp", "--headless",
        "--automation-read-root", "/studio/projects",
        "--automation-write-root", "/studio/projects",
    ],
    client_name="kinolab-effectcraft",
)
app = FastAPI(title="KinoLab Studio — agent-effectcraft (EffectCraft v0.27.0)")
mcp = MCPRegistry(server_name="kinolab-effectcraft", version="0.27.0")


def _safe_path(raw: str) -> Path:
    rp = Path(raw).resolve()
    for r in ALLOWED_ROOTS:
        if rp == r or r in rp.parents:
            return rp
    raise ValueError(f"Cesta neni povolena: {raw}")


def _extract_mcp_payload(res: dict[str, Any]) -> Any:
    for item in (res.get("content") or []):
        if isinstance(item, dict) and item.get("type") == "text":
            txt = item.get("text", "")
            try:
                return json.loads(txt)
            except Exception:
                return txt
    return res


@mcp.register(
    name="list_engine_tools",
    description="Vraci seznam nativnich MCP nastroju EffectCraft VFX enginu.",
    input_schema={"type": "object", "properties": {}},
)
def tool_list_engine_tools() -> dict[str, Any]:
    tools = _engine.list_tools(timeout_s=20.0)
    return {"count": len(tools), "tools": [t["name"] for t in tools]}


@mcp.register(
    name="call_effectcraft",
    description="Zavola nativni MCP nastroj EffectCraftu v piskovisti /studio/projects.",
    input_schema={
        "type": "object",
        "properties": {"tool_name": {"type": "string"}, "arguments": {"type": "object"}},
        "required": ["tool_name"],
    },
)
def tool_call_effectcraft(tool_name: str, arguments: Optional[dict[str, Any]] = None) -> dict[str, Any]:
    raw = _engine.call_tool(tool_name, dict(arguments or {}), timeout_s=180.0)
    return {"tool": tool_name, "result": _extract_mcp_payload(raw), "is_error": bool(raw.get("isError"))}


@mcp.register(
    name="create_title_comp",
    description="Vytvori nativni EffectCraft projekt (.ecproj) s ceskou titulkovou kompozici a ulozi ho.",
    input_schema={
        "type": "object",
        "properties": {
            "project_id": {"type": "string"},
            "title": {"type": "string"},
            "subtitle": {"type": "string", "default": ""},
            "year": {"type": "string", "default": ""},
            "style": {"type": "string", "default": "retro8mm"},
            "duration_s": {"type": "number", "default": 4.5},
            "out_ecproj_path": {"type": "string"},
        },
        "required": ["project_id", "title", "out_ecproj_path"],
    },
)
def tool_create_title_comp(
    project_id: str,
    title: str,
    out_ecproj_path: str,
    subtitle: str = "",
    year: str = "",
    style: str = "retro8mm",
    duration_s: float = 4.5,
) -> dict[str, Any]:
    validate_project_id(project_id)
    out_p = _safe_path(out_ecproj_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)

    bg = "#14100c" if style == "retro8mm" else ("#0b0d12" if style == "classic" else "#10141c")
    title_color = "#f6dfb3" if style == "retro8mm" else ("#f3d27a" if style == "classic" else "#ffffff")
    sub_color = "#c9a875" if style == "retro8mm" else "#cbd5e1"

    commands = [
        {"id": "file.newProject", "params": {}},
        {
            "id": "comp.new",
            "params": {
                "name": f"{project_id}-intro",
                "width": 1280,
                "height": 720,
                "frameRate": 25,
                "duration": max(2.0, float(duration_s)),
                "background": bg,
                "open": True,
            },
        },
        {
            "id": "layer.newText",
            "params": {
                "text": title,
                "name": "TitleMain",
                "position": [640, 320],
                "size": 68,
                "fill": title_color,
                "justify": "center",
            },
        },
    ]
    if subtitle:
        commands.append(
            {
                "id": "layer.newText",
                "params": {
                    "text": subtitle,
                    "name": "TitleSub",
                    "position": [640, 410],
                    "size": 28,
                    "fill": sub_color,
                    "justify": "center",
                },
            }
        )
    if year:
        commands.append(
            {
                "id": "layer.newText",
                "params": {
                    "text": year,
                    "name": "TitleYear",
                    "position": [640, 225],
                    "size": 32,
                    "fill": sub_color,
                    "justify": "center",
                },
            }
        )
    commands.append({"id": "file.saveAs", "params": {"path": str(out_p)}})

    res = subprocess.run(
        [CLI_BIN, "--empty", "run", "--commands", "-"],
        input=json.dumps(commands, ensure_ascii=False),
        text=True,
        capture_output=True,
        timeout=120,
    )
    if res.returncode != 0 or not out_p.is_file():
        raise RuntimeError(f"effectcraft-cli selhalo (rc={res.returncode}): {res.stderr.strip()[:600]} {res.stdout.strip()[:400]}")

    info_res = subprocess.run([CLI_BIN, "--project", str(out_p), "info", "--json"], text=True, capture_output=True, timeout=30)
    try:
        info = json.loads(info_res.stdout)
    except Exception:
        info = {"raw": info_res.stdout[:1000]}
    return {
        "project_id": project_id,
        "ecproj_path": str(out_p),
        "size_bytes": out_p.stat().st_size,
        "info": info,
    }


app.include_router(mcp.router())


@app.get("/health")
def health() -> dict[str, Any]:
    return {"status": "ok", "service": "kinolab-effectcraft", "engine": "effectcraft-cli v0.27.0", "tools": list(mcp.tools.keys())}

"""KinoLab Studio 2027 — agent-soundcraft (ArtCraft SoundCraft v0.21.0 headless DAW MCP wrapper)."""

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
CLI_BIN = "/usr/local/bin/soundcraft-cli"

for env_k in ("HOME", "XDG_CONFIG_HOME", "XDG_DATA_HOME", "XDG_CACHE_HOME"):
    Path(os.environ.get(env_k, f"/tmp/{env_k.lower()}")).mkdir(parents=True, exist_ok=True)

_engine = StdioMCPClient(
    [
        CLI_BIN, "mcp",
        "--automation-read-root", "/studio/projects",
        "--automation-write-root", "/studio/projects",
    ],
    client_name="kinolab-soundcraft",
)
app = FastAPI(title="KinoLab Studio — agent-soundcraft (SoundCraft v0.21.0)")
mcp = MCPRegistry(server_name="kinolab-soundcraft", version="0.21.0")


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
    description="Vraci seznam nativnich MCP nastroju SoundCraft DAW enginu.",
    input_schema={"type": "object", "properties": {}},
)
def tool_list_engine_tools() -> dict[str, Any]:
    tools = _engine.list_tools(timeout_s=20.0)
    return {"count": len(tools), "tools": [t["name"] for t in tools]}


@mcp.register(
    name="call_soundcraft",
    description="Zavola nativni MCP nastroj SoundCraftu v piskovisti /studio/projects.",
    input_schema={
        "type": "object",
        "properties": {"tool_name": {"type": "string"}, "arguments": {"type": "object"}},
        "required": ["tool_name"],
    },
)
def tool_call_soundcraft(tool_name: str, arguments: Optional[dict[str, Any]] = None) -> dict[str, Any]:
    raw = _engine.call_tool(tool_name, dict(arguments or {}), timeout_s=180.0)
    return {"tool": tool_name, "result": _extract_mcp_payload(raw), "is_error": bool(raw.get("isError"))}


@mcp.register(
    name="create_daw_session",
    description="Vytvori a ulozi nativni SoundCraft DAW session (.scraft) ze stop projektu (score, narration, foley).",
    input_schema={
        "type": "object",
        "properties": {
            "project_id": {"type": "string"},
            "out_scraft_path": {"type": "string"},
            "audio_paths": {"type": "array", "items": {"type": "string"}},
            "sample_rate": {"type": "integer", "default": 48000},
        },
        "required": ["project_id", "out_scraft_path", "audio_paths"],
    },
)
def tool_create_daw_session(
    project_id: str,
    out_scraft_path: str,
    audio_paths: list[str],
    sample_rate: int = 48000,
) -> dict[str, Any]:
    validate_project_id(project_id)
    out_p = _safe_path(out_scraft_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    valid_paths = [str(_safe_path(p)) for p in audio_paths if p and _safe_path(p).is_file()]
    if not valid_paths:
        raise ValueError("Zadny platny audio soubor pro vytvoreni SoundCraft session.")

    lines = [f"session.new {json.dumps({'name': project_id, 'sample_rate': sample_rate, 'bit_depth': 24, 'template': 'blank'})}"]
    for ap in valid_paths:
        lines.append(f"file.import_audio {json.dumps({'path': ap, 'new_tracks': True})}")
    lines.append(f"session.save_as {json.dumps({'path': str(out_p), 'replace': True})}")

    import tempfile
    with tempfile.NamedTemporaryFile("w", suffix=".scscript", dir="/tmp", delete=True, encoding="utf-8") as tf:
        tf.write("\n".join(lines) + "\n")
        tf.flush()
        res = subprocess.run(
            [CLI_BIN, "script", tf.name],
            text=True,
            capture_output=True,
            timeout=120,
        )
    if res.returncode != 0 or not out_p.is_file():
        raise RuntimeError(f"soundcraft-cli script selhalo (rc={res.returncode}): {res.stderr.strip()[:600]} {res.stdout.strip()[:400]}")

    info_res = subprocess.run([CLI_BIN, "info", str(out_p)], text=True, capture_output=True, timeout=30)
    try:
        info = json.loads(info_res.stdout)
    except Exception:
        info = {"raw": info_res.stdout[:1000]}
    return {
        "project_id": project_id,
        "scraft_path": str(out_p),
        "size_bytes": out_p.stat().st_size,
        "imported_tracks": valid_paths,
        "session_info": info,
    }


app.include_router(mcp.router())


@app.get("/health")
def health() -> dict[str, Any]:
    return {"status": "ok", "service": "kinolab-soundcraft", "engine": "soundcraft-cli v0.21.0", "tools": list(mcp.tools.keys())}

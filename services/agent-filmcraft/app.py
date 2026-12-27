"""KinoLab Studio 2027 — agent-filmcraft (ArtCraft FilmCraft v0.21.1 headless NLE MCP wrapper)."""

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

ALLOWED_ROOTS = [
    Path("/studio/projects").resolve(),
    Path("/media/Videa-nestrihana").resolve(),
]
WRITE_ROOTS = [Path("/studio/projects").resolve()]
CLI_BIN = "/usr/local/bin/filmcraft-cli"

for env_k in ("HOME", "XDG_CONFIG_HOME", "XDG_DATA_HOME", "XDG_CACHE_HOME"):
    d = Path(os.environ.get(env_k, f"/tmp/{env_k.lower()}"))
    d.mkdir(parents=True, exist_ok=True)
DATA_DIR = Path("/tmp/filmcraft-data")
DATA_DIR.mkdir(parents=True, exist_ok=True)

_engine = StdioMCPClient([CLI_BIN, "mcp", "--data-dir", str(DATA_DIR)], client_name="kinolab-filmcraft")
app = FastAPI(title="KinoLab Studio — agent-filmcraft (FilmCraft v0.21.1)")
mcp = MCPRegistry(server_name="kinolab-filmcraft", version="0.21.1")


def _safe_path(raw: str, write: bool = False) -> Path:
    rp = Path(raw).resolve()
    roots = WRITE_ROOTS if write else ALLOWED_ROOTS
    for r in roots:
        if rp == r or r in rp.parents:
            return rp
    raise ValueError(f"Cesta neni povolena ({'write' if write else 'read'}): {raw}")


def _validate_paths_in_obj(obj: Any) -> None:
    if isinstance(obj, str) and obj.startswith("/"):
        _safe_path(obj, write=False)
    elif isinstance(obj, dict):
        for k, v in obj.items():
            if k in ("path", "out", "output", "savePath") and isinstance(v, str) and v.startswith("/"):
                _safe_path(v, write=False)
            else:
                _validate_paths_in_obj(v)
    elif isinstance(obj, list):
        for item in obj:
            _validate_paths_in_obj(item)


def _extract_mcp_payload(res: dict[str, Any]) -> Any:
    content = res.get("content") or []
    for item in content:
        if isinstance(item, dict) and item.get("type") == "text":
            txt = item.get("text", "")
            try:
                return json.loads(txt)
            except Exception:
                return txt
    return res


@mcp.register(
    name="list_engine_tools",
    description="Vraci seznam nativnich MCP nastroju FilmCraft enginu.",
    input_schema={"type": "object", "properties": {}},
)
def tool_list_engine_tools() -> dict[str, Any]:
    tools = _engine.list_tools(timeout_s=20.0)
    return {"count": len(tools), "tools": [t["name"] for t in tools]}


@mcp.register(
    name="call_filmcraft",
    description="Zavola nativni MCP nastroj FilmCraftu (cesty validovany uvnitr /studio/projects a /media/Videa-nestrihana).",
    input_schema={
        "type": "object",
        "properties": {
            "tool_name": {"type": "string"},
            "arguments": {"type": "object"},
        },
        "required": ["tool_name"],
    },
)
def tool_call_filmcraft(tool_name: str, arguments: Optional[dict[str, Any]] = None) -> dict[str, Any]:
    args = dict(arguments or {})
    _validate_paths_in_obj(args)
    raw = _engine.call_tool(tool_name, args, timeout_s=180.0)
    return {"tool": tool_name, "result": _extract_mcp_payload(raw), "is_error": bool(raw.get("isError"))}


@mcp.register(
    name="import_otio_to_fcproj",
    description="Importuje OpenTimelineIO (.otio) timeline do headless FilmCraft enginu a ulozi nativni projekt .fcproj.",
    input_schema={
        "type": "object",
        "properties": {
            "project_id": {"type": "string"},
            "otio_path": {"type": "string"},
            "out_fcproj_path": {"type": "string"},
        },
        "required": ["project_id", "otio_path", "out_fcproj_path"],
    },
)
def tool_import_otio_to_fcproj(project_id: str, otio_path: str, out_fcproj_path: str) -> dict[str, Any]:
    validate_project_id(project_id)
    otio_p = _safe_path(otio_path, write=False)
    out_p = _safe_path(out_fcproj_path, write=True)
    if not otio_p.is_file():
        raise FileNotFoundError(f"OTIO soubor nenalezen: {otio_p}")
    out_p.parent.mkdir(parents=True, exist_ok=True)

    # Fresh isolated project run via filmcraft-cli run (deterministic, zero cross-project bleed)
    script_lines = [
        json.dumps({"id": "file.newProject", "params": {}}),
        json.dumps({"id": "file.import", "params": {"paths": [str(otio_p)]}}),
        json.dumps({"id": "file.saveAs", "params": {"path": str(out_p)}}),
        json.dumps({"id": "project.inspect", "params": {}}),
    ]
    res = subprocess.run(
        [CLI_BIN, "--data-dir", str(DATA_DIR), "run", "-"],
        input="\n".join(script_lines) + "\n",
        text=True,
        capture_output=True,
        timeout=120,
    )
    if res.returncode != 0 or not out_p.is_file():
        raise RuntimeError(f"filmcraft-cli import/save selhalo (rc={res.returncode}): {res.stderr.strip()[:600]}")

    parsed: list[Any] = []
    for line in res.stdout.splitlines():
        line = line.strip()
        if line.startswith("{"):
            try:
                parsed.append(json.loads(line))
            except Exception:
                pass
    import_info = parsed[1] if len(parsed) > 1 else {}
    inspect_info = parsed[-1] if parsed else {}
    return {
        "project_id": project_id,
        "otio_path": str(otio_p),
        "fcproj_path": str(out_p),
        "size_bytes": out_p.stat().st_size,
        "import_summary": import_info,
        "inspect": inspect_info,
    }


@mcp.register(
    name="inspect_project",
    description="Nacte nativni .fcproj projekt a vrati jeho inspekci z FilmCraft enginu.",
    input_schema={"type": "object", "properties": {"fcproj_path": {"type": "string"}}, "required": ["fcproj_path"]},
)
def tool_inspect_project(fcproj_path: str) -> dict[str, Any]:
    fp = _safe_path(fcproj_path, write=False)
    if not fp.is_file():
        raise FileNotFoundError(f"Projekt nenalezen: {fp}")
    res = subprocess.run(
        [CLI_BIN, "--data-dir", str(DATA_DIR), "--project", str(fp), "inspect"],
        text=True,
        capture_output=True,
        timeout=60,
    )
    if res.returncode != 0:
        raise RuntimeError(f"filmcraft-cli inspect selhalo: {res.stderr.strip()[:500]}")
    try:
        data = json.loads(res.stdout)
    except Exception:
        data = {"raw": res.stdout[:2000]}
    return {"fcproj_path": str(fp), "inspect": data}


app.include_router(mcp.router())


@app.get("/health")
def health() -> dict[str, Any]:
    return {"status": "ok", "service": "kinolab-filmcraft", "engine": "filmcraft-cli v0.21.1", "tools": list(mcp.tools.keys())}

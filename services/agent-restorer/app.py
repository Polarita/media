"""KinoLab Studio 2027 — agent-restorer (AI video remaster + checkpoints + GPU broker MCP service)."""

from __future__ import annotations

import threading
from dataclasses import fields
from pathlib import Path
from typing import Any

from fastapi import FastAPI

from gpu_broker import GPUBroker
from orchestrator import CheckpointOrchestrator
from pipeline import MODELS, RenderParams
from studio_core.mcp_server import MCPRegistry

ALLOWED_ROOTS = [
    Path("/media/Videa-nestrihana").resolve(),
    Path("/media/Filmy").resolve(),
    Path("/media/Videa").resolve(),
    Path("/studio/projects").resolve(),
]

JOBS: dict[str, dict[str, Any]] = {}
CANCEL_EVENTS: dict[str, threading.Event] = {}
JOB_LOCK = threading.Lock()
BROKER = GPUBroker()


def _to_params(d: dict[str, Any]) -> RenderParams:
    valid = {f.name for f in fields(RenderParams)}
    return RenderParams(**{k: v for k, v in (d or {}).items() if k in valid})


def _safe_path(raw: str) -> Path:
    rp = Path(raw).resolve()
    for root in ALLOWED_ROOTS:
        if rp == root or root in rp.parents:
            return rp
    raise ValueError(f"Cesta neni v povolenych knihovnach: {raw}")


ORCH = CheckpointOrchestrator(
    jobs=JOBS,
    cancel_events=CANCEL_EVENTS,
    job_lock=JOB_LOCK,
    render_sem=BROKER.gpu_mutex,
    get_worker_health=BROKER.health,
    worker_req=BROKER.request,
    to_params=_to_params,
    refresh_jellyfin=lambda: None,
    upload_chunk_job=BROKER.upload_chunk_job,
    download_job_output=BROKER.download_job_output,
    delete_job_files=BROKER.delete_job_files,
    flush_worker_vram=BROKER.flush_worker_vram,
)

app = FastAPI(title="KinoLab Studio — agent-restorer")
mcp = MCPRegistry(server_name="kinolab-restorer", version="0.1.0")


@app.on_event("startup")
def _startup() -> None:
    BROKER.trigger_refresh_bg()
    ORCH.restore_on_startup()


@mcp.register(
    name="worker_status",
    description="Vraci stav wendyho-pc GTX 1060 6GB GPU workeru a lokalnich modelu.",
    input_schema={"type": "object", "properties": {"force": {"type": "boolean", "default": False}}},
)
def tool_worker_status(force: bool = False) -> dict[str, Any]:
    return {
        "remote_worker": BROKER.health(force=force),
        "local_models": MODELS.available_models(),
    }


@mcp.register(
    name="start_restore",
    description="Spusti checkpointovanou AI restauraci videa s Auto-Failoverem (wendyho-pc <-> fulnek).",
    input_schema={
        "type": "object",
        "properties": {
            "project_id": {"type": "string"},
            "input_path": {"type": "string"},
            "output_path": {"type": "string"},
            "params": {"type": "object"},
            "backend": {"type": "string", "default": "auto"},
            "chunk_frames": {"type": "integer", "default": 100},
            "sample_duration": {"type": "number"},
        },
        "required": ["project_id", "input_path", "output_path"],
    },
)
def tool_start_restore(
    project_id: str,
    input_path: str,
    output_path: str,
    params: dict[str, Any] | None = None,
    backend: str = "auto",
    chunk_frames: int = 100,
    sample_duration: float | None = None,
) -> dict[str, Any]:
    src = _safe_path(input_path)
    dst = _safe_path(output_path)
    if not src.is_file():
        raise FileNotFoundError(f"Vstup nenalezen: {src}")
    if dst == src:
        raise ValueError("Vystup nesmi prepsat original")
    job = ORCH.create_job(
        input_path=str(src),
        output_path=str(dst),
        params_dict=params or {},
        requested_backend=backend,
        chunk_frames=chunk_frames,
        sample_duration=sample_duration,
    )
    return {"job": job}


@mcp.register(
    name="job_status",
    description="Vraci stav restauracni ulohy (nebo seznam vsech uloh, pokud job_id chybi).",
    input_schema={"type": "object", "properties": {"job_id": {"type": "string"}}},
)
def tool_job_status(job_id: str | None = None) -> dict[str, Any]:
    with JOB_LOCK:
        if job_id:
            j = JOBS.get(job_id)
            if not j:
                raise FileNotFoundError(f"Uloha nenalezena: {job_id}")
            return {"job": dict(j)}
        return {"jobs": [dict(v) for v in sorted(JOBS.values(), key=lambda x: x.get("created_at", 0), reverse=True)]}


@mcp.register(
    name="resume_job",
    description="Obnovi prerusenou checkpointovanou ulohu (c_*).",
    input_schema={"type": "object", "properties": {"job_id": {"type": "string"}}, "required": ["job_id"]},
)
def tool_resume_job(job_id: str) -> dict[str, Any]:
    return {"job": ORCH.resume_job(job_id)}


@mcp.register(
    name="cancel_job",
    description="Zrusi bezici ulohu (hotove checkpoint bloky zustanou ulozene).",
    input_schema={"type": "object", "properties": {"job_id": {"type": "string"}}, "required": ["job_id"]},
)
def tool_cancel_job(job_id: str) -> dict[str, Any]:
    return {"ok": bool(ORCH.cancel_job(job_id))}


@mcp.register(
    name="flush_vram",
    description="Uvolni VRAM na vzdalenem GPU workeru wendyho-pc (bez preruseni bezici ulohy).",
    input_schema={"type": "object", "properties": {}},
)
def tool_flush_vram() -> dict[str, Any]:
    return BROKER.flush_worker_vram()


app.include_router(mcp.router())


@app.get("/health")
def health() -> dict[str, Any]:
    return {
        "status": "ok",
        "service": "kinolab-restorer",
        "tools": list(mcp.tools.keys()),
        "models": MODELS.available_models(),
        "remote_worker": BROKER.health(non_blocking=True),
        "active_jobs": sum(1 for j in JOBS.values() if j.get("status") in ("queued", "running")),
    }

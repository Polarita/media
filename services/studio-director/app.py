"""KinoLab Studio 2027 — studio-director (Orchestrator API + Web Studio UI)."""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any, Optional

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from director_agent import generate_director_script
from studio_core.mcp_client import MCPClient, MCPClientError
from studio_core.otio_builder import build_otio_timeline
from studio_core.schemas import (
    DirectorScript,
    ProjectManifest,
    VideoAnalysis,
    validate_project_id,
)

PROJECTS_DIR = Path("/studio/projects")
ALLOWED_MEDIA_ROOTS = [
    Path("/media/Videa-nestrihana").resolve(),
    Path("/media/Filmy").resolve(),
    Path("/media/Videa").resolve(),
]
VIDEO_EXTS = {".mp4", ".mkv", ".avi", ".mov", ".m4v", ".ts", ".wmv", ".mpg", ".mpeg"}

MCP_AGENTS = {
    "editor": MCPClient(os.environ.get("EDITOR_URL", "http://kinolab-editor:8000"), timeout=180.0),
    "titles": MCPClient(os.environ.get("TITLES_URL", "http://kinolab-titles:8000"), timeout=240.0),
    "restorer": MCPClient(os.environ.get("RESTORER_URL", "http://kinolab-restorer:8000"), timeout=60.0),
    "master": MCPClient(os.environ.get("MASTER_URL", "http://kinolab-master:8000"), timeout=300.0),
}

app = FastAPI(title="KinoLab Studio 2027 — AI Film Director")
app.mount("/static", StaticFiles(directory="/app/static"), name="static")
PROJECTS_DIR.mkdir(parents=True, exist_ok=True)
app.mount("/projects-files", StaticFiles(directory=str(PROJECTS_DIR)), name="projects_files")


def _manifest_path(pid: str) -> Path:
    return PROJECTS_DIR / validate_project_id(pid) / "project.json"


def _load_project(pid: str) -> ProjectManifest:
    mp = _manifest_path(pid)
    if not mp.is_file():
        raise HTTPException(status_code=404, detail=f"Projekt nenalezen: {pid}")
    return ProjectManifest.model_validate_json(mp.read_text(encoding="utf-8"))


def _save_project(proj: ProjectManifest) -> ProjectManifest:
    proj.updated_at = time.time()
    mp = _manifest_path(proj.project_id)
    mp.parent.mkdir(parents=True, exist_ok=True)
    mp.write_text(proj.model_dump_json(indent=2), encoding="utf-8")
    return proj


def _safe_media_path(raw: str) -> Path:
    rp = Path(raw).resolve()
    for root in ALLOWED_MEDIA_ROOTS:
        if rp == root or root in rp.parents:
            return rp
    raise HTTPException(status_code=403, detail="Cesta neni v povolenych knihovnach.")


@app.get("/")
def index() -> FileResponse:
    return FileResponse("/app/static/index.html")


@app.get("/api/health")
def api_health() -> dict[str, Any]:
    return {"status": "ok", "service": "kinolab-director", "version": "2027.1"}


@app.get("/api/agents")
def api_agents() -> dict[str, Any]:
    out: dict[str, Any] = {
        "director": {"online": True, "role": "AI Režisér & Orchestrátor", "tools": ["create_project", "generate_script", "build_otio"]},
    }
    for key, client in MCP_AGENTS.items():
        try:
            h = client.health(timeout=3.0)
            tools = [t["name"] for t in client.list_tools(timeout=4.0)]
            out[key] = {"online": True, "tools": tools, "health": h}
        except Exception as exc:
            out[key] = {"online": False, "tools": [], "error": str(exc)[:160]}
    return {"agents": out}


@app.get("/api/files")
def api_files(dir: Optional[str] = Query(default=None)) -> dict[str, Any]:
    if not dir:
        return {
            "dir": "/",
            "parent": None,
            "entries": [{"name": r.name, "path": str(r), "type": "dir"} for r in ALLOWED_MEDIA_ROOTS if r.exists()],
        }
    target = _safe_media_path(dir)
    if not target.is_dir():
        raise HTTPException(status_code=404, detail="Slozka nenalezena")
    parent = None
    if target not in ALLOWED_MEDIA_ROOTS:
        parent = str(target.parent)
    entries = []
    for item in sorted(target.iterdir(), key=lambda x: (not x.is_dir(), x.name.lower())):
        if item.name.startswith(".") or item.name.startswith("_kinolab_ckpt_"):
            continue
        if item.is_dir():
            entries.append({"name": item.name, "path": str(item), "type": "dir"})
        elif item.suffix.lower() in VIDEO_EXTS:
            entries.append({"name": item.name, "path": str(item), "type": "file", "size": item.stat().st_size})
    return {"dir": str(target), "parent": parent, "entries": entries}


@app.get("/api/projects")
def api_list_projects() -> dict[str, Any]:
    items = []
    for mp in sorted(PROJECTS_DIR.glob("*/project.json"), key=lambda p: p.stat().st_mtime, reverse=True):
        try:
            items.append(ProjectManifest.model_validate_json(mp.read_text(encoding="utf-8")).model_dump())
        except Exception:
            continue
    return {"projects": items}


class CreateProjectReq(BaseModel):
    project_id: str
    name: str
    input_path: str
    style: str = "retro8mm"


@app.post("/api/projects")
def api_create_project(req: CreateProjectReq) -> dict[str, Any]:
    pid = validate_project_id(req.project_id)
    src = _safe_media_path(req.input_path)
    if not src.is_file():
        raise HTTPException(status_code=404, detail=f"Video nenalezeno: {src}")
    proj = ProjectManifest(project_id=pid, name=req.name.strip() or pid, input_path=str(src))
    _save_project(proj)
    return {"project": proj.model_dump()}


@app.get("/api/projects/{pid}")
def api_get_project(pid: str) -> dict[str, Any]:
    return {"project": _load_project(pid).model_dump()}


class AnalyzeReq(BaseModel):
    max_scenes: int = 24
    threshold: float = 28.0
    style: str = "retro8mm"
    auto_script: bool = True


@app.post("/api/projects/{pid}/analyze")
def api_analyze_project(pid: str, req: AnalyzeReq = AnalyzeReq()) -> dict[str, Any]:
    proj = _load_project(pid)
    try:
        res = MCP_AGENTS["editor"].call_tool(
            "analyze_video",
            {
                "project_id": pid,
                "input_path": proj.input_path,
                "max_scenes": req.max_scenes,
                "threshold": req.threshold,
            },
            timeout=240.0,
        )
    except MCPClientError as exc:
        raise HTTPException(status_code=502, detail=str(exc))
    analysis = VideoAnalysis.model_validate(res)
    proj.analysis = analysis
    if req.auto_script or proj.script is None:
        proj.script = generate_director_script(analysis, style=req.style)
    _save_project(proj)
    return {"project": proj.model_dump()}


@app.put("/api/projects/{pid}/script")
def api_update_script(pid: str, script: DirectorScript) -> dict[str, Any]:
    proj = _load_project(pid)
    proj.script = script
    _save_project(proj)
    return {"project": proj.model_dump()}


class RenderTitlesReq(BaseModel):
    resolution: str = "720p"  # 720p | 1080p


@app.post("/api/projects/{pid}/render-titles")
def api_render_titles(pid: str, req: RenderTitlesReq = RenderTitlesReq()) -> dict[str, Any]:
    proj = _load_project(pid)
    if not proj.script:
        raise HTTPException(status_code=400, detail="Nejprve vytvor rezijni scenar (spust analyzu).")
    w, h = (1920, 1080) if req.resolution == "1080p" else (1280, 720)
    fps = float(proj.analysis.fps) if proj.analysis and proj.analysis.fps > 1 else 25.0
    tdir = PROJECTS_DIR / pid / "titles"
    tdir.mkdir(parents=True, exist_ok=True)
    rendered: list[str] = []

    try:
        if proj.script.intro.enabled:
            ip = proj.script.intro.model_dump()
            out_png = str(tdir / "intro.png")
            out_mp4 = str(tdir / "intro.mp4")
            MCP_AGENTS["titles"].call_tool(
                "render_still",
                {"template": "IntroTitle", "props": ip, "width": w, "height": h, "frame": 40, "out_path": out_png},
                timeout=120.0,
            )
            MCP_AGENTS["titles"].call_tool(
                "render_clip",
                {"template": "IntroTitle", "props": ip, "width": w, "height": h, "fps": fps, "duration_s": proj.script.intro.duration_s, "out_path": out_mp4},
                timeout=240.0,
            )
            proj.assets.intro_png = out_png
            proj.assets.intro_mp4 = out_mp4
            rendered.append("intro")

        for ch in proj.script.chapters:
            if not ch.insert_card:
                continue
            cp = {
                "style": proj.script.style,
                "chapterNumber": ch.index,
                "title": ch.title,
                "subtitle": ch.subtitle,
            }
            out_png = str(tdir / f"chapter_{ch.index:02d}.png")
            out_mp4 = str(tdir / f"chapter_{ch.index:02d}.mp4")
            MCP_AGENTS["titles"].call_tool(
                "render_still",
                {"template": "ChapterCard", "props": cp, "width": w, "height": h, "frame": 30, "out_path": out_png},
                timeout=120.0,
            )
            MCP_AGENTS["titles"].call_tool(
                "render_clip",
                {"template": "ChapterCard", "props": cp, "width": w, "height": h, "fps": fps, "duration_s": ch.card_duration_s, "out_path": out_mp4},
                timeout=240.0,
            )
            proj.assets.chapter_cards_png[str(ch.index)] = out_png
            proj.assets.chapter_cards_mp4[str(ch.index)] = out_mp4
            rendered.append(f"chapter_{ch.index:02d}")

        if proj.script.end_credits.enabled:
            ep = proj.script.end_credits.model_dump()
            out_png = str(tdir / "end_credits.png")
            out_mp4 = str(tdir / "end_credits.mp4")
            MCP_AGENTS["titles"].call_tool(
                "render_still",
                {"template": "EndCredits", "props": ep, "width": w, "height": h, "frame": int(fps * 2.2), "out_path": out_png},
                timeout=120.0,
            )
            MCP_AGENTS["titles"].call_tool(
                "render_clip",
                {"template": "EndCredits", "props": ep, "width": w, "height": h, "fps": fps, "duration_s": proj.script.end_credits.duration_s, "out_path": out_mp4},
                timeout=300.0,
            )
            proj.assets.end_credits_png = out_png
            proj.assets.end_credits_mp4 = out_mp4
            rendered.append("end_credits")
    except MCPClientError as exc:
        raise HTTPException(status_code=502, detail=str(exc))

    _save_project(proj)
    return {"rendered": rendered, "project": proj.model_dump()}


class BuildProxyReq(BaseModel):
    max_video_s: float = 30.0
    use_restored: bool = False


@app.post("/api/projects/{pid}/build-proxy")
def api_build_proxy(pid: str, req: BuildProxyReq = BuildProxyReq()) -> dict[str, Any]:
    proj = _load_project(pid)
    if not proj.script or not proj.analysis:
        raise HTTPException(status_code=400, detail="Chybi analyza nebo scenar.")
    video_src = proj.assets.restored_mp4 if (req.use_restored and proj.assets.restored_mp4 and Path(proj.assets.restored_mp4).is_file()) else proj.input_path
    ver = proj.assets.otio_version + 1
    otio_path = PROJECTS_DIR / pid / "timeline" / f"v{ver}.otio"
    tl_info = build_otio_timeline(
        project_id=pid,
        script=proj.script,
        video_path=video_src,
        video_duration_s=proj.analysis.duration_s,
        fps=proj.analysis.fps or 25.0,
        assets=proj.assets,
        output_otio_path=otio_path,
    )
    proj.assets.otio_version = ver
    proj.assets.latest_otio = str(otio_path)

    proxy_path = PROJECTS_DIR / pid / "renders" / f"{pid}-proxy480.mp4"
    try:
        res = MCP_AGENTS["master"].call_tool(
            "compile_proxy",
            {
                "project_id": pid,
                "otio_path": str(otio_path),
                "output_path": str(proxy_path),
                "max_video_s": req.max_video_s,
            },
            timeout=300.0,
        )
    except MCPClientError as exc:
        raise HTTPException(status_code=502, detail=str(exc))

    proj.assets.proxy_mp4 = str(proxy_path)
    proj.last_qc = res.get("qc")
    _save_project(proj)
    return {"timeline": tl_info, "master_result": res, "project": proj.model_dump()}


@app.post("/api/projects/{pid}/build-master")
def api_build_master(pid: str) -> dict[str, Any]:
    proj = _load_project(pid)
    if not proj.script or not proj.analysis:
        raise HTTPException(status_code=400, detail="Chybi analyza nebo scenar.")
    video_src = proj.assets.restored_mp4 if (proj.assets.restored_mp4 and Path(proj.assets.restored_mp4).is_file()) else proj.input_path
    ver = proj.assets.otio_version + 1
    otio_path = PROJECTS_DIR / pid / "timeline" / f"v{ver}.otio"
    build_otio_timeline(
        project_id=pid,
        script=proj.script,
        video_path=video_src,
        video_duration_s=proj.analysis.duration_s,
        fps=proj.analysis.fps or 25.0,
        assets=proj.assets,
        output_otio_path=otio_path,
    )
    proj.assets.otio_version = ver
    proj.assets.latest_otio = str(otio_path)
    master_path = Path(proj.input_path).with_name(f"{Path(proj.input_path).stem}-studio-master.mp4")
    try:
        res = MCP_AGENTS["master"].call_tool(
            "compile_master",
            {"project_id": pid, "otio_path": str(otio_path), "output_path": str(master_path)},
            timeout=1800.0,
        )
    except MCPClientError as exc:
        raise HTTPException(status_code=502, detail=str(exc))
    proj.assets.master_mp4 = str(master_path)
    proj.last_qc = res.get("qc")
    _save_project(proj)
    return {"master_result": res, "project": proj.model_dump()}


class StartRestoreReq(BaseModel):
    backend: str = "auto"
    chunk_frames: int = 100


@app.post("/api/projects/{pid}/start-restore")
def api_start_restore(pid: str, req: StartRestoreReq = StartRestoreReq()) -> dict[str, Any]:
    proj = _load_project(pid)
    if not proj.script:
        raise HTTPException(status_code=400, detail="Chybi rezijni scenar.")
    out_path = Path(proj.input_path).with_name(f"{Path(proj.input_path).stem}-studio-restored.mp4")
    try:
        res = MCP_AGENTS["restorer"].call_tool(
            "start_restore",
            {
                "project_id": pid,
                "input_path": proj.input_path,
                "output_path": str(out_path),
                "params": proj.script.restore_params.model_dump(),
                "backend": req.backend,
                "chunk_frames": req.chunk_frames,
            },
            timeout=60.0,
        )
    except MCPClientError as exc:
        raise HTTPException(status_code=502, detail=str(exc))
    job = res.get("job") or {}
    proj.active_restore_job_id = job.get("id")
    proj.assets.restored_mp4 = str(out_path)
    _save_project(proj)
    return {"job": job, "project": proj.model_dump()}


@app.get("/api/projects/{pid}/otio")
def api_download_otio(pid: str) -> FileResponse:
    proj = _load_project(pid)
    if not proj.assets.latest_otio or not Path(proj.assets.latest_otio).is_file():
        raise HTTPException(status_code=404, detail="OTIO timeline jeste nebyla vygenerovana.")
    return FileResponse(proj.assets.latest_otio, filename=f"{pid}.otio", media_type="application/json")

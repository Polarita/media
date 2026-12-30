"""KinoLab Studio 2027 — studio-director (Orchestrator API + Web Studio UI)."""

from __future__ import annotations

import json
import os
import re
import time
from pathlib import Path
from typing import Any, Optional

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from director_agent import generate_director_script
from queue_manager import StudioQueueManager
from studio_core.mcp_client import MCPClient, MCPClientError
from studio_core.otio_builder import build_otio_timeline
from studio_core.schemas import (
    DirectorScript,
    MusicCueSheet,
    ProjectManifest,
    VideoAnalysis,
    validate_project_id,
)

PROJECTS_DIR = Path("/studio/projects")
MUSIC_COMPOSE_TIMEOUT_S = float(os.environ.get("KINOLAB_MUSIC_TIMEOUT_S", "3600.0"))
ALLOWED_MEDIA_ROOTS = [
    Path("/media/Videa-nestrihana").resolve(),
    Path("/media/Filmy").resolve(),
    Path("/media/Videa").resolve(),
]
VIDEO_EXTS = {".mp4", ".mkv", ".avi", ".mov", ".m4v", ".ts", ".mts", ".m2ts", ".vob", ".wmv", ".mpg", ".mpeg", ".webm"}
DVD_VOB_RE = re.compile(r"^VTS_\d+_[1-9]\d*\.VOB$", re.IGNORECASE)

MCP_AGENTS = {
    "editor": MCPClient(os.environ.get("EDITOR_URL", "http://kinolab-editor:8000"), timeout=180.0),
    "titles": MCPClient(os.environ.get("TITLES_URL", "http://kinolab-titles:8000"), timeout=240.0),
    "restorer": MCPClient(os.environ.get("RESTORER_URL", "http://kinolab-restorer:8000"), timeout=60.0),
    "composer": MCPClient(os.environ.get("COMPOSER_URL", "http://kinolab-composer:8000"), timeout=240.0),
    "sound": MCPClient(os.environ.get("SOUND_URL", "http://kinolab-sound:8000"), timeout=240.0),
    "translator": MCPClient(os.environ.get("TRANSLATOR_URL", "http://kinolab-translator:8000"), timeout=300.0),
    "master": MCPClient(os.environ.get("MASTER_URL", "http://kinolab-master:8000"), timeout=300.0),
    "filmcraft": MCPClient(os.environ.get("FILMCRAFT_URL", "http://kinolab-filmcraft:8000"), timeout=180.0),
    "soundcraft": MCPClient(os.environ.get("SOUNDCRAFT_URL", "http://kinolab-soundcraft:8000"), timeout=180.0),
    "effectcraft": MCPClient(os.environ.get("EFFECTCRAFT_URL", "http://kinolab-effectcraft:8000"), timeout=180.0),
    "photocraft": MCPClient(os.environ.get("PHOTOCRAFT_URL", "http://kinolab-photocraft:8000"), timeout=180.0),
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


def _movie_folder_name(proj: ProjectManifest) -> str:
    """Derive clean movie folder/file name (e.g. '2026-07-dovolena-Recko-potapeni') preserving spaces & Czech diacritics."""
    cand = ""
    if proj.source_dir:
        try:
            sd = Path(proj.source_dir).resolve()
            if sd not in ALLOWED_MEDIA_ROOTS and sd.name:
                cand = sd.name
        except Exception:
            pass
    if not cand:
        inp = Path(proj.input_path)
        if inp.stem and inp.stem not in ("assembled_source", ""):
            cand = inp.stem
        elif proj.name:
            cand = proj.name
        else:
            cand = proj.project_id
    cand = cand.replace("/", "-").replace("\\", "-").replace("\x00", "").replace("..", "").strip(" .")
    return cand or proj.project_id


def _safe_media_path(raw: str) -> Path:
    rp = Path(raw).resolve()
    for root in ALLOWED_MEDIA_ROOTS:
        if rp == root or root in rp.parents:
            return rp
    raise HTTPException(status_code=403, detail="Cesta neni v povolenych knihovnach.")


@app.get("/")
def index() -> FileResponse:
    return FileResponse(
        "/app/static/index.html",
        headers={
            "Cache-Control": "no-store, no-cache, must-revalidate",
            "Pragma": "no-cache",
            "Expires": "0",
        },
    )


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


def _natural_key(name: str) -> list[Any]:
    return [int(tok) if tok.isdigit() else tok.lower() for tok in re.split(r"(\d+)", name)]


def _slug_from_name(raw: str) -> str:
    stem = Path(raw).stem.lower() if ("." in Path(raw).name and Path(raw).suffix.lower() in VIDEO_EXTS) else Path(raw).name.lower()
    slug = re.sub(r"[^a-z0-9]+", "-", stem).strip("-")
    slug = slug[:52] if slug else "film"
    if len(slug) < 2:
        slug = f"film-{slug}"
    return f"{slug}-studio"


def _discover_folder_clips_recursive(folder: Path) -> tuple[list[Path], bool, dict[str, int]]:
    """Recursively collect playable clips (skipping hidden files and DVD menu VOBs)."""
    vob_clips: list[Path] = []
    regular_clips: list[Path] = []
    subdir_counts: dict[str, int] = {}

    for root_s, dirs, files in os.walk(str(folder)):
        dirs[:] = sorted([d for d in dirs if not d.startswith(".") and not d.startswith("_kinolab_")], key=_natural_key)
        root_p = Path(root_s)
        in_video_ts = root_p.name.upper() == "VIDEO_TS"
        for fn in sorted(files, key=_natural_key):
            if fn.startswith(".") or fn.startswith("_kinolab_"):
                continue
            fp = root_p / fn
            suf = fp.suffix.lower()
            if suf not in VIDEO_EXTS:
                continue
            if suf == ".vob":
                if not DVD_VOB_RE.match(fn):
                    continue
                if in_video_ts:
                    vob_clips.append(fp)
                    continue
            regular_clips.append(fp)

    # Pure DVD folder if it contains VIDEO_TS VOBs and no regular clips outside VIDEO_TS
    if vob_clips and not regular_clips:
        vob_clips.sort(key=lambda p: (str(p.parent.relative_to(folder)) if p.parent != folder else "", _natural_key(p.name)))
        for p in vob_clips:
            rel_d = str(p.parent.relative_to(folder)).replace("\\", "/") if p.parent != folder else "."
            subdir_counts[rel_d] = subdir_counts.get(rel_d, 0) + 1
        return vob_clips, True, subdir_counts

    all_clips = regular_clips + vob_clips
    all_clips.sort(key=lambda p: (str(p.parent.relative_to(folder)).replace("\\", "/") if p.parent != folder else "", _natural_key(p.name)))
    for p in all_clips:
        rel_d = str(p.parent.relative_to(folder)).replace("\\", "/") if p.parent != folder else "."
        subdir_counts[rel_d] = subdir_counts.get(rel_d, 0) + 1
    return all_clips, False, subdir_counts


@app.get("/api/files")
def api_files(dir: Optional[str] = Query(default=None)) -> dict[str, Any]:
    if not dir:
        return {
            "dir": "/",
            "parent": None,
            "can_select_folder": False,
            "entries": [{"name": r.name, "path": str(r), "type": "dir", "is_root": True} for r in ALLOWED_MEDIA_ROOTS if r.exists()],
        }
    target = _safe_media_path(dir)
    if not target.is_dir():
        raise HTTPException(status_code=404, detail="Slozka nenalezena")
    parent = None
    if target not in ALLOWED_MEDIA_ROOTS:
        parent = str(target.parent)
    entries = []
    direct_videos = 0
    for item in sorted(target.iterdir(), key=lambda x: (not x.is_dir(), _natural_key(x.name))):
        if item.name.startswith(".") or item.name.startswith("_kinolab_"):
            continue
        if item.is_dir():
            has_vts = (item / "VIDEO_TS").is_dir()
            entries.append({"name": item.name, "path": str(item), "type": "dir", "has_video_ts": has_vts})
        elif item.suffix.lower() in VIDEO_EXTS:
            if item.suffix.lower() == ".vob" and not DVD_VOB_RE.match(item.name):
                continue
            direct_videos += 1
            entries.append({"name": item.name, "path": str(item), "type": "file", "size": item.stat().st_size})
    return {
        "dir": str(target),
        "parent": parent,
        "can_select_folder": target not in ALLOWED_MEDIA_ROOTS,
        "direct_video_count": direct_videos,
        "has_video_ts": (target / "VIDEO_TS").is_dir(),
        "entries": entries,
    }


@app.get("/api/files/scan-folder")
def api_scan_folder(dir: str = Query(...)) -> dict[str, Any]:
    target = _safe_media_path(dir)
    if not target.is_dir():
        raise HTTPException(status_code=404, detail="Slozka nenalezena")
    clips, is_dvd, subdir_counts = _discover_folder_clips_recursive(target)
    total_bytes = 0
    clips_out = []
    for fp in clips:
        try:
            st = fp.stat()
            sz = st.st_size
            mt = st.st_mtime
        except OSError:
            sz, mt = 0, 0.0
        total_bytes += sz
        rel = str(fp.relative_to(target)).replace("\\", "/")
        rel_d = str(fp.parent.relative_to(target)).replace("\\", "/") if fp.parent != target else "."
        clips_out.append({
            "path": str(fp),
            "relpath": rel,
            "name": fp.name,
            "subdir": "" if rel_d == "." else rel_d,
            "size": sz,
            "mtime": mt,
        })
    return {
        "dir": str(target),
        "name": target.name,
        "suggested_pid": _slug_from_name(target.name),
        "total_clips": len(clips_out),
        "is_dvd": is_dvd,
        "total_bytes": total_bytes,
        "subdirs": [{"subdir": k, "count": v} for k, v in subdir_counts.items()],
        "clips": clips_out,
    }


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
    name: str = ""
    input_path: Optional[str] = None
    source_dir: Optional[str] = None
    source_clips: list[str] = []
    sort_mode: str = "chronological"
    style: str = "retro8mm"


def _init_project_manifest(
    pid: str,
    name: str = "",
    input_path: Optional[str] = None,
    source_dir: Optional[str] = None,
    source_clips: Optional[list[str]] = None,
    sort_mode: str = "chronological",
) -> ProjectManifest:
    pid = validate_project_id(pid)
    explicit_clips = [str(_safe_media_path(c)) for c in (source_clips or [])]
    for cp in explicit_clips:
        if not Path(cp).is_file():
            raise HTTPException(status_code=404, detail=f"Klip nenalezen: {cp}")

    is_dvd = False
    src_dir_resolved: Optional[str] = None
    clips: list[str] = []

    if explicit_clips:
        clips = explicit_clips
        if source_dir:
            sd = _safe_media_path(source_dir)
            src_dir_resolved = str(sd)
        else:
            parents = [Path(c).parent for c in clips]
            src_dir_resolved = str(Path(os.path.commonpath([str(p) for p in parents])))
        is_dvd = all(Path(c).suffix.lower() == ".vob" for c in clips)
        proj_name = name.strip() or (Path(src_dir_resolved).name if len(clips) > 1 else Path(clips[0]).stem)
    elif source_dir or (input_path and _safe_media_path(input_path).is_dir()):
        folder = _safe_media_path(source_dir or input_path or "")
        if not folder.is_dir():
            raise HTTPException(status_code=404, detail=f"Slozka nenalezena: {folder}")
        found, is_dvd, _ = _discover_folder_clips_recursive(folder)
        if not found:
            raise HTTPException(status_code=400, detail=f"Ve slozce (ani podslozkach) nebyly nalezeny zadne video soubory: {folder}")
        clips = [str(p) for p in found]
        src_dir_resolved = str(folder)
        proj_name = name.strip() or folder.name
    elif input_path:
        src = _safe_media_path(input_path)
        if not src.is_file():
            raise HTTPException(status_code=404, detail=f"Video nenalezeno: {src}")
        clips = [str(src)]
        src_dir_resolved = str(src.parent)
        is_dvd = src.suffix.lower() == ".vob"
        proj_name = name.strip() or src.stem
    else:
        raise HTTPException(status_code=400, detail="Zadej input_path, source_dir nebo source_clips.")

    if len(clips) >= 2 or is_dvd:
        eff_input = str(PROJECTS_DIR / pid / "work" / "assembled_source.mp4")
    else:
        eff_input = clips[0]

    return ProjectManifest(
        project_id=pid,
        name=proj_name,
        input_path=eff_input,
        source_dir=src_dir_resolved,
        source_clips=clips,
        is_dvd_vob=is_dvd,
        sort_mode="chronological" if sort_mode == "chronological" else "folder",
    )


@app.post("/api/projects")
def api_create_project(req: CreateProjectReq) -> dict[str, Any]:
    proj = _init_project_manifest(
        pid=req.project_id,
        name=req.name,
        input_path=req.input_path,
        source_dir=req.source_dir,
        source_clips=req.source_clips,
        sort_mode=req.sort_mode,
    )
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
    reassemble: bool = False


@app.post("/api/projects/{pid}/analyze")
def api_analyze_project(pid: str, req: AnalyzeReq = AnalyzeReq()) -> dict[str, Any]:
    proj = _load_project(pid)
    ingest_info: Optional[dict[str, Any]] = None

    if len(proj.source_clips) >= 2 or proj.is_dvd_vob:
        assembled = Path(proj.input_path)
        if req.reassemble or not assembled.is_file() or assembled.stat().st_size < 1024:
            try:
                ingest_info = MCP_AGENTS["editor"].call_tool(
                    "ingest_clips",
                    {
                        "project_id": pid,
                        "clip_paths": proj.source_clips,
                        "output_path": proj.input_path,
                        "is_dvd_vob": proj.is_dvd_vob,
                        "sort_chronological": (proj.sort_mode == "chronological"),
                        "source_root": proj.source_dir,
                    },
                    timeout=1800.0,
                )
            except MCPClientError as exc:
                raise HTTPException(status_code=502, detail=f"Chyba spojeni klipu: {exc}")
            proj.clip_boundaries = [] if proj.is_dvd_vob else list(ingest_info.get("clip_boundaries") or [])
            if ingest_info.get("ordered_clips"):
                proj.source_clips = list(ingest_info["ordered_clips"])
            _save_project(proj)

    analyze_params: dict[str, Any] = {
        "project_id": pid,
        "input_path": proj.input_path,
        "max_scenes": req.max_scenes,
        "threshold": req.threshold,
    }
    if (not proj.is_dvd_vob) and len(proj.clip_boundaries) >= 2:
        analyze_params["clip_boundaries"] = proj.clip_boundaries

    try:
        res = MCP_AGENTS["editor"].call_tool("analyze_video", analyze_params, timeout=300.0)
    except MCPClientError as exc:
        raise HTTPException(status_code=502, detail=str(exc))
    analysis = VideoAnalysis.model_validate(res)
    proj.analysis = analysis
    if req.auto_script or proj.script is None:
        proj.script = generate_director_script(analysis, style=req.style, source_name=proj.name)
    _save_project(proj)
    return {"project": proj.model_dump(), "ingest": ingest_info}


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
        scenes=proj.analysis.scenes,
    )
    proj.assets.otio_version = ver
    proj.assets.latest_otio = str(otio_path)

    proxy_path = PROJECTS_DIR / pid / "renders" / f"{pid}-proxy480.mp4"
    sub_tracks = [{"lang": lang, "path": sp} for lang, sp in (proj.assets.subtitles_srt or {}).items() if sp and Path(sp).is_file()]
    mixed_a = proj.assets.mixed_audio if (proj.assets.mixed_audio and Path(proj.assets.mixed_audio).is_file()) else None
    try:
        res = MCP_AGENTS["master"].call_tool(
            "compile_proxy",
            {
                "project_id": pid,
                "otio_path": str(otio_path),
                "output_path": str(proxy_path),
                "max_video_s": req.max_video_s,
                "mixed_audio_path": mixed_a,
                "subtitle_tracks": sub_tracks,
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
        scenes=proj.analysis.scenes,
    )
    proj.assets.otio_version = ver
    proj.assets.latest_otio = str(otio_path)
    movie_name = _movie_folder_name(proj)
    renders_dir = PROJECTS_DIR / pid / "renders"
    renders_dir.mkdir(parents=True, exist_ok=True)
    master_path = renders_dir / f"{movie_name}.mp4"
    sub_tracks = [{"lang": lang, "path": sp} for lang, sp in (proj.assets.subtitles_srt or {}).items() if sp and Path(sp).is_file()]
    mixed_a = proj.assets.mixed_audio if (proj.assets.mixed_audio and Path(proj.assets.mixed_audio).is_file()) else None
    try:
        res = MCP_AGENTS["master"].call_tool(
            "compile_master",
            {
                "project_id": pid,
                "otio_path": str(otio_path),
                "output_path": str(master_path),
                "mixed_audio_path": mixed_a,
                "subtitle_tracks": sub_tracks,
            },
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


class PlanMusicReq(BaseModel):
    visual_notes: dict[str, str] = {}


@app.post("/api/projects/{pid}/plan-music")
def api_plan_music(pid: str, req: PlanMusicReq = PlanMusicReq()) -> dict[str, Any]:
    proj = _load_project(pid)
    if not proj.script:
        raise HTTPException(status_code=400, detail="Chybi rezijni scenar.")
    cs_path = str(PROJECTS_DIR / pid / "audio" / "music_cue_sheet.json")
    try:
        res = MCP_AGENTS["composer"].call_tool(
            "build_music_cue_sheet",
            {"project_id": pid, "out_json_path": cs_path, "visual_notes": req.visual_notes},
            timeout=120.0,
        )
    except MCPClientError as exc:
        raise HTTPException(status_code=502, detail=str(exc))
    proj.assets.music_cue_sheet_json = cs_path
    _save_project(proj)
    return {"cue_sheet": res.get("cue_sheet"), "cue_sheet_path": cs_path, "project": proj.model_dump()}


@app.get("/api/projects/{pid}/music-cue-sheet")
def api_get_music_cue_sheet(pid: str) -> dict[str, Any]:
    proj = _load_project(pid)
    cp = Path(proj.assets.music_cue_sheet_json or (PROJECTS_DIR / pid / "audio" / "music_cue_sheet.json"))
    if not cp.is_file():
        raise HTTPException(status_code=404, detail="music_cue_sheet.json jeste neexistuje.")
    return {"cue_sheet": json.loads(cp.read_text(encoding="utf-8"))}


@app.put("/api/projects/{pid}/music-cue-sheet")
def api_put_music_cue_sheet(pid: str, sheet: MusicCueSheet) -> dict[str, Any]:
    proj = _load_project(pid)
    cp = PROJECTS_DIR / pid / "audio" / "music_cue_sheet.json"
    cp.parent.mkdir(parents=True, exist_ok=True)
    cp.write_text(sheet.model_dump_json(indent=2), encoding="utf-8")
    proj.assets.music_cue_sheet_json = str(cp)
    _save_project(proj)
    return {"cue_sheet": sheet.model_dump(), "project": proj.model_dump()}


class ComposeAudioReq(BaseModel):
    mode: str = "thematic"  # thematic | beat_cut | compose
    backend: str = "auto"  # auto | ace_step | library | synth
    target_duration_s: Optional[float] = None
    bpm: int = 96
    foley_style: str = "retro8mm"
    music_db: float = -6.0
    foley_db: float = -24.0
    target_lufs: float = -14.0


@app.post("/api/projects/{pid}/compose-audio")
def api_compose_audio(pid: str, req: ComposeAudioReq = ComposeAudioReq()) -> dict[str, Any]:
    proj = _load_project(pid)
    if not proj.script:
        raise HTTPException(status_code=400, detail="Chybi rezijni scenar.")
    adir = PROJECTS_DIR / pid / "audio"
    adir.mkdir(parents=True, exist_ok=True)
    dur = float(req.target_duration_s or (proj.analysis.duration_s if proj.analysis else 45.0))
    if proj.assets.intro_mp4 and proj.script.intro.enabled and not req.target_duration_s:
        dur += float(proj.script.intro.duration_s)
    if proj.assets.end_credits_mp4 and proj.script.end_credits.enabled and not req.target_duration_s:
        dur += float(proj.script.end_credits.duration_s)

    score_path = str(adir / "score.wav")
    beats_path = str(adir / "beats.json")
    foley_path = str(adir / "foley.wav")
    mixed_path = str(adir / "mixed_master.m4a")
    cs_path = str(adir / "music_cue_sheet.json")
    try:
        if req.mode == "thematic":
            if not Path(cs_path).is_file():
                MCP_AGENTS["composer"].call_tool(
                    "build_music_cue_sheet",
                    {"project_id": pid, "out_json_path": cs_path},
                    timeout=120.0,
                )
            proj.assets.music_cue_sheet_json = cs_path
            score_res = MCP_AGENTS["composer"].call_tool(
                "compose_thematic_score",
                {
                    "project_id": pid,
                    "cue_sheet_path": cs_path,
                    "out_path": score_path,
                    "backend": req.backend,
                    "target_duration_s": dur,
                },
                timeout=MUSIC_COMPOSE_TIMEOUT_S,
            )
        elif req.mode == "beat_cut":
            lib = MCP_AGENTS["composer"].call_tool("list_music_library", {}, timeout=15.0)
            tracks = lib.get("tracks") or []
            if tracks:
                score_res = MCP_AGENTS["composer"].call_tool(
                    "cut_score_to_duration",
                    {"source_audio_path": tracks[0]["path"], "target_duration_s": dur, "out_path": score_path},
                    timeout=180.0,
                )
            else:
                score_res = MCP_AGENTS["composer"].call_tool(
                    "compose_score",
                    {"project_id": pid, "target_duration_s": dur, "mood": proj.script.music_mood, "bpm": req.bpm, "out_path": score_path},
                    timeout=180.0,
                )
        else:
            score_res = MCP_AGENTS["composer"].call_tool(
                "compose_score",
                {"project_id": pid, "target_duration_s": dur, "mood": proj.script.music_mood, "bpm": req.bpm, "out_path": score_path},
                timeout=180.0,
            )
        beats_res = MCP_AGENTS["composer"].call_tool(
            "analyze_beats", {"audio_path": score_path, "out_json_path": beats_path}, timeout=120.0
        )
        foley_res = MCP_AGENTS["sound"].call_tool(
            "generate_foley", {"project_id": pid, "duration_s": dur, "style": req.foley_style, "out_path": foley_path}, timeout=120.0
        )
        nar_p = proj.assets.narration_wav if (proj.assets.narration_wav and Path(proj.assets.narration_wav).is_file()) else None
        mix_res = MCP_AGENTS["sound"].call_tool(
            "mix_soundtrack",
            {
                "project_id": pid,
                "total_duration_s": dur,
                "out_path": mixed_path,
                "narration_path": nar_p,
                "music_path": score_path,
                "foley_path": foley_path,
                "music_db": req.music_db,
                "foley_db": req.foley_db,
                "ducking": bool(nar_p),
                "target_lufs": req.target_lufs,
            },
            timeout=600.0,
        )
    except MCPClientError as exc:
        raise HTTPException(status_code=502, detail=str(exc))

    proj.assets.score_audio = score_path
    proj.assets.beats_json = beats_path
    proj.assets.foley_audio = foley_path
    proj.assets.mixed_audio = mixed_path
    _save_project(proj)
    return {"score": score_res, "beats": beats_res, "foley": foley_res, "mix": mix_res, "project": proj.model_dump()}


class VoiceSubsReq(BaseModel):
    narration_text: str = ""
    voice: str = "cs_CZ-jirka-medium"
    verify_whisper: bool = True
    model_size: str = "small"
    target_duration_s: Optional[float] = None


@app.post("/api/projects/{pid}/produce-voice-subtitles")
def api_produce_voice_subtitles(pid: str, req: VoiceSubsReq) -> dict[str, Any]:
    proj = _load_project(pid)
    if not proj.script:
        raise HTTPException(status_code=400, detail="Chybi rezijni scenar.")
    adir = PROJECTS_DIR / pid / "audio"
    sdir = PROJECTS_DIR / pid / "subtitles"
    adir.mkdir(parents=True, exist_ok=True)
    sdir.mkdir(parents=True, exist_ok=True)

    text = req.narration_text.strip() or f"Vítejte u restaurovaného filmu {proj.script.title}."
    nar_path = str(adir / "narration_cs.wav")
    srt_cs_path = str(sdir / "cs.srt")
    out: dict[str, Any] = {}
    try:
        tts_res = MCP_AGENTS["translator"].call_tool(
            "synthesize_narration",
            {"project_id": pid, "text": text, "out_wav_path": nar_path, "voice": req.voice},
            timeout=180.0,
        )
        out["tts"] = tts_res
        proj.assets.narration_wav = nar_path

        if req.verify_whisper:
            stt_res = MCP_AGENTS["translator"].call_tool(
                "transcribe_audio",
                {"project_id": pid, "input_path": nar_path, "language": "cs", "model_size": req.model_size, "out_srt_path": srt_cs_path},
                timeout=240.0,
            )
            out["stt"] = stt_res
        else:
            ch_res = MCP_AGENTS["translator"].call_tool(
                "generate_chapter_subtitles",
                {"project_id": pid, "chapters": [c.model_dump() for c in proj.script.chapters], "out_srt_path": srt_cs_path, "language": "cs"},
                timeout=60.0,
            )
            out["chapters_srt"] = ch_res
        proj.assets.subtitles_srt["cs"] = srt_cs_path

        # Remix soundtrack with sidechain ducking under the Czech narration
        if proj.assets.score_audio and Path(proj.assets.score_audio).is_file():
            dur = float(req.target_duration_s or (proj.analysis.duration_s if proj.analysis else 45.0))
            mixed_path = str(adir / "mixed_master.m4a")
            mix_res = MCP_AGENTS["sound"].call_tool(
                "mix_soundtrack",
                {
                    "project_id": pid,
                    "total_duration_s": dur,
                    "out_path": mixed_path,
                    "narration_path": nar_path,
                    "music_path": proj.assets.score_audio,
                    "foley_path": proj.assets.foley_audio if (proj.assets.foley_audio and Path(proj.assets.foley_audio).is_file()) else None,
                    "music_db": -6.0,
                    "foley_db": -24.0,
                    "ducking": True,
                    "target_lufs": -14.0,
                },
                timeout=180.0,
            )
            out["mix"] = mix_res
            proj.assets.mixed_audio = mixed_path
    except MCPClientError as exc:
        raise HTTPException(status_code=502, detail=str(exc))

    _save_project(proj)
    return {**out, "project": proj.model_dump()}


class TranscribeReq(BaseModel):
    language: str = "cs"
    model_size: str = "small"


@app.post("/api/projects/{pid}/transcribe")
def api_transcribe(pid: str, req: TranscribeReq = TranscribeReq()) -> dict[str, Any]:
    proj = _load_project(pid)
    sdir = PROJECTS_DIR / pid / "subtitles"
    sdir.mkdir(parents=True, exist_ok=True)
    srt_path = str(sdir / f"{req.language}.srt")
    try:
        res = MCP_AGENTS["translator"].call_tool(
            "transcribe_audio",
            {"project_id": pid, "input_path": proj.input_path, "language": req.language, "model_size": req.model_size, "out_srt_path": srt_path},
            timeout=1800.0,
        )
    except MCPClientError as exc:
        raise HTTPException(status_code=502, detail=str(exc))
    proj.assets.subtitles_srt[req.language] = srt_path
    _save_project(proj)
    return {"transcript": res, "project": proj.model_dump()}


@app.post("/api/projects/{pid}/export-artcraft")
def api_export_artcraft(pid: str) -> dict[str, Any]:
    proj = _load_project(pid)
    if not proj.script:
        raise HTTPException(status_code=400, detail="Chybi rezijni scenar.")
    results: dict[str, Any] = {}
    errors: dict[str, str] = {}

    # 1. FilmCraft (.fcproj from OTIO)
    if proj.assets.latest_otio and Path(proj.assets.latest_otio).is_file():
        out_fc = str(PROJECTS_DIR / pid / "timeline" / f"{pid}.fcproj")
        try:
            res_fc = MCP_AGENTS["filmcraft"].call_tool(
                "import_otio_to_fcproj",
                {"project_id": pid, "otio_path": proj.assets.latest_otio, "out_fcproj_path": out_fc},
                timeout=180.0,
            )
            proj.assets.filmcraft_fcproj = out_fc
            results["filmcraft"] = res_fc
        except Exception as exc:
            errors["filmcraft"] = str(exc)[:400]
    else:
        errors["filmcraft"] = "Chybi OTIO timeline — nejprve sestav 480p Proxy."

    # 2. EffectCraft (.ecproj title composition)
    out_ec = str(PROJECTS_DIR / pid / "titles" / f"{pid}-titles.ecproj")
    try:
        res_ec = MCP_AGENTS["effectcraft"].call_tool(
            "create_title_comp",
            {
                "project_id": pid,
                "title": proj.script.intro.title or proj.script.title,
                "subtitle": proj.script.intro.subtitle or "",
                "year": proj.script.intro.year or proj.script.year or "",
                "style": proj.script.style,
                "duration_s": proj.script.intro.duration_s,
                "out_ecproj_path": out_ec,
            },
            timeout=180.0,
        )
        proj.assets.effectcraft_project = out_ec
        results["effectcraft"] = res_ec
    except Exception as exc:
        errors["effectcraft"] = str(exc)[:400]

    # 3. SoundCraft (.scraft DAW session)
    audio_tracks = [
        p for p in [proj.assets.score_audio, proj.assets.narration_wav, proj.assets.foley_audio]
        if p and Path(p).is_file()
    ]
    if audio_tracks:
        out_sc = str(PROJECTS_DIR / pid / "audio" / f"{pid}.scraft")
        try:
            res_sc = MCP_AGENTS["soundcraft"].call_tool(
                "create_daw_session",
                {"project_id": pid, "out_scraft_path": out_sc, "audio_paths": audio_tracks, "sample_rate": 48000},
                timeout=180.0,
            )
            proj.assets.soundcraft_project = out_sc
            results["soundcraft"] = res_sc
        except Exception as exc:
            errors["soundcraft"] = str(exc)[:400]
    else:
        errors["soundcraft"] = "Chybi audio stopy — nejprve vygeneruj hudbu."

    _save_project(proj)
    return {"results": results, "errors": errors, "project": proj.model_dump()}


@app.get("/api/projects/{pid}/download/{kind}")
def api_download_asset(pid: str, kind: str) -> FileResponse:
    proj = _load_project(pid)
    mapping = {
        "otio": (proj.assets.latest_otio, f"{pid}.otio", "application/json"),
        "fcproj": (proj.assets.filmcraft_fcproj, f"{pid}.fcproj", "application/octet-stream"),
        "ecproj": (proj.assets.effectcraft_project, f"{pid}-titles.ecproj", "application/octet-stream"),
        "scraft": (proj.assets.soundcraft_project, f"{pid}.scraft", "application/octet-stream"),
        "music_cue_sheet": (proj.assets.music_cue_sheet_json, f"{pid}-music_cue_sheet.json", "application/json"),
        "poster": (proj.assets.poster_jpg, f"{pid}-poster.jpg", "image/jpeg"),
        "fanart": (proj.assets.fanart_jpg, f"{pid}-fanart.jpg", "image/jpeg"),
        "photocraft": (proj.assets.photocraft_project, f"{pid}-poster.pcraft", "application/octet-stream"),
    }
    if kind not in mapping:
        raise HTTPException(status_code=400, detail=f"Neznamy typ souboru: {kind}")
    fpath, dl_name, mtype = mapping[kind]
    if not fpath or not Path(fpath).is_file():
        raise HTTPException(status_code=404, detail=f"Soubor {kind} jeste nebyl vygenerovan.")
    return FileResponse(fpath, filename=dl_name, media_type=mtype)


@app.post("/api/projects/{pid}/describe-scenes")
def api_describe_scenes(pid: str) -> dict[str, Any]:
    proj = _load_project(pid)
    try:
        res = MCP_AGENTS["editor"].call_tool("describe_existing_scenes", {"project_id": pid}, timeout=180.0)
    except MCPClientError as exc:
        raise HTTPException(status_code=502, detail=str(exc))
    proj.analysis = VideoAnalysis.model_validate(res)
    _save_project(proj)
    return {"analysis": proj.analysis.model_dump(), "project": proj.model_dump()}


class ArtworkReq(BaseModel):
    keyframe_path: Optional[str] = None


@app.post("/api/projects/{pid}/generate-artwork")
def api_generate_artwork(pid: str, req: ArtworkReq = ArtworkReq()) -> dict[str, Any]:
    proj = _load_project(pid)
    if not proj.script:
        raise HTTPException(status_code=400, detail="Chybi rezijni scenar.")
    params: dict[str, Any] = {
        "project_id": pid,
        "title": proj.script.intro.title or proj.script.title,
        "subtitle": proj.script.intro.subtitle or "",
        "year": proj.script.intro.year or proj.script.year or "",
        "style": proj.script.style,
    }
    if req.keyframe_path:
        params["keyframe_path"] = req.keyframe_path
    try:
        res = MCP_AGENTS["photocraft"].call_tool("generate_film_artwork", params, timeout=180.0)
    except MCPClientError as exc:
        raise HTTPException(status_code=502, detail=str(exc))
    proj.assets.poster_jpg = res.get("poster_jpg")
    proj.assets.fanart_jpg = res.get("fanart_jpg")
    proj.assets.photocraft_project = res.get("photocraft_project")
    _save_project(proj)
    return {"artwork": res, "project": proj.model_dump()}


class PublishJellyfinReq(BaseModel):
    artwork_only: bool = True
    dest_dir: Optional[str] = None


@app.post("/api/projects/{pid}/publish-jellyfin")
def api_publish_jellyfin(pid: str, req: PublishJellyfinReq = PublishJellyfinReq()) -> dict[str, Any]:
    proj = _load_project(pid)
    if not proj.script:
        raise HTTPException(status_code=400, detail="Chybi rezijni scenar.")

    # Auto-generate artwork via PhotoCraft if missing
    if not proj.assets.poster_jpg or not Path(proj.assets.poster_jpg).is_file():
        aw_res = MCP_AGENTS["photocraft"].call_tool(
            "generate_film_artwork",
            {
                "project_id": pid,
                "title": proj.script.intro.title or proj.script.title,
                "subtitle": proj.script.intro.subtitle or "",
                "year": proj.script.intro.year or proj.script.year or "",
                "style": proj.script.style,
            },
            timeout=180.0,
        )
        proj.assets.poster_jpg = aw_res.get("poster_jpg")
        proj.assets.fanart_jpg = aw_res.get("fanart_jpg")
        proj.assets.photocraft_project = aw_res.get("photocraft_project")
        _save_project(proj)

    movie_name = _movie_folder_name(proj)
    target_video = (
        proj.assets.master_mp4
        if (not req.artwork_only and proj.assets.master_mp4 and Path(proj.assets.master_mp4).is_file())
        else proj.input_path
    )
    videa_dir = f"/media/Videa/{movie_name}"
    if not req.artwork_only:
        dest_dir = req.dest_dir or videa_dir
        out_filename = f"{movie_name}.mp4"
    else:
        if req.dest_dir:
            dest_dir = req.dest_dir
        elif Path(videa_dir).is_dir():
            dest_dir = videa_dir
        else:
            dest_dir = proj.source_dir or (str(Path(proj.input_path).parent) if str(proj.input_path).startswith("/media/") else "/media/Videa-nestrihana")
        out_filename = f"{movie_name}.mp4" if Path(videa_dir).is_dir() else None
    pub_args: dict[str, Any] = {
        "video_path": target_video,
        "dest_dir": dest_dir,
        "title": proj.script.title,
        "year": proj.script.year or "",
        "plot": proj.script.description or f"{proj.script.title} — restaurováno v KinoLab Studio 2027.",
        "poster_path": proj.assets.poster_jpg,
        "fanart_path": proj.assets.fanart_jpg,
        "genres": ["Rodinný archiv", "Dokument"],
        "tags": ["KinoLab Studio 2027", proj.script.style],
        "artwork_only": req.artwork_only,
    }
    if out_filename:
        pub_args["output_filename"] = out_filename
    try:
        res = MCP_AGENTS["master"].call_tool(
            "publish_jellyfin",
            pub_args,
            timeout=300.0,
        )
    except MCPClientError as exc:
        raise HTTPException(status_code=502, detail=str(exc))
    return {"publish": res, "project": proj.model_dump()}


@app.get("/api/projects/{pid}/restore-status")
def api_restore_status(pid: str) -> dict[str, Any]:
    proj = _load_project(pid)
    jid = proj.active_restore_job_id
    try:
        all_res = MCP_AGENTS["restorer"].call_tool("job_status", {}, timeout=20.0)
        jobs = list(all_res.get("jobs") or [])
    except MCPClientError as exc:
        return {"job": None, "all_jobs": [], "error": str(exc)[:200]}
    cur = next((j for j in jobs if j.get("id") == jid), None) if jid else None
    if cur is None and jobs:
        cur = next((j for j in jobs if j.get("input_path") == proj.input_path), None)
    return {"job": cur, "all_jobs": jobs[:12]}


@app.post("/api/projects/{pid}/resume-restore")
def api_resume_restore(pid: str) -> dict[str, Any]:
    proj = _load_project(pid)
    if not proj.active_restore_job_id:
        raise HTTPException(status_code=400, detail="Projekt nema zadnou aktivni ulohu k obnoveni.")
    try:
        res = MCP_AGENTS["restorer"].call_tool("resume_job", {"job_id": proj.active_restore_job_id}, timeout=60.0)
    except MCPClientError as exc:
        raise HTTPException(status_code=502, detail=str(exc))
    return {"job": res.get("job"), "project": proj.model_dump()}


@app.post("/api/projects/{pid}/cancel-restore")
def api_cancel_restore(pid: str) -> dict[str, Any]:
    proj = _load_project(pid)
    if not proj.active_restore_job_id:
        raise HTTPException(status_code=400, detail="Projekt nema zadnou aktivni ulohu ke zruseni.")
    try:
        res = MCP_AGENTS["restorer"].call_tool("cancel_job", {"job_id": proj.active_restore_job_id}, timeout=30.0)
    except MCPClientError as exc:
        raise HTTPException(status_code=502, detail=str(exc))
    return {"ok": bool(res.get("ok")), "project": proj.model_dump()}


def _flush_remote_vram(target: str = "all") -> None:
    targets = ("restorer", "composer") if target == "all" else (target,)
    for name in targets:
        try:
            MCP_AGENTS[name].call_tool("flush_vram", {}, timeout=15.0)
        except Exception:
            pass


def _run_queue_item(item: dict[str, Any], update_cb: Any, is_cancelled_cb: Any) -> None:
    pid = item["project_id"]
    mode = item["mode"]

    def _check_cancel() -> None:
        if is_cancelled_cb():
            raise RuntimeError("Zruseno uzivatelem")

    item_style = str(item.get("style") or "retro8mm")

    try:
        _run_queue_item_body(pid, mode, item_style, update_cb, _check_cancel, is_cancelled_cb)
    finally:
        _flush_remote_vram("all")


def _run_queue_item_body(pid: str, mode: str, item_style: str, update_cb: Any, _check_cancel: Any, is_cancelled_cb: Any) -> None:
    if mode == "prepare_proxy":
        update_cb("Analyzuji scény (CV/VLM)…", 10)
        api_analyze_project(pid, AnalyzeReq(auto_script=True, style=item_style))
        _check_cancel()

        update_cb("Renderuji titulky (Remotion 4)…", 28)
        api_render_titles(pid, RenderTitlesReq(resolution="720p"))
        _check_cancel()

        update_cb("Sestavuji hudební scénář…", 45)
        api_plan_music(pid, PlanMusicReq())
        _check_cancel()

        update_cb("Skládám hudbu a mixuji (-14 LUFS)…", 62)
        _flush_remote_vram("restorer")
        api_compose_audio(pid, ComposeAudioReq(mode="thematic", backend="auto", target_duration_s=43.5))
        _flush_remote_vram("composer")
        _check_cancel()

        update_cb("Kompiluji 480p Proxy náhled…", 80)
        api_build_proxy(pid, BuildProxyReq(max_video_s=30.0))
        _check_cancel()

        update_cb("Generuji plakát a fanart (PhotoCraft)…", 92)
        api_generate_artwork(pid, ArtworkReq())
        return

    # full_autopilot
    proj = _load_project(pid)
    if not proj.analysis or not proj.script:
        update_cb("Analyzuji scény…", 5)
        api_analyze_project(pid, AnalyzeReq(auto_script=True, style=item_style))
        proj = _load_project(pid)
    _check_cancel()

    if proj.script and not proj.script.needs_ai_remaster:
        update_cb("Moderní digitální záznam — AI remaster přeskočen (AI rozhodnutí)", 65)
    elif not proj.assets.restored_mp4 or not Path(proj.assets.restored_mp4).is_file():
        update_cb("Spouštím AI remaster obrazu…", 10)
        if not proj.active_restore_job_id:
            api_start_restore(pid, StartRestoreReq(backend="auto", chunk_frames=100))
            proj = _load_project(pid)
            jid = proj.active_restore_job_id
        else:
            jid = proj.active_restore_job_id
            try:
                st0 = MCP_AGENTS["restorer"].call_tool("job_status", {"job_id": jid}, timeout=20.0)
                job0 = st0.get("job") or {}
                jstatus0 = str(job0.get("status") or "")
                if jstatus0 in ("cancelled", "error", "failed") and job0.get("can_resume"):
                    update_cb(f"Obnovuji AI remaster {jid} z checkpointu…", 10)
                    MCP_AGENTS["restorer"].call_tool("resume_job", {"job_id": jid}, timeout=60.0)
            except MCPClientError:
                try:
                    update_cb(f"Obnovuji AI remaster {jid} z checkpointu…", 10)
                    MCP_AGENTS["restorer"].call_tool("resume_job", {"job_id": jid}, timeout=60.0)
                except MCPClientError:
                    api_start_restore(pid, StartRestoreReq(backend="auto", chunk_frames=100))
                    proj = _load_project(pid)
                    jid = proj.active_restore_job_id
        while True:
            if is_cancelled_cb():
                try:
                    MCP_AGENTS["restorer"].call_tool("cancel_job", {"job_id": jid}, timeout=15.0)
                except Exception:
                    pass
                raise RuntimeError("Zruseno uzivatelem")
            st = MCP_AGENTS["restorer"].call_tool("job_status", {"job_id": jid}, timeout=20.0)
            job = st.get("job") or {}
            jstatus = str(job.get("status") or "")
            pct = float(job.get("progress") or 0.0)
            stage_txt = str(job.get("stage") or jstatus)
            update_cb(f"AI Remaster: {stage_txt}", 10.0 + pct * 0.55)
            if jstatus == "done":
                break
            if jstatus in ("error", "failed", "cancelled"):
                raise RuntimeError(f"Remaster skoncil stavem {jstatus}: {job.get('error')}")
            time.sleep(10.0)

    _check_cancel()
    update_cb("Skládám plný tematický soundtrack…", 68)
    _flush_remote_vram("restorer")
    api_plan_music(pid, PlanMusicReq())
    api_compose_audio(pid, ComposeAudioReq(mode="thematic", backend="auto"))
    _flush_remote_vram("composer")
    _check_cancel()

    update_cb("Renderuji 1080p titulky a Master…", 80)
    api_render_titles(pid, RenderTitlesReq(resolution="1080p"))
    api_build_master(pid)
    _check_cancel()

    proj = _load_project(pid)
    if not proj.assets.poster_jpg or not Path(proj.assets.poster_jpg).is_file():
        update_cb("Generuji PhotoCraft plakát a fanart…", 90)
        api_generate_artwork(pid, ArtworkReq())

    update_cb("Publikuji do Jellyfinu…", 95)
    api_publish_jellyfin(pid, PublishJellyfinReq(artwork_only=False))


QUEUE_MGR = StudioQueueManager(PROJECTS_DIR / "_queue.json", _run_queue_item)


def _slug_from_path(raw: str) -> str:
    import re
    stem = Path(raw).stem.lower()
    slug = re.sub(r"[^a-z0-9]+", "-", stem).strip("-")
    slug = slug[:52] if slug else "film"
    if len(slug) < 2:
        slug = f"film-{slug}"
    return f"{slug}-studio"


class QueueEnqueueReq(BaseModel):
    project_ids: list[str] = []
    input_paths: list[str] = []
    mode: str = "prepare_proxy"  # prepare_proxy | full_autopilot
    style: str = "retro8mm"


@app.get("/api/queue")
def api_get_queue() -> dict[str, Any]:
    return {"items": QUEUE_MGR.list_items()}


@app.post("/api/queue/enqueue")
def api_queue_enqueue(req: QueueEnqueueReq) -> dict[str, Any]:
    enqueued: list[dict[str, Any]] = []
    for pid in req.project_ids:
        _load_project(pid)
        enqueued.append(QUEUE_MGR.enqueue(pid, mode=req.mode, style=req.style))
    for raw_p in req.input_paths:
        src = _safe_media_path(raw_p)
        if not (src.is_file() or src.is_dir()):
            continue
        pid = validate_project_id(_slug_from_name(src.name))
        if not _manifest_path(pid).is_file():
            _save_project(_init_project_manifest(pid=pid, name=src.name if src.is_dir() else src.stem, input_path=str(src)))
        enqueued.append(QUEUE_MGR.enqueue(pid, mode=req.mode, style=req.style))
    return {"enqueued": enqueued, "items": QUEUE_MGR.list_items()}


@app.post("/api/queue/{item_id}/cancel")
def api_queue_cancel(item_id: str) -> dict[str, Any]:
    res = QUEUE_MGR.cancel(item_id)
    if not res:
        raise HTTPException(status_code=404, detail="Polozka fronty nenalezena.")
    return {"item": res, "items": QUEUE_MGR.list_items()}


@app.post("/api/queue/{item_id}/retry")
def api_queue_retry(item_id: str) -> dict[str, Any]:
    try:
        res = QUEUE_MGR.retry(item_id)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    if not res:
        raise HTTPException(status_code=404, detail="Polozka fronty nenalezena.")
    return {"item": res, "items": QUEUE_MGR.list_items()}


@app.delete("/api/queue/clear-done")
def api_queue_clear_done() -> dict[str, Any]:
    removed = QUEUE_MGR.clear_done()
    return {"removed": removed, "items": QUEUE_MGR.list_items()}

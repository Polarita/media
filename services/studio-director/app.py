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
    MusicCueSheet,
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
    )
    proj.assets.otio_version = ver
    proj.assets.latest_otio = str(otio_path)
    master_path = Path(proj.input_path).with_name(f"{Path(proj.input_path).stem}-studio-master.mp4")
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
                timeout=1800.0,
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
            timeout=180.0,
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
                {"project_id": pid, "input_path": nar_path, "language": "cs", "model_size": "tiny", "out_srt_path": srt_cs_path},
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
    model_size: str = "tiny"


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

    target_video = (
        proj.assets.master_mp4
        if (not req.artwork_only and proj.assets.master_mp4 and Path(proj.assets.master_mp4).is_file())
        else proj.input_path
    )
    dest_dir = req.dest_dir or str(Path(target_video).parent)
    try:
        res = MCP_AGENTS["master"].call_tool(
            "publish_jellyfin",
            {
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
            },
            timeout=120.0,
        )
    except MCPClientError as exc:
        raise HTTPException(status_code=502, detail=str(exc))
    return {"publish": res, "project": proj.model_dump()}

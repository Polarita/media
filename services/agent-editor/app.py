"""KinoLab Studio 2027 — agent-editor (PySceneDetect + OpenCV scene analysis MCP service)."""

from __future__ import annotations

import json
import os
import re
import subprocess
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from fastapi import FastAPI, HTTPException
from scenedetect import ContentDetector, SceneManager, open_video

from scene_describer import describe_scene
from studio_core.mcp_server import MCPRegistry
from studio_core.schemas import SceneInfo, VideoAnalysis, validate_project_id

ALLOWED_ROOTS = [
    Path("/media/Videa-nestrihana").resolve(),
    Path("/media/Filmy").resolve(),
    Path("/media/Videa").resolve(),
    Path("/studio/projects").resolve(),
]
PROJECTS_DIR = Path("/studio/projects")

app = FastAPI(title="KinoLab Studio — agent-editor")
mcp = MCPRegistry(server_name="kinolab-editor", version="0.1.0")


def _safe_media_path(raw: str) -> Path:
    rp = Path(raw).resolve()
    for root in ALLOWED_ROOTS:
        if rp == root or root in rp.parents:
            return rp
    raise ValueError(f"Cesta neni v povolenych knihovnach: {raw}")


def _probe_video(path: Path) -> dict[str, Any]:
    cmd = [
        "ffprobe", "-v", "error", "-print_format", "json",
        "-show_format", "-show_streams", str(path),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=True)
    data = json.loads(res.stdout)
    vs = next((s for s in data.get("streams", []) if s.get("codec_type") == "video"), {})
    aus = next((s for s in data.get("streams", []) if s.get("codec_type") == "audio"), None)
    fps_str = vs.get("avg_frame_rate", "25/1")
    try:
        n, d = fps_str.split("/")
        fps = float(n) / float(d) if float(d) else 25.0
    except Exception:
        fps = 25.0
    return {
        "duration_s": float(data.get("format", {}).get("duration", 0.0) or 0.0),
        "width": int(vs.get("width", 0) or 0),
        "height": int(vs.get("height", 0) or 0),
        "fps": round(fps, 4),
        "has_audio": aus is not None,
    }


def _detect_crop(path: Path, sample_s: float = 15.0) -> list[int]:
    info = _probe_video(path)
    w, h = info["width"], info["height"]
    ss = max(0.0, min(sample_s, max(0.0, info["duration_s"] - 1.0)))
    cmd = [
        "ffmpeg", "-v", "info", "-ss", f"{ss:.2f}", "-i", str(path),
        "-t", "2", "-vf", "cropdetect=24:16:0", "-f", "null", "-",
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    matches = re.findall(r"crop=(\d+:\d+:\d+:\d+)", res.stderr)
    if not matches:
        return [0, 0, w, h]
    best = max(set(matches), key=matches.count)
    cw, ch, cx, cy = [int(x) for x in best.split(":")]
    if cw < w * 0.5 or ch < h * 0.5:
        return [0, 0, w, h]
    return [cx, cy, cw, ch]


def _extract_frame(path: Path, ts_s: float) -> np.ndarray | None:
    cmd = [
        "ffmpeg", "-v", "error", "-ss", f"{max(0.0, ts_s):.3f}", "-i", str(path),
        "-frames:v", "1", "-vf", "scale=640:-2", "-f", "image2pipe", "-vcodec", "png", "-",
    ]
    res = subprocess.run(cmd, capture_output=True)
    if res.returncode != 0 or not res.stdout:
        return None
    arr = np.frombuffer(res.stdout, dtype=np.uint8)
    bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    return bgr


def _measure_metrics(bgr: np.ndarray) -> tuple[float, float, float, bool]:
    # Chroma in CIELAB
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    a = lab[:, :, 1] - 128.0
    b = lab[:, :, 2] - 128.0
    chroma = float(np.mean(np.sqrt(a * a + b * b)))
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    brightness = float(np.mean(gray))
    sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    is_bw = chroma < 7.0
    return round(chroma, 2), round(brightness, 1), round(sharpness, 1), is_bw


@mcp.register(
    name="detect_crop",
    description="Detekuje aktivni oblast obrazu (odstraneni cernych okraju/pillarboxu).",
    input_schema={
        "type": "object",
        "properties": {
            "input_path": {"type": "string"},
            "sample_s": {"type": "number", "default": 15.0},
        },
        "required": ["input_path"],
    },
)
def tool_detect_crop(input_path: str, sample_s: float = 15.0) -> dict[str, Any]:
    path = _safe_media_path(input_path)
    if not path.is_file():
        raise FileNotFoundError(f"Soubor nenalezen: {path}")
    info = _probe_video(path)
    crop = _detect_crop(path, sample_s)
    return {"crop": crop, "video": info}


@mcp.register(
    name="analyze_video",
    description="Analyzuje sceny pomoci PySceneDetect + OpenCV, rozlisi CB/barvu, jas, ostrost a ulozi miniatury.",
    input_schema={
        "type": "object",
        "properties": {
            "project_id": {"type": "string"},
            "input_path": {"type": "string"},
            "max_scenes": {"type": "integer", "default": 24},
            "threshold": {"type": "number", "default": 28.0},
            "min_scene_len_s": {"type": "number", "default": 2.5},
        },
        "required": ["project_id", "input_path"],
    },
)
def tool_analyze_video(
    project_id: str,
    input_path: str,
    max_scenes: int = 24,
    threshold: float = 28.0,
    min_scene_len_s: float = 2.5,
) -> dict[str, Any]:
    pid = validate_project_id(project_id)
    path = _safe_media_path(input_path)
    if not path.is_file():
        raise FileNotFoundError(f"Soubor nenalezen: {path}")

    info = _probe_video(path)
    dur_s = max(0.5, info["duration_s"])
    fps = info["fps"] if info["fps"] > 1 else 25.0
    crop = _detect_crop(path, min(20.0, dur_s * 0.25))

    # Fast downscaled scene detection via PySceneDetect
    raw_scenes: list[tuple[float, float]] = []
    try:
        video = open_video(str(path))
        sm = SceneManager()
        sm.auto_downscale = True
        sm.add_detector(ContentDetector(threshold=float(threshold), min_scene_len=max(10, int(round(min_scene_len_s * fps)))))
        sm.detect_scenes(video=video, frame_skip=2)
        for s_tc, e_tc in sm.get_scene_list():
            st = float(s_tc.get_seconds())
            en = float(e_tc.get_seconds())
            if en - st >= 0.8:
                raw_scenes.append((st, en))
    except Exception:
        raw_scenes = []

    if not raw_scenes:
        # Fallback: clean equal segments (e.g. single continuous shot)
        n_seg = min(max(1, int(round(dur_s / 45.0))), max_scenes)
        step = dur_s / n_seg
        raw_scenes = [(i * step, min(dur_s, (i + 1) * step)) for i in range(n_seg)]

    # Cap total scenes by merging evenly if too many
    if len(raw_scenes) > max_scenes:
        step = len(raw_scenes) / max_scenes
        merged: list[tuple[float, float]] = []
        for i in range(max_scenes):
            a = int(round(i * step))
            b = int(round((i + 1) * step)) - 1
            b = max(a, min(b, len(raw_scenes) - 1))
            merged.append((raw_scenes[a][0], raw_scenes[b][1]))
        raw_scenes = merged

    kf_dir = PROJECTS_DIR / pid / "keyframes"
    kf_dir.mkdir(parents=True, exist_ok=True)
    for old_kf in kf_dir.glob("scene_*.jpg"):
        old_kf.unlink(missing_ok=True)

    cx, cy, cw, ch = crop
    scenes_out: list[SceneInfo] = []
    for idx, (st, en) in enumerate(raw_scenes):
        mid = st + (en - st) * 0.5
        bgr = _extract_frame(path, mid)
        chroma = brightness = sharpness = 0.0
        is_bw = False
        kf_rel: str | None = None
        if bgr is not None:
            # Measure on active area approximation if pillarboxed
            fh, fw = bgr.shape[:2]
            sx0 = int(fw * (cx / max(1, info["width"])))
            sx1 = int(fw * ((cx + cw) / max(1, info["width"])))
            sy0 = int(fh * (cy / max(1, info["height"])))
            sy1 = int(fh * ((cy + ch) / max(1, info["height"])))
            roi = bgr[sy0:max(sy0 + 1, sy1), sx0:max(sx0 + 1, sx1)] if sx1 > sx0 + 10 and sy1 > sy0 + 10 else bgr
            chroma, brightness, sharpness, is_bw = _measure_metrics(roi)
            kf_name = f"scene_{idx:03d}.jpg"
            cv2.imwrite(str(kf_dir / kf_name), bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 86])
            kf_rel = f"keyframes/{kf_name}"
            bgr_prev = _extract_frame(path, max(st, mid - 1.0)) if (en - st) >= 2.6 else None
            bgr_next = _extract_frame(path, min(en - 0.1, mid + 1.0)) if (en - st) >= 2.6 else None
            desc = describe_scene(
                bgr_mid=bgr, bgr_prev=bgr_prev, bgr_next=bgr_next,
                is_bw=is_bw, brightness=brightness, chroma=chroma, sharpness=sharpness,
            )
        else:
            desc = {"visual_caption": "", "visual_tags": [], "faces_count": 0, "warmth": 0.0, "motion_score": 0.0}
        scenes_out.append(
            SceneInfo(
                index=idx,
                start_s=round(st, 3),
                end_s=round(en, 3),
                duration_s=round(max(0.1, en - st), 3),
                is_bw=is_bw,
                mean_chroma=chroma,
                brightness=brightness,
                sharpness=sharpness,
                keyframe_relpath=kf_rel,
                label=f"{'ČB' if is_bw else 'Barva'} · Scéna {idx + 1}",
                visual_caption=desc["visual_caption"],
                visual_tags=desc["visual_tags"],
                faces_count=desc["faces_count"],
                warmth=desc["warmth"],
                motion_score=desc["motion_score"],
            )
        )

    analysis = VideoAnalysis(
        input_path=str(path),
        duration_s=round(dur_s, 3),
        width=info["width"],
        height=info["height"],
        fps=info["fps"],
        has_audio=info["has_audio"],
        crop=crop,
        scenes=scenes_out,
        analyzed_at=time.time(),
    )
    out_file = PROJECTS_DIR / pid / "scenes.json"
    out_file.parent.mkdir(parents=True, exist_ok=True)
    out_file.write_text(analysis.model_dump_json(indent=2), encoding="utf-8")
    return analysis.model_dump()


app.include_router(mcp.router())


@app.get("/health")
def health() -> dict[str, Any]:
    vlm_url = os.environ.get("VLM_API_URL", "").strip()
    return {"status": "ok", "service": "kinolab-editor", "tools": list(mcp.tools.keys()), "vlm_configured": bool(vlm_url), "vlm_model": os.environ.get("VLM_MODEL", "")}


@mcp.register(
    name="describe_existing_scenes",
    description="Doplni automaticky vizualni popis scen (CV obličej/teplota/pohyb + volitelny VLM) do existujiciho scenes.json.",
    input_schema={"type": "object", "properties": {"project_id": {"type": "string"}}, "required": ["project_id"]},
)
def tool_describe_existing_scenes(project_id: str) -> dict[str, Any]:
    pid = validate_project_id(project_id)
    pdir = PROJECTS_DIR / pid
    scenes_file = pdir / "scenes.json"
    if not scenes_file.is_file():
        raise FileNotFoundError(f"scenes.json nenalezen: {scenes_file}")
    analysis = VideoAnalysis.model_validate_json(scenes_file.read_text(encoding="utf-8"))
    src_path = Path(analysis.input_path)
    can_read_video = src_path.is_file()

    for sc in analysis.scenes:
        bgr = None
        if sc.keyframe_relpath:
            kfp = pdir / sc.keyframe_relpath
            if kfp.is_file():
                bgr = cv2.imread(str(kfp), cv2.IMREAD_COLOR)
        if bgr is None:
            continue
        mid = sc.start_s + sc.duration_s * 0.5
        bgr_prev = _extract_frame(src_path, max(sc.start_s, mid - 1.0)) if (can_read_video and sc.duration_s >= 2.6) else None
        bgr_next = _extract_frame(src_path, min(sc.end_s - 0.1, mid + 1.0)) if (can_read_video and sc.duration_s >= 2.6) else None
        desc = describe_scene(
            bgr_mid=bgr, bgr_prev=bgr_prev, bgr_next=bgr_next,
            is_bw=sc.is_bw, brightness=sc.brightness, chroma=sc.mean_chroma, sharpness=sc.sharpness,
        )
        sc.visual_caption = desc["visual_caption"]
        sc.visual_tags = desc["visual_tags"]
        sc.faces_count = desc["faces_count"]
        sc.warmth = desc["warmth"]
        sc.motion_score = desc["motion_score"]

    scenes_file.write_text(analysis.model_dump_json(indent=2), encoding="utf-8")
    return analysis.model_dump()

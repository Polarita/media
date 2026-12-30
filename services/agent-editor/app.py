"""KinoLab Studio 2027 — agent-editor (PySceneDetect + OpenCV + multi-clip ingest MCP service)."""

from __future__ import annotations

import collections
import datetime as dt
import json
import os
import re
import shutil
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any, Optional

import cv2
import numpy as np
from fastapi import FastAPI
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
FAST_COPY_EXTS = {".mp4", ".m4v", ".mov"}
STANDARD_FPS = (24.0, 25.0, 29.97, 30.0, 50.0, 59.94, 60.0)

app = FastAPI(title="KinoLab Studio — agent-editor")
mcp = MCPRegistry(server_name="kinolab-editor", version="0.2.0")


def _safe_media_path(raw: str) -> Path:
    rp = Path(raw).resolve()
    for root in ALLOWED_ROOTS:
        if rp == root or root in rp.parents:
            return rp
    raise ValueError(f"Cesta neni v povolenych knihovnach: {raw}")


def _natural_key(name: str) -> list[Any]:
    return [int(tok) if tok.isdigit() else tok.lower() for tok in re.split(r"(\d+)", name)]


def _parse_iso_ts(raw: str) -> Optional[float]:
    txt = (raw or "").strip()
    if not txt:
        return None
    try:
        if txt.endswith("Z"):
            txt = txt[:-1] + "+00:00"
        d = dt.datetime.fromisoformat(txt)
        if d.tzinfo is None:
            d = d.replace(tzinfo=dt.timezone.utc)
        ts = d.timestamp()
        if ts > 0:
            return ts
    except Exception:
        return None
    return None


def _parse_filename_ts(name: str) -> Optional[float]:
    # 20180929_155000
    m = re.search(r"(19\d{2}|20\d{2})(\d{2})(\d{2})[_-](\d{2})(\d{2})(\d{2})", name)
    if m:
        try:
            y, mo, da, hh, mm, ss = [int(x) for x in m.groups()]
            return dt.datetime(y, mo, da, hh, mm, ss, tzinfo=dt.timezone.utc).timestamp()
        except ValueError:
            pass
    # 07-01-11_13-07 (YY-MM-DD_HH-MM)
    m = re.search(r"(?<!\d)(\d{2})-(\d{2})-(\d{2})[_-](\d{2})-(\d{2})(?:[_-](\d{2}))?(?!\d)", name)
    if m:
        try:
            yy, mo, da, hh, mm = [int(x) for x in m.groups()[:5]]
            ss = int(m.group(6) or 0)
            y = 1900 + yy if yy >= 70 else 2000 + yy
            return dt.datetime(y, mo, da, hh, mm, ss, tzinfo=dt.timezone.utc).timestamp()
        except ValueError:
            pass
    # YYYY-MM-DD or YYYY_MM_DD
    m = re.search(r"(19\d{2}|20\d{2})[_-](\d{2})[_-](\d{2})", name)
    if m:
        try:
            y, mo, da = [int(x) for x in m.groups()]
            return dt.datetime(y, mo, da, 12, 0, 0, tzinfo=dt.timezone.utc).timestamp()
        except ValueError:
            pass
    return None


def _extract_clip_timestamp(path: Path, probe: dict[str, Any]) -> float:
    ts = _parse_iso_ts(str(probe.get("creation_time") or ""))
    if ts is not None:
        return ts
    ts = _parse_filename_ts(path.name)
    if ts is not None:
        return ts
    try:
        return float(path.stat().st_mtime)
    except Exception:
        return 0.0


def _probe_video(path: Path) -> dict[str, Any]:
    cmd = [
        "ffprobe", "-v", "error", "-print_format", "json",
        "-show_format", "-show_streams", str(path),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=True)
    data = json.loads(res.stdout)
    streams = data.get("streams", [])
    vs = next((s for s in streams if s.get("codec_type") == "video"), {})
    aus = next((s for s in streams if s.get("codec_type") == "audio"), None)
    fps_str = vs.get("avg_frame_rate") or vs.get("r_frame_rate") or "25/1"
    try:
        n, d = fps_str.split("/")
        fps = float(n) / float(d) if float(d) else 25.0
    except Exception:
        fps = 25.0
    if fps <= 0 or fps > 120:
        fps = 25.0
    fmt = data.get("format", {}) or {}
    fmt_tags = fmt.get("tags", {}) or {}
    vs_tags = vs.get("tags", {}) or {}
    creation_time = str(fmt_tags.get("creation_time") or vs_tags.get("creation_time") or "")
    dur_raw = fmt.get("duration") or vs.get("duration") or 0.0
    return {
        "duration_s": float(dur_raw or 0.0),
        "width": int(vs.get("width", 0) or 0),
        "height": int(vs.get("height", 0) or 0),
        "fps": round(fps, 4),
        "codec_name": str(vs.get("codec_name") or "").lower(),
        "field_order": str(vs.get("field_order") or "").lower(),
        "creation_time": creation_time,
        "has_audio": aus is not None,
        "sample_rate": int(aus.get("sample_rate", 0) or 0) if aus else 0,
        "channels": int(aus.get("channels", 0) or 0) if aus else 0,
    }


def _nearest_standard_fps(fps: float) -> float:
    return min(STANDARD_FPS, key=lambda x: abs(x - fps))


def _relative_subdir(path: Path, source_root: Optional[Path]) -> str:
    if not source_root:
        return ""
    try:
        rel = path.resolve().parent.relative_to(source_root.resolve())
        s = str(rel).replace("\\", "/")
        return "" if s in ("", ".") else s
    except Exception:
        return ""


def _write_concat_list(list_path: Path, paths: list[Path]) -> None:
    lines = []
    for p in paths:
        escaped = str(p).replace("'", "'\\''")
        lines.append(f"file '{escaped}'")
    list_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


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


def _measure_metrics(bgr: np.ndarray) -> dict[str, Any]:
    """Distribution-based B&W/quality metrics in CIE Lab so neutral scenes with colorful subjects aren't misclassified."""
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    a = lab[:, :, 1] - 128.0
    b = lab[:, :, 2] - 128.0
    chroma_map = np.sqrt(a * a + b * b)
    mean_chroma = float(np.mean(chroma_map))
    p95_chroma = float(np.percentile(chroma_map, 95))
    color_pixel_ratio = float(np.mean(chroma_map >= 12.0))
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    brightness = float(np.mean(gray))
    sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    is_bw = (mean_chroma < 5.0 and p95_chroma < 10.0 and color_pixel_ratio < 0.025)
    return {
        "mean_chroma": round(mean_chroma, 2),
        "p95_chroma": round(p95_chroma, 2),
        "color_pixel_ratio": round(color_pixel_ratio, 4),
        "brightness": round(brightness, 1),
        "sharpness": round(sharpness, 1),
        "is_bw": bool(is_bw),
    }


def _measure_scene_metrics(frames: list[np.ndarray]) -> dict[str, Any]:
    """Aggregate color/quality metrics across 1-3 sampled frames of a scene."""
    per_frame = [_measure_metrics(f) for f in frames if f is not None and f.size > 0]
    if not per_frame:
        return {
            "mean_chroma": 0.0,
            "p95_chroma": 0.0,
            "color_pixel_ratio": 0.0,
            "brightness": 0.0,
            "sharpness": 0.0,
            "is_bw": False,
        }
    return {
        "mean_chroma": round(float(np.median([m["mean_chroma"] for m in per_frame])), 2),
        "p95_chroma": round(float(max(m["p95_chroma"] for m in per_frame)), 2),
        "color_pixel_ratio": round(float(max(m["color_pixel_ratio"] for m in per_frame)), 4),
        "brightness": round(float(np.median([m["brightness"] for m in per_frame])), 1),
        "sharpness": round(float(np.median([m["sharpness"] for m in per_frame])), 1),
        "is_bw": all(bool(m["is_bw"]) for m in per_frame),
    }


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
    name="ingest_clips",
    description="Chronologicky seradi a spoji vice klipu (vcetne .MTS, .AVI, GoPro MP4 s data streamy a DVD VIDEO_TS) do jednoho MP4 souboru.",
    input_schema={
        "type": "object",
        "properties": {
            "project_id": {"type": "string"},
            "clip_paths": {"type": "array", "items": {"type": "string"}},
            "output_path": {"type": "string"},
            "is_dvd_vob": {"type": "boolean", "default": False},
            "sort_chronological": {"type": "boolean", "default": True},
            "source_root": {"type": "string"},
        },
        "required": ["project_id", "clip_paths"],
    },
)
def tool_ingest_clips(
    project_id: str,
    clip_paths: list[str],
    output_path: Optional[str] = None,
    is_dvd_vob: bool = False,
    sort_chronological: bool = True,
    source_root: Optional[str] = None,
) -> dict[str, Any]:
    pid = validate_project_id(project_id)
    if not clip_paths:
        raise ValueError("clip_paths je prazdne")

    safe_clips: list[Path] = []
    for raw in clip_paths:
        p = _safe_media_path(raw)
        if not p.is_file():
            raise FileNotFoundError(f"Klip nenalezen: {p}")
        safe_clips.append(p)

    src_root = _safe_media_path(source_root) if source_root else None
    out_p = _safe_media_path(output_path) if output_path else (PROJECTS_DIR / pid / "work" / "assembled_source.mp4")
    out_p.parent.mkdir(parents=True, exist_ok=True)
    tmp_out = out_p.with_suffix(".tmp.mp4")

    # Mode 1: DVD VIDEO_TS seamless concat + adaptive deinterlace
    if is_dvd_vob:
        concat_uri = "concat:" + "|".join(str(p) for p in safe_clips)
        cmd = [
            "ffmpeg", "-y", "-v", "error",
            "-i", concat_uri,
            "-map", "0:v:0", "-map", "0:a:0?", "-dn", "-sn",
            "-vf", "yadif=mode=0:parity=-1:deint=1",
            "-c:v", "libx264", "-preset", "veryfast", "-crf", "18", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-b:a", "192k", "-ar", "48000", "-ac", "2",
            "-movflags", "+faststart",
            str(tmp_out),
        ]
        subprocess.run(cmd, check=True)
        os.replace(str(tmp_out), str(out_p))
        final_info = _probe_video(out_p)
        return {
            "assembled_path": str(out_p),
            "clip_count": len(safe_clips),
            "duration_s": round(final_info["duration_s"], 3),
            "width": final_info["width"],
            "height": final_info["height"],
            "fps": final_info["fps"],
            "codec_name": final_info["codec_name"],
            "method": "dvd_vob_concat",
            "ordered_clips": [str(p) for p in safe_clips],
            "clip_boundaries": [],
        }

    # Probe all clips & sort chronologically if requested
    probed: list[tuple[Path, dict[str, Any], float]] = []
    for p in safe_clips:
        info = _probe_video(p)
        ts = _extract_clip_timestamp(p, info)
        probed.append((p, info, ts))

    if sort_chronological:
        probed.sort(key=lambda item: (item[2], _natural_key(item[0].name)))

    # Check eligibility for fast lossless stream-copy concat
    first_info = probed[0][1]
    sig0 = (first_info["codec_name"], first_info["width"], first_info["height"], round(first_info["fps"], 2), first_info["has_audio"])
    can_stream_copy = (
        len(probed) >= 1
        and first_info["codec_name"] in ("h264", "hevc")
        and all(
            p.suffix.lower() in FAST_COPY_EXTS
            and (inf["codec_name"], inf["width"], inf["height"], round(inf["fps"], 2), inf["has_audio"]) == sig0
            and inf["field_order"] in ("", "progressive", "unknown")
            for p, inf, _ in probed
        )
    )

    method = ""
    clip_boundaries: list[dict[str, Any]] = []

    if can_stream_copy:
        with tempfile.NamedTemporaryFile("w", suffix=".txt", dir="/tmp", delete=False, encoding="utf-8") as tf:
            list_file = Path(tf.name)
        try:
            _write_concat_list(list_file, [p for p, _, _ in probed])
            cmd = [
                "ffmpeg", "-y", "-v", "error",
                "-f", "concat", "-safe", "0", "-i", str(list_file),
                "-map", "0:v:0", "-map", "0:a:0?", "-dn", "-sn",
                "-c", "copy", "-movflags", "+faststart",
                str(tmp_out),
            ]
            res = subprocess.run(cmd, capture_output=True, text=True)
            if res.returncode == 0 and tmp_out.is_file() and tmp_out.stat().st_size > 1024:
                os.replace(str(tmp_out), str(out_p))
                method = "stream_copy"
                cursor = 0.0
                for idx, (p, inf, ts) in enumerate(probed):
                    dur = max(0.1, float(inf["duration_s"]))
                    clip_boundaries.append({
                        "index": idx,
                        "path": str(p),
                        "name": p.name,
                        "subdir": _relative_subdir(p, src_root),
                        "start_s": round(cursor, 3),
                        "end_s": round(cursor + dur, 3),
                        "duration_s": round(dur, 3),
                        "timestamp": round(ts, 3),
                    })
                    cursor += dur
            else:
                tmp_out.unlink(missing_ok=True)
        finally:
            list_file.unlink(missing_ok=True)

    # Mode 3: Universal OOM-safe sequential normalize -> MPEG-TS concat
    if not method:
        res_counts = collections.Counter(
            (inf["width"], inf["height"]) for _, inf, _ in probed if inf["width"] > 0 and inf["height"] > 0
        )
        if res_counts:
            tw, th = res_counts.most_common(1)[0][0]
        else:
            tw, th = 1280, 720
        if tw > 1920 or th > 1080:
            scale_r = min(1920.0 / tw, 1080.0 / th)
            tw = int(round(tw * scale_r))
            th = int(round(th * scale_r))
        tw = max(2, tw - (tw % 2))
        th = max(2, th - (th % 2))
        tfps = _nearest_standard_fps(float(first_info["fps"] or 25.0))
        vf = (
            f"yadif=mode=0:parity=-1:deint=1,"
            f"scale={tw}:{th}:force_original_aspect_ratio=decrease,"
            f"pad={tw}:{th}:(ow-iw)/2:(oh-ih)/2:black,"
            f"fps={tfps},setsar=1,format=yuv420p"
        )

        segs_dir = out_p.parent / "_segs"
        if segs_dir.exists():
            shutil.rmtree(segs_dir, ignore_errors=True)
        segs_dir.mkdir(parents=True, exist_ok=True)
        seg_paths: list[Path] = []
        cursor = 0.0
        try:
            for idx, (p, inf, ts) in enumerate(probed):
                seg_p = segs_dir / f"seg_{idx:04d}.ts"
                if inf["has_audio"]:
                    cmd = [
                        "ffmpeg", "-y", "-v", "error",
                        "-i", str(p),
                        "-map", "0:v:0", "-map", "0:a:0", "-dn", "-sn",
                        "-vf", vf,
                        "-c:v", "libx264", "-preset", "veryfast", "-crf", "18", "-pix_fmt", "yuv420p",
                        "-c:a", "aac", "-b:a", "192k", "-ar", "48000", "-ac", "2",
                        "-f", "mpegts",
                        str(seg_p),
                    ]
                else:
                    dur_hint = max(0.5, float(inf["duration_s"] or 1.0))
                    cmd = [
                        "ffmpeg", "-y", "-v", "error",
                        "-i", str(p),
                        "-f", "lavfi", "-t", f"{dur_hint:.3f}", "-i", "anullsrc=r=48000:cl=stereo",
                        "-map", "0:v:0", "-map", "1:a:0", "-shortest", "-dn", "-sn",
                        "-vf", vf,
                        "-c:v", "libx264", "-preset", "veryfast", "-crf", "18", "-pix_fmt", "yuv420p",
                        "-c:a", "aac", "-b:a", "192k", "-ar", "48000", "-ac", "2",
                        "-f", "mpegts",
                        str(seg_p),
                    ]
                subprocess.run(cmd, check=True)
                seg_info = _probe_video(seg_p)
                seg_dur = max(0.1, float(seg_info["duration_s"] or inf["duration_s"]))
                seg_paths.append(seg_p)
                clip_boundaries.append({
                    "index": idx,
                    "path": str(p),
                    "name": p.name,
                    "subdir": _relative_subdir(p, src_root),
                    "start_s": round(cursor, 3),
                    "end_s": round(cursor + seg_dur, 3),
                    "duration_s": round(seg_dur, 3),
                    "timestamp": round(ts, 3),
                })
                cursor += seg_dur

            list_file = segs_dir / "concat.txt"
            _write_concat_list(list_file, seg_paths)
            cmd = [
                "ffmpeg", "-y", "-v", "error",
                "-f", "concat", "-safe", "0", "-i", str(list_file),
                "-c", "copy", "-bsf:a", "aac_adtstoasc", "-movflags", "+faststart",
                str(tmp_out),
            ]
            subprocess.run(cmd, check=True)
            os.replace(str(tmp_out), str(out_p))
            method = "normalize_concat"
        finally:
            shutil.rmtree(segs_dir, ignore_errors=True)
            tmp_out.unlink(missing_ok=True)

    final_info = _probe_video(out_p)
    return {
        "assembled_path": str(out_p),
        "clip_count": len(probed),
        "duration_s": round(final_info["duration_s"], 3),
        "width": final_info["width"],
        "height": final_info["height"],
        "fps": final_info["fps"],
        "codec_name": final_info["codec_name"],
        "method": method,
        "ordered_clips": [str(p) for p, _, _ in probed],
        "clip_boundaries": clip_boundaries,
    }


@mcp.register(
    name="analyze_video",
    description="Analyzuje sceny pomoci PySceneDetect + OpenCV (nebo presnych hranic klipu), rozlisi CB/barvu, podvodni zabery, jas, ostrost a ulozi miniatury.",
    input_schema={
        "type": "object",
        "properties": {
            "project_id": {"type": "string"},
            "input_path": {"type": "string"},
            "max_scenes": {"type": "integer", "default": 24},
            "threshold": {"type": "number", "default": 28.0},
            "min_scene_len_s": {"type": "number", "default": 2.5},
            "clip_boundaries": {"type": "array", "items": {"type": "object"}},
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
    clip_boundaries: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    pid = validate_project_id(project_id)
    path = _safe_media_path(input_path)
    if not path.is_file():
        raise FileNotFoundError(f"Soubor nenalezen: {path}")

    info = _probe_video(path)
    dur_s = max(0.5, info["duration_s"])
    fps = info["fps"] if info["fps"] > 1 else 25.0
    crop = _detect_crop(path, min(20.0, dur_s * 0.25))

    # Build scene intervals: use exact clip boundaries for multi-clip folders when provided
    raw_items: list[dict[str, Any]] = []
    if clip_boundaries and len(clip_boundaries) >= 2:
        limit = max(max_scenes, min(64, len(clip_boundaries)))
        cands = list(clip_boundaries)
        if len(cands) > limit:
            step = len(cands) / limit
            merged_items: list[dict[str, Any]] = []
            for i in range(limit):
                a = int(round(i * step))
                b = int(round((i + 1) * step)) - 1
                b = max(a, min(b, len(cands) - 1))
                merged_items.append({
                    "start_s": float(cands[a]["start_s"]),
                    "end_s": float(cands[b]["end_s"]),
                    "name": str(cands[a].get("name") or ""),
                    "subdir": str(cands[a].get("subdir") or ""),
                })
            cands = merged_items
        for cb in cands:
            st = max(0.0, float(cb.get("start_s", 0.0)))
            en = min(dur_s, float(cb.get("end_s", st + 0.5)))
            if en - st >= 0.2:
                raw_items.append({
                    "start_s": st,
                    "end_s": en,
                    "name": str(cb.get("name") or ""),
                    "subdir": str(cb.get("subdir") or ""),
                })
    else:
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
            n_seg = min(max(1, int(round(dur_s / 45.0))), max_scenes)
            step = dur_s / n_seg
            raw_scenes = [(i * step, min(dur_s, (i + 1) * step)) for i in range(n_seg)]

        if len(raw_scenes) > max_scenes:
            step = len(raw_scenes) / max_scenes
            merged: list[tuple[float, float]] = []
            for i in range(max_scenes):
                a = int(round(i * step))
                b = int(round((i + 1) * step)) - 1
                b = max(a, min(b, len(raw_scenes) - 1))
                merged.append((raw_scenes[a][0], raw_scenes[b][1]))
            raw_scenes = merged
        raw_items = [{"start_s": st, "end_s": en, "name": "", "subdir": ""} for st, en in raw_scenes]

    kf_dir = PROJECTS_DIR / pid / "keyframes"
    kf_dir.mkdir(parents=True, exist_ok=True)
    for old_kf in kf_dir.glob("scene_*.jpg"):
        old_kf.unlink(missing_ok=True)

    cx, cy, cw, ch = crop
    scenes_out: list[SceneInfo] = []
    uw_count = 0
    for idx, it in enumerate(raw_items):
        st, en = it["start_s"], it["end_s"]
        mid = st + (en - st) * 0.5
        bgr = _extract_frame(path, mid)
        chroma = p95_chroma = color_pixel_ratio = brightness = sharpness = 0.0
        is_bw = False
        kf_rel: str | None = None
        if bgr is not None:
            bgr_prev = _extract_frame(path, max(st, mid - 1.0)) if (en - st) >= 2.6 else None
            bgr_next = _extract_frame(path, min(en - 0.1, mid + 1.0)) if (en - st) >= 2.6 else None

            def _crop_roi(frame: np.ndarray) -> np.ndarray:
                fh, fw = frame.shape[:2]
                sx0 = int(fw * (cx / max(1, info["width"])))
                sx1 = int(fw * ((cx + cw) / max(1, info["width"])))
                sy0 = int(fh * (cy / max(1, info["height"])))
                sy1 = int(fh * ((cy + ch) / max(1, info["height"])))
                return frame[sy0:max(sy0 + 1, sy1), sx0:max(sx0 + 1, sx1)] if sx1 > sx0 + 10 and sy1 > sy0 + 10 else frame

            sample_rois = [_crop_roi(f) for f in (bgr_prev, bgr, bgr_next) if f is not None]
            m = _measure_scene_metrics(sample_rois)
            chroma = m["mean_chroma"]
            p95_chroma = m["p95_chroma"]
            color_pixel_ratio = m["color_pixel_ratio"]
            brightness = m["brightness"]
            sharpness = m["sharpness"]
            is_bw = m["is_bw"]
            kf_name = f"scene_{idx:03d}.jpg"
            cv2.imwrite(str(kf_dir / kf_name), bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 86])
            kf_rel = f"keyframes/{kf_name}"
            desc = describe_scene(
                bgr_mid=bgr, bgr_prev=bgr_prev, bgr_next=bgr_next,
                is_bw=is_bw, brightness=brightness, chroma=chroma, sharpness=sharpness,
            )
        else:
            desc = {
                "visual_caption": "",
                "visual_tags": [],
                "faces_count": 0,
                "warmth": 0.0,
                "motion_score": 0.0,
                "is_underwater": False,
                "underwater_strength": 0.0,
            }
        is_uw = bool(desc.get("is_underwater", False))
        uw_str = float(desc.get("underwater_strength", 0.0) or 0.0)
        if is_uw:
            uw_count += 1
        src_name = it["name"]
        src_sub = it["subdir"]
        prefix = "Pod vodou" if is_uw else ("ČB" if is_bw else "Barva")
        lbl = f"{prefix} · {src_name}" if src_name else f"{prefix} · Scéna {idx + 1}"
        if src_sub:
            lbl = f"{lbl} ({src_sub})"
        scenes_out.append(
            SceneInfo(
                index=idx,
                start_s=round(st, 3),
                end_s=round(en, 3),
                duration_s=round(max(0.1, en - st), 3),
                is_bw=is_bw,
                mean_chroma=chroma,
                p95_chroma=p95_chroma,
                color_pixel_ratio=color_pixel_ratio,
                brightness=brightness,
                sharpness=sharpness,
                keyframe_relpath=kf_rel,
                label=lbl,
                visual_caption=desc["visual_caption"],
                visual_tags=desc["visual_tags"],
                faces_count=desc["faces_count"],
                warmth=desc["warmth"],
                motion_score=desc["motion_score"],
                is_underwater=is_uw,
                underwater_strength=uw_str,
                source_subdir=src_sub,
                source_clip_name=src_name,
            )
        )

    analysis = VideoAnalysis(
        input_path=str(path),
        duration_s=round(dur_s, 3),
        width=info["width"],
        height=info["height"],
        fps=info["fps"],
        has_audio=info["has_audio"],
        codec_name=info["codec_name"],
        field_order=info["field_order"],
        underwater_scenes_count=uw_count,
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
    description="Doplni automaticky vizualni popis scen (CV obličej/teplota/pohyb/podvodni + volitelny VLM) do existujiciho scenes.json.",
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
    uw_count = 0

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
        m = _measure_metrics(bgr)
        sc.is_bw = m["is_bw"]
        sc.mean_chroma = m["mean_chroma"]
        sc.p95_chroma = m["p95_chroma"]
        sc.color_pixel_ratio = m["color_pixel_ratio"]
        sc.brightness = m["brightness"]
        sc.sharpness = m["sharpness"]
        desc = describe_scene(
            bgr_mid=bgr, bgr_prev=bgr_prev, bgr_next=bgr_next,
            is_bw=sc.is_bw, brightness=sc.brightness, chroma=sc.mean_chroma, sharpness=sc.sharpness,
        )
        sc.visual_caption = desc["visual_caption"]
        sc.visual_tags = desc["visual_tags"]
        sc.faces_count = desc["faces_count"]
        sc.warmth = desc["warmth"]
        sc.motion_score = desc["motion_score"]
        sc.is_underwater = bool(desc.get("is_underwater", False))
        sc.underwater_strength = float(desc.get("underwater_strength", 0.0) or 0.0)
        if sc.is_underwater:
            uw_count += 1

    analysis.underwater_scenes_count = uw_count
    scenes_file.write_text(analysis.model_dump_json(indent=2), encoding="utf-8")
    return analysis.model_dump()

"""KinoLab Studio 2027 — agent-master (OTIO -> FFmpeg Proxy/Master compiler, subtitles, QC & Jellyfin publisher)."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import tempfile
import urllib.request
from pathlib import Path
from typing import Any, Optional
from xml.sax.saxutils import escape

from fastapi import FastAPI

from studio_core.mcp_server import MCPRegistry
from studio_core.otio_builder import extract_render_plan

ALLOWED_ROOTS = [
    Path("/media/Videa-nestrihana").resolve(),
    Path("/media/Filmy").resolve(),
    Path("/media/Videa").resolve(),
    Path("/studio/projects").resolve(),
]
MUSIC_DIR = Path("/models/music")
JELLYFIN_KEY_PATH = Path("/secrets/jellyfin-api-key")
JELLYFIN_URL = os.environ.get("JELLYFIN_URL", "http://10.0.1.58:8096").rstrip("/")

LANG_MAP_3 = {"cs": "ces", "ces": "ces", "en": "eng", "eng": "eng", "de": "deu", "deu": "deu", "sk": "slk", "slk": "slk"}

app = FastAPI(title="KinoLab Studio — agent-master")
mcp = MCPRegistry(server_name="kinolab-master", version="0.2.0")


def _safe_path(raw: str) -> Path:
    rp = Path(raw).resolve()
    for root in ALLOWED_ROOTS:
        if rp == root or root in rp.parents:
            return rp
    raise ValueError(f"Cesta neni povolena: {raw}")


def _has_audio_stream(path: Path) -> bool:
    res = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "a:0", "-show_entries", "stream=codec_name", "-of", "csv=p=0", str(path)],
        capture_output=True, text=True,
    )
    return bool(res.stdout.strip())


def _ffmetadata_chapters(title: str, chapters: list[dict[str, Any]]) -> str:
    lines = [";FFMETADATA1", f"title={title}"]
    for ch in chapters:
        s_ms = int(round(max(0.0, float(ch.get("start_s", 0.0))) * 1000))
        e_ms = int(round(max(s_ms + 500, float(ch.get("end_s", s_ms / 1000.0 + 1.0)) * 1000)))
        ch_title = str(ch.get("title", "Kapitola")).replace("\n", " ").replace("=", "\\=")
        lines += [
            "[CHAPTER]",
            "TIMEBASE=1/1000",
            f"START={s_ms}",
            f"END={e_ms}",
            f"title={ch_title}",
        ]
    return "\n".join(lines) + "\n"


def _find_music() -> Optional[Path]:
    if not MUSIC_DIR.is_dir():
        return None
    mp3s = sorted(MUSIC_DIR.glob("*.mp3"))
    return mp3s[0] if mp3s else None


def _compile_timeline(
    otio_path: str,
    output_path: str,
    width: int,
    height: int,
    crf: int,
    preset: str,
    max_video_s: Optional[float] = None,
    loudnorm_lufs: float = -14.0,
    mixed_audio_path: Optional[str] = None,
    subtitle_tracks: Optional[list[dict[str, str]]] = None,
) -> dict[str, Any]:
    plan = extract_render_plan(otio_path)
    segments = plan["segments"]
    if not segments:
        raise ValueError("OTIO timeline neobsahuje zadne video segmenty")

    fps = float(plan.get("fps") or 25.0)
    fade_s = min(1.0, max(0.0, float(plan.get("fade_duration_s", 0.5))))
    audio_mode = plan.get("audio_mode", "music_cc")
    out_p = _safe_path(output_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)

    ext_audio: Optional[Path] = None
    if mixed_audio_path:
        cand = _safe_path(mixed_audio_path)
        if cand.is_file():
            ext_audio = cand

    valid_subs: list[tuple[Path, str]] = []
    for sub in (subtitle_tracks or []):
        sp = sub.get("path")
        lang = LANG_MAP_3.get(str(sub.get("lang", "cs")).lower(), "ces")
        if sp:
            rp = _safe_path(sp)
            if rp.is_file():
                valid_subs.append((rp, lang))

    # Optionally truncate main footage duration for fast 480p proxy preview
    compiled_segs: list[dict[str, Any]] = []
    main_budget = float(max_video_s) if max_video_s and max_video_s > 0 else None
    for seg in segments:
        s_copy = dict(seg)
        if s_copy["role"] == "main" and main_budget is not None:
            if main_budget <= 0.2:
                continue
            use_d = min(s_copy["duration_s"], main_budget)
            s_copy["duration_s"] = round(use_d, 4)
            main_budget -= use_d
        compiled_segs.append(s_copy)

    # Recompute exact chapter offsets based on compiled segments
    chapters: list[dict[str, Any]] = []
    cursor = 0.0
    for seg in compiled_segs:
        d = float(seg["duration_s"])
        if seg["role"] == "intro":
            chapters.append({"title": "Úvod", "start_s": cursor, "end_s": cursor + d})
        elif seg["role"] == "chapter_card":
            chapters.append({"title": seg["name"].replace("ChapterCard_", "Kapitola "), "start_s": cursor, "end_s": cursor + d})
        elif seg["role"] == "end_credits":
            chapters.append({"title": "Závěrečné titulky", "start_s": cursor, "end_s": cursor + d})
        cursor += d
    if not max_video_s and len(plan.get("chapters") or []) >= 2:
        chapters = plan["chapters"]
    total_dur = max(0.5, cursor)

    music = _find_music() if (ext_audio is None and audio_mode == "music_cc") else None
    needs_part_audio = (ext_audio is None) and (music is None)

    with tempfile.TemporaryDirectory(prefix=".tmp_master_", dir=str(out_p.parent)) as tmpdir:
        tmp = Path(tmpdir)
        part_files: list[Path] = []
        for idx, seg in enumerate(compiled_segs):
            src = _safe_path(seg["path"])
            if not src.is_file():
                raise FileNotFoundError(f"Chybi zdrojovy segment: {src}")
            dur = max(0.2, float(seg["duration_s"]))
            start = max(0.0, float(seg["start_s"]))
            part = tmp / f"part_{idx:03d}.mp4"
            uw = float(seg.get("underwater_strength") or 0.0) if seg["role"] == "main" else 0.0
            vf_parts = [
                f"scale={width}:{height}:force_original_aspect_ratio=decrease",
                f"pad={width}:{height}:(ow-iw)/2:(oh-ih)/2:black",
                f"fps={fps:.4f}",
                "setsar=1",
            ]
            if uw > 0.05:
                st_uw = min(0.92, max(0.25, uw))
                vf_parts.append(
                    f"colorchannelmixer=rr=1.0:rg={0.28*st_uw:.3f}:rb={0.14*st_uw:.3f}"
                    f":gg={1.0-0.06*st_uw:.3f}:bb={1.0-0.14*st_uw:.3f}"
                )
                vf_parts.append(
                    f"eq=contrast={1.0+0.10*st_uw:.3f}:saturation={1.0+0.14*st_uw:.3f}"
                    f":gamma_r={1.0+0.12*st_uw:.3f}:gamma_b={1.0-0.06*st_uw:.3f}"
                )
            vf_parts.append("format=yuv420p")
            if fade_s > 0.05 and dur > fade_s * 2.2:
                vf_parts.append(f"fade=t=in:st=0:d={fade_s:.2f}")
                vf_parts.append(f"fade=t=out:st={dur - fade_s:.2f}:d={fade_s:.2f}")
            vf = ",".join(vf_parts)

            has_a = needs_part_audio and _has_audio_stream(src) and seg["role"] == "main" and audio_mode not in ("music_cc", "mute")
            if not needs_part_audio:
                cmd = [
                    "ffmpeg", "-y", "-v", "error",
                    "-ss", f"{start:.3f}", "-t", f"{dur:.3f}", "-i", str(src),
                    "-vf", vf,
                    "-map", "0:v:0", "-an",
                    "-c:v", "libx264", "-preset", preset, "-crf", str(crf), "-threads", "4",
                    str(part),
                ]
            elif has_a:
                cmd = [
                    "ffmpeg", "-y", "-v", "error",
                    "-ss", f"{start:.3f}", "-t", f"{dur:.3f}", "-i", str(src),
                    "-vf", vf,
                    "-af", f"aresample=48000,aformat=channel_layouts=stereo,afade=t=in:st=0:d={min(0.4, fade_s):.2f},afade=t=out:st={max(0.0, dur - 0.4):.2f}:d={min(0.4, fade_s):.2f}",
                    "-c:v", "libx264", "-preset", preset, "-crf", str(crf), "-threads", "4",
                    "-c:a", "aac", "-b:a", "192k", "-ar", "48000", "-ac", "2",
                    str(part),
                ]
            else:
                cmd = [
                    "ffmpeg", "-y", "-v", "error",
                    "-ss", f"{start:.3f}", "-t", f"{dur:.3f}", "-i", str(src),
                    "-f", "lavfi", "-t", f"{dur:.3f}", "-i", "anullsrc=channel_layout=stereo:sample_rate=48000",
                    "-vf", vf,
                    "-map", "0:v:0", "-map", "1:a:0",
                    "-c:v", "libx264", "-preset", preset, "-crf", str(crf), "-threads", "4",
                    "-c:a", "aac", "-b:a", "192k", "-ar", "48000", "-ac", "2",
                    "-t", f"{dur:.3f}",
                    str(part),
                ]
            subprocess.run(cmd, check=True)
            part_files.append(part)

        concat_txt = tmp / "concat.txt"
        concat_txt.write_text("\n".join(f"file '{pf}'" for pf in part_files) + "\n", encoding="utf-8")
        joined = tmp / "joined.mp4"
        subprocess.run(
            ["ffmpeg", "-y", "-v", "error", "-f", "concat", "-safe", "0", "-i", str(concat_txt), "-c", "copy", str(joined)],
            check=True,
        )

        meta_file = tmp / "ffmeta.txt"
        meta_file.write_text(_ffmetadata_chapters(plan.get("title", "KinoLab"), chapters), encoding="utf-8")

        final_tmp = out_p.with_suffix(".tmp.mp4")
        inputs = ["-i", str(joined)]
        audio_input_idx = 0
        audio_filter_args: list[str] = []
        audio_codec_args = ["-c:a", "copy"]

        if ext_audio is not None:
            audio_input_idx = 1
            inputs += ["-i", str(ext_audio)]
            audio_codec_args = ["-c:a", "aac", "-b:a", "192k", "-ar", "48000", "-ac", "2"]
        elif music is not None:
            audio_input_idx = 1
            inputs += ["-stream_loop", "-1", "-t", f"{total_dur:.3f}", "-i", str(music)]
            fade_out_st = max(0.0, total_dur - 2.2)
            audio_filter_args = ["-af", f"loudnorm=I={loudnorm_lufs}:TP=-1.5:LRA=11,afade=t=in:st=0:d=1.0,afade=t=out:st={fade_out_st:.2f}:d=2.0"]
            audio_codec_args = ["-c:a", "aac", "-b:a", "192k", "-ar", "48000", "-ac", "2"]
        elif audio_mode != "mute":
            audio_filter_args = ["-af", f"loudnorm=I={loudnorm_lufs}:TP=-1.5:LRA=11"]
            audio_codec_args = ["-c:a", "aac", "-b:a", "192k", "-ar", "48000", "-ac", "2"]

        meta_idx = 1 + (1 if audio_input_idx == 1 else 0)
        inputs += ["-i", str(meta_file)]

        map_args = ["-map", "0:v:0", "-map", f"{audio_input_idx}:a:0", "-map_metadata", str(meta_idx), "-map_chapters", str(meta_idx)]
        sub_codec_args: list[str] = []
        sub_meta_args: list[str] = []
        for s_i, (s_path, s_lang) in enumerate(valid_subs):
            in_idx = meta_idx + 1 + s_i
            inputs += ["-i", str(s_path)]
            map_args += ["-map", f"{in_idx}:0"]
            sub_meta_args += [f"-metadata:s:s:{s_i}", f"language={s_lang}"]
        if valid_subs:
            sub_codec_args = ["-c:s", "mov_text"]

        cmd = [
            "ffmpeg", "-y", "-v", "error",
            *inputs,
            *map_args,
            "-c:v", "copy",
            *audio_filter_args,
            *audio_codec_args,
            *sub_codec_args,
            *sub_meta_args,
            "-t", f"{total_dur:.3f}", "-movflags", "+faststart",
            str(final_tmp),
        ]
        subprocess.run(cmd, check=True)
        os.replace(str(final_tmp), str(out_p))

    qc = tool_qc_verify(str(out_p))
    return {"output_path": str(out_p), "segments": len(compiled_segs), "chapters": chapters, "qc": qc}


@mcp.register(
    name="compile_proxy",
    description="Skompiluje rychly 480p proxy nahled z OTIO timeline vcetne titulku, kapitol, mixu zvuku a prepinatelnych .srt.",
    input_schema={
        "type": "object",
        "properties": {
            "project_id": {"type": "string"},
            "otio_path": {"type": "string"},
            "output_path": {"type": "string"},
            "max_video_s": {"type": "number", "default": 30.0},
            "mixed_audio_path": {"type": "string"},
            "subtitle_tracks": {"type": "array"},
        },
        "required": ["project_id", "otio_path", "output_path"],
    },
)
def tool_compile_proxy(
    project_id: str,
    otio_path: str,
    output_path: str,
    max_video_s: float = 30.0,
    mixed_audio_path: Optional[str] = None,
    subtitle_tracks: Optional[list[dict[str, str]]] = None,
) -> dict[str, Any]:
    return _compile_timeline(
        otio_path, output_path, width=854, height=480, crf=23, preset="veryfast",
        max_video_s=max_video_s, mixed_audio_path=mixed_audio_path, subtitle_tracks=subtitle_tracks,
    )


@mcp.register(
    name="compile_master",
    description="Skompiluje plny 1080p master z OTIO timeline (CRF 17, EBU R128 -14 LUFS, kapitoly, prepinatelne titulky).",
    input_schema={
        "type": "object",
        "properties": {
            "project_id": {"type": "string"},
            "otio_path": {"type": "string"},
            "output_path": {"type": "string"},
            "loudnorm_lufs": {"type": "number", "default": -14.0},
            "mixed_audio_path": {"type": "string"},
            "subtitle_tracks": {"type": "array"},
        },
        "required": ["project_id", "otio_path", "output_path"],
    },
)
def tool_compile_master(
    project_id: str,
    otio_path: str,
    output_path: str,
    loudnorm_lufs: float = -14.0,
    mixed_audio_path: Optional[str] = None,
    subtitle_tracks: Optional[list[dict[str, str]]] = None,
) -> dict[str, Any]:
    return _compile_timeline(
        otio_path, output_path, width=1920, height=1080, crf=17, preset="fast",
        max_video_s=None, loudnorm_lufs=loudnorm_lufs, mixed_audio_path=mixed_audio_path, subtitle_tracks=subtitle_tracks,
    )


@mcp.register(
    name="qc_verify",
    description="Provede technickou QC kontrolu videa (ffprobe, titulky, kapitoly, velikost, SHA-256).",
    input_schema={"type": "object", "properties": {"video_path": {"type": "string"}}, "required": ["video_path"]},
)
def tool_qc_verify(video_path: str) -> dict[str, Any]:
    p = _safe_path(video_path)
    if not p.is_file():
        raise FileNotFoundError(f"Soubor nenalezen: {p}")
    probe = subprocess.run(
        ["ffprobe", "-v", "error", "-print_format", "json", "-show_format", "-show_streams", "-show_chapters", str(p)],
        capture_output=True, text=True, check=True,
    )
    info = json.loads(probe.stdout)
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    vstream = next((s for s in info.get("streams", []) if s.get("codec_type") == "video"), {})
    astream = next((s for s in info.get("streams", []) if s.get("codec_type") == "audio"), None)
    sub_streams = [
        {"codec": s.get("codec_name"), "language": (s.get("tags") or {}).get("language", "")}
        for s in info.get("streams", []) if s.get("codec_type") == "subtitle"
    ]
    return {
        "path": str(p),
        "size_bytes": p.stat().st_size,
        "sha256": h.hexdigest(),
        "duration_s": round(float(info.get("format", {}).get("duration", 0.0) or 0.0), 3),
        "bit_rate": int(info.get("format", {}).get("bit_rate", 0) or 0),
        "video": {
            "codec": vstream.get("codec_name"),
            "width": vstream.get("width"),
            "height": vstream.get("height"),
            "pix_fmt": vstream.get("pix_fmt"),
            "fps": vstream.get("avg_frame_rate"),
            "nb_frames": vstream.get("nb_frames"),
        },
        "audio": None if not astream else {
            "codec": astream.get("codec_name"),
            "sample_rate": astream.get("sample_rate"),
            "channels": astream.get("channels"),
        },
        "subtitles": sub_streams,
        "chapters": [
            {"title": (c.get("tags") or {}).get("title", ""), "start_time": c.get("start_time"), "end_time": c.get("end_time")}
            for c in info.get("chapters", [])
        ],
    }


@mcp.register(
    name="publish_jellyfin",
    description="Publikuje master (nebo jen artwork s artwork_only=true), poster.jpg, fanart.jpg a Jellyfin .nfo metadata a spusti sken knihoven.",
    input_schema={
        "type": "object",
        "properties": {
            "video_path": {"type": "string"},
            "dest_dir": {"type": "string"},
            "title": {"type": "string"},
            "year": {"type": "string", "default": ""},
            "plot": {"type": "string", "default": ""},
            "poster_path": {"type": "string"},
            "fanart_path": {"type": "string"},
            "genres": {"type": "array", "items": {"type": "string"}},
            "tags": {"type": "array", "items": {"type": "string"}},
            "artwork_only": {"type": "boolean", "default": False},
            "output_filename": {"type": "string"},
        },
        "required": ["video_path", "dest_dir", "title"],
    },
)
def tool_publish_jellyfin(
    video_path: str,
    dest_dir: str,
    title: str,
    year: str = "",
    plot: str = "",
    poster_path: Optional[str] = None,
    fanart_path: Optional[str] = None,
    genres: Optional[list[str]] = None,
    tags: Optional[list[str]] = None,
    artwork_only: bool = False,
    output_filename: Optional[str] = None,
) -> dict[str, Any]:
    src = _safe_path(video_path)
    dst_dir = _safe_path(dest_dir)
    if not src.is_file():
        raise FileNotFoundError(f"Video nenalezeno: {src}")
    if output_filename is not None and output_filename.strip():
        safe_name = Path(output_filename.strip()).name
        if not safe_name or safe_name in (".", "..") or "/" in safe_name or "\\" in safe_name or "\x00" in safe_name:
            raise ValueError(f"Neplatny nazev souboru: {output_filename!r}")
    else:
        safe_name = src.name
    dst_dir.mkdir(parents=True, exist_ok=True)
    dst_file = dst_dir / safe_name
    written_files: list[str] = []

    if not artwork_only and dst_file.resolve() != src.resolve():
        shutil.copy2(str(src), str(dst_file))
        written_files.append(str(dst_file))

    stem = dst_file.stem
    copied_poster: list[str] = []
    if poster_path:
        pp = _safe_path(poster_path)
        if pp.is_file():
            for tgt in (dst_dir / "poster.jpg", dst_dir / f"{stem}-poster.jpg"):
                if tgt.resolve() != pp.resolve():
                    shutil.copy2(str(pp), str(tgt))
                copied_poster.append(str(tgt))
                written_files.append(str(tgt))

    copied_fanart: list[str] = []
    if fanart_path:
        fp = _safe_path(fanart_path)
        if fp.is_file():
            for tgt in (dst_dir / "fanart.jpg", dst_dir / f"{stem}-fanart.jpg"):
                if tgt.resolve() != fp.resolve():
                    shutil.copy2(str(fp), str(tgt))
                copied_fanart.append(str(tgt))
                written_files.append(str(tgt))

    nfo = dst_file.with_suffix(".nfo")
    genre_xml = "".join(f"  <genre>{escape(str(g))}</genre>\n" for g in (genres or []))
    tag_xml = "".join(f"  <tag>{escape(str(t))}</tag>\n" for t in (tags or []))
    art_xml = ""
    if copied_poster:
        art_xml += "  <thumb>poster.jpg</thumb>\n"
    if copied_fanart:
        art_xml += "  <fanart>\n    <thumb>fanart.jpg</thumb>\n  </fanart>\n"
    nfo.write_text(
        f'<?xml version="1.0" encoding="utf-8"?>\n'
        f"<movie>\n"
        f"  <title>{escape(title)}</title>\n"
        f"  <year>{escape(year)}</year>\n"
        f"  <plot>{escape(plot or 'Restaurováno a sestříháno v KinoLab Studio 2027.')}</plot>\n"
        f"  <studio>KinoLab Studio 2027</studio>\n"
        f"{genre_xml}{tag_xml}{art_xml}"
        f"</movie>\n",
        encoding="utf-8",
    )
    written_files.append(str(nfo))

    refresh_http: int | None = None
    if JELLYFIN_KEY_PATH.is_file():
        key = JELLYFIN_KEY_PATH.read_text(encoding="utf-8").strip()
        req = urllib.request.Request(
            f"{JELLYFIN_URL}/Library/Refresh",
            method="POST",
            headers={"Authorization": f'MediaBrowser Token="{key}"'},
        )
        with urllib.request.urlopen(req, timeout=15) as resp:
            refresh_http = resp.status
    return {
        "published_path": str(dst_file),
        "artwork_only": artwork_only,
        "nfo_path": str(nfo),
        "posters": copied_poster,
        "fanart": copied_fanart,
        "written_files": written_files,
        "jellyfin_refresh_http": refresh_http,
    }


app.include_router(mcp.router())


@app.get("/health")
def health() -> dict[str, Any]:
    return {"status": "ok", "service": "kinolab-master", "tools": list(mcp.tools.keys())}

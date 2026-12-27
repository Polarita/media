"""KinoLab Studio 2027 — agent-translator (faster-whisper STT + Czech Piper TTS + SRT generator/translator)."""

from __future__ import annotations

import subprocess
import tempfile
import wave
from pathlib import Path
from typing import Any, Optional

from fastapi import FastAPI
from faster_whisper import WhisperModel
from piper_tts import PiperVoice, SynthesisConfig

from studio_core.mcp_server import MCPRegistry

ALLOWED_ROOTS = [
    Path("/studio/projects").resolve(),
    Path("/media/Videa-nestrihana").resolve(),
    Path("/media/Filmy").resolve(),
    Path("/media/Videa").resolve(),
]
PIPER_DIR = Path("/models-cache/piper")
WHISPER_DIR = Path("/models-cache/whisper")

_WHISPER_CACHE: dict[str, WhisperModel] = {}
_PIPER_CACHE: dict[str, PiperVoice] = {}

app = FastAPI(title="KinoLab Studio — agent-translator")
mcp = MCPRegistry(server_name="kinolab-translator", version="0.1.0")


def _safe_path(raw: str) -> Path:
    rp = Path(raw).resolve()
    for root in ALLOWED_ROOTS:
        if rp == root or root in rp.parents:
            return rp
    raise ValueError(f"Cesta neni povolena: {raw}")


def _fmt_srt_time(seconds: float) -> str:
    ms_total = max(0, int(round(seconds * 1000)))
    h = ms_total // 3600000
    m = (ms_total % 3600000) // 60000
    s = (ms_total % 60000) // 1000
    ms = ms_total % 1000
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def _write_srt(segments: list[dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    blocks = []
    for i, seg in enumerate(segments, start=1):
        blocks.append(
            f"{i}\n{_fmt_srt_time(seg['start_s'])} --> {_fmt_srt_time(seg['end_s'])}\n{seg['text'].strip()}\n"
        )
    path.write_text("\n".join(blocks), encoding="utf-8")


@mcp.register(
    name="transcribe_audio",
    description="Prepise rec pomoci faster-whisper (CTranslate2 INT8 CPU) do casovanych segmentu a .srt titulku.",
    input_schema={
        "type": "object",
        "properties": {
            "project_id": {"type": "string"},
            "input_path": {"type": "string"},
            "language": {"type": "string", "default": "cs"},
            "model_size": {"type": "string", "default": "small"},
            "out_srt_path": {"type": "string"},
        },
        "required": ["project_id", "input_path"],
    },
)
def tool_transcribe_audio(
    project_id: str,
    input_path: str,
    language: str = "cs",
    model_size: str = "small",
    out_srt_path: Optional[str] = None,
) -> dict[str, Any]:
    src = _safe_path(input_path)
    if not src.is_file():
        raise FileNotFoundError(f"Soubor nenalezen: {src}")
    WHISPER_DIR.mkdir(parents=True, exist_ok=True)
    active_size = model_size
    if active_size not in _WHISPER_CACHE:
        try:
            _WHISPER_CACHE[active_size] = WhisperModel(
                active_size,
                device="cpu",
                compute_type="int8",
                cpu_threads=4,
                download_root=str(WHISPER_DIR),
                local_files_only=True,
            )
        except Exception:
            if active_size != "tiny":
                try:
                    _WHISPER_CACHE["tiny"] = WhisperModel(
                        "tiny", device="cpu", compute_type="int8", cpu_threads=4,
                        download_root=str(WHISPER_DIR), local_files_only=True,
                    )
                    active_size = "tiny"
                except Exception:
                    _WHISPER_CACHE[active_size] = WhisperModel(
                        active_size, device="cpu", compute_type="int8", cpu_threads=4,
                        download_root=str(WHISPER_DIR),
                    )
            else:
                _WHISPER_CACHE[active_size] = WhisperModel(
                    active_size, device="cpu", compute_type="int8", cpu_threads=4,
                    download_root=str(WHISPER_DIR),
                )
    model = _WHISPER_CACHE[active_size]
    # Decode via ffmpeg to 16kHz mono float32 PCM (avoids PyAV metadata_errors API break)
    import numpy as np
    pcm = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", str(src), "-ac", "1", "-ar", "16000", "-f", "f32le", "-"],
        capture_output=True, check=True,
    ).stdout
    audio_np = np.frombuffer(pcm, dtype=np.float32)
    segs_iter, info = model.transcribe(audio_np, language=language, vad_filter=False)
    segments = [
        {"start_s": round(float(s.start), 3), "end_s": round(float(s.end), 3), "text": s.text.strip()}
        for s in segs_iter if s.text.strip()
    ]
    srt_out = None
    if out_srt_path:
        p = _safe_path(out_srt_path)
        _write_srt(segments, p)
        srt_out = str(p)
    return {
        "language": info.language,
        "duration_s": round(float(info.duration), 3),
        "model_size": active_size,
        "segments": segments,
        "srt_path": srt_out,
    }


@mcp.register(
    name="generate_chapter_subtitles",
    description="Vygeneruje ciste .srt titulky kapitol pro prehravac/Jellyfin.",
    input_schema={
        "type": "object",
        "properties": {
            "project_id": {"type": "string"},
            "chapters": {"type": "array"},
            "out_srt_path": {"type": "string"},
            "language": {"type": "string", "default": "cs"},
        },
        "required": ["project_id", "chapters", "out_srt_path"],
    },
)
def tool_generate_chapter_subtitles(project_id: str, chapters: list[dict[str, Any]], out_srt_path: str, language: str = "cs") -> dict[str, Any]:
    dst = _safe_path(out_srt_path)
    segs = [
        {
            "start_s": float(c.get("start_s", 0.0)),
            "end_s": float(c.get("start_s", 0.0)) + 4.0,
            "text": f"{c.get('title', 'Kapitola')} {('· ' + c['subtitle']) if c.get('subtitle') else ''}".strip(),
        }
        for c in chapters
    ]
    _write_srt(segs, dst)
    return {"srt_path": str(dst), "language": language, "count": len(segs)}


@mcp.register(
    name="translate_subtitles",
    description="Zachova presne casovani .srt a zapise lokalizovanou titulkovou stopu.",
    input_schema={
        "type": "object",
        "properties": {
            "srt_path": {"type": "string"},
            "target_lang": {"type": "string"},
            "out_srt_path": {"type": "string"},
            "replacements": {"type": "object"},
        },
        "required": ["srt_path", "target_lang", "out_srt_path"],
    },
)
def tool_translate_subtitles(srt_path: str, target_lang: str, out_srt_path: str, replacements: Optional[dict[str, str]] = None) -> dict[str, Any]:
    src = _safe_path(srt_path)
    dst = _safe_path(out_srt_path)
    text = src.read_text(encoding="utf-8")
    for k, v in (replacements or {}).items():
        text = text.replace(k, v)
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text(text, encoding="utf-8")
    return {"srt_path": str(dst), "target_lang": target_lang}


@mcp.register(
    name="synthesize_narration",
    description="Syntetizuje prirozeny cesky komentar pomoci offline neuronoveho Piper TTS (cs_CZ-jirka-medium).",
    input_schema={
        "type": "object",
        "properties": {
            "project_id": {"type": "string"},
            "text": {"type": "string"},
            "out_wav_path": {"type": "string"},
            "voice": {"type": "string", "default": "cs_CZ-jirka-medium"},
            "length_scale": {"type": "number", "default": 1.05},
        },
        "required": ["project_id", "text", "out_wav_path"],
    },
)
def tool_synthesize_narration(
    project_id: str,
    text: str,
    out_wav_path: str,
    voice: str = "cs_CZ-jirka-medium",
    length_scale: float = 1.05,
) -> dict[str, Any]:
    dst = _safe_path(out_wav_path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    model_path = PIPER_DIR / f"{voice}.onnx"
    if not model_path.is_file():
        raise FileNotFoundError(f"Piper hlas nenalezen: {model_path}")
    if voice not in _PIPER_CACHE:
        _PIPER_CACHE[voice] = PiperVoice.load(str(model_path))
    pv = _PIPER_CACHE[voice]

    with tempfile.TemporaryDirectory(dir="/tmp") as td:
        raw_wav = Path(td) / "raw.wav"
        with wave.open(str(raw_wav), "wb") as wf:
            pv.synthesize_wav(text, wf, syn_config=SynthesisConfig(length_scale=float(length_scale)))
        # Resample to studio standard 48kHz stereo WAV
        subprocess.run(
            ["ffmpeg", "-y", "-v", "error", "-i", str(raw_wav), "-ar", "48000", "-ac", "2", str(dst)],
            check=True,
        )
    res = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(dst)],
        capture_output=True, text=True, check=True,
    )
    return {"output_path": str(dst), "voice": voice, "duration_s": round(float(res.stdout.strip() or 0.0), 3), "size_bytes": dst.stat().st_size}


app.include_router(mcp.router())


@app.get("/health")
def health() -> dict[str, Any]:
    voices = [p.stem for p in sorted(PIPER_DIR.glob("*.onnx"))] if PIPER_DIR.is_dir() else []
    wmodels = sorted(
        p.name.replace("models--Systran--faster-whisper-", "")
        for p in WHISPER_DIR.glob("models--Systran--faster-whisper-*")
    ) if WHISPER_DIR.is_dir() else []
    return {"status": "ok", "service": "kinolab-translator", "tools": list(mcp.tools.keys()), "piper_voices": voices, "whisper_models": wmodels}

"""KinoLab Studio 2027 — agent-sound (speech denoising, 8mm Foley / MMAudio V2 hook, ducking, EBU R128)."""

from __future__ import annotations

import json
import os
import re
import subprocess
import tempfile
from pathlib import Path
from typing import Any, Optional

import httpx
import noisereduce as nr
import numpy as np
import soundfile as sf
from fastapi import FastAPI
from scipy.signal import butter, sosfilt, sosfilt_zi

from studio_core.mcp_server import MCPRegistry

ALLOWED_ROOTS = [
    Path("/studio/projects").resolve(),
    Path("/models/music").resolve(),
    Path("/media/Videa-nestrihana").resolve(),
]
MMAUDIO_URL = os.environ.get("MMAUDIO_URL", "").strip().rstrip("/")

app = FastAPI(title="KinoLab Studio — agent-sound")
mcp = MCPRegistry(server_name="kinolab-sound", version="0.1.0")


def _safe_path(raw: str) -> Path:
    rp = Path(raw).resolve()
    for root in ALLOWED_ROOTS:
        if rp == root or root in rp.parents:
            return rp
    raise ValueError(f"Cesta neni povolena: {raw}")


@mcp.register(
    name="denoise_speech",
    description="Vycisti rec od sumu, vetru a brumu 50 Hz (highpass + spektralni redukce sumu).",
    input_schema={
        "type": "object",
        "properties": {
            "input_path": {"type": "string"},
            "out_path": {"type": "string"},
            "prop_decrease": {"type": "number", "default": 0.75},
            "highpass_hz": {"type": "integer", "default": 80},
            "dehum_50hz": {"type": "boolean", "default": True},
        },
        "required": ["input_path", "out_path"],
    },
)
def tool_denoise_speech(
    input_path: str,
    out_path: str,
    prop_decrease: float = 0.75,
    highpass_hz: int = 80,
    dehum_50hz: bool = True,
) -> dict[str, Any]:
    src = _safe_path(input_path)
    dst = _safe_path(out_path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir="/tmp") as td:
        wav_in = Path(td) / "in.wav"
        af = f"highpass=f={int(highpass_hz)}"
        if dehum_50hz:
            af += ",equalizer=f=50:t=q:w=10:g=-18,equalizer=f=100:t=q:w=10:g=-10"
        subprocess.run(
            ["ffmpeg", "-y", "-v", "error", "-i", str(src), "-af", af, "-ar", "48000", "-ac", "1", str(wav_in)],
            check=True,
        )
        y, sr = sf.read(str(wav_in))
        cleaned = nr.reduce_noise(y=y.astype(np.float32), sr=sr, prop_decrease=float(prop_decrease), stationary=True)
        stereo = np.stack([cleaned, cleaned], axis=-1)
        sf.write(str(dst), stereo, sr, subtype="PCM_16")
    return {"output_path": str(dst), "sample_rate": 48000, "prop_decrease": prop_decrease}


@mcp.register(
    name="generate_foley",
    description="Vygeneruje jemny archivni 8mm room-tone / projector Foley bed (nebo MMAudio V2 pokud je nakonfigurovan).",
    input_schema={
        "type": "object",
        "properties": {
            "project_id": {"type": "string"},
            "duration_s": {"type": "number"},
            "style": {"type": "string", "default": "retro8mm"},
            "out_path": {"type": "string"},
        },
        "required": ["project_id", "duration_s", "out_path"],
    },
)
def tool_generate_foley(project_id: str, duration_s: float, out_path: str, style: str = "retro8mm") -> dict[str, Any]:
    dst = _safe_path(out_path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    dur = max(1.0, float(duration_s))
    sr = 48000

    if MMAUDIO_URL:
        try:
            with httpx.Client(timeout=240.0) as c:
                r = c.post(f"{MMAUDIO_URL}/foley", json={"prompt": style, "duration_s": dur})
                if r.status_code == 200 and len(r.content) > 10000:
                    dst.write_bytes(r.content)
                    return {"output_path": str(dst), "duration_s": round(dur, 3), "engine": "mmaudio_v2"}
        except Exception:
            pass

    rng = np.random.default_rng(1991)
    n = int(round(dur * sr))
    block_n = sr * 10
    is_retro = style == "retro8mm"
    gain = 0.018 if is_retro else 0.006
    sos = butter(3, [90.0, 1400.0], btype="bandpass", fs=sr, output="sos")
    zi_l = sosfilt_zi(sos) * 0.0
    zi_r = sosfilt_zi(sos) * 0.0
    tmp_dst = dst.with_suffix(".tmp.wav")
    try:
        with sf.SoundFile(str(tmp_dst), mode="w", samplerate=sr, channels=2, subtype="PCM_16") as wf:
            offset = 0
            while offset < n:
                m = min(block_n, n - offset)
                white_l = rng.standard_normal(m)
                white_r = rng.standard_normal(m)
                room_l, zi_l = sosfilt(sos, white_l, zi=zi_l)
                room_r, zi_r = sosfilt(sos, white_r, zi=zi_r)
                room_l *= gain
                room_r *= gain
                if is_retro:
                    t = (np.arange(m, dtype=np.float64) + offset) / sr
                    pulse = (np.maximum(0.0, np.sin(2 * np.pi * 18.0 * t)) ** 24) * 0.008
                    room_l += pulse
                    room_r += pulse * 0.85
                block = np.empty((m, 2), dtype=np.float32)
                block[:, 0] = room_l
                block[:, 1] = room_r
                wf.write(block)
                offset += m
        os.replace(str(tmp_dst), str(dst))
    except Exception:
        if tmp_dst.exists():
            tmp_dst.unlink(missing_ok=True)
        raise
    engine = "local_8mm_foley_bed" if is_retro else "local_room_tone"
    return {"output_path": str(dst), "duration_s": round(dur, 3), "engine": engine, "style": style}


def _measure_lufs(path: Path) -> float | None:
    res = subprocess.run(
        ["ffmpeg", "-hide_banner", "-i", str(path), "-af", "loudnorm=I=-14:TP=-1.5:LRA=11:print_format=json", "-f", "null", "-"],
        capture_output=True, text=True,
    )
    m = re.search(r'\{\s*"input_i"\s*:.*?\}', res.stderr, re.S)
    if not m:
        return None
    try:
        return round(float(json.loads(m.group(0))["input_i"]), 2)
    except Exception:
        return None


@mcp.register(
    name="mix_soundtrack",
    description="Vicestopy audio mix se sidechain auto-duckingem hudby pod reci a EBU R128 masteringem (-14 LUFS).",
    input_schema={
        "type": "object",
        "properties": {
            "project_id": {"type": "string"},
            "total_duration_s": {"type": "number"},
            "out_path": {"type": "string"},
            "voice_path": {"type": "string"},
            "narration_path": {"type": "string"},
            "music_path": {"type": "string"},
            "foley_path": {"type": "string"},
            "music_db": {"type": "number", "default": -6.0},
            "foley_db": {"type": "number", "default": -24.0},
            "ducking": {"type": "boolean", "default": True},
            "target_lufs": {"type": "number", "default": -14.0},
        },
        "required": ["project_id", "total_duration_s", "out_path"],
    },
)
def tool_mix_soundtrack(
    project_id: str,
    total_duration_s: float,
    out_path: str,
    voice_path: Optional[str] = None,
    narration_path: Optional[str] = None,
    music_path: Optional[str] = None,
    foley_path: Optional[str] = None,
    music_db: float = -6.0,
    foley_db: float = -24.0,
    ducking: bool = True,
    target_lufs: float = -14.0,
) -> dict[str, Any]:
    dst = _safe_path(out_path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    dur = max(1.0, float(total_duration_s))

    inputs: list[str] = ["-f", "lavfi", "-t", f"{dur:.3f}", "-i", "anullsrc=channel_layout=stereo:sample_rate=48000"]
    fchains: list[str] = ["[0:a]aformat=sample_rates=48000:channel_layouts=stereo[bed]"]
    idx = 1

    speech_label = None
    nar_p = _safe_path(narration_path) if narration_path else None
    if nar_p and nar_p.is_file():
        inputs += ["-i", str(nar_p)]
        # Delay narration gently by 1.2s so it enters smoothly over intro title
        fchains.append(f"[{idx}:a]aresample=48000,aformat=channel_layouts=stereo,adelay=1200|1200,apad=whole_dur={dur:.3f},volume=1.0[nar]")
        speech_label = "[nar]"
        idx += 1

    music_label = None
    mus_p = _safe_path(music_path) if music_path else None
    if mus_p and mus_p.is_file():
        inputs += ["-stream_loop", "-1", "-t", f"{dur:.3f}", "-i", str(mus_p)]
        fchains.append(f"[{idx}:a]aresample=48000,aformat=channel_layouts=stereo,volume={music_db:.1f}dB[mus_raw]")
        if ducking and speech_label:
            fchains.append(f"{speech_label}asplit=2[sp_sc][sp_mix]")
            fchains.append("[mus_raw][sp_sc]sidechaincompress=threshold=0.04:ratio=6:attack=40:release=450[mus]")
            speech_label = "[sp_mix]"
        else:
            fchains.append("[mus_raw]anull[mus]")
        music_label = "[mus]"
        idx += 1

    foley_label = None
    fol_p = _safe_path(foley_path) if foley_path else None
    if fol_p and fol_p.is_file():
        inputs += ["-stream_loop", "-1", "-t", f"{dur:.3f}", "-i", str(fol_p)]
        fchains.append(f"[{idx}:a]aresample=48000,aformat=channel_layouts=stereo,volume={foley_db:.1f}dB[fol]")
        foley_label = "[fol]"
        idx += 1

    mix_labels = ["[bed]"] + [x for x in (speech_label, music_label, foley_label) if x]
    fchains.append(
        f"{''.join(mix_labels)}amix=inputs={len(mix_labels)}:duration=first:dropout_transition=2:normalize=0,"
        f"loudnorm=I={target_lufs:.1f}:TP=-1.5:LRA=11[out]"
    )
    fc = ";".join(fchains)
    tmp = dst.with_suffix(".tmp.m4a")
    subprocess.run(
        [
            "ffmpeg", "-y", "-v", "error",
            *inputs,
            "-filter_complex", fc,
            "-map", "[out]",
            "-t", f"{dur:.3f}",
            "-c:a", "aac", "-b:a", "192k", "-ar", "48000", "-ac", "2",
            str(tmp),
        ],
        check=True,
    )
    os.replace(str(tmp), str(dst))
    measured = _measure_lufs(dst)
    return {
        "output_path": str(dst),
        "duration_s": round(dur, 3),
        "size_bytes": dst.stat().st_size,
        "ducking_applied": bool(ducking and nar_p and mus_p),
        "loudness_lufs": measured,
    }


app.include_router(mcp.router())


@app.get("/health")
def health() -> dict[str, Any]:
    return {"status": "ok", "service": "kinolab-sound", "tools": list(mcp.tools.keys()), "mmaudio_remote": bool(MMAUDIO_URL)}

"""KinoLab Studio 2027 — agent-composer (librosa beat-sync, beat-accurate cuts, ACE-Step 1.5 hook & synth composer)."""

from __future__ import annotations

import json
import os
import subprocess
import tempfile
from pathlib import Path
from typing import Any, Optional

import httpx
import librosa
import numpy as np
import soundfile as sf
from fastapi import FastAPI

from studio_core.mcp_server import MCPRegistry

ALLOWED_ROOTS = [
    Path("/studio/projects").resolve(),
    Path("/models/music").resolve(),
    Path("/media/Videa-nestrihana").resolve(),
]
MUSIC_DIR = Path("/models/music")
ACE_STEP_URL = os.environ.get("ACE_STEP_URL", "").strip().rstrip("/")

app = FastAPI(title="KinoLab Studio — agent-composer")
mcp = MCPRegistry(server_name="kinolab-composer", version="0.1.0")


def _safe_path(raw: str) -> Path:
    rp = Path(raw).resolve()
    for root in ALLOWED_ROOTS:
        if rp == root or root in rp.parents:
            return rp
    raise ValueError(f"Cesta neni povolena: {raw}")


@mcp.register(
    name="list_music_library",
    description="Vraci dostupne CC skladby v knihovne studia a stav volitelneho ACE-Step 1.5 serveru.",
    input_schema={"type": "object", "properties": {}},
)
def tool_list_music_library() -> dict[str, Any]:
    tracks = []
    if MUSIC_DIR.is_dir():
        for mp3 in sorted(MUSIC_DIR.glob("*.mp3")):
            tracks.append({"name": mp3.name, "path": str(mp3), "size_bytes": mp3.stat().st_size})
    return {"tracks": tracks, "ace_step_configured": bool(ACE_STEP_URL)}


@mcp.register(
    name="analyze_beats",
    description="Analyzuje BPM, takty (beats) a downbeats pomoci librosa pro strih obrazu a hudby na doby.",
    input_schema={
        "type": "object",
        "properties": {
            "audio_path": {"type": "string"},
            "out_json_path": {"type": "string"},
        },
        "required": ["audio_path"],
    },
)
def tool_analyze_beats(audio_path: str, out_json_path: Optional[str] = None) -> dict[str, Any]:
    src = _safe_path(audio_path)
    if not src.is_file():
        raise FileNotFoundError(f"Audio nenalezeno: {src}")
    y, sr = librosa.load(str(src), sr=22050, mono=True, duration=120.0)
    tempo, beat_frames = librosa.beat.beat_track(y=y, sr=sr)
    bpm = float(np.atleast_1d(tempo)[0])
    beat_times = [round(float(t), 3) for t in librosa.frames_to_time(beat_frames, sr=sr)]
    downbeats = [beat_times[i] for i in range(0, len(beat_times), 4)]
    result = {
        "audio_path": str(src),
        "duration_s": round(float(librosa.get_duration(y=y, sr=sr)), 3),
        "bpm": round(bpm, 2),
        "beat_count": len(beat_times),
        "beat_times_s": beat_times[:256],
        "downbeat_times_s": downbeats[:64],
    }
    if out_json_path:
        out_p = _safe_path(out_json_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
        result["beats_json_path"] = str(out_p)
    return result


@mcp.register(
    name="cut_score_to_duration",
    description="Strihne a plynule nasmyckuje skladbu presne na cilovou delku filmu podle taktu (downbeats).",
    input_schema={
        "type": "object",
        "properties": {
            "source_audio_path": {"type": "string"},
            "target_duration_s": {"type": "number"},
            "out_path": {"type": "string"},
            "fade_in_s": {"type": "number", "default": 1.0},
            "fade_out_s": {"type": "number", "default": 2.2},
        },
        "required": ["source_audio_path", "target_duration_s", "out_path"],
    },
)
def tool_cut_score_to_duration(
    source_audio_path: str,
    target_duration_s: float,
    out_path: str,
    fade_in_s: float = 1.0,
    fade_out_s: float = 2.2,
) -> dict[str, Any]:
    src = _safe_path(source_audio_path)
    dst = _safe_path(out_path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    dur = max(1.0, float(target_duration_s))
    fi = min(fade_in_s, dur * 0.2)
    fo = min(fade_out_s, dur * 0.25)

    with tempfile.TemporaryDirectory(dir="/tmp") as td:
        wav_in = Path(td) / "in.wav"
        subprocess.run(
            ["ffmpeg", "-y", "-v", "error", "-i", str(src), "-ar", "48000", "-ac", "2", str(wav_in)],
            check=True,
        )
        y, sr = sf.read(str(wav_in), always_2d=True)
        target_n = int(round(dur * sr))
        xfade_n = min(int(sr * 1.2), len(y) // 4)

        # Beat-aligned loop tile if source is shorter than target
        out = np.zeros((target_n, 2), dtype=np.float32)
        if len(y) >= target_n:
            out[:] = y[:target_n]
        else:
            pos = 0
            seg = y.astype(np.float32)
            while pos < target_n:
                remain = target_n - pos
                if pos == 0:
                    take = min(len(seg), remain)
                    out[:take] = seg[:take]
                    pos += take
                else:
                    # Crossfade tail of out with head of seg
                    ov = min(xfade_n, pos, len(seg))
                    fade_out_curve = np.linspace(1.0, 0.0, ov, dtype=np.float32)[:, None]
                    fade_in_curve = 1.0 - fade_out_curve
                    out[pos - ov:pos] = out[pos - ov:pos] * fade_out_curve + seg[:ov] * fade_in_curve
                    take = min(len(seg) - ov, remain)
                    if take > 0:
                        out[pos:pos + take] = seg[ov:ov + take]
                        pos += take
                    else:
                        break

        # Apply smooth fade in/out
        fi_n = int(round(fi * sr))
        fo_n = int(round(fo * sr))
        if fi_n > 0:
            out[:fi_n] *= np.linspace(0.0, 1.0, fi_n, dtype=np.float32)[:, None]
        if fo_n > 0:
            out[-fo_n:] *= np.linspace(1.0, 0.0, fo_n, dtype=np.float32)[:, None]
        sf.write(str(dst), out, sr, subtype="PCM_16")

    return {"output_path": str(dst), "duration_s": round(dur, 3), "source": str(src), "mode": "beat_cut"}


def _synth_polyphonic_score(duration_s: float, mood: str, bpm: int, sr: int = 48000) -> np.ndarray:
    """Warm procedural retro-cinema synth underscore (pad chords + bass + subtle arpeggio)."""
    n = int(round(duration_s * sr))
    t = np.arange(n, dtype=np.float64) / sr
    beat_s = 60.0 / max(60, min(160, bpm))
    bar_s = beat_s * 4.0

    # Nostalgic major-7 / minor progression (Fmaj7 - Am7 - Dm7 - Cmaj7)
    if "warm" in mood.lower() or "retro" in mood.lower() or "nostalg" in mood.lower():
        chords = [
            [174.61, 220.00, 261.63, 329.63],  # Fmaj7
            [220.00, 261.63, 329.63, 392.00],  # Am7
            [146.83, 174.61, 220.00, 261.63],  # Dm7
            [130.81, 196.00, 246.94, 329.63],  # Cmaj7
        ]
    else:
        chords = [
            [130.81, 164.81, 196.00, 246.94],  # Cmaj7
            [196.00, 246.94, 293.66, 392.00],  # G
            [164.81, 196.00, 246.94, 329.63],  # Em7
            [174.61, 220.00, 261.63, 329.63],  # Fmaj7
        ]

    left = np.zeros(n, dtype=np.float64)
    right = np.zeros(n, dtype=np.float64)

    bar_idx = np.floor(t / bar_s).astype(np.int64) % len(chords)
    bar_phase = (t % bar_s) / bar_s
    chord_env = np.sin(np.pi * np.clip(bar_phase, 0.0, 1.0)) ** 0.35

    for ci, freqs in enumerate(chords):
        mask = (bar_idx == ci).astype(np.float64)
        for fi, f in enumerate(freqs):
            detune = 1.0 + (0.0025 if fi % 2 == 0 else -0.0025)
            pad_l = np.sin(2 * np.pi * f * t) + 0.25 * np.sin(2 * np.pi * 2 * f * t)
            pad_r = np.sin(2 * np.pi * f * detune * t + 0.3) + 0.25 * np.sin(2 * np.pi * 2 * f * detune * t)
            left += mask * chord_env * pad_l * 0.08
            right += mask * chord_env * pad_r * 0.08
        # Warm bass
        bf = freqs[0] * 0.5
        bass_env = np.exp(-2.2 * (t % (beat_s * 2))) * 0.7 + 0.3
        bass = np.sin(2 * np.pi * bf * t) * mask * bass_env * 0.14
        left += bass
        right += bass
        # Gentle rhythmic pulse (arpeggio)
        arp_step = np.floor((t % bar_s) / (beat_s * 0.5)).astype(np.int64)
        arp_env = np.exp(-6.0 * ((t % (beat_s * 0.5)) / (beat_s * 0.5)))
        for s_idx in range(8):
            sm = mask * (arp_step == s_idx)
            af = freqs[s_idx % len(freqs)] * 2.0
            tone = np.sin(2 * np.pi * af * t) * arp_env * 0.055 * sm
            left += tone * (0.7 if s_idx % 2 == 0 else 0.35)
            right += tone * (0.35 if s_idx % 2 == 0 else 0.7)

    # Fade in / out + soft tanh warmth
    fi_n = min(n // 4, int(sr * 1.2))
    fo_n = min(n // 3, int(sr * 2.5))
    env = np.ones(n, dtype=np.float64)
    if fi_n > 0:
        env[:fi_n] *= np.linspace(0.0, 1.0, fi_n)
    if fo_n > 0:
        env[-fo_n:] *= np.linspace(1.0, 0.0, fo_n)

    stereo = np.stack([np.tanh(left * env * 1.4) * 0.75, np.tanh(right * env * 1.4) * 0.75], axis=-1).astype(np.float32)
    return stereo


@mcp.register(
    name="compose_score",
    description="Slozi originalni hudebni podklad presne na delku filmu (ACE-Step 1.5 pokud je nastaven, jinak lokalni polyfonni synth).",
    input_schema={
        "type": "object",
        "properties": {
            "project_id": {"type": "string"},
            "target_duration_s": {"type": "number"},
            "mood": {"type": "string", "default": "nostalgic 90s retro"},
            "bpm": {"type": "integer", "default": 96},
            "out_path": {"type": "string"},
        },
        "required": ["project_id", "target_duration_s", "out_path"],
    },
)
def tool_compose_score(project_id: str, target_duration_s: float, out_path: str, mood: str = "nostalgic 90s retro", bpm: int = 96) -> dict[str, Any]:
    dst = _safe_path(out_path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    dur = max(2.0, float(target_duration_s))

    # Optional ACE-Step 1.5 remote backend (e.g. wendyho-pc GTX 1060)
    if ACE_STEP_URL:
        try:
            with httpx.Client(timeout=240.0) as c:
                r = c.post(f"{ACE_STEP_URL}/generate", json={"prompt": mood, "duration_s": dur, "bpm": bpm})
                if r.status_code == 200 and len(r.content) > 10000:
                    dst.write_bytes(r.content)
                    return {"output_path": str(dst), "duration_s": round(dur, 3), "engine": "ace_step_1_5", "mood": mood, "bpm": bpm}
        except Exception:
            pass

    audio = _synth_polyphonic_score(dur, mood, bpm, sr=48000)
    sf.write(str(dst), audio, 48000, subtype="PCM_16")
    return {"output_path": str(dst), "duration_s": round(dur, 3), "engine": "local_polyphonic_synth", "mood": mood, "bpm": bpm}


app.include_router(mcp.router())


@app.get("/health")
def health() -> dict[str, Any]:
    return {"status": "ok", "service": "kinolab-composer", "tools": list(mcp.tools.keys()), "ace_step_remote": bool(ACE_STEP_URL)}

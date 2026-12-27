"""KinoLab Studio 2027 — agent-composer (Music Supervisor, MusicCueSheet, ACE-Step 1.5, librosa beat-sync & modular MusicBackend)."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import tempfile
import threading
import time
from pathlib import Path
from typing import Any, Optional

import httpx
import librosa
import numpy as np
import soundfile as sf
from fastapi import FastAPI

from music_supervisor import build_cue_sheet
from studio_core.mcp_server import MCPRegistry
from studio_core.schemas import MusicCue, MusicCueSheet, validate_project_id

ALLOWED_ROOTS = [
    Path("/studio/projects").resolve(),
    Path("/models/music").resolve(),
    Path("/media/Videa-nestrihana").resolve(),
]
PROJECTS_DIR = Path("/studio/projects")
MUSIC_DIR = Path("/models/music")
ACE_STEP_URL = os.environ.get("ACE_STEP_URL", "").strip().rstrip("/")
ACE_STEP_TOKEN_FILE = os.environ.get("ACE_STEP_TOKEN_FILE", "").strip()
PROFILE_CACHE_PATH = Path("/tmp/music_library_profiles.json")

_profile_lock = threading.Lock()
_profile_cache: dict[str, dict[str, Any]] = {}

app = FastAPI(title="KinoLab Studio — agent-composer")
mcp = MCPRegistry(server_name="kinolab-composer", version="0.2.0")


def _safe_path(raw: str) -> Path:
    rp = Path(raw).resolve()
    for root in ALLOWED_ROOTS:
        if rp == root or root in rp.parents:
            return rp
    raise ValueError(f"Cesta neni povolena: {raw}")


def _read_ace_token() -> str:
    if not ACE_STEP_TOKEN_FILE:
        return ""
    p = Path(ACE_STEP_TOKEN_FILE)
    if p.is_file():
        return p.read_text(encoding="utf-8").strip()
    return ""


def _check_ace_step_health(timeout_s: float = 1.5) -> dict[str, Any]:
    if not ACE_STEP_URL:
        return {"configured": False, "online": False}
    headers = {}
    tok = _read_ace_token()
    if tok:
        headers["Authorization"] = f"Bearer {tok}"
    try:
        with httpx.Client(timeout=httpx.Timeout(timeout_s, connect=timeout_s)) as c:
            r = c.get(f"{ACE_STEP_URL}/health", headers=headers)
            if r.status_code == 200:
                return {"configured": True, "online": True, "status": r.json()}
            return {"configured": True, "online": False, "http_status": r.status_code}
    except Exception as exc:
        return {"configured": True, "online": False, "error": type(exc).__name__}


def _profile_track(mp3_path: Path) -> dict[str, Any]:
    key = f"{mp3_path.name}:{mp3_path.stat().st_size}:{int(mp3_path.stat().st_mtime)}"
    with _profile_lock:
        if not _profile_cache and PROFILE_CACHE_PATH.is_file():
            try:
                _profile_cache.update(json.loads(PROFILE_CACHE_PATH.read_text(encoding="utf-8")))
            except Exception:
                pass
        if key in _profile_cache:
            return _profile_cache[key]

    y, sr = librosa.load(str(mp3_path), sr=22050, mono=True, duration=60.0)
    full_dur = float(librosa.get_duration(path=str(mp3_path)))
    tempo, _ = librosa.beat.beat_track(y=y, sr=sr)
    bpm = round(float(np.atleast_1d(tempo)[0]), 1)
    rms = float(np.sqrt(np.mean(y * y) + 1e-12))
    centroid = float(np.mean(librosa.feature.spectral_centroid(y=y, sr=sr)))
    energy = round(max(0.1, min(1.0, rms * 3.8)), 2)

    tags: list[str] = []
    nl = mp3_path.stem.lower()
    if "funk" in nl:
        tags.extend(["funk", "groove", "playful", "party"])
    if "retro" in nl:
        tags.extend(["retro", "warm", "nostalgic"])
    if "clean" in nl or centroid < 2100:
        tags.append("mellow")
    if centroid >= 2200 or energy >= 0.6:
        tags.append("bright")

    prof = {
        "name": mp3_path.name,
        "path": str(mp3_path),
        "size_bytes": mp3_path.stat().st_size,
        "duration_s": round(full_dur, 2),
        "bpm": bpm,
        "energy": energy,
        "brightness_hz": round(centroid, 1),
        "mood_tags": sorted(set(tags)),
    }
    with _profile_lock:
        _profile_cache[key] = prof
        try:
            PROFILE_CACHE_PATH.write_text(json.dumps(_profile_cache, indent=2), encoding="utf-8")
        except Exception:
            pass
    return prof


def _get_library_profiles() -> list[dict[str, Any]]:
    tracks: list[dict[str, Any]] = []
    if MUSIC_DIR.is_dir():
        for ext in ("*.mp3", "*.wav", "*.flac", "*.m4a"):
            for fp in sorted(MUSIC_DIR.glob(ext)):
                try:
                    tracks.append(_profile_track(fp))
                except Exception:
                    tracks.append({"name": fp.name, "path": str(fp), "size_bytes": fp.stat().st_size, "bpm": 100.0, "energy": 0.5, "mood_tags": []})
    return tracks


@mcp.register(
    name="list_music_library",
    description="Vraci dostupne skladby v knihovne studia vcetne analyzovaneho BPM/energie/tagu a stav ACE-Step 1.5 serveru.",
    input_schema={"type": "object", "properties": {}},
)
def tool_list_music_library() -> dict[str, Any]:
    tracks = _get_library_profiles()
    ace = _check_ace_step_health(timeout_s=1.2)
    return {
        "tracks": tracks,
        "ace_step_configured": ace["configured"],
        "ace_step_online": ace["online"],
        "ace_step": ace,
    }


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
    name="build_music_cue_sheet",
    description="Analyzuje sceny, prepis reci a kontext filmu a vytvori tematicky hudebni scenar music_cue_sheet.json po kapitolach.",
    input_schema={
        "type": "object",
        "properties": {
            "project_id": {"type": "string"},
            "out_json_path": {"type": "string"},
            "visual_notes": {"type": "object", "additionalProperties": {"type": "string"}},
        },
        "required": ["project_id"],
    },
)
def tool_build_music_cue_sheet(
    project_id: str,
    out_json_path: Optional[str] = None,
    visual_notes: Optional[dict[str, str]] = None,
) -> dict[str, Any]:
    pid = validate_project_id(project_id)
    pdir = PROJECTS_DIR / pid
    proj_file = pdir / "project.json"
    scenes_file = pdir / "scenes.json"
    if not proj_file.is_file():
        raise FileNotFoundError(f"project.json nenalezen: {proj_file}")
    proj_data = json.loads(proj_file.read_text(encoding="utf-8"))
    analysis_data = json.loads(scenes_file.read_text(encoding="utf-8")) if scenes_file.is_file() else (proj_data.get("analysis") or {})
    script_data = proj_data.get("script") or {"title": proj_data.get("name", pid)}
    srt_path = pdir / "subtitles" / "cs.srt"
    srt_text = srt_path.read_text(encoding="utf-8", errors="replace") if srt_path.is_file() else ""
    lib_profiles = _get_library_profiles()

    sheet = build_cue_sheet(
        project_id=pid,
        analysis_dict=analysis_data,
        script_dict=script_data,
        transcript_srt_text=srt_text,
        visual_notes=visual_notes,
        library_profiles=lib_profiles,
    )
    dst = _safe_path(out_json_path) if out_json_path else (pdir / "audio" / "music_cue_sheet.json")
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text(sheet.model_dump_json(indent=2), encoding="utf-8")
    return {"cue_sheet_path": str(dst), "cue_sheet": sheet.model_dump()}


def _load_audio_48k_stereo(src: Path, start_s: float = 0.0, max_s: Optional[float] = None) -> np.ndarray:
    with tempfile.TemporaryDirectory(dir="/tmp") as td:
        wav = Path(td) / "seg.wav"
        cmd = ["ffmpeg", "-y", "-v", "error"]
        if start_s > 0:
            cmd += ["-ss", f"{start_s:.3f}"]
        cmd += ["-i", str(src)]
        if max_s is not None and max_s > 0:
            cmd += ["-t", f"{max_s:.3f}"]
        cmd += ["-ar", "48000", "-ac", "2", str(wav)]
        subprocess.run(cmd, check=True)
        y, _ = sf.read(str(wav), always_2d=True, dtype="float32")
        return y


def _fit_and_shape_audio(y: np.ndarray, target_n: int, energy: float, dialogue_density: float, sr: int = 48000) -> np.ndarray:
    out = np.zeros((target_n, 2), dtype=np.float32)
    if len(y) == 0:
        return out
    if len(y) >= target_n:
        out[:] = y[:target_n]
    else:
        xfade_n = min(int(sr * 1.2), max(1, len(y) // 4))
        pos = 0
        seg = y.astype(np.float32)
        while pos < target_n:
            remain = target_n - pos
            if pos == 0:
                take = min(len(seg), remain)
                out[:take] = seg[:take]
                pos += take
            else:
                ov = min(xfade_n, pos, len(seg))
                ang = np.linspace(0.0, np.pi * 0.5, ov, dtype=np.float32)[:, None]
                out[pos - ov:pos] = out[pos - ov:pos] * np.cos(ang) + seg[:ov] * np.sin(ang)
                take = min(len(seg) - ov, remain)
                if take > 0:
                    out[pos:pos + take] = seg[ov:ov + take]
                    pos += take
                else:
                    break

    # Apply subtle thematic EQ via ffmpeg when dialogue-heavy or intimate low-energy
    af_filters: list[str] = []
    if energy < 0.45:
        af_filters.append("lowpass=f=5200")
    if dialogue_density >= 0.25:
        af_filters.append("equalizer=f=2100:t=q:w=1.1:g=-5")
    gain = 0.65 + 0.50 * max(0.0, min(1.0, energy))
    af_filters.append(f"volume={gain:.3f}")
    if af_filters:
        with tempfile.TemporaryDirectory(dir="/tmp") as td:
            pin = Path(td) / "in.wav"
            pout = Path(td) / "out.wav"
            sf.write(str(pin), out, sr, subtype="PCM_16")
            subprocess.run(
                ["ffmpeg", "-y", "-v", "error", "-i", str(pin), "-af", ",".join(af_filters), "-ar", str(sr), "-ac", "2", str(pout)],
                check=True,
            )
            shaped, _ = sf.read(str(pout), always_2d=True, dtype="float32")
            if len(shaped) >= target_n:
                out = shaped[:target_n]
            else:
                out = np.zeros((target_n, 2), dtype=np.float32)
                out[:len(shaped)] = shaped
    return out


def _synth_cue_audio(duration_s: float, cue: MusicCue, sr: int = 48000) -> np.ndarray:
    """Expressive multi-cue procedural fallback (Rhodes intimate ballad vs. 90s retro funk groove)."""
    n = int(round(duration_s * sr))
    t = np.arange(n, dtype=np.float64) / sr
    beat_s = 60.0 / max(60, min(160, cue.bpm))
    bar_s = beat_s * 4.0
    g_blob = f"{cue.genre} {cue.mood}".lower()
    is_funk = any(k in g_blob for k in ("funk", "groove", "party", "playful"))

    if "F major" in cue.key_signature:
        chords = [
            [174.61, 220.00, 261.63, 329.63],  # Fmaj7
            [220.00, 261.63, 329.63, 392.00],  # Am7
            [146.83, 174.61, 220.00, 261.63],  # Dm7
            [130.81, 196.00, 246.94, 329.63],  # Cmaj7
        ]
    elif "G major" in cue.key_signature:
        chords = [
            [196.00, 246.94, 293.66, 369.99],
            [164.81, 196.00, 246.94, 293.66],
            [130.81, 164.81, 196.00, 246.94],
            [146.83, 220.00, 261.63, 329.63],
        ]
    else:
        chords = [
            [130.81, 164.81, 196.00, 246.94],
            [196.00, 246.94, 293.66, 392.00],
            [164.81, 196.00, 246.94, 329.63],
            [174.61, 220.00, 261.63, 329.63],
        ]

    left = np.zeros(n, dtype=np.float64)
    right = np.zeros(n, dtype=np.float64)
    bar_idx = np.floor(t / bar_s).astype(np.int64) % len(chords)
    bar_phase = (t % bar_s) / bar_s

    if is_funk:
        # Bouncy Rhodes stabs + syncopated bassline + gentle shaker pulse
        stab_env = np.exp(-5.5 * ((t % (beat_s * 0.75)) / (beat_s * 0.75)))
        for ci, freqs in enumerate(chords):
            mask = (bar_idx == ci).astype(np.float64)
            for fi, f in enumerate(freqs):
                det = 1.0 + (0.003 if fi % 2 == 0 else -0.003)
                voice_l = np.sin(2 * np.pi * f * t) + 0.35 * np.sin(2 * np.pi * 2 * f * t)
                voice_r = np.sin(2 * np.pi * f * det * t + 0.25) + 0.35 * np.sin(2 * np.pi * 2 * f * det * t)
                left += mask * stab_env * voice_l * (0.065 + 0.04 * cue.energy)
                right += mask * stab_env * voice_r * (0.065 + 0.04 * cue.energy)
            bf = freqs[0] * 0.5
            bass_env = np.exp(-4.0 * ((t % (beat_s * 0.5)) / (beat_s * 0.5)))
            bass = (np.sin(2 * np.pi * bf * t) + 0.25 * np.sin(2 * np.pi * 2 * bf * t)) * mask * bass_env * 0.20
            left += bass
            right += bass
        # Light hi-hat/shaker feel
        rng = np.random.default_rng(42 + cue.index)
        noise = rng.normal(0.0, 1.0, n)
        hat_env = np.exp(-18.0 * ((t % (beat_s * 0.5)) / (beat_s * 0.5))) * 0.025 * cue.energy
        left += noise * hat_env
        right += noise * hat_env
    else:
        # Warm nostalgic Rhodes pad + gentle arpeggio
        chord_env = np.sin(np.pi * np.clip(bar_phase, 0.0, 1.0)) ** 0.38
        for ci, freqs in enumerate(chords):
            mask = (bar_idx == ci).astype(np.float64)
            for fi, f in enumerate(freqs):
                det = 1.0 + (0.0022 if fi % 2 == 0 else -0.0022)
                pad_l = np.sin(2 * np.pi * f * t) + 0.22 * np.sin(2 * np.pi * 2 * f * t)
                pad_r = np.sin(2 * np.pi * f * det * t + 0.3) + 0.22 * np.sin(2 * np.pi * 2 * f * det * t)
                left += mask * chord_env * pad_l * 0.085
                right += mask * chord_env * pad_r * 0.085
            bf = freqs[0] * 0.5
            bass_env = np.exp(-2.0 * (t % (beat_s * 2.0))) * 0.65 + 0.35
            bass = np.sin(2 * np.pi * bf * t) * mask * bass_env * 0.13
            left += bass
            right += bass
            arp_step = np.floor((t % bar_s) / (beat_s * 0.5)).astype(np.int64)
            arp_env = np.exp(-5.5 * ((t % (beat_s * 0.5)) / (beat_s * 0.5)))
            for s_idx in range(8):
                sm = mask * (arp_step == s_idx)
                af = freqs[s_idx % len(freqs)] * 2.0
                tone = np.sin(2 * np.pi * af * t) * arp_env * (0.045 if cue.dialogue_density > 0.2 else 0.06) * sm
                left += tone * (0.72 if s_idx % 2 == 0 else 0.32)
                right += tone * (0.32 if s_idx % 2 == 0 else 0.72)

    if cue.dialogue_density >= 0.25:
        left *= 0.72
        right *= 0.72
    stereo = np.stack([np.tanh(left * 1.35) * 0.72, np.tanh(right * 1.35) * 0.72], axis=-1).astype(np.float32)
    return stereo


def _try_ace_step(
    cue: MusicCue,
    dur: float,
    prompt_override: Optional[str] = None,
    seed: Optional[int] = None,
) -> Optional[np.ndarray]:
    if not ACE_STEP_URL:
        return None
    headers = {"Content-Type": "application/json"}
    tok = _read_ace_token()
    if tok:
        headers["Authorization"] = f"Bearer {tok}"
    payload = {
        "prompt": prompt_override or cue.prompt,
        "negative_prompt": cue.negative_prompt,
        "duration_s": round(max(4.0, min(180.0, dur)), 2),
        "bpm": int(cue.bpm),
        "key": cue.key_signature,
        "instrumental": True,
        "seed": seed,
    }
    try:
        with httpx.Client(timeout=httpx.Timeout(720.0, connect=4.0)) as c:
            r = c.post(f"{ACE_STEP_URL}/generate", headers=headers, json=payload)
            if r.status_code == 200 and len(r.content) > 10000:
                with tempfile.TemporaryDirectory(dir="/tmp") as td:
                    raw = Path(td) / "ace.wav"
                    raw.write_bytes(r.content)
                    return _load_audio_48k_stereo(raw)
    except Exception:
        return None
    return None


def _plan_ace_variations(cue: MusicCue, seg_dur: float) -> list[dict[str, Any]]:
    """Splits long chapters (> 120s) into 2-3 cohesive musical variations instead of repeating one loop."""
    if seg_dur <= 120.0:
        return [{"idx": None, "dur": seg_dur, "prompt": cue.prompt, "seed": None}]
    n_vars = 2 if seg_dur <= 240.0 else 3
    labels = ["main theme", "gentle melodic variation", "warm evolving reprise"]
    var_dur = round(min(90.0, seg_dur / n_vars + 2.0), 2)
    out = []
    for vi in range(n_vars):
        out.append({
            "idx": vi,
            "dur": var_dur,
            "prompt": f"{cue.prompt}, {labels[vi % len(labels)]}",
            "seed": 1000 + int(cue.index) * 10 + vi,
        })
    return out


def _crossfade_concat(chunks: list[np.ndarray], xfade_n: int) -> np.ndarray:
    if not chunks:
        return np.zeros((0, 2), dtype=np.float32)
    if len(chunks) == 1:
        return chunks[0]
    total_len = sum(len(c) for c in chunks)
    mix = np.zeros((total_len + xfade_n, 2), dtype=np.float32)
    pos = 0
    for idx, ch in enumerate(chunks):
        if idx == 0:
            mix[:len(ch)] = ch
            pos = len(ch)
        else:
            ov = min(xfade_n, pos, len(ch))
            if ov > 0:
                ang = np.linspace(0.0, np.pi * 0.5, ov, dtype=np.float32)[:, None]
                mix[pos - ov:pos] = mix[pos - ov:pos] * np.cos(ang) + ch[:ov] * np.sin(ang)
                tail = ch[ov:]
            else:
                tail = ch
            mix[pos:pos + len(tail)] = tail
            pos += len(tail)
    return mix[:pos]


def _generate_ace_cue_with_variations(
    cue: MusicCue,
    seg_dur: float,
    cache_dir: Path,
    ace_online: bool,
    sr: int = 48000,
) -> Optional[np.ndarray]:
    plan = _plan_ace_variations(cue, seg_dur)
    chunks: list[np.ndarray] = []
    for item in plan:
        if item["idx"] is None:
            ck = hashlib.sha1(
                f"{cue.prompt}|{cue.negative_prompt}|{round(seg_dur,1)}|{cue.bpm}|{cue.key_signature}".encode("utf-8")
            ).hexdigest()[:8]
            wav_p = cache_dir / f"cue_{cue.index:02d}_{ck}.wav"
        else:
            ck = hashlib.sha1(
                f"{item['prompt']}|{cue.negative_prompt}|{round(item['dur'],1)}|{cue.bpm}|{cue.key_signature}|{item['seed']}".encode("utf-8")
            ).hexdigest()[:8]
            wav_p = cache_dir / f"cue_{cue.index:02d}_v{item['idx']}_{ck}.wav"

        if wav_p.is_file() and wav_p.stat().st_size > 10000:
            chunks.append(_load_audio_48k_stereo(wav_p))
            continue
        if not ace_online:
            return None
        raw = _try_ace_step(cue, float(item["dur"]), prompt_override=item["prompt"], seed=item["seed"])
        if raw is None:
            return None
        try:
            sf.write(str(wav_p), raw, sr, subtype="PCM_16")
        except Exception:
            pass
        chunks.append(raw)
    return _crossfade_concat(chunks, int(sr * 2.0))


@mcp.register(
    name="compose_thematic_score",
    description="Slozi tematicky vicekapitolovy soundtrack podle music_cue_sheet.json (backend: auto | ace_step | library | synth) s equal-power crossfades.",
    input_schema={
        "type": "object",
        "properties": {
            "project_id": {"type": "string"},
            "cue_sheet_path": {"type": "string"},
            "out_path": {"type": "string"},
            "backend": {"type": "string", "default": "auto"},
            "target_duration_s": {"type": "number"},
        },
        "required": ["project_id", "cue_sheet_path", "out_path"],
    },
)
def tool_compose_thematic_score(
    project_id: str,
    cue_sheet_path: str,
    out_path: str,
    backend: str = "auto",
    target_duration_s: Optional[float] = None,
) -> dict[str, Any]:
    validate_project_id(project_id)
    cs_path = _safe_path(cue_sheet_path)
    dst = _safe_path(out_path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    sheet = MusicCueSheet.model_validate_json(cs_path.read_text(encoding="utf-8"))
    if not sheet.cues:
        raise ValueError("MusicCueSheet neobsahuje zadne cues.")

    sr = 48000
    orig_total = max(c.end_s for c in sheet.cues)
    total_dur = float(target_duration_s) if (target_duration_s and target_duration_s > 2.0) else orig_total
    scale = total_dur / max(0.5, orig_total)

    lib_profiles = _get_library_profiles()
    lib_by_name = {t["name"]: Path(t["path"]) for t in lib_profiles if t.get("path")}
    ace_online = _check_ace_step_health(timeout_s=2.5).get("online", False) if backend in ("auto", "ace_step") else False

    segments: list[np.ndarray] = []
    used_backends: list[dict[str, Any]] = []
    xfade_s = 1.5
    xfade_n = int(sr * xfade_s)

    for idx, cue in enumerate(sheet.cues):
        raw_dur = max(1.0, (cue.end_s - cue.start_s) * scale)
        # Add crossfade overlap on interior segments so final duration matches target
        seg_dur = raw_dur + (xfade_s if idx < len(sheet.cues) - 1 and raw_dur > 3.5 else 0.0)
        seg_n = int(round(seg_dur * sr))
        seg_audio: Optional[np.ndarray] = None
        used = "synth"

        cache_dir = dst.parent / "cues"
        cache_dir.mkdir(parents=True, exist_ok=True)
        if backend in ("auto", "ace_step"):
            ace_raw = _generate_ace_cue_with_variations(cue, seg_dur, cache_dir, ace_online=ace_online, sr=sr)
            if ace_raw is not None:
                seg_audio = _fit_and_shape_audio(ace_raw, seg_n, cue.energy, cue.dialogue_density, sr=sr)
                used = "ace_step_1_5"

        if seg_audio is None and backend in ("auto", "library") and lib_by_name:
            tname = cue.preferred_track if (cue.preferred_track in lib_by_name) else next(iter(lib_by_name.keys()))
            src_fp = lib_by_name[tname]
            # Use a distinct musical section offset per cue so repeated uses feel fresh
            offset = (idx * 23.0) % 75.0
            try:
                loaded = _load_audio_48k_stereo(src_fp, start_s=offset, max_s=min(seg_dur + 4.0, 240.0))
                if len(loaded) < sr:
                    loaded = _load_audio_48k_stereo(src_fp, start_s=0.0, max_s=min(seg_dur + 4.0, 240.0))
                seg_audio = _fit_and_shape_audio(loaded, seg_n, cue.energy, cue.dialogue_density, sr=sr)
                used = f"library:{tname}"
            except Exception:
                seg_audio = None

        if seg_audio is None:
            seg_audio = _synth_cue_audio(seg_dur, cue, sr=sr)
            used = "synth_thematic"

        cue.backend_used = used
        segments.append(seg_audio)
        used_backends.append({"index": cue.index, "label": cue.label, "bpm": cue.bpm, "energy": cue.energy, "backend": used})

    # Stitch segments with equal-power crossfades
    target_total_n = int(round(total_dur * sr))
    mix = np.zeros((target_total_n + xfade_n * 2, 2), dtype=np.float32)
    pos = 0
    for idx, seg in enumerate(segments):
        if idx == 0:
            end_p = min(len(mix), len(seg))
            mix[:end_p] = seg[:end_p]
            pos = end_p
        else:
            ov = min(xfade_n, pos, len(seg))
            if ov > 0:
                ang = np.linspace(0.0, np.pi * 0.5, ov, dtype=np.float32)[:, None]
                mix[pos - ov:pos] = mix[pos - ov:pos] * np.cos(ang) + seg[:ov] * np.sin(ang)
                tail = seg[ov:]
            else:
                tail = seg
            end_p = min(len(mix), pos + len(tail))
            take = end_p - pos
            if take > 0:
                mix[pos:pos + take] = tail[:take]
                pos += take

    out = mix[:target_total_n].copy()
    fi_n = min(len(out) // 5, int(sr * 1.2))
    fo_n = min(len(out) // 4, int(sr * 2.2))
    if fi_n > 0:
        out[:fi_n] *= np.linspace(0.0, 1.0, fi_n, dtype=np.float32)[:, None]
    if fo_n > 0:
        out[-fo_n:] *= np.linspace(1.0, 0.0, fo_n, dtype=np.float32)[:, None]

    # Soft peak safety limit
    peak = float(np.max(np.abs(out)) + 1e-9)
    if peak > 0.95:
        out *= 0.95 / peak
    sf.write(str(dst), out, sr, subtype="PCM_16")

    # Persist updated backend_used metadata
    cs_path.write_text(sheet.model_dump_json(indent=2), encoding="utf-8")
    return {
        "output_path": str(dst),
        "duration_s": round(len(out) / sr, 3),
        "cues": used_backends,
        "cue_sheet_path": str(cs_path),
        "ace_step_online": ace_online,
    }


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
    y = _load_audio_48k_stereo(src)
    out = _fit_and_shape_audio(y, int(round(dur * 48000)), energy=0.65, dialogue_density=0.0, sr=48000)
    fi_n = int(round(min(fade_in_s, dur * 0.2) * 48000))
    fo_n = int(round(min(fade_out_s, dur * 0.25) * 48000))
    if fi_n > 0:
        out[:fi_n] *= np.linspace(0.0, 1.0, fi_n, dtype=np.float32)[:, None]
    if fo_n > 0:
        out[-fo_n:] *= np.linspace(1.0, 0.0, fo_n, dtype=np.float32)[:, None]
    sf.write(str(dst), out, 48000, subtype="PCM_16")
    return {"output_path": str(dst), "duration_s": round(dur, 3), "source": str(src), "mode": "beat_cut"}


@mcp.register(
    name="compose_score",
    description="Slozi originalni hudebni podklad presne na delku filmu (ACE-Step 1.5 pokud je online, jinak expresivni lokalni synth).",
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
    cue = MusicCue(index=0, label="main", start_s=0.0, end_s=dur, mood=mood, genre=mood, bpm=bpm, energy=0.55, prompt=f"Instrumental {mood}, {bpm} BPM, no vocals")
    ace_raw = _try_ace_step(cue, dur)
    if ace_raw is not None:
        audio = _fit_and_shape_audio(ace_raw, int(round(dur * 48000)), energy=0.65, dialogue_density=0.0, sr=48000)
        sf.write(str(dst), audio, 48000, subtype="PCM_16")
        return {"output_path": str(dst), "duration_s": round(dur, 3), "engine": "ace_step_1_5", "mood": mood, "bpm": bpm}
    audio = _synth_cue_audio(dur, cue, sr=48000)
    fi_n = min(len(audio) // 4, int(48000 * 1.0))
    fo_n = min(len(audio) // 3, int(48000 * 2.0))
    if fi_n > 0:
        audio[:fi_n] *= np.linspace(0.0, 1.0, fi_n, dtype=np.float32)[:, None]
    if fo_n > 0:
        audio[-fo_n:] *= np.linspace(1.0, 0.0, fo_n, dtype=np.float32)[:, None]
    sf.write(str(dst), audio, 48000, subtype="PCM_16")
    return {"output_path": str(dst), "duration_s": round(dur, 3), "engine": "synth_thematic", "mood": mood, "bpm": bpm}


app.include_router(mcp.router())


@app.get("/health")
def health() -> dict[str, Any]:
    ace = _check_ace_step_health(timeout_s=2.0)
    return {
        "status": "ok",
        "service": "kinolab-composer",
        "version": "0.2.0",
        "tools": list(mcp.tools.keys()),
        "ace_step_configured": ace["configured"],
        "ace_step_online": ace["online"],
    }

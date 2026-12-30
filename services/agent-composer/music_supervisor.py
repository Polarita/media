"""KinoLab Studio 2027 — Thematic Music Supervisor (scene/transcript/visual cues -> MusicCueSheet)."""

from __future__ import annotations

import re
import time
from pathlib import Path
from typing import Any, Optional

from studio_core.schemas import MusicCue, MusicCueSheet

SRT_BLOCK_RE = re.compile(
    r"(\d{2}):(\d{2}):(\d{2})[,.](\d{3})\s*-->\s*(\d{2}):(\d{2}):(\d{2})[,.](\d{3})\s*\n(.*?)(?=\n\s*\n|\Z)",
    re.S,
)


def _to_sec(h: str, m: str, s: str, ms: str) -> float:
    return int(h) * 3600 + int(m) * 60 + int(s) + int(ms) / 1000.0


def parse_srt_segments(srt_text: str) -> list[tuple[float, float, str]]:
    out: list[tuple[float, float, str]] = []
    if not srt_text:
        return out
    normalized = srt_text.replace("\r\n", "\n").strip()
    for m in SRT_BLOCK_RE.finditer(normalized):
        st = _to_sec(m.group(1), m.group(2), m.group(3), m.group(4))
        en = _to_sec(m.group(5), m.group(6), m.group(7), m.group(8))
        txt = re.sub(r"<[^>]+>", "", m.group(9)).replace("\n", " ").strip()
        if en > st and txt:
            out.append((st, en, txt))
    return out


def _dialogue_density(segments: list[tuple[float, float, str]], start_s: float, end_s: float) -> float:
    span = max(0.5, end_s - start_s)
    overlap = 0.0
    for st, en, _ in segments:
        lo = max(start_s, st)
        hi = min(end_s, en)
        if hi > lo:
            overlap += hi - lo
    return round(min(1.0, overlap / span), 3)


def _infer_theme_context(title: str, year: str, visual_notes_all: str, is_archival: bool = True) -> dict[str, Any]:
    blob = f"{title} {year} {visual_notes_all}".lower()
    year_int = int(year) if year.isdigit() else 0
    if any(k in blob for k in ["mejdan", "party", "párty", "oslava", "disc", "vinyl", "lp"]):
        if not is_archival and year_int >= 2015:
            return {
                "kind": "party_retro",
                "era": "modern upbeat",
                "global_key": "F major",
                "overall_style": "warm modern celebration underscore — upbeat acoustic guitar, Rhodes keys, light tight groove",
                "theme_summary": "Živá moderní atmosféra oslavy s teplým rytmem a pozitivní energií.",
            }
        return {
            "kind": "party_retro",
            "era": "early 1990s Czech" if year.startswith("199") else ("1980s retro" if year.startswith("198") else "vintage retro"),
            "global_key": "F major",
            "overall_style": "warm analog 90s house party underscore — nostalgic Rhodes & vinyl intimacy evolving into playful retro funk groove",
            "theme_summary": "Intimní nostalgický úvod se postupně promění v teplý, přátelský retro groove odpovídající domácímu mejdanu u vinylů.",
        }
    if any(k in blob for k in ["svatb", "wedding", "obrad", "obřad"]):
        if not is_archival:
            return {
                "kind": "wedding",
                "era": "modern romantic",
                "global_key": "G major",
                "overall_style": "tender acoustic strings, felt piano, warm modern romantic cinematic lift",
                "theme_summary": "Jemná moderní romantická klavírně-smyčcová linka s radostným vyvrcholením.",
            }
        return {
            "kind": "wedding",
            "era": f"{year} archival" if year else "timeless",
            "global_key": "G major",
            "overall_style": "tender acoustic strings, felt piano, romantic celebratory lift",
            "theme_summary": "Jemná romantická klavírně-smyčcová linka s radostným vyvrcholením.",
        }
    if any(k in blob for k in ["vánoc", "vanoc", "christmas", "stromeč"]):
        return {
            "kind": "christmas",
            "era": ("modern warm family" if not is_archival else (f"{year} family archive" if year else "warm family")),
            "global_key": "D major",
            "overall_style": "warm felt piano, celesta chimes, cozy acoustic guitar",
            "theme_summary": "Hřejivá rodinná vánoční atmosféra s jemným klavírem a akustickou kytarou.",
        }
    if any(k in blob for k in ["potap", "potáp", "underwater", "dovolen", "výlet", "vylet", "moř", "hory", "léto", "leto", "summer"]):
        if not is_archival:
            return {
                "kind": "travel",
                "era": "modern coastal cinematic",
                "global_key": "C major",
                "overall_style": "breezy acoustic guitar, warm strings, modern sunlit cinematic underscore",
                "theme_summary": "Lehká moderní cestovatelská atmosféra s akustickou kytarou a vzdušnými smyčkami.",
            }
        return {
            "kind": "travel",
            "era": f"{year} vintage" if year else "sunlit retro",
            "global_key": "C major",
            "overall_style": "breezy acoustic guitar, warm upright bass, sunny analog synth pad",
            "theme_summary": "Lehká cestovatelská atmosféra s akustickou kytarou a teplým analogovým pozadím.",
        }
    if not is_archival:
        return {
            "kind": "modern_general",
            "era": "modern cinematic",
            "global_key": "G major",
            "overall_style": "warm modern cinematic — felt piano, gentle strings, acoustic guitar",
            "theme_summary": "Moderní filmová hudba sladěná s náladou a tempem střihu.",
        }
    return {
        "kind": "archival_general",
        "era": f"{year} archival" if year else "nostalgic analog",
        "global_key": "F major",
        "overall_style": "warm nostalgic archival cinema — felt piano, gentle strings, analog tape warmth",
        "theme_summary": "Nostalgická archivní filmová hudba sladěná podle přechodů ČB/barva a tempa střihu.",
    }


def _match_library_track(
    target_bpm: int,
    target_energy: float,
    genre: str,
    mood: str,
    library_profiles: Optional[list[dict[str, Any]]],
) -> Optional[str]:
    if not library_profiles:
        return None
    best_name: Optional[str] = None
    best_score = -1e9
    g_blob = f"{genre} {mood}".lower()
    for tr in library_profiles:
        name = str(tr.get("name", ""))
        nl = name.lower()
        bpm = float(tr.get("bpm") or 100.0)
        energy = float(tr.get("energy") or 0.5)
        tags = " ".join(tr.get("mood_tags") or []).lower()
        # Closer BPM & energy score higher
        bpm_diff = min(abs(bpm - target_bpm), abs(bpm * 0.5 - target_bpm), abs(bpm * 2.0 - target_bpm))
        score = -0.06 * bpm_diff - 2.5 * abs(energy - target_energy)
        if ("funk" in g_blob or "groove" in g_blob or "party" in g_blob) and ("funk" in nl or "groove" in tags or "bright" in tags):
            score += 2.2
        if ("retro" in g_blob or "nostalg" in g_blob or "lo-fi" in g_blob or "ambient" in g_blob or "rhodes" in g_blob) and ("retro" in nl or "clean" in nl or "warm" in tags or "mellow" in tags):
            score += 2.2
        if target_energy >= 0.62 and energy >= 0.55:
            score += 0.9
        if target_energy <= 0.45 and energy <= 0.55:
            score += 0.9
        if score > best_score:
            best_score = score
            best_name = name
    return best_name


def _build_cue_profile(
    idx: int,
    label: str,
    start_s: float,
    end_s: float,
    scenes_in_span: list[dict[str, Any]],
    ctx: dict[str, Any],
    dlg_density: float,
    role: str,  # intro | chapter | credits
    visual_note: str,
    library_profiles: Optional[list[dict[str, Any]]],
    is_archival: bool = True,
) -> MusicCue:
    dur_min = max(0.05, (end_s - start_s) / 60.0)
    cuts_per_min = len(scenes_in_span) / dur_min if scenes_in_span else 1.0
    bw_ratio = (
        sum(1 for s in scenes_in_span if s.get("is_bw")) / len(scenes_in_span)
        if scenes_in_span
        else 0.0
    )
    avg_brightness = (
        sum(float(s.get("brightness", 60.0)) for s in scenes_in_span) / len(scenes_in_span)
        if scenes_in_span
        else 60.0
    )
    avg_chroma = (
        sum(float(s.get("mean_chroma", 12.0)) for s in scenes_in_span) / len(scenes_in_span)
        if scenes_in_span
        else 12.0
    )
    avg_warmth = (
        sum(float(s.get("warmth", 0.0)) for s in scenes_in_span) / len(scenes_in_span)
        if scenes_in_span
        else 0.0
    )
    avg_motion = (
        sum(float(s.get("motion_score", 0.0)) for s in scenes_in_span) / len(scenes_in_span)
        if scenes_in_span
        else 0.0
    )
    max_faces = max((int(s.get("faces_count", 0) or 0) for s in scenes_in_span), default=0)
    auto_captions = [str(s.get("visual_caption", "")).strip() for s in scenes_in_span if str(s.get("visual_caption", "")).strip()]
    auto_tags = sorted({t for s in scenes_in_span for t in (s.get("visual_tags") or [])})
    auto_vis_summary = ""
    if auto_captions:
        # Pick up to 2 representative unique captions for compact summary
        uniq = list(dict.fromkeys(auto_captions))
        auto_vis_summary = " / ".join(uniq[:2])
        if max_faces > 0 and "osob" not in auto_vis_summary.lower():
            auto_vis_summary += f" (osoby: {max_faces})"

    era = ctx["era"]
    gkey = ctx["global_key"]
    kind = ctx["kind"]

    if role == "intro":
        if not is_archival:
            mood = "warm inviting emotional"
            genre = "modern romantic cinema" if kind == "wedding" else "modern cinematic piano"
            instruments = ["felt piano", "warm strings", "soft acoustic guitar", "gentle cello"]
            bpm = 82
            energy = 0.36
            vis = visual_note or f"Úvodní titulek ({era})"
        else:
            mood = "nostalgic intimate inviting"
            genre = "retro lo-fi jazz piano" if kind == "party_retro" else "warm archival cinema"
            instruments = ["warm Rhodes electric piano", "soft brush drums", "tape hiss texture", "gentle upright bass"]
            bpm = 88 if kind == "party_retro" else 82
            energy = 0.34
            vis = visual_note or f"Úvodní titulek ({era} archivní estetika)"
    elif role == "credits":
        if not is_archival:
            mood = "warm uplifting heartfelt resolution"
            genre = "modern orchestral piano coda"
            instruments = ["felt piano", "warm strings", "soft acoustic guitar", "gentle cello"]
        else:
            mood = "bittersweet warm nostalgic resolution"
            genre = "analog synth & acoustic coda" if kind == "party_retro" else "warm orchestral piano coda"
            instruments = ["felt piano", "warm analog pad", "soft acoustic guitar", "gentle bass swell"]
        bpm = 84
        energy = 0.32
        vis = visual_note or "Závěrečné titulky — klidné doznění hlavního motivu"
    else:
        if bw_ratio >= 0.6:
            # Dark / B&W archival section
            mood = "nostalgic moody intimate vintage"
            genre = "warm retro ambient jazz" if kind == "party_retro" else "nostalgic archival piano"
            instruments = ["warm Rhodes piano", "muted acoustic guitar", "upright bass", "subtle analog tape pad"]
            base_bpm = 88 if avg_brightness < 45 else 92
            bpm = int(max(76, min(104, round(base_bpm + min(10.0, cuts_per_min * 1.4)))))
            energy = round(max(0.28, min(0.52, 0.32 + (avg_brightness / 255.0) * 0.25)), 2)
            if avg_motion >= 0.30:
                bpm = min(108, bpm + 4)
            vis = visual_note or auto_vis_summary or (
                f"Černobílé archivní záběry ({int(round(bw_ratio*100))}% ČB, jas {avg_brightness:.0f}, "
                f"{len(scenes_in_span)} scén, {cuts_per_min:.1f} střihů/min)"
            )
        elif kind == "party_retro":
            # Warm colorful 90s house party!
            mood = "playful warm joyful nostalgic retro"
            genre = "90s retro funk groove"
            instruments = ["warm funky bassline", "vintage Rhodes keys", "soft disco-funk rhythm guitar", "light tight drums"]
            base_bpm = 104 if (avg_chroma > 18 or avg_warmth > 8 or max_faces >= 1) else 98
            bpm = int(max(94, min(122, round(base_bpm + min(10.0, cuts_per_min * 1.2) + avg_motion * 8.0))))
            energy = round(max(0.58, min(0.88, 0.62 + (avg_chroma / 45.0) * 0.14 + avg_motion * 0.12)), 2)
            vis = visual_note or auto_vis_summary or (
                f"Teplé barevné záběry z oslavy/mejdanu (chroma {avg_chroma:.1f}, jas {avg_brightness:.0f}, "
                f"{len(scenes_in_span)} scén)"
            )
        else:
            mood = "warm uplifting nostalgic"
            genre = "indie acoustic cinematic"
            instruments = ["fingerpicked acoustic guitar", "warm piano", "light percussion", "soft analog strings"]
            bpm = int(max(84, min(112, round(92 + min(12.0, cuts_per_min * 1.5)))))
            bpm = int(max(84, min(118, round(bpm + avg_motion * 8.0 + (3.0 if "people" in auto_tags else 0.0)))))
            energy = round(max(0.45, min(0.82, 0.50 + (avg_chroma / 50.0) * 0.18 + avg_motion * 0.10)), 2)
            vis = visual_note or auto_vis_summary or f"Barevná pasáž ({len(scenes_in_span)} scén, jas {avg_brightness:.0f}, chroma {avg_chroma:.1f})"

    if dlg_density >= 0.25:
        energy = round(max(0.22, energy - 0.16), 2)
        arrange_note = "sparse arrangement, gentle underscore, wide midrange space for Czech spoken dialogue"
    else:
        arrange_note = "cohesive melodic phrasing, smooth bar transitions"

    mix_desc = "warm vintage analog mix" if is_archival else "clean modern cinematic studio mix"
    prompt = (
        f"Instrumental {era} {genre}, {mood}, featuring {', '.join(instruments)}, "
        f"{bpm} BPM, key of {gkey}, {arrange_note}, {mix_desc}, no vocals"
    )
    preferred = _match_library_track(bpm, energy, genre, mood, library_profiles)

    return MusicCue(
        index=idx,
        label=label,
        start_s=round(start_s, 3),
        end_s=round(end_s, 3),
        visual_summary=vis,
        mood=mood,
        genre=genre,
        era=era,
        instruments=instruments,
        key_signature=gkey,
        bpm=bpm,
        energy=energy,
        dialogue_density=dlg_density,
        prompt=prompt,
        negative_prompt="vocals, singing, speech, rap, harsh distortion, modern trap hi-hats, aggressive EDM",
        preferred_track=preferred,
    )


def build_cue_sheet(
    project_id: str,
    analysis_dict: dict[str, Any],
    script_dict: dict[str, Any],
    transcript_srt_text: str = "",
    visual_notes: Optional[dict[str, str]] = None,
    library_profiles: Optional[list[dict[str, Any]]] = None,
) -> MusicCueSheet:
    """Builds a cohesive, scene-aware, harmonically consistent MusicCueSheet."""
    title = str(script_dict.get("title") or project_id)
    year = str(script_dict.get("year") or "")
    vnotes = {str(k): str(v).strip() for k, v in (visual_notes or {}).items() if str(v).strip()}
    tmode = str(script_dict.get("treatment_mode") or "").strip().lower()
    if tmode in ("digital_modern", "underwater_grade"):
        is_archival = False
    elif tmode == "archival_restore" or script_dict.get("needs_ai_remaster") is True:
        is_archival = True
    else:
        year_int = int(year) if year.isdigit() else 0
        is_archival = not (year_int >= 2015)
    ctx = _infer_theme_context(title, year, " ".join(vnotes.values()), is_archival=is_archival)
    srt_segs = parse_srt_segments(transcript_srt_text)
    scenes = list(analysis_dict.get("scenes") or [])
    chapters = list(script_dict.get("chapters") or [])
    duration_s = float(analysis_dict.get("duration_s") or 60.0)

    cues: list[MusicCue] = []
    cue_idx = 0

    intro = script_dict.get("intro") or {}
    if intro.get("enabled", True):
        intro_dur = float(intro.get("duration_s") or 4.5)
        cues.append(
            _build_cue_profile(
                idx=cue_idx,
                label="Úvodní titulek",
                start_s=0.0,
                end_s=intro_dur,
                scenes_in_span=scenes[:1],
                ctx=ctx,
                dlg_density=0.0,
                role="intro",
                visual_note=vnotes.get("intro", ""),
                library_profiles=library_profiles,
                is_archival=is_archival,
            )
        )
        cue_idx += 1
        offset_s = intro_dur
    else:
        offset_s = 0.0

    if not chapters:
        chapters = [{"index": 1, "start_s": 0.0, "end_s": duration_s, "title": "Hlavní část"}]

    for ch in chapters:
        ch_num = ch.get("index", cue_idx)
        c_start = float(ch.get("start_s", 0.0))
        c_end = max(c_start + 1.0, float(ch.get("end_s", duration_s)))
        ch_title = str(ch.get("title") or f"Kapitola {ch_num}")
        ch_scenes = [
            s for s in scenes
            if float(s.get("end_s", 0.0)) > c_start and float(s.get("start_s", 0.0)) < c_end
        ]
        # Shift dialogue timestamps slightly for intro offset if subtitles are from narration/film
        dlg = _dialogue_density(srt_segs, c_start, c_end)
        vnote = vnotes.get(f"chapter_{ch_num}", "") or vnotes.get(str(ch_num), "")
        cues.append(
            _build_cue_profile(
                idx=cue_idx,
                label=f"{ch_title}",
                start_s=offset_s + c_start,
                end_s=offset_s + c_end,
                scenes_in_span=ch_scenes,
                ctx=ctx,
                dlg_density=dlg,
                role="chapter",
                visual_note=vnote,
                library_profiles=library_profiles,
                is_archival=is_archival,
            )
        )
        cue_idx += 1

    end_credits = script_dict.get("end_credits") or {}
    if end_credits.get("enabled", True):
        end_dur = float(end_credits.get("duration_s") or 6.0)
        last_end = cues[-1].end_s if cues else duration_s
        cues.append(
            _build_cue_profile(
                idx=cue_idx,
                label="Závěrečné titulky",
                start_s=last_end,
                end_s=last_end + end_dur,
                scenes_in_span=scenes[-1:],
                ctx=ctx,
                dlg_density=0.0,
                role="credits",
                visual_note=vnotes.get("credits", ""),
                library_profiles=library_profiles,
                is_archival=is_archival,
            )
        )

    return MusicCueSheet(
        project_id=project_id,
        theme_summary=ctx["theme_summary"],
        global_key=ctx["global_key"],
        overall_style=ctx["overall_style"],
        cues=cues,
        generator="scene_audio_supervisor_v1",
        created_at=time.time(),
    )

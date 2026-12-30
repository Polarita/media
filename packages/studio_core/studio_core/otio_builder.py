"""OpenTimelineIO timeline builder and compiler-plan extractor for KinoLab Studio 2027."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Optional

import opentimelineio as otio
from opentimelineio.opentime import RationalTime, TimeRange

from .schemas import DirectorScript, RenderedAssets


def _rt(seconds: float, fps: float) -> RationalTime:
    return RationalTime(round(max(0.0, seconds) * fps), fps)


def _range(start_s: float, dur_s: float, fps: float) -> TimeRange:
    return TimeRange(start_time=_rt(start_s, fps), duration=_rt(dur_s, fps))


def _make_clip(name: str, media_path: str, start_s: float, dur_s: float, fps: float, meta: Optional[dict[str, Any]] = None) -> otio.schema.Clip:
    clip = otio.schema.Clip(
        name=name,
        media_reference=otio.schema.ExternalReference(
            target_url=media_path,
            available_range=_range(0.0, max(dur_s, 0.1), fps),
        ),
        source_range=_range(start_s, dur_s, fps),
    )
    if meta:
        clip.metadata["kinolab"] = meta
    return clip


def _build_underwater_spans(scenes: Optional[list[Any]], video_duration_s: float, enabled: bool) -> list[tuple[float, float, float]]:
    """Return contiguous (start_s, end_s, underwater_strength) spans covering [0, video_duration_s]."""
    if not enabled or not scenes:
        return [(0.0, video_duration_s, 0.0)]

    items: list[tuple[float, float, bool, float]] = []
    for sc in sorted(scenes, key=lambda x: float(getattr(x, "start_s", 0.0) if not isinstance(x, dict) else x.get("start_s", 0.0))):
        if isinstance(sc, dict):
            st = float(sc.get("start_s", 0.0))
            en = float(sc.get("end_s", st))
            uw = bool(sc.get("is_underwater", False))
            uws = float(sc.get("underwater_strength", 0.0) or 0.0)
        else:
            st = float(getattr(sc, "start_s", 0.0))
            en = float(getattr(sc, "end_s", st))
            uw = bool(getattr(sc, "is_underwater", False))
            uws = float(getattr(sc, "underwater_strength", 0.0) or 0.0)
        st = max(0.0, min(video_duration_s, st))
        en = max(st, min(video_duration_s, en))
        if en - st <= 0.05:
            continue
        if uw and uws <= 0.0:
            uws = 0.55
        items.append((st, en, uw, uws if uw else 0.0))

    if not items or not any(it[2] for it in items):
        return [(0.0, video_duration_s, 0.0)]

    # Group contiguous same-state (underwater vs normal) spans
    grouped: list[tuple[float, float, bool, list[float]]] = []
    for st, en, uw, uws in items:
        if grouped and grouped[-1][2] == uw and st - grouped[-1][1] <= 0.5:
            g_st, _, g_uw, g_vals = grouped[-1]
            g_vals.append(uws)
            grouped[-1] = (g_st, max(grouped[-1][1], en), g_uw, g_vals)
        else:
            grouped.append((st, en, uw, [uws]))

    spans: list[tuple[float, float, float]] = []
    cursor = 0.0
    for g_st, g_en, g_uw, g_vals in grouped:
        if g_st - cursor > 0.1:
            spans.append((cursor, g_st, 0.0))
        strength = round(max(0.25, min(0.90, sum(g_vals) / len(g_vals))), 3) if g_uw else 0.0
        spans.append((max(cursor, g_st), g_en, strength))
        cursor = max(cursor, g_en)
    if video_duration_s - cursor > 0.1:
        spans.append((cursor, video_duration_s, 0.0))
    return spans or [(0.0, video_duration_s, 0.0)]


def _append_main_range(
    v1: otio.schema.Track,
    a1: otio.schema.Track,
    video_path: str,
    seg_start: float,
    seg_end: float,
    fps: float,
    uw_spans: list[tuple[float, float, float]],
    label_prefix: str,
) -> float:
    added = 0.0
    for idx, (sp_st, sp_en, uws) in enumerate(uw_spans):
        lo = max(seg_start, sp_st)
        hi = min(seg_end, sp_en)
        if hi - lo <= 0.2:
            continue
        dur = hi - lo
        meta: dict[str, Any] = {"role": "main", "underwater_strength": uws}
        suffix = f"_uw{idx}" if uws > 0.05 else f"_{idx}"
        clip_name = f"{label_prefix}{suffix}" if len(uw_spans) > 1 else label_prefix
        v1.append(_make_clip(clip_name, video_path, lo, dur, fps, meta))
        a1.append(_make_clip(f"Audio_{clip_name}", video_path, lo, dur, fps, {"role": "main_audio"}))
        added += dur
    if added <= 0.0 and seg_end - seg_start > 0.2:
        dur = seg_end - seg_start
        v1.append(_make_clip(label_prefix, video_path, seg_start, dur, fps, {"role": "main", "underwater_strength": 0.0}))
        a1.append(_make_clip(f"Audio_{label_prefix}", video_path, seg_start, dur, fps, {"role": "main_audio"}))
        added = dur
    return added


def build_otio_timeline(
    project_id: str,
    script: DirectorScript,
    video_path: str,
    video_duration_s: float,
    fps: float,
    assets: RenderedAssets,
    output_otio_path: str | Path,
    scenes: Optional[list[Any]] = None,
) -> dict[str, Any]:
    """Build a versioned OpenTimelineIO Timeline with V1_Video, V2_Titles, A1_Audio, A2_Music, and chapter markers."""
    tl = otio.schema.Timeline(name=script.title or project_id)
    tl.metadata["kinolab"] = {
        "project_id": project_id,
        "title": script.title,
        "year": script.year,
        "style": script.style,
        "fps": fps,
        "source_video": video_path,
        "source_duration_s": video_duration_s,
        "audio_mode": script.audio_mode,
        "fade_duration_s": script.fade_duration_s,
        "underwater_correction": bool(getattr(script, "underwater_correction", False)),
    }

    v1 = otio.schema.Track(name="V1_Video", kind=otio.schema.TrackKind.Video)
    v2 = otio.schema.Track(name="V2_Titles", kind=otio.schema.TrackKind.Video)
    a1 = otio.schema.Track(name="A1_Audio", kind=otio.schema.TrackKind.Audio)
    a2 = otio.schema.Track(name="A2_Music", kind=otio.schema.TrackKind.Audio)

    uw_enabled = bool(getattr(script, "underwater_correction", False))
    uw_spans = _build_underwater_spans(scenes, video_duration_s, uw_enabled)

    cursor_s = 0.0
    chapters_out: list[dict[str, Any]] = []

    # 1) Intro title card
    if script.intro.enabled and assets.intro_mp4:
        d = float(script.intro.duration_s)
        clip = _make_clip("IntroTitle", assets.intro_mp4, 0.0, d, fps, {"role": "intro", "style": script.intro.style, "underwater_strength": 0.0})
        v1.append(clip)
        v2.append(_make_clip("IntroTitleRef", assets.intro_mp4, 0.0, d, fps, {"role": "intro"}))
        a1.append(otio.schema.Gap(source_range=_range(0.0, d, fps)))
        chapters_out.append({"title": "Úvod", "start_s": round(cursor_s, 3), "end_s": round(cursor_s + d, 3)})
        cursor_s += d

    # 2) Main footage split by chapter cards (and underwater spans when enabled)
    sorted_chapters = sorted(script.chapters, key=lambda c: c.start_s)
    inserted_cards = [
        c for c in sorted_chapters
        if c.insert_card and str(c.index) in assets.chapter_cards_mp4 and 0.0 <= c.start_s < video_duration_s
    ]

    if not inserted_cards:
        added = _append_main_range(v1, a1, video_path, 0.0, video_duration_s, fps, uw_spans, "MainFootage")
        if sorted_chapters:
            for ch in sorted_chapters:
                ch_start = max(0.0, min(video_duration_s, float(ch.start_s)))
                ch_end = max(ch_start + 0.5, min(video_duration_s, float(ch.end_s)))
                tl_start = cursor_s + ch_start
                tl_end = cursor_s + ch_end
                v1.markers.append(
                    otio.schema.Marker(name=ch.title, marked_range=_range(tl_start, 0.0, fps), color=otio.schema.MarkerColor.CYAN)
                )
                chapters_out.append({"title": ch.title, "start_s": round(tl_start, 3), "end_s": round(tl_end, 3)})
        else:
            chapters_out.append({"title": script.title or "Film", "start_s": round(cursor_s, 3), "end_s": round(cursor_s + video_duration_s, 3)})
        cursor_s += added if added > 0 else video_duration_s
    else:
        seg_start = 0.0
        for ch in inserted_cards:
            split_pt = max(seg_start, min(video_duration_s, float(ch.start_s)))
            if split_pt - seg_start > 0.2:
                cursor_s += _append_main_range(v1, a1, video_path, seg_start, split_pt, fps, uw_spans, f"Main_{seg_start:.1f}")
            card_path = assets.chapter_cards_mp4[str(ch.index)]
            cd = float(ch.card_duration_s)
            v1.append(_make_clip(f"ChapterCard_{ch.index}", card_path, 0.0, cd, fps, {"role": "chapter_card", "title": ch.title, "underwater_strength": 0.0}))
            v2.append(_make_clip(f"ChapterCardRef_{ch.index}", card_path, 0.0, cd, fps, {"role": "chapter_card"}))
            a1.append(otio.schema.Gap(source_range=_range(0.0, cd, fps)))
            chapters_out.append({"title": ch.title, "start_s": round(cursor_s, 3), "end_s": round(cursor_s + cd, 3)})
            cursor_s += cd
            seg_start = split_pt
        if video_duration_s - seg_start > 0.2:
            cursor_s += _append_main_range(v1, a1, video_path, seg_start, video_duration_s, fps, uw_spans, "Main_Tail")

    # 3) End credits
    if script.end_credits.enabled and assets.end_credits_mp4:
        d = float(script.end_credits.duration_s)
        clip = _make_clip("EndCredits", assets.end_credits_mp4, 0.0, d, fps, {"role": "end_credits", "style": script.end_credits.style, "underwater_strength": 0.0})
        v1.append(clip)
        v2.append(_make_clip("EndCreditsRef", assets.end_credits_mp4, 0.0, d, fps, {"role": "end_credits"}))
        a1.append(otio.schema.Gap(source_range=_range(0.0, d, fps)))
        chapters_out.append({"title": "Závěrečné titulky", "start_s": round(cursor_s, 3), "end_s": round(cursor_s + d, 3)})
        cursor_s += d

    # Track music bed placeholder matching full duration
    a2.append(otio.schema.Gap(source_range=_range(0.0, max(cursor_s, 0.1), fps)))

    tl.tracks.append(v1)
    tl.tracks.append(v2)
    tl.tracks.append(a1)
    tl.tracks.append(a2)
    tl.metadata["kinolab"]["chapters"] = chapters_out
    tl.metadata["kinolab"]["total_duration_s"] = round(cursor_s, 3)

    out_p = Path(output_otio_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    otio.adapters.write_to_file(tl, str(out_p))

    return {
        "otio_path": str(out_p),
        "total_duration_s": round(cursor_s, 3),
        "chapters": chapters_out,
        "video_segments": len(v1),
        "underwater_spans": len([x for x in uw_spans if x[2] > 0.05]),
    }


def extract_render_plan(otio_path: str | Path) -> dict[str, Any]:
    """Read an .otio file back and produce a clean deterministic segment plan for FFmpeg compilation."""
    tl = otio.adapters.read_from_file(str(otio_path))
    meta = dict(tl.metadata.get("kinolab") or {})
    fps = float(meta.get("fps") or 25.0)
    v1 = next((t for t in tl.tracks if t.name == "V1_Video"), None)
    if v1 is None:
        raise ValueError("OTIO timeline neobsahuje stopu V1_Video")

    segments: list[dict[str, Any]] = []
    for item in v1:
        if not isinstance(item, otio.schema.Clip):
            continue
        sr = item.source_range
        start_s = float(sr.start_time.to_seconds()) if sr else 0.0
        dur_s = float(sr.duration.to_seconds()) if sr else 1.0
        url = getattr(item.media_reference, "target_url", "")
        kmeta = dict(item.metadata.get("kinolab") or {})
        segments.append({
            "name": item.name,
            "role": kmeta.get("role", "main"),
            "path": url,
            "start_s": round(start_s, 4),
            "duration_s": round(dur_s, 4),
            "underwater_strength": float(kmeta.get("underwater_strength", 0.0) or 0.0),
        })

    raw_chapters = meta.get("chapters") or []
    chapters: list[dict[str, Any]] = [
        {
            "title": str(ch.get("title", "Kapitola")),
            "start_s": float(ch.get("start_s", 0.0)),
            "end_s": float(ch.get("end_s", 0.0)),
        }
        for ch in raw_chapters
    ]
    return {
        "title": str(meta.get("title", tl.name) or ""),
        "fps": float(fps),
        "audio_mode": str(meta.get("audio_mode", "music_cc")),
        "fade_duration_s": float(meta.get("fade_duration_s", 0.75)),
        "chapters": chapters,
        "total_duration_s": float(meta.get("total_duration_s", 0.0) or 0.0),
        "segments": segments,
    }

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


def build_otio_timeline(
    project_id: str,
    script: DirectorScript,
    video_path: str,
    video_duration_s: float,
    fps: float,
    assets: RenderedAssets,
    output_otio_path: str | Path,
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
    }

    v1 = otio.schema.Track(name="V1_Video", kind=otio.schema.TrackKind.Video)
    v2 = otio.schema.Track(name="V2_Titles", kind=otio.schema.TrackKind.Video)
    a1 = otio.schema.Track(name="A1_Audio", kind=otio.schema.TrackKind.Audio)
    a2 = otio.schema.Track(name="A2_Music", kind=otio.schema.TrackKind.Audio)

    cursor_s = 0.0
    chapters_out: list[dict[str, Any]] = []

    # 1) Intro title card
    if script.intro.enabled and assets.intro_mp4:
        d = float(script.intro.duration_s)
        clip = _make_clip("IntroTitle", assets.intro_mp4, 0.0, d, fps, {"role": "intro", "style": script.intro.style})
        v1.append(clip)
        v2.append(_make_clip("IntroTitleRef", assets.intro_mp4, 0.0, d, fps, {"role": "intro"}))
        a1.append(otio.schema.Gap(source_range=_range(0.0, d, fps)))
        chapters_out.append({"title": "Úvod", "start_s": round(cursor_s, 3), "end_s": round(cursor_s + d, 3)})
        cursor_s += d

    # 2) Main footage split by chapter cards (if any chapter asks for insert_card)
    sorted_chapters = sorted(script.chapters, key=lambda c: c.start_s)
    inserted_cards = [
        c for c in sorted_chapters
        if c.insert_card and str(c.index) in assets.chapter_cards_mp4 and 0.0 <= c.start_s < video_duration_s
    ]

    if not inserted_cards:
        # Single continuous main clip with chapter markers
        main_clip = _make_clip("MainFootage", video_path, 0.0, video_duration_s, fps, {"role": "main"})
        v1.append(main_clip)
        a1.append(_make_clip("MainAudio", video_path, 0.0, video_duration_s, fps, {"role": "main_audio"}))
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
        cursor_s += video_duration_s
    else:
        seg_start = 0.0
        for ch in inserted_cards:
            split_pt = max(seg_start, min(video_duration_s, float(ch.start_s)))
            if split_pt - seg_start > 0.2:
                seg_dur = split_pt - seg_start
                v1.append(_make_clip(f"Main_{seg_start:.1f}", video_path, seg_start, seg_dur, fps, {"role": "main"}))
                a1.append(_make_clip(f"Audio_{seg_start:.1f}", video_path, seg_start, seg_dur, fps, {"role": "main_audio"}))
                cursor_s += seg_dur
            card_path = assets.chapter_cards_mp4[str(ch.index)]
            cd = float(ch.card_duration_s)
            v1.append(_make_clip(f"ChapterCard_{ch.index}", card_path, 0.0, cd, fps, {"role": "chapter_card", "title": ch.title}))
            v2.append(_make_clip(f"ChapterCardRef_{ch.index}", card_path, 0.0, cd, fps, {"role": "chapter_card"}))
            a1.append(otio.schema.Gap(source_range=_range(0.0, cd, fps)))
            chapters_out.append({"title": ch.title, "start_s": round(cursor_s, 3), "end_s": round(cursor_s + cd, 3)})
            cursor_s += cd
            seg_start = split_pt
        if video_duration_s - seg_start > 0.2:
            tail_dur = video_duration_s - seg_start
            v1.append(_make_clip("Main_Tail", video_path, seg_start, tail_dur, fps, {"role": "main"}))
            a1.append(_make_clip("Audio_Tail", video_path, seg_start, tail_dur, fps, {"role": "main_audio"}))
            cursor_s += tail_dur

    # 3) End credits
    if script.end_credits.enabled and assets.end_credits_mp4:
        d = float(script.end_credits.duration_s)
        clip = _make_clip("EndCredits", assets.end_credits_mp4, 0.0, d, fps, {"role": "end_credits", "style": script.end_credits.style})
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
        })

    return {
        "title": meta.get("title", tl.name),
        "fps": fps,
        "audio_mode": meta.get("audio_mode", "music_cc"),
        "fade_duration_s": float(meta.get("fade_duration_s", 0.75)),
        "chapters": meta.get("chapters", []),
        "total_duration_s": meta.get("total_duration_s", 0.0),
        "segments": segments,
    }

"""Deterministic + optionally AI-assisted Film Director script generator."""

from __future__ import annotations

import re
from pathlib import Path

from studio_core.schemas import (
    ChapterSpec,
    CreditsSection,
    DirectorScript,
    EndCreditsSpec,
    IntroTitleSpec,
    RestoreParams,
    VideoAnalysis,
)


def _guess_title_and_year(input_path: str) -> tuple[str, str]:
    stem = Path(input_path).stem
    m = re.match(r"^(19\d{2}|20\d{2})[\s._-]+(.+)$", stem)
    if m:
        year = m.group(1)
        clean = m.group(2).replace("_", " ").replace("-", " ").strip()
        return f"{year} · {clean}", year
    return stem.replace("_", " ").replace("-", " ").strip(), ""


def generate_director_script(analysis: VideoAnalysis, style: str = "retro8mm") -> DirectorScript:
    title, year = _guess_title_and_year(analysis.input_path)
    scenes = analysis.scenes
    has_bw = any(s.is_bw for s in scenes)
    has_color = any(not s.is_bw for s in scenes)

    # Group contiguous B&W / color blocks into meaningful chapters
    chapters: list[ChapterSpec] = []
    if scenes:
        cur_bw = scenes[0].is_bw
        cur_start = scenes[0].start_s
        cur_end = scenes[0].end_s
        ch_idx = 1
        for sc in scenes[1:]:
            if sc.is_bw == cur_bw and (sc.end_s - cur_start) < 240.0:
                cur_end = sc.end_s
            else:
                ch_label = "Černobílá vzpomínka" if cur_bw else "Barevná část"
                if ch_idx == 1:
                    ch_label = "Úvodní záběry" if not cur_bw else "Černobílý úvod"
                chapters.append(
                    ChapterSpec(
                        index=ch_idx,
                        start_s=round(cur_start, 2),
                        end_s=round(cur_end, 2),
                        title=ch_label,
                        subtitle=f"{int(cur_start // 60):02d}:{int(cur_start % 60):02d} – {int(cur_end // 60):02d}:{int(cur_end % 60):02d}",
                        insert_card=(ch_idx > 1 and (cur_end - cur_start) >= 15.0),
                        card_duration_s=3.0,
                    )
                )
                ch_idx += 1
                cur_bw = sc.is_bw
                cur_start = sc.start_s
                cur_end = sc.end_s
        ch_label = "Finále" if ch_idx > 1 else ("Archivní záznam" if not cur_bw else "Černobílá vzpomínka")
        chapters.append(
            ChapterSpec(
                index=ch_idx,
                start_s=round(cur_start, 2),
                end_s=round(cur_end, 2),
                title=ch_label,
                subtitle=f"{int(cur_start // 60):02d}:{int(cur_start % 60):02d} – {int(cur_end // 60):02d}:{int(cur_end % 60):02d}",
                insert_card=(ch_idx > 1 and (cur_end - cur_start) >= 15.0),
                card_duration_s=3.0,
            )
        )
    else:
        chapters = [
            ChapterSpec(index=1, start_s=0.0, end_s=round(analysis.duration_s, 2), title=title, insert_card=False)
        ]

    # Limit inserted chapter cards to 4 so archival films stay classy
    inserted = 0
    for ch in chapters:
        if ch.insert_card:
            if inserted >= 4:
                ch.insert_card = False
            else:
                inserted += 1

    desc_parts = ["Archivní film restaurovaný a sestříhaný v KinoLab Studio 2027."]
    if has_bw and has_color:
        desc_parts.append("Obsahuje kombinaci černobílých i barevných částí.")
    elif has_bw:
        desc_parts.append("Původně černobílý záznam s automatickou AI kolorizací.")

    mood = "nostalgic 90s retro" if year.startswith("199") else "warm archival cinema"
    intro_sub = f"Rodinný archiv{' · Restaurováno' if year else ''}"
    return DirectorScript(
        title=title,
        year=year,
        description=" ".join(desc_parts),
        style=style if style in ("retro8mm", "classic", "modern") else "retro8mm",
        intro=IntroTitleSpec(
            enabled=True,
            style=style if style in ("retro8mm", "classic", "modern") else "retro8mm",
            title=title,
            subtitle=intro_sub,
            year=year,
            duration_s=4.5,
        ),
        chapters=chapters,
        lower_thirds=[],
        end_credits=EndCreditsSpec(
            enabled=True,
            style=style if style in ("retro8mm", "classic", "modern") else "retro8mm",
            title="Konec filmu",
            subtitle=f"{title} · Restaurováno v KinoLab Studio 2027",
            duration_s=6.0,
            sections=[
                CreditsSection(heading="Obraz & Kolorizace", items=["SCUNet-GAN · DDColor-Large · Real-ESRGAN 2×"]),
                CreditsSection(heading="Režie, Střih & Titulky", items=["KinoLab AI Director · PySceneDetect · Remotion 4"]),
                CreditsSection(heading="Timeline & Master", items=["OpenTimelineIO · FFmpeg EBU R128"]),
            ],
        ),
        music_mood=mood,
        fade_duration_s=0.75,
        audio_mode="music_cc",
        restore_params=RestoreParams(auto_colorize_bw=has_bw),
    )

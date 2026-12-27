"""Deterministic + AI-informed Film Director script generator."""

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


def _guess_title_and_year(source: str) -> tuple[str, str]:
    raw = source or "Archivní film"
    stem = Path(raw).stem if ("/" in raw or "." in Path(raw).name) else raw
    # YYYY-MM Název or YYYY_MM_Název
    m_ym = re.match(r"^(19\d{2}|20\d{2})[\s._-]+(0[1-9]|1[0-2])[\s._-]+(.+)$", stem)
    if m_ym:
        year, month, rest = m_ym.groups()
        clean = rest.replace("_", " ").replace("-", " ").strip()
        return f"{year}/{month} · {clean}", year
    # YYYY Název
    m = re.match(r"^(19\d{2}|20\d{2})[\s._-]+(.+)$", stem)
    if m:
        year = m.group(1)
        clean = m.group(2).replace("_", " ").replace("-", " ").strip()
        return f"{year} · {clean}", year
    return stem.replace("_", " ").replace("-", " ").strip(), ""


def _fmt_range(st: float, en: float) -> str:
    return f"{int(st // 60):02d}:{int(st % 60):02d} – {int(en // 60):02d}:{int(en % 60):02d}"


def generate_director_script(analysis: VideoAnalysis, style: str = "retro8mm", source_name: str = "") -> DirectorScript:
    title, year = _guess_title_and_year(source_name or analysis.input_path)
    scenes = analysis.scenes
    has_bw = any(s.is_bw for s in scenes)
    has_color = any(not s.is_bw for s in scenes)
    uw_count = sum(1 for s in scenes if getattr(s, "is_underwater", False))
    avg_sharpness = (sum(s.sharpness for s in scenes) / len(scenes)) if scenes else 100.0

    # AI decision: is heavy AI video restoration needed?
    year_int = int(year) if year.isdigit() else 0
    codec = (analysis.codec_name or "").upper() or "VIDEO"
    field_order = (analysis.field_order or "").lower()
    is_interlaced = field_order not in ("", "progressive", "unknown")
    is_old_or_archival = (
        bool(has_bw)
        or (0 < analysis.height <= 576)
        or (0 < year_int < 2010)
        or is_interlaced
        or (avg_sharpness < 45.0 and analysis.height < 1080)
    )

    resolved_style = style if style in ("retro8mm", "classic", "modern") else "retro8mm"
    if is_old_or_archival:
        treatment_mode = "archival_restore"
        needs_ai_remaster = True
        underwater_correction = uw_count > 0
        reasons = []
        if has_bw:
            reasons.append("černobílé záběry")
        if 0 < analysis.height <= 576:
            reasons.append(f"nízké SD rozlišení {analysis.width}×{analysis.height}")
        if 0 < year_int < 2010:
            reasons.append(f"archivní ročník {year_int}")
        if is_interlaced:
            reasons.append(f"prokládaný obraz ({field_order})")
        if avg_sharpness < 45.0 and analysis.height < 1080:
            reasons.append(f"nižší ostrost ({avg_sharpness:.0f})")
        treatment_reason = f"Doporučen plný AI remaster obrazu ({', '.join(reasons)})."
        if uw_count > 0:
            treatment_reason += f" Navíc detekováno {uw_count} podvodních scén se zapnutou barevnou korekcí."
    elif uw_count > 0:
        treatment_mode = "underwater_grade"
        needs_ai_remaster = False
        underwater_correction = True
        if year_int >= 2015 and resolved_style == "retro8mm":
            resolved_style = "modern"
        treatment_reason = (
            f"Moderní digitální záznam ({analysis.width}×{analysis.height} {codec}) — "
            f"těžký AI remaster obrazu není nutný (přeskočeno). "
            f"Detekováno {uw_count} podvodních scén → automatická obnova barev pod vodou jen na podvodních záběrech."
        )
    else:
        treatment_mode = "digital_modern"
        needs_ai_remaster = False
        underwater_correction = False
        if year_int >= 2015 and resolved_style == "retro8mm":
            resolved_style = "modern"
        treatment_reason = (
            f"Moderní digitální HD/4K záznam ({analysis.width}×{analysis.height} {codec}) — "
            f"těžký AI remaster obrazu není nutný (přeskočeno), použije se čistý střih, titulky, hudba a EBU R128 master."
        )

    # Build chapters: prefer named subfolders when present, else B&W/color + underwater separation
    chapters: list[ChapterSpec] = []
    named_subdirs = { (s.source_subdir or "").strip() for s in scenes if (s.source_subdir or "").strip() }
    if scenes and named_subdirs:
        cur_sub = (scenes[0].source_subdir or "").strip()
        cur_start = scenes[0].start_s
        cur_end = scenes[0].end_s
        ch_idx = 1
        for sc in scenes[1:]:
            sc_sub = (sc.source_subdir or "").strip()
            if sc_sub == cur_sub:
                cur_end = sc.end_s
            else:
                ch_label = cur_sub.split("/")[-1] if cur_sub else ("Pod hladinou" if any(x.is_underwater for x in scenes if x.start_s >= cur_start and x.end_s <= cur_end) else "Hlavní záběry")
                chapters.append(
                    ChapterSpec(
                        index=ch_idx,
                        start_s=round(cur_start, 2),
                        end_s=round(cur_end, 2),
                        title=ch_label,
                        subtitle=_fmt_range(cur_start, cur_end),
                        insert_card=(ch_idx > 1 and (cur_end - cur_start) >= 12.0),
                        card_duration_s=3.0,
                    )
                )
                ch_idx += 1
                cur_sub = sc_sub
                cur_start = sc.start_s
                cur_end = sc.end_s
        ch_label = cur_sub.split("/")[-1] if cur_sub else "Finále"
        chapters.append(
            ChapterSpec(
                index=ch_idx,
                start_s=round(cur_start, 2),
                end_s=round(cur_end, 2),
                title=ch_label,
                subtitle=_fmt_range(cur_start, cur_end),
                insert_card=(ch_idx > 1 and (cur_end - cur_start) >= 12.0),
                card_duration_s=3.0,
            )
        )
    elif scenes:
        def _state(sc) -> tuple[bool, bool]:
            return (bool(sc.is_bw), bool(getattr(sc, "is_underwater", False)))

        cur_state = _state(scenes[0])
        cur_start = scenes[0].start_s
        cur_end = scenes[0].end_s
        ch_idx = 1
        for sc in scenes[1:]:
            st_key = _state(sc)
            if st_key == cur_state and (sc.end_s - cur_start) < 240.0:
                cur_end = sc.end_s
            else:
                cur_bw, cur_uw = cur_state
                if cur_uw:
                    ch_label = "Pod hladinou"
                elif uw_count > 0:
                    ch_label = "Nad hladinou"
                elif cur_bw:
                    ch_label = "Černobílý úvod" if ch_idx == 1 else "Černobílá vzpomínka"
                else:
                    ch_label = "Úvodní záběry" if ch_idx == 1 else "Barevná část"
                chapters.append(
                    ChapterSpec(
                        index=ch_idx,
                        start_s=round(cur_start, 2),
                        end_s=round(cur_end, 2),
                        title=ch_label,
                        subtitle=_fmt_range(cur_start, cur_end),
                        insert_card=(ch_idx > 1 and (cur_end - cur_start) >= 15.0),
                        card_duration_s=3.0,
                    )
                )
                ch_idx += 1
                cur_state = st_key
                cur_start = sc.start_s
                cur_end = sc.end_s
        cur_bw, cur_uw = cur_state
        if cur_uw:
            ch_label = "Pod hladinou"
        elif uw_count > 0 and ch_idx > 1:
            ch_label = "Návrat nad hladinu"
        elif ch_idx > 1:
            ch_label = "Finále"
        else:
            ch_label = "Archivní záznam" if not cur_bw else "Černobílá vzpomínka"
        chapters.append(
            ChapterSpec(
                index=ch_idx,
                start_s=round(cur_start, 2),
                end_s=round(cur_end, 2),
                title=ch_label,
                subtitle=_fmt_range(cur_start, cur_end),
                insert_card=(ch_idx > 1 and (cur_end - cur_start) >= 15.0),
                card_duration_s=3.0,
            )
        )
    else:
        chapters = [
            ChapterSpec(index=1, start_s=0.0, end_s=round(analysis.duration_s, 2), title=title, insert_card=False)
        ]

    # Limit inserted chapter cards to 6 so films stay classy
    inserted = 0
    for ch in chapters:
        if ch.insert_card:
            if inserted >= 6:
                ch.insert_card = False
            else:
                inserted += 1

    desc_parts = ["Rodinný film zpracovaný v KinoLab Studio 2027."]
    if has_bw and has_color:
        desc_parts.append("Obsahuje kombinaci černobílých i barevných částí.")
    elif has_bw:
        desc_parts.append("Původně černobílý záznam s automatickou AI kolorizací.")
    if uw_count > 0:
        desc_parts.append(f"Obsahuje {uw_count} podvodních záběrů s barevnou korekcí.")

    mood = "ambient coastal documentary" if uw_count > 0 else ("nostalgic 90s retro" if year.startswith("199") else "warm archival cinema")
    intro_sub = f"Rodinný archiv{' · Restaurováno' if needs_ai_remaster else (' · Podvodní edice' if uw_count > 0 else '')}"
    credits_sub = f"{title} · {'Restaurováno' if needs_ai_remaster else 'Sestříháno'} v KinoLab Studio 2027"
    return DirectorScript(
        title=title,
        year=year,
        description=" ".join(desc_parts),
        style=resolved_style,
        intro=IntroTitleSpec(
            enabled=True,
            style=resolved_style,
            title=title,
            subtitle=intro_sub,
            year=year,
            duration_s=4.5,
        ),
        chapters=chapters,
        lower_thirds=[],
        end_credits=EndCreditsSpec(
            enabled=True,
            style=resolved_style,
            title="Konec filmu",
            subtitle=credits_sub,
            duration_s=6.0,
            sections=[
                CreditsSection(
                    heading="Obraz & Kolorizace" if needs_ai_remaster else "Obraz & Barevná korekce",
                    items=["SCUNet-GAN · DDColor-Large · Real-ESRGAN 2×"] if needs_ai_remaster else (["FFmpeg Underwater Color Recovery · EBU R128"] if uw_count > 0 else ["Originální HD/4K záznam · Čistý střih"]),
                ),
                CreditsSection(heading="Režie, Střih & Titulky", items=["KinoLab AI Director · PySceneDetect · Remotion 4"]),
                CreditsSection(heading="Timeline & Master", items=["OpenTimelineIO · FFmpeg EBU R128"]),
            ],
        ),
        music_mood=mood,
        fade_duration_s=0.75,
        audio_mode="music_cc",
        restore_params=RestoreParams(auto_colorize_bw=has_bw),
        treatment_mode=treatment_mode,
        needs_ai_remaster=needs_ai_remaster,
        underwater_correction=underwater_correction,
        treatment_reason=treatment_reason,
    )

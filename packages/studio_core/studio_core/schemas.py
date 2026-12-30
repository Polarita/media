from __future__ import annotations

import re
import time
from typing import Any, Literal, Optional

from pydantic import BaseModel, Field, field_validator

SLUG_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{1,63}$")
TitleStyle = Literal["retro8mm", "classic", "modern"]


def validate_project_id(value: str) -> str:
    if not SLUG_RE.match(value):
        raise ValueError("project_id musi byt 2-64 znaku [a-z0-9_-]")
    return value


class SceneInfo(BaseModel):
    index: int
    start_s: float
    end_s: float
    duration_s: float
    is_bw: bool = False
    mean_chroma: float = 0.0
    p95_chroma: float = 0.0
    color_pixel_ratio: float = 0.0
    brightness: float = 0.0
    sharpness: float = 0.0
    keyframe_relpath: Optional[str] = None
    label: str = ""
    visual_caption: str = ""
    visual_tags: list[str] = Field(default_factory=list)
    faces_count: int = 0
    warmth: float = 0.0
    motion_score: float = 0.0
    is_underwater: bool = False
    underwater_strength: float = 0.0
    source_subdir: str = ""
    source_clip_name: str = ""


class VideoAnalysis(BaseModel):
    input_path: str
    duration_s: float
    width: int
    height: int
    fps: float
    has_audio: bool = False
    codec_name: str = ""
    field_order: str = ""
    underwater_scenes_count: int = 0
    crop: list[int] = Field(default_factory=lambda: [0, 0, 0, 0])
    scenes: list[SceneInfo] = Field(default_factory=list)
    analyzed_at: float = Field(default_factory=time.time)


class IntroTitleSpec(BaseModel):
    enabled: bool = True
    style: TitleStyle = "retro8mm"
    title: str = "Archivní film"
    subtitle: str = ""
    year: str = ""
    duration_s: float = Field(default=4.5, ge=1.5, le=12.0)


class ChapterSpec(BaseModel):
    index: int
    start_s: float = Field(ge=0.0)
    end_s: float = Field(gt=0.0)
    title: str
    subtitle: str = ""
    insert_card: bool = False
    card_duration_s: float = Field(default=3.0, ge=1.5, le=8.0)


class LowerThirdSpec(BaseModel):
    text: str
    subtext: str = ""
    at_s: float = Field(ge=0.0)
    duration_s: float = Field(default=4.0, ge=1.5, le=10.0)


class CreditsSection(BaseModel):
    heading: str
    items: list[str] = Field(default_factory=list)


class EndCreditsSpec(BaseModel):
    enabled: bool = True
    style: TitleStyle = "retro8mm"
    title: str = "Konec filmu"
    subtitle: str = "Restaurováno v KinoLab Studio 2027"
    sections: list[CreditsSection] = Field(default_factory=list)
    duration_s: float = Field(default=6.0, ge=2.0, le=30.0)


class RestoreParams(BaseModel):
    denoise_engine: str = "scunet_gan"
    denoise_sigma: float = 35.0
    work_width: int = 768
    upscale_engine: str = "realesrgan_x2"
    dust_strength: int = 50
    stabilize_strength: int = 55
    deflicker: bool = True
    auto_wb: bool = False
    auto_colorize_bw: bool = True
    colorize_model: str = "ddcolor_large"
    colorize_strength: float = 0.85
    shadow_lift: float = 0.0
    gamma: float = 1.06
    contrast: float = 1.18
    warm_fix: float = 0.10
    saturation: float = 1.20
    sharpen: float = 0.20
    grain_strength: float = 3.0
    framing: str = "blur_16_9"
    output_res: str = "1080p"
    audio_mode: str = "music_cc"
    crop_auto: bool = True
    crop_x: int = 0
    crop_y: int = 0
    crop_w: int = 0
    crop_h: int = 0
    mode: str = "full"
    sample_start: float = 0.0
    suffix: str = "-studio-restored"


class MusicCue(BaseModel):
    index: int
    label: str
    start_s: float = Field(ge=0.0)
    end_s: float = Field(gt=0.0)
    visual_summary: str = ""
    mood: str = "nostalgic warm"
    genre: str = "retro cinematic"
    era: str = ""
    instruments: list[str] = Field(default_factory=list)
    key_signature: str = "C major"
    bpm: int = Field(default=96, ge=50, le=180)
    energy: float = Field(default=0.5, ge=0.0, le=1.0)
    dialogue_density: float = Field(default=0.0, ge=0.0, le=1.0)
    prompt: str = ""
    negative_prompt: str = "vocals, singing, speech, harsh distortion"
    preferred_track: Optional[str] = None
    backend_used: Optional[str] = None


class MusicCueSheet(BaseModel):
    project_id: str
    theme_summary: str = ""
    global_key: str = "C major"
    overall_style: str = ""
    cues: list[MusicCue] = Field(default_factory=list)
    generator: str = "scene_audio_supervisor_v1"
    created_at: float = Field(default_factory=time.time)


class DirectorScript(BaseModel):
    title: str
    year: str = ""
    description: str = ""
    style: TitleStyle = "retro8mm"
    intro: IntroTitleSpec = Field(default_factory=IntroTitleSpec)
    chapters: list[ChapterSpec] = Field(default_factory=list)
    lower_thirds: list[LowerThirdSpec] = Field(default_factory=list)
    end_credits: EndCreditsSpec = Field(default_factory=EndCreditsSpec)
    music_mood: str = "nostalgic 90s retro"
    fade_duration_s: float = Field(default=0.75, ge=0.0, le=2.5)
    audio_mode: str = "music_cc"
    restore_params: RestoreParams = Field(default_factory=RestoreParams)
    treatment_mode: Literal["archival_restore", "underwater_grade", "digital_modern"] = "archival_restore"
    needs_ai_remaster: bool = True
    underwater_correction: bool = False
    treatment_reason: str = ""
    updated_at: float = Field(default_factory=time.time)


class MasterSpec(BaseModel):
    project_id: str
    otio_path: str
    output_path: str
    mode: Literal["proxy480", "master1080"] = "proxy480"
    max_video_s: Optional[float] = None
    loudnorm_lufs: float = -14.0


class RenderedAssets(BaseModel):
    intro_mp4: Optional[str] = None
    intro_png: Optional[str] = None
    end_credits_mp4: Optional[str] = None
    end_credits_png: Optional[str] = None
    chapter_cards_mp4: dict[str, str] = Field(default_factory=dict)
    chapter_cards_png: dict[str, str] = Field(default_factory=dict)
    proxy_mp4: Optional[str] = None
    master_mp4: Optional[str] = None
    restored_mp4: Optional[str] = None
    latest_otio: Optional[str] = None
    otio_version: int = 0
    music_cue_sheet_json: Optional[str] = None
    score_audio: Optional[str] = None
    beats_json: Optional[str] = None
    foley_audio: Optional[str] = None
    narration_wav: Optional[str] = None
    mixed_audio: Optional[str] = None
    subtitles_srt: dict[str, str] = Field(default_factory=dict)
    filmcraft_fcproj: Optional[str] = None
    effectcraft_project: Optional[str] = None
    soundcraft_project: Optional[str] = None
    poster_jpg: Optional[str] = None
    fanart_jpg: Optional[str] = None
    photocraft_project: Optional[str] = None


class ProjectManifest(BaseModel):
    project_id: str
    name: str
    input_path: str
    source_dir: Optional[str] = None
    source_clips: list[str] = Field(default_factory=list)
    clip_boundaries: list[dict[str, Any]] = Field(default_factory=list)
    is_dvd_vob: bool = False
    sort_mode: str = "chronological"
    created_at: float = Field(default_factory=time.time)
    updated_at: float = Field(default_factory=time.time)
    analysis: Optional[VideoAnalysis] = None
    script: Optional[DirectorScript] = None
    assets: RenderedAssets = Field(default_factory=RenderedAssets)
    active_restore_job_id: Optional[str] = None
    last_qc: Optional[dict[str, Any]] = None

    @field_validator("project_id")
    @classmethod
    def _check_id(cls, v: str) -> str:
        return validate_project_id(v)

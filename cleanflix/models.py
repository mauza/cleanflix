"""Core domain schemas for CleanFlix: media, profiles, manifests, overrides, render plans, and jobs."""

from __future__ import annotations

from datetime import UTC, datetime
from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, Field


class MediaKind(StrEnum):
    MOVIE = "movie"
    EPISODE = "episode"


class ProfanityCategory(StrEnum):
    F_WORD = "f_word"
    S_WORD = "s_word"
    SLUR = "slur"
    BLASPHEMY = "blasphemy"
    SEXUAL_LANGUAGE = "sexual_language"
    MILD = "mild"
    CUSTOM = "custom"


class VisualCategory(StrEnum):
    EXPLICIT_NUDITY = "explicit_nudity"
    PARTIAL_NUDITY = "partial_nudity"
    SEX_EXPLICIT = "sex_explicit"
    SEX_IMPLIED = "sex_implied"
    KISSING_PASSIONATE = "kissing_passionate"
    GORE_VIOLENCE = "gore_violence"
    FALSE_POSITIVE = "false_positive"


class AudioAction(StrEnum):
    MUTE_VOCAL = "mute_vocal"
    MUTE_CENTER = "mute_center"
    MUTE_HARD = "mute_hard"
    KEEP = "keep"


class VisualAction(StrEnum):
    SKIP = "skip"
    KEEP = "keep"


class MediaItem(BaseModel):
    """Unified representation of either a Plex Movie or a Plex TV Episode."""

    media_id: str  # Stable ID: e.g. "plex:12345" or "file:<sha1>"
    kind: MediaKind
    title: str
    year: int | None = None
    source_path: str  # Path on the media server or local disk
    file_size: int | None = None
    file_mtime: float | None = None
    duration_sec: float | None = None

    # Identifiers
    plex_rating_key: str | None = None
    imdb_id: str | None = None
    tmdb_id: str | None = None
    tvdb_id: str | None = None

    # TV-specific fields (None for movies)
    show_title: str | None = None
    show_year: int | None = None
    season_number: int | None = None
    episode_number: int | None = None
    episode_title: str | None = None

    # Existing clean output path if rendered
    clean_output_path: str | None = None

    # Optional display metadata from Plex
    thumb_path: str | None = None
    content_rating: str | None = None
    summary: str | None = None
    genres: list[str] = Field(default_factory=list)

    @property
    def display_name(self) -> str:
        if self.kind == MediaKind.EPISODE and self.show_title:
            s = f"S{self.season_number or 0:02d}E{self.episode_number or 0:02d}"
            ep = f" - {self.episode_title}" if self.episode_title else ""
            return f"{self.show_title} {s}{ep}"
        yr = f" ({self.year})" if self.year else ""
        return f"{self.title}{yr}"


class AdvisorySummary(BaseModel):
    """Stage 0 pre-screening metadata (IMDb Parents Guide / DoesTheDogDie)."""

    source: str = "imdb"
    sex_nudity_severity: Literal["unknown", "none", "mild", "moderate", "severe"] = "unknown"
    profanity_severity: Literal["unknown", "none", "mild", "moderate", "severe"] = "unknown"
    violence_severity: Literal["unknown", "none", "mild", "moderate", "severe"] = "unknown"
    sex_nudity_notes: list[str] = Field(default_factory=list)
    profanity_notes: list[str] = Field(default_factory=list)
    fetched_at: datetime = Field(default_factory=lambda: datetime.now(UTC))

    @property
    def skip_visual_scan_recommended(self) -> bool:
        return self.sex_nudity_severity == "none" and not self.sex_nudity_notes


class AudioHit(BaseModel):
    """Detected profanity occurrence with word-level timestamps."""

    id: str
    start_sec: float
    end_sec: float
    word: str
    matched_term: str
    category: ProfanityCategory
    confidence: float = 0.9
    context_text: str = ""
    source: Literal["whisper", "srt", "both", "mcf", "manual"] = "whisper"
    llm_verified: bool = False
    llm_keep_reason: str | None = None  # Non-empty if LLM thinks it's a benign usage
    clip_path: str | None = None  # Optional 3-second preview clip for UI


class VisualInterval(BaseModel):
    """Detected visual scene interval (nudity / sex / intimacy)."""

    id: str
    start_sec: float
    end_sec: float
    category: VisualCategory
    confidence: float = 0.8
    peak_nudenet_score: float = 0.0
    nudenet_labels: list[str] = Field(default_factory=list)
    vlm_verified: bool = False
    vlm_description: str = ""
    snapped_to_shot: bool = False
    source: Literal["gpu_pipeline", "mcf", "manual"] = "gpu_pipeline"
    thumbnail_path: str | None = None  # Blurred preview frame for UI


class UserOverride(BaseModel):
    """User review adjustment preserved across profile changes and re-renders."""

    target_id: str  # AudioHit.id or VisualInterval.id
    target_type: Literal["audio", "visual"]
    force_action: Literal["keep", "filter"] | None = None
    start_sec: float | None = None
    end_sec: float | None = None
    note: str = ""


class FilterManifest(BaseModel):
    """Versioned detection artifact for a single media file (independent of filter profile)."""

    schema_version: int = 1
    media: MediaItem
    advisory: AdvisorySummary | None = None
    audio_hits: list[AudioHit] = Field(default_factory=list)
    visual_intervals: list[VisualInterval] = Field(default_factory=list)
    overrides: list[UserOverride] = Field(default_factory=list)
    visual_scan_skipped: bool = False
    visual_scan_skip_reason: str = ""
    warnings: list[str] = Field(default_factory=list)  # Limits of this scan, in words for the reviewer
    detector_versions: dict[str, str] = Field(default_factory=dict)
    published: RenderPlan | None = None  # What the clean copy in Plex was made from
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    updated_at: datetime = Field(default_factory=lambda: datetime.now(UTC))


class FilterProfile(BaseModel):
    """VidAngel-style configurable filter policy."""

    id: str = "default"
    name: str = "Family Clean"
    description: str = "Skip sex & nudity scenes; vocal-mute strong profanity and blasphemy."

    # Visual actions per category
    visual_rules: dict[VisualCategory, VisualAction] = Field(
        default_factory=lambda: {
            VisualCategory.EXPLICIT_NUDITY: VisualAction.SKIP,
            VisualCategory.PARTIAL_NUDITY: VisualAction.SKIP,
            VisualCategory.SEX_EXPLICIT: VisualAction.SKIP,
            VisualCategory.SEX_IMPLIED: VisualAction.SKIP,
            VisualCategory.KISSING_PASSIONATE: VisualAction.KEEP,
            VisualCategory.GORE_VIOLENCE: VisualAction.KEEP,
            VisualCategory.FALSE_POSITIVE: VisualAction.KEEP,
        }
    )

    # Audio actions per category
    audio_rules: dict[ProfanityCategory, AudioAction] = Field(
        default_factory=lambda: {
            ProfanityCategory.F_WORD: AudioAction.MUTE_VOCAL,
            ProfanityCategory.S_WORD: AudioAction.MUTE_VOCAL,
            ProfanityCategory.SLUR: AudioAction.MUTE_VOCAL,
            ProfanityCategory.BLASPHEMY: AudioAction.MUTE_VOCAL,
            ProfanityCategory.SEXUAL_LANGUAGE: AudioAction.MUTE_VOCAL,
            ProfanityCategory.MILD: AudioAction.KEEP,
            ProfanityCategory.CUSTOM: AudioAction.MUTE_VOCAL,
        }
    )

    # Fine-tuning knobs
    custom_block_words: list[str] = Field(default_factory=list)
    custom_allow_words: list[str] = Field(default_factory=list)
    min_audio_confidence: float = 0.25
    min_visual_confidence: float = 0.60
    # Whisper word timestamps drift 100-300 ms; tighter pads let word onsets/tails leak through
    mute_pad_before_ms: int = 150
    mute_pad_after_ms: int = 250
    mute_fade_ms: int = 30
    skip_pad_before_sec: float = 0.25
    skip_pad_after_sec: float = 0.25
    merge_gap_sec: float = 2.0  # Merge adjacent visual cuts within 2 s
    audio_crossfade_ms: int = 150
    scrub_subtitles: bool = True


class MuteWindow(BaseModel):
    start_sec: float
    end_sec: float
    action: AudioAction
    word: str
    category: ProfanityCategory
    source_ids: list[str]


class SkipInterval(BaseModel):
    start_sec: float
    end_sec: float
    categories: list[VisualCategory]
    source_ids: list[str]
    reason: str = ""


class RenderPlan(BaseModel):
    """Compiled, deterministic edit list ready for audio muting + smart cutting."""

    media_id: str
    profile_id: str
    duration_sec: float
    skip_intervals: list[SkipInterval] = Field(default_factory=list)
    keep_segments: list[tuple[float, float]] = Field(default_factory=list)
    mute_windows: list[MuteWindow] = Field(default_factory=list)
    total_removed_sec: float = 0.0
    total_muted_count: int = 0
    scrub_subtitles: bool = True


class JobStatus(StrEnum):
    QUEUED = "queued"
    WAITING_GPU = "waiting_gpu"
    DETECTING = "detecting"
    RENDERING = "rendering"
    PUBLISHING = "publishing"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"


class JobType(StrEnum):
    FULL = "full"  # Detect + auto-render + publish
    DETECT_ONLY = "detect_only"
    RENDER_ONLY = "render_only"


class JobStage(StrEnum):
    COPY = "copy"
    CHECK = "check"
    MAKE = "make"
    SEND = "send"


class JobRecord(BaseModel):
    id: str
    media_id: str
    media_kind: MediaKind
    display_name: str
    job_type: JobType = JobType.FULL
    profile_id: str = "default"
    status: JobStatus = JobStatus.QUEUED
    progress: float = 0.0  # 0.0..1.0
    stage_message: str = ""
    error: str | None = None
    output_path: str | None = None
    force_now: bool = False  # Bypass overnight schedule
    stage_started: dict[JobStage, datetime] = Field(default_factory=dict)  # In the order the stages ran
    finished_at: datetime | None = None
    eta_sec: float | None = None  # Filled in for the API
    thumb_path: str | None = None
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    updated_at: datetime = Field(default_factory=lambda: datetime.now(UTC))

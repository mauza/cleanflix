export type MediaKind = "movie" | "episode";

export type VisualCategory =
  | "explicit_nudity"
  | "partial_nudity"
  | "sex_explicit"
  | "sex_implied"
  | "kissing_passionate"
  | "gore_violence"
  | "false_positive";

export type ProfanityCategory =
  | "f_word"
  | "s_word"
  | "slur"
  | "blasphemy"
  | "sexual_language"
  | "mild"
  | "custom";

export type VisualAction = "skip" | "keep";
export type AudioAction = "mute_vocal" | "mute_center" | "mute_hard" | "keep";

export interface AuthUser {
  id: string;
  name: string;
  avatar?: string;
}

export interface AuthStatusResponse {
  auth_enabled: boolean;
  authenticated: boolean;
  user: AuthUser | null;
}

export interface HealthResponse {
  status: string;
  version: string;
  gpu: {
    available: boolean;
    name: string;
    total_mib: number;
    used_mib: number;
    free_mib: number;
    can_run_cuda: boolean;
    in_schedule_window: boolean;
    reason: string;
  };
  vlm: { enabled: boolean; model: string; reachable: boolean };
  plex: { configured: boolean };
  schedule: { overnight_only: boolean; window: string };
}

export interface LibraryMovie {
  media_id: string;
  kind: "movie";
  title: string;
  year?: number | null;
  source_path: string;
  duration_sec?: number | null;
  plex_rating_key?: string | null;
  imdb_id?: string | null;
  has_manifest: boolean;
  clean_output_path?: string | null;
  audio_hit_count: number;
  visual_interval_count: number;
  planned_clean_path: string;
  thumb_path?: string | null;
  content_rating?: string | null;
  summary?: string | null;
  genres?: string[];
}

export interface LibraryShow {
  rating_key: string;
  title: string;
  year?: number | null;
  leaf_count: number;
  child_count: number;
  imdb_id?: string | null;
  thumb_path?: string | null;
  content_rating?: string | null;
  summary?: string | null;
  genres?: string[];
}

export interface LibraryEpisode {
  media_id: string;
  kind: "episode";
  title: string;
  show_title?: string | null;
  season_number?: number | null;
  episode_number?: number | null;
  episode_title?: string | null;
  source_path: string;
  duration_sec?: number | null;
  plex_rating_key?: string | null;
  has_manifest: boolean;
  clean_output_path?: string | null;
  audio_hit_count: number;
  visual_interval_count: number;
  planned_clean_path: string;
  thumb_path?: string | null;
  content_rating?: string | null;
  summary?: string | null;
}

export interface ManifestSummary {
  media_id: string;
  kind: MediaKind;
  display_name: string;
  source_path: string;
  clean_output_path?: string | null;
  audio_hit_count: number;
  visual_interval_count: number;
  updated_at: string;
}

export interface AudioHit {
  id: string;
  start_sec: number;
  end_sec: number;
  word: string;
  matched_term: string;
  category: ProfanityCategory;
  confidence: number;
  context_text: string;
  source: string;
  llm_verified: boolean;
  llm_keep_reason?: string | null;
  clip_path?: string | null;
}

export interface VisualInterval {
  id: string;
  start_sec: number;
  end_sec: number;
  category: VisualCategory;
  confidence: number;
  peak_nudenet_score: number;
  nudenet_labels: string[];
  vlm_verified: boolean;
  vlm_description: string;
  snapped_to_shot: boolean;
  thumbnail_path?: string | null;
}

export interface UserOverride {
  target_id: string;
  target_type: "audio" | "visual";
  force_action?: "keep" | "filter" | null;
  start_sec?: number | null;
  end_sec?: number | null;
  note?: string;
}

export interface FilterManifest {
  media: {
    media_id: string;
    kind: MediaKind;
    title: string;
    year?: number | null;
    show_title?: string | null;
    season_number?: number | null;
    episode_number?: number | null;
    episode_title?: string | null;
    source_path: string;
    duration_sec?: number | null;
    clean_output_path?: string | null;
    thumb_path?: string | null;
    content_rating?: string | null;
    summary?: string | null;
    genres?: string[];
  };
  advisory?: {
    sex_nudity_severity: string;
    profanity_severity: string;
    violence_severity: string;
    sex_nudity_notes: string[];
  } | null;
  audio_hits: AudioHit[];
  visual_intervals: VisualInterval[];
  overrides: UserOverride[];
  visual_scan_skipped: boolean;
  visual_scan_skip_reason: string;
  detector_versions: Record<string, string>;
}

export interface FilterProfile {
  id: string;
  name: string;
  description: string;
  visual_rules: Record<VisualCategory, VisualAction>;
  audio_rules: Record<ProfanityCategory, AudioAction>;
  custom_block_words: string[];
  custom_allow_words: string[];
  min_audio_confidence: number;
  min_visual_confidence: number;
  mute_pad_before_ms: number;
  mute_pad_after_ms: number;
  mute_fade_ms: number;
  skip_pad_before_sec: number;
  skip_pad_after_sec: number;
  merge_gap_sec: number;
  audio_crossfade_ms: number;
  scrub_subtitles: boolean;
}

export interface RenderPlan {
  media_id: string;
  profile_id: string;
  duration_sec: number;
  skip_intervals: Array<{
    start_sec: number;
    end_sec: number;
    categories: string[];
    source_ids: string[];
    reason: string;
  }>;
  mute_windows: Array<{
    start_sec: number;
    end_sec: number;
    action: string;
    word: string;
    category: string;
    source_id: string;
  }>;
  total_removed_sec: number;
  total_muted_count: number;
}

export interface JobRecord {
  id: string;
  media_id: string;
  media_kind: MediaKind;
  display_name: string;
  job_type: "full" | "detect_only" | "render_only";
  profile_id: string;
  status: string;
  progress: number;
  stage_message: string;
  error?: string | null;
  output_path?: string | null;
  force_now: boolean;
  created_at: string;
  updated_at: string;
}

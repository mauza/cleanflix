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

export interface SystemStatus {
  version: string;
  gpu: { available: boolean };
  vlm: { enabled: boolean; reachable: boolean };
  plex: { configured: boolean };
}

export interface LibraryItem {
  media_id: string;
  kind: "movie" | "episode";
  title: string;
  year?: number | null;
  duration_sec?: number | null;
  plex_rating_key?: string | null;
  thumb_path?: string | null;
  content_rating?: string | null;
  season_number?: number | null;
  episode_number?: number | null;
  episode_title?: string | null;
  has_manifest: boolean;
  clean_rating_key?: string | null;
}

export interface Library {
  configured: boolean;
  items: LibraryItem[];
}

export interface Show {
  rating_key: string;
  title: string;
  year?: number | null;
  leaf_count: number;
  thumb_path?: string | null;
}

export interface AudioHit {
  id: string;
  start_sec: number;
  end_sec: number;
  word: string;
  matched_term: string;
  category: ProfanityCategory;
  context_text: string;
  llm_keep_reason?: string | null;
  clip_path?: string | null;
}

export interface VisualInterval {
  id: string;
  start_sec: number;
  end_sec: number;
  category: VisualCategory;
  confidence: number;
  vlm_description: string;
  thumbnail_path?: string | null;
}

export interface UserOverride {
  target_id: string;
  target_type: "audio" | "visual";
  force_action?: "keep" | "filter" | null;
  start_sec?: number | null;
  end_sec?: number | null;
}

export interface Manifest {
  audio_hits: AudioHit[];
  visual_intervals: VisualInterval[];
  overrides: UserOverride[];
  created_at: string;
  visual_scan_skipped: boolean;
  warnings: string[];
  published: RenderPlan | null;
  updated_at: string;
}

export interface RenderPlan {
  profile_id: string;
  skip_intervals: { start_sec: number; end_sec: number; source_ids: string[] }[];
  mute_windows: { start_sec: number; end_sec: number; source_ids: string[] }[];
  total_removed_sec: number;
  total_muted_count: number;
}

export interface FilmDetails {
  media: {
    media_id: string;
    kind: "movie" | "episode";
    title: string;
    year?: number | null;
    show_title?: string | null;
    season_number?: number | null;
    episode_number?: number | null;
    duration_sec?: number | null;
    plex_rating_key?: string | null;
    thumb_path?: string | null;
    content_rating?: string | null;
    summary?: string | null;
  };
  manifest: Manifest | null;
  plan: RenderPlan | null;
  pending_changes: number | null;
  after_clips: Record<string, string>;
  clean_rating_key: string | null;
  plex_server_id: string | null;
  estimate_sec: { full: number; render_only: number };
  jobs: Job[];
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
  merge_gap_sec: number;
  audio_crossfade_ms: number;
  scrub_subtitles: boolean;
}

export type JobStage = "copy" | "check" | "make" | "send";
export type JobStatus =
  | "queued"
  | "waiting_gpu"
  | "detecting"
  | "rendering"
  | "publishing"
  | "completed"
  | "failed"
  | "cancelled";

export interface Job {
  id: string;
  media_id: string;
  media_kind: "movie" | "episode";
  display_name: string;
  job_type: "full" | "detect_only" | "render_only";
  status: JobStatus;
  progress: number;
  stage_message: string;
  error?: string | null;
  stage_started: Partial<Record<JobStage, string>>;
  finished_at?: string | null;
  eta_sec?: number | null;
  thumb_path?: string | null;
  created_at: string;
  updated_at: string;
}

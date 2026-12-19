"""Application configuration loaded from environment variables or .env."""

from __future__ import annotations

import math
import os
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


def cpu_budget() -> int:
    """Thread cap for heavy media/ML work: CLEANFLIX_CPU_THREADS, else cgroup v2 quota, else host cores."""
    raw = os.environ.get("CLEANFLIX_CPU_THREADS", "").strip()
    if raw:
        try:
            val = int(raw)
            if val > 0:
                return val
        except ValueError:
            pass
    try:
        quota, period = Path("/sys/fs/cgroup/cpu.max").read_text().split()
        if quota != "max":
            return max(1, math.ceil(int(quota) / int(period)))
    except (OSError, ValueError):
        pass
    return os.cpu_count() or 1


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="CLEANFLIX_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Storage & local scratch (keep SQLite & FFmpeg scratch on fast local disk, never on a network share)
    data_dir: Path = Field(default_factory=lambda: Path.home() / ".local/state/cleanflix")
    work_dir: Path = Field(default_factory=lambda: Path("/tmp/cleanflix-work"))

    # Media roots — either local paths or remote paths on an SSH-reachable media server
    media_transport: str = "local"  # "local" or "ssh"
    ssh_host: str = ""
    ssh_key_path: str = ""
    ssh_known_hosts_path: str = ""
    movies_source_root: str = "/media/Movies"
    movies_clean_root: str = "/media/Movies-Clean"
    tv_source_root: str = "/media/TV"
    tv_clean_root: str = "/media/TV-Clean"
    # Plex may see the same files under a different root (e.g. inside its container)
    plex_media_root: str = "/data"
    host_media_root: str = "/media"

    # Public origin & Plex owner-only authentication
    app_origin: str = "http://localhost:8095"
    auth_enabled: bool = True
    plex_owner_id: str = ""
    plex_client_id: str = "cleanflix"
    webhook_token: str = ""

    # Plex API
    plex_url: str = "http://localhost:32400"
    plex_token: str = ""
    plex_movies_section_id: str = "1"
    plex_tv_section_id: str = "2"
    plex_clean_tv_section_id: str = ""
    plex_collection_trigger: str = "Clean Me"
    plex_edition_name: str = "Clean"

    # Radarr / Sonarr (optional metadata & webhook reconciliation)
    radarr_url: str = ""
    radarr_api_key: str = ""
    sonarr_url: str = ""
    sonarr_api_key: str = ""

    # OpenAI-compatible multimodal VLM/LLM endpoint (any server or gateway route that takes images)
    vlm_base_url: str = "http://localhost:8000/v1"
    vlm_api_key: str = "not-needed"
    vlm_model: str = "qwen4-35b-a3b"
    vlm_max_images_per_request: int = 4
    vlm_enabled: bool = True

    # Detection settings
    # Speech-to-text: "cohere-nano" (default), "cohere" (2B, ~5.2 GB VRAM) or "whisper"; Cohere falls back to Whisper
    stt_model: str = "cohere-nano"
    whisper_model: str = "large-v3-turbo"
    whisper_device: str = "auto"  # "auto", "cuda", "cpu"
    whisper_compute_type: str = "int8"
    visual_sample_fps: float = 1.0
    visual_detail_fps: float = 2.0
    nudenet_threshold: float = 0.45
    enable_vocal_separation: bool = True
    vocal_separator_model: str = "model_bs_roformer_ep_317_sdr_12.9755.ckpt"

    # GPU guard (yield when other GPU workloads need VRAM or outside overnight window)
    min_free_vram_mib: int = 2000
    overnight_only: bool = False
    overnight_start_hour: int = 23
    overnight_end_hour: int = 7
    auto_render_on_detect: bool = True

    @property
    def db_path(self) -> Path:
        return self.data_dir / "cleanflix.db"

    @property
    def thumbnails_dir(self) -> Path:
        return self.data_dir / "thumbnails"

    @property
    def clips_dir(self) -> Path:
        return self.data_dir / "clips"

    @property
    def secure_cookies(self) -> bool:
        return self.app_origin.lower().startswith("https://")

    def ensure_dirs(self) -> None:
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.work_dir.mkdir(parents=True, exist_ok=True)
        self.thumbnails_dir.mkdir(parents=True, exist_ok=True)
        self.clips_dir.mkdir(parents=True, exist_ok=True)


def get_settings() -> Settings:
    settings = Settings()
    settings.ensure_dirs()
    return settings

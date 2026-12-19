# CleanFlix

Self-hosted VidAngel-style content filter for Plex **Movies** and **TV Shows**.

## How It Works

1. **Triage (Stage 0)**: Reads Plex library items (Movies & TV Shows), checks local manifests and MovieContentFilter (MCF) imports, and fetches IMDb Parents Guide advisories so titles with no sex/nudity skip visual GPU scanning.
2. **Detection (Stage 1)**:
   - **Audio (`detect/audio.py`)**: Word-level speech transcription (Cohere Transcribe 2.0 Nano, `faster-whisper` fallback) cross-checked with subtitles and disambiguated via a local LLM into configurable profanity tiers.
   - **Visual (`detect/visual.py`)**: NVDEC frame sampling + `PySceneDetect` shot boundaries + `NudeNet` + local multimodal VLM verification to classify explicit/partial nudity, explicit/implied sex scenes, and kissing while rejecting false positives.
3. **Review & Profiles (Stage 2)**: FastAPI + React web UI to configure VidAngel-style filter profiles, inspect blurred scene thumbnails and 3-second profanity clips, override false positives, and trigger fast re-renders.
4. **Render & Publish (Stage 3)**:
   - Windowed vocal-only muting (RoFormer / center-channel targeting) with smooth cosine fades so background music and SFX keep playing.
   - Frame-accurate GOP-edge smart cutting (`smartcut` / FFmpeg hybrid) + audio crossfades + resynced/scrubbed `.srt` subtitles.
   - Publishes Movies as Plex Pass `{edition-Clean}` in `Movies-Clean/` and TV episodes in `TV-Clean/`.

## Quick Start

Requires Python 3.12+, [uv](https://docs.astral.sh/uv/), FFmpeg, and (for the web UI) Node 22+. GPU detection needs an NVIDIA GPU with CUDA.

```bash
uv sync --extra ml
npm --prefix frontend ci && npm --prefix frontend run build
uv run cleanflix inspect /path/to/movie.mkv
uv run cleanflix detect /path/to/movie.mkv --out manifest.json
uv run cleanflix render /path/to/movie.mkv manifest.json --out clean.mkv
uv run cleanflix serve --port 8095
```

Or build the container: `docker build -t cleanflix .` (serves on port 8095, data in `/data`, scratch in `/scratch`). To publish over SSH, mount a key and `known_hosts` at `/ssh-src/id_ed25519` and `/ssh-src/known_hosts`.

## Configuration

Settings come from `CLEANFLIX_*` environment variables or a `.env` file. See `cleanflix/config.py` for the full list. The common ones:

| Variable | Default | Purpose |
| --- | --- | --- |
| `CLEANFLIX_APP_ORIGIN` | `http://localhost:8095` | Public URL of the web UI (HTTPS enables secure cookies) |
| `CLEANFLIX_PLEX_URL` / `CLEANFLIX_PLEX_TOKEN` | `http://localhost:32400` / – | Plex server API access |
| `CLEANFLIX_PLEX_OWNER_ID` | – | Plex account ID allowed to sign in |
| `CLEANFLIX_PLEX_MOVIES_SECTION_ID` / `CLEANFLIX_PLEX_TV_SECTION_ID` | `1` / `2` | Plex library sections to scan |
| `CLEANFLIX_MEDIA_TRANSPORT` | `local` | `local` or `ssh` (rsync to/from `CLEANFLIX_SSH_HOST`) |
| `CLEANFLIX_MOVIES_SOURCE_ROOT` / `CLEANFLIX_MOVIES_CLEAN_ROOT` | `/media/Movies` / `/media/Movies-Clean` | Original and clean movie folders |
| `CLEANFLIX_TV_SOURCE_ROOT` / `CLEANFLIX_TV_CLEAN_ROOT` | `/media/TV` / `/media/TV-Clean` | Original and clean TV folders |
| `CLEANFLIX_PLEX_MEDIA_ROOT` / `CLEANFLIX_HOST_MEDIA_ROOT` | `/data` / `/media` | Path translation when Plex sees media under a different root |
| `CLEANFLIX_VLM_BASE_URL` / `CLEANFLIX_VLM_MODEL` | `http://localhost:8000/v1` / `qwen4-35b-a3b` | OpenAI-compatible multimodal endpoint (`CLEANFLIX_VLM_ENABLED=false` to skip) |
| `CLEANFLIX_WEBHOOK_TOKEN` | – | Shared secret for `/api/webhooks/radarr` and `/api/webhooks/sonarr` |

## License

[MIT](LICENSE)

# Working on CleanFlix

CleanFlix is a self-hosted VidAngel-style content filter for Plex Movies and TV Shows.

## Architecture

1. **Decoupled Detection vs. Rendering**:
   - **Detection** runs GPU-backed audio/visual analysis once per media file and stores a versioned `FilterManifest` JSON (never loses user overrides across re-renders).
   - **Rendering** compiles `FilterManifest + FilterProfile + user overrides -> RenderPlan` and produces a clean MKV in ~1–2 minutes without re-running GPU detection.
2. **Plex & *arr Coexistence**:
   - **Movies**: Originals stay untouched in `CLEANFLIX_MOVIES_SOURCE_ROOT` (owned by Radarr). Clean cuts go to `CLEANFLIX_MOVIES_CLEAN_ROOT/<Title (Year)> {edition-Clean}/<Title (Year)> {edition-Clean}.mkv` so Plex Pass **Editions** pairs them under one entry without touching Radarr.
   - **TV Shows**: Plex does not support Editions on episodes. Originals stay untouched in `CLEANFLIX_TV_SOURCE_ROOT` (owned by Sonarr). Clean episodes go to `CLEANFLIX_TV_CLEAN_ROOT/<Show>/Season XX/<Episode>.mkv`, served by a dedicated `Clean TV` Plex library.
3. **Resource Placement**:
   - Multimodal VLM verification and profanity context disambiguation call an OpenAI-compatible endpoint (`CLEANFLIX_VLM_BASE_URL`, up to 4 images/request).
   - Local GPU detection (Cohere Transcribe 2.0 Nano speech-to-text with a `faster-whisper` fallback, `NudeNet`, windowed vocal separation) stays under ~2.5 GB VRAM and respects `gpu_guard.py` (VRAM headroom + schedule). Model choice is measured in `bench/stt/`.
   - All scratch I/O runs on local disk before a single sequential write to the media server (avoids parity-array read-modify-write thrash).
   - SQLite stays on local disk, never on NFS.
4. **No deployment specifics in this repo**: hostnames, IPs, domains, and credentials come from `CLEANFLIX_*` environment variables, never from code defaults.

## Checks

- Backend: `uv run ruff check . && uv run ruff format --check . && uv run pytest -q`
- Frontend: `npm --prefix frontend run build`

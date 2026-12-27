# CleanFlix

Self-hosted VidAngel-style content filter for Plex **Movies** and **TV Shows**.

## How It Works

1. **Copy**: One copy of the film goes to local scratch and serves every later step. Detection and rendering never read from the media share.
2. **Check** (`detect/`), once per file:
   - **Sound**: Word-level speech-to-text (Cohere Transcribe 2.0 Nano, `faster-whisper` as fallback) is cross-checked with the subtitles. A local LLM sorts out words with innocent meanings.
   - **Picture**: One frame a second, decoded on the GPU and tone-mapped from HDR. NudeNet flags skin, and a multimodal model looks at the whole film and at every flagged moment. Films that the IMDb Parents Guide lists as free of sex and nudity skip this.
   - A check that cannot finish fails. A half-checked film is never published.
3. **Make** (`render/`), from the check plus the rule set plus your own choices, so changing your mind never repeats the check:
   - **Words**: A speech separation model (Bandit v2) takes the voice out of the front channels for the length of the word. Music and effects keep playing.
   - **Scenes**: Cut to the frame. Only the video next to a cut is re-encoded.
   - **Subtitles**: Blanked and re-timed the same way.
4. **Send**: The clean copy is written once to `Movies-Clean/` as a Plex edition called "Clean", or to `TV-Clean/`. Originals are never changed.

The web UI has three pages: the library, the activity queue and the rules. Each film has its own page with everything that was found, where any word or scene can be kept or taken out.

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

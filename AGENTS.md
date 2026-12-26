# Working on CleanFlix

Self-hosted content filter for Plex movies and TV shows.

- Detection runs GPU analysis once per file and stores a versioned `FilterManifest`; rendering compiles manifest, profile and user overrides into a `RenderPlan`. Rendering never re-runs detection.
- Local GPU detection stays under about 2.5 GB VRAM and respects `gpu_guard.py`. Speech-to-text choices are measured in `bench/stt/`.
- Scratch I/O and SQLite stay on local disk, never NFS. Publish to the media server in one sequential write (parity-array thrash).

## Checks

- `uv run ruff check . && uv run ruff format --check . && uv run pytest -q`
- `npm --prefix frontend run build`

# STT bake-off

Compares speech-to-text models on what CleanFlix needs: hearing every swear in film audio and timing it well
enough to mute. Ground truth is each film's English subtitles, matched with CleanFlix's own lexicon.

Data, model environments and outputs live outside the repo in `~/.cache/cleanflix-stt-bench/`
(`fixtures/`, `envs/<model>/`, `out/`). Film audio is never committed.

## Runner contract

Each model has `setup_<model>.sh` (idempotent; creates `~/.cache/cleanflix-stt-bench/envs/<model>/.venv`) and
`run_<model>.py`, run with that venv's python:

    run_<model>.py --wav FILM.wav --chunks CHUNKS.json --out WORDS.json [--device cuda|cpu]

- `FILM.wav`: 16 kHz mono PCM, the speech mix CleanFlix transcribes (`pan=mono|c0=0.8*FC+0.1*FL+0.1*FR`).
- `CHUNKS.json`: `[[start_sec, end_sec], ...]`, at most 30 s each. Transcribe every chunk on its own and offset its
  times by `start_sec`, so every model sees exactly the same audio windows.
- `WORDS.json`:

      {"model": "<hf repo id>@<revision>", "device": "cuda", "wall_sec": 812.4, "load_sec": 21.0,
       "peak_vram_mb": 4310, "chunks": 312, "failed_chunks": 0,
       "words": [{"w": "Shit.", "s": 3233.71, "e": 3234.02, "p": 0.93}, ...]}

  `w` keeps the model's raw spelling and punctuation; `s`/`e` are absolute seconds; `p` is the word probability or
  `null`. `peak_vram_mb` comes from `torch.cuda.max_memory_allocated()` (or `null` on CPU). A chunk that errors is
  logged, counted in `failed_chunks`, and skipped, never fatal.

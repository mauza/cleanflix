#!/usr/bin/env python3
"""CleanFlix STT bake-off runner for local NVIDIA Parakeet TDT 0.6B v3 (NeMo)."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

# (repo, revision, file); "unified" is the model the house's cluster service runs (apps/parakeet/docker/models.json)
MODELS = {
    "tdt-v3": (
        "nvidia/parakeet-tdt-0.6b-v3",
        "541d1f99c6b0c3cd0b11a95167540bb8edefd82b",
        "parakeet-tdt-0.6b-v3.nemo",
    ),
    "unified": (
        "nvidia/parakeet-unified-en-0.6b",
        "fe53cd885760c96b6a5f51a0bfd362cb4584a98b",
        "parakeet-unified-en-0.6b.nemo",
    ),
}
EXPECTED_SR = 16000


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Transcribe chunked WAV with local Parakeet TDT 0.6B v3.")
    parser.add_argument("--wav", required=True, help="Path to 16 kHz mono PCM WAV")
    parser.add_argument("--chunks", required=True, help="Path to chunks JSON ([[start, end], ...])")
    parser.add_argument("--out", required=True, help="Path to output words JSON")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda", help="Inference device")
    parser.add_argument("--model", choices=tuple(MODELS), default="tdt-v3")
    return parser.parse_args()


def extract_words(hyp, offset: float) -> list[dict]:
    stamps = getattr(hyp, "timestamp", None) or {}
    word_stamps = stamps.get("word") or []
    confidences = getattr(hyp, "word_confidence", None)
    has_conf = isinstance(confidences, list) and len(confidences) == len(word_stamps)

    out: list[dict] = []
    for i, item in enumerate(word_stamps):
        tok = (item.get("word") or "").strip()
        if not tok:
            continue
        start = item.get("start")
        end = item.get("end")
        if start is None or end is None:
            continue
        prob = round(float(confidences[i]), 4) if has_conf and confidences[i] is not None else None
        out.append(
            {
                "w": tok,
                "s": round(offset + float(start), 3),
                "e": round(offset + float(end), 3),
                "p": prob,
            }
        )
    return out


def transcribe_batch(model, audios: list, batch_size: int) -> list:
    out = model.transcribe(audios, batch_size=batch_size, timestamps=True, verbose=False)
    if isinstance(out, tuple):
        out = out[0]
    return list(out)


def main() -> int:
    args = parse_args()

    # Keep CPU runs completely isolated from the local GPU.
    if args.device == "cpu":
        os.environ["CUDA_VISIBLE_DEVICES"] = ""

    import nemo.collections.asr as nemo_asr
    import numpy as np
    import soundfile as sf
    import torch
    from huggingface_hub import hf_hub_download
    from nemo.utils import logging as nemo_logging

    nemo_logging.setLevel(nemo_logging.ERROR)

    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("--device cuda requested, but torch.cuda.is_available() is False")

    if args.device == "cuda":
        torch.cuda.reset_peak_memory_stats()

    t_load0 = time.perf_counter()
    repo_id, revision, nemo_file = MODELS[args.model]
    nemo_path = hf_hub_download(repo_id, nemo_file, revision=revision)
    model = nemo_asr.models.ASRModel.restore_from(nemo_path, map_location=torch.device(args.device))
    model.eval()
    load_sec = time.perf_counter() - t_load0

    audio, sr = sf.read(args.wav, dtype="float32")
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    if sr != EXPECTED_SR:
        raise ValueError(f"expected {EXPECTED_SR} Hz WAV, got {sr} Hz")

    chunks = json.loads(Path(args.chunks).read_text(encoding="utf-8"))
    batch_size = 8 if args.device == "cuda" else 4

    words: list[dict] = []
    failed_chunks = 0
    t_run0 = time.perf_counter()

    # Prepare slices up front so batches stay simple and preserve chunk order.
    prepared: list[tuple[int, float, float, np.ndarray]] = []
    n_samples = len(audio)
    for idx, (start_sec, end_sec) in enumerate(chunks):
        s_sec = float(start_sec)
        e_sec = float(end_sec)
        s_idx = max(0, min(n_samples, round(s_sec * sr)))
        e_idx = max(s_idx, min(n_samples, round(e_sec * sr)))
        prepared.append((idx, s_sec, e_sec, np.ascontiguousarray(audio[s_idx:e_idx], dtype=np.float32)))

    for pos in range(0, len(prepared), batch_size):
        batch = prepared[pos : pos + batch_size]
        non_empty = [item for item in batch if item[3].size > 0]
        if not non_empty:
            continue
        try:
            hyps = transcribe_batch(model, [item[3] for item in non_empty], batch_size=len(non_empty))
            for (_, s_sec, _, _), hyp in zip(non_empty, hyps):
                words.extend(extract_words(hyp, s_sec))
        except Exception as batch_exc:
            print(
                f"[parakeet] batch starting at chunk {non_empty[0][0]} failed ({batch_exc}); "
                "retrying chunks individually",
                file=sys.stderr,
            )
            for idx, s_sec, e_sec, clip in non_empty:
                try:
                    hyp = transcribe_batch(model, [clip], batch_size=1)[0]
                    words.extend(extract_words(hyp, s_sec))
                except Exception as exc:
                    failed_chunks += 1
                    print(
                        f"[parakeet] chunk {idx} [{s_sec:.2f}, {e_sec:.2f}] failed: {exc}",
                        file=sys.stderr,
                    )

    wall_sec = time.perf_counter() - t_run0

    peak_vram_mb = round(torch.cuda.max_memory_allocated() / (1024 * 1024)) if args.device == "cuda" else None

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    result = {
        "model": f"{repo_id}@{revision}",
        "device": args.device,
        "wall_sec": round(wall_sec, 3),
        "load_sec": round(load_sec, 3),
        "peak_vram_mb": peak_vram_mb,
        "chunks": len(chunks),
        "failed_chunks": failed_chunks,
        "words": words,
    }
    out_path.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

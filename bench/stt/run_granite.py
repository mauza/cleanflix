#!/usr/bin/env python3
"""STT bake-off runner for IBM Granite Speech 4.1 2B-Plus."""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

import soundfile as sf
import torch
import torchaudio
from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

MODEL_ID = "ibm-granite/granite-speech-4.1-2b-plus"
MODEL_REV = "e69efe37f97b6283c61f5a8dadda2b3eb67765d6"
SAMPLE_RATE = 16000

# Verbatim system and word-timestamp prompts from the official model card.
SYSTEM_PROMPT = (
    "Knowledge Cutoff Date: April 2024.\n"
    "Today's Date: December 19, 2024.\n"
    "You are Granite, developed by IBM. You are a helpful AI assistant"
)
TS_PROMPT = (
    "<|audio|> Timestamps: Transcribe the speech. After each word, add a timestamp "
    "tag showing the end time in centiseconds, e.g. hello [T:45] world [T:82]"
)
_TS_SPLIT_RE = re.compile(r"\[T:(\d+)\]")


def parse_word_timestamps(text: str, offset_sec: float) -> list[dict]:
    """Parse word + `[T:N]` centisecond tags (mod 1000) into absolute word entries."""
    parts = _TS_SPLIT_RE.split(text)
    words: list[dict] = []
    last_end = 0.0
    rollover = 0.0

    for raw_word, ts_str in zip(parts[::2], parts[1::2]):
        end_mod = int(ts_str) / 100.0
        while end_mod + rollover < last_end:
            rollover += 10.0
        end_rel = end_mod + rollover
        start_rel = last_end
        last_end = end_rel

        subwords = [tok for tok in raw_word.strip().split() if tok != "_"]
        if not subwords:
            continue
        if len(subwords) == 1:
            words.append(
                {
                    "w": subwords[0],
                    "s": round(offset_sec + start_rel, 2),
                    "e": round(offset_sec + end_rel, 2),
                    "p": None,
                }
            )
        else:
            step = (end_rel - start_rel) / len(subwords)
            for idx, sw in enumerate(subwords):
                words.append(
                    {
                        "w": sw,
                        "s": round(offset_sec + start_rel + idx * step, 2),
                        "e": round(offset_sec + start_rel + (idx + 1) * step, 2),
                        "p": None,
                    }
                )

    return words


def load_wav_16k_mono(path: str) -> torch.Tensor:
    data, sr = sf.read(path, dtype="float32", always_2d=False)
    wav = torch.from_numpy(data)
    if wav.ndim == 2:
        wav = wav.mean(dim=-1)
    if sr != SAMPLE_RATE:
        wav = torchaudio.functional.resample(wav.unsqueeze(0), sr, SAMPLE_RATE).squeeze(0)
    return wav


def main() -> None:
    parser = argparse.ArgumentParser(description="Granite Speech 4.1 2B-Plus STT runner")
    parser.add_argument("--wav", required=True, help="Path to 16 kHz mono PCM WAV")
    parser.add_argument("--chunks", required=True, help="Path to chunks JSON [[start, end], ...]")
    parser.add_argument("--out", required=True, help="Path to output words JSON")
    parser.add_argument("--beams", type=int, default=1, help="num_beams (IBM leaderboard used 4)")
    parser.add_argument(
        "--device",
        choices=["cuda", "cpu"],
        default="cuda" if torch.cuda.is_available() else "cpu",
        help="Execution device",
    )
    args = parser.parse_args()

    device = args.device
    chunks: list[list[float]] = json.loads(Path(args.chunks).read_text(encoding="utf-8"))
    wav = load_wav_16k_mono(args.wav)

    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()

    t_load0 = time.perf_counter()
    processor = AutoProcessor.from_pretrained(MODEL_ID, revision=MODEL_REV)
    model = AutoModelForSpeechSeq2Seq.from_pretrained(
        MODEL_ID,
        revision=MODEL_REV,
        device_map=device,
        dtype=torch.bfloat16,
    )
    model.eval()
    load_sec = time.perf_counter() - t_load0

    chat = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": TS_PROMPT},
    ]
    prompt_text = processor.tokenizer.apply_chat_template(chat, tokenize=False, add_generation_prompt=True)

    all_words: list[dict] = []
    failed_chunks = 0

    t_run0 = time.perf_counter()
    for idx, (start_sec, end_sec) in enumerate(chunks):
        s_idx = max(0, int(round(start_sec * SAMPLE_RATE)))
        e_idx = min(wav.shape[0], int(round(end_sec * SAMPLE_RATE)))
        if e_idx <= s_idx:
            continue
        chunk_wav = wav[s_idx:e_idx].unsqueeze(0)
        chunk_dur = chunk_wav.shape[-1] / SAMPLE_RATE
        try:
            inputs = processor(prompt_text, chunk_wav, device=device, return_tensors="pt").to(device)
            max_new_tokens = max(256, int(48 * chunk_dur))
            # Note: the model card snippet passes repetition_penalty=2.0, which in
            # transformers penalizes repeated `[T:...]` tag tokens and corrupts the
            # timestamp format; omitting it (1.0) matches granite-speech's backend.
            with torch.inference_mode():
                outputs = model.generate(
                    **inputs,
                    max_new_tokens=max_new_tokens,
                    do_sample=False,
                    num_beams=args.beams,
                )
            new_tokens = outputs[0, inputs["input_ids"].shape[-1] :]
            raw_text = processor.tokenizer.decode(
                new_tokens, add_special_tokens=False, skip_special_tokens=True
            )
            all_words.extend(parse_word_timestamps(raw_text, float(start_sec)))
        except Exception as exc:
            failed_chunks += 1
            print(
                f"[granite] chunk {idx} ({start_sec:.2f}-{end_sec:.2f}s) failed: {exc}",
                file=sys.stderr,
                flush=True,
            )
    wall_sec = time.perf_counter() - t_run0

    peak_vram_mb = round(torch.cuda.max_memory_allocated() / (1024 * 1024)) if device == "cuda" else None

    result = {
        "model": f"{MODEL_ID}@{MODEL_REV}/beams{args.beams}",
        "device": device,
        "wall_sec": round(wall_sec, 2),
        "load_sec": round(load_sec, 2),
        "peak_vram_mb": peak_vram_mb,
        "chunks": len(chunks),
        "failed_chunks": failed_chunks,
        "words": all_words,
    }

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()

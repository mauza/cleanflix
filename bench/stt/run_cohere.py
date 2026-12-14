#!/usr/bin/env python3
import argparse
import json
import sys
from pathlib import Path
from time import perf_counter

import soundfile
import torch
from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

MODELS = {
    "2b": ("CohereLabs/cohere-transcribe-2.0", "9a3e4a35285e4d7a390bd632bc6a90c871fc7531"),
    "nano": ("CohereLabs/cohere-transcribe-2.0-nano", "6ae4cfe3a74eb329fc34d991e52fc027d0210ff7"),
}
SAMPLE_RATE = 16000
LANGUAGE = "en"


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--wav", required=True, type=Path)
    parser.add_argument("--chunks", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--model", choices=tuple(MODELS), default="2b")
    args = parser.parse_args()
    MODEL, REVISION = MODELS[args.model]

    chunks = json.loads(args.chunks.read_text(encoding="utf-8"))
    use_cuda = args.device == "cuda"
    start = perf_counter()
    if use_cuda:
        torch.cuda.reset_peak_memory_stats()

    processor = AutoProcessor.from_pretrained(MODEL, revision=REVISION, token=False)
    model = AutoModelForSpeechSeq2Seq.from_pretrained(
        MODEL, revision=REVISION, token=False, device_map=args.device, dtype="auto"
    )
    if use_cuda:
        torch.cuda.synchronize()
    load_sec = perf_counter() - start

    words = []
    failed_chunks = 0
    with soundfile.SoundFile(args.wav) as wav:
        if wav.samplerate != SAMPLE_RATE or wav.channels != 1:
            parser.error("--wav must be 16 kHz mono")
        for index, (begin, end) in enumerate(chunks, start=1):
            try:
                first_frame = round(begin * SAMPLE_RATE)
                last_frame = round(end * SAMPLE_RATE)
                if not 0 <= first_frame < last_frame <= wav.frames:
                    raise ValueError("chunk falls outside the WAV or contains no samples")
                wav.seek(first_frame)
                audio = wav.read(last_frame - first_frame, dtype="float32")
                inputs = processor.apply_transcription_request(
                    audio, language=LANGUAGE, transcript_mode="verbatim"
                ).to(model.device, dtype=model.dtype)
                outputs = model.generate(**inputs, return_alignment_logits=True)
                transcripts = processor.decode(
                    outputs.sequences, skip_special_tokens=True, clean_up_tokenization_spaces=False
                )
                alignment = processor.align_word_timestamps(
                    transcripts,
                    outputs.alignment_logits,
                    inputs["attention_mask"],
                    language=LANGUAGE,
                    audio_chunk_index=inputs["audio_chunk_index"],
                )[0]
                if alignment["alignment_error"]:
                    print(f"Chunk {index} alignment: {alignment['alignment_error']}", file=sys.stderr)
                chunk_words = [
                    {"w": word["text"], "s": begin + s, "e": begin + e, "p": None}
                    for word in alignment["chunks"]
                    for s, e in (word["timestamp"],)
                ]
            except Exception as exc:
                print(f"Chunk {index} ({begin:g}–{end:g} s) failed: {exc}", file=sys.stderr)
                failed_chunks += 1
                continue
            words.extend(chunk_words)

    if use_cuda:
        torch.cuda.synchronize()
    result = {
        "model": f"{MODEL}@{REVISION}",
        "device": args.device,
        "wall_sec": perf_counter() - start,
        "load_sec": load_sec,
        "peak_vram_mb": torch.cuda.max_memory_allocated() / 2**20 if use_cuda else None,
        "chunks": len(chunks),
        "failed_chunks": failed_chunks,
        "words": words,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()

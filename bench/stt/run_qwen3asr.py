#!/usr/bin/env python3
import argparse
import json
import sys
from pathlib import Path
from time import perf_counter

import soundfile as sf
import torch
from huggingface_hub import snapshot_download
from qwen_asr import Qwen3ASRModel

ASR_REPO = "Qwen/Qwen3-ASR-1.7B"
ASR_REVISION = "7278e1e70fe206f11671096ffdd38061171dd6e5"
ALIGNER_REPO = "Qwen/Qwen3-ForcedAligner-0.6B"
ALIGNER_REVISION = "c7cbfc2048c462b0d63a45797104fc9db3ad62b7"
SAMPLE_RATE = 16000


def timed_words(result, start, tokenizer):
    # The aligner strips punctuation and can split a transcript word into CJK characters.
    stamps = list(result.time_stamps or [])
    words = []
    index = 0
    for word in result.text.split():
        tokens = tokenizer.tokenize_space_lang(word)
        if not tokens:
            continue
        aligned = stamps[index : index + len(tokens)]
        if [item.text for item in aligned] != tokens:
            raise ValueError(f"alignment does not match transcript at {word!r}")
        words.append(
            {
                "w": word,
                "s": round(start + aligned[0].start_time, 3),
                "e": round(start + aligned[-1].end_time, 3),
                "p": None,
            }
        )
        index += len(tokens)
    if index != len(stamps):
        raise ValueError("alignment has extra timestamps")
    return words


def main():
    parser = argparse.ArgumentParser(description="Run Qwen3-ASR on STT bake-off chunks")
    parser.add_argument("--wav", type=Path, required=True)
    parser.add_argument("--chunks", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    args = parser.parse_args()

    started = perf_counter()
    chunks = json.loads(args.chunks.read_text())
    cuda = args.device == "cuda"
    batch_size = 4 if cuda else 1
    if cuda:
        torch.cuda.reset_peak_memory_stats()
    loading = perf_counter()
    # Resolve both snapshots before loading so the weights and processors share each pin.
    asr = snapshot_download(ASR_REPO, revision=ASR_REVISION, token=False)
    aligner = snapshot_download(ALIGNER_REPO, revision=ALIGNER_REVISION, token=False)
    placement = {"dtype": torch.bfloat16, "device_map": args.device}
    model = Qwen3ASRModel.from_pretrained(
        asr,
        **placement,
        max_inference_batch_size=batch_size,
        max_new_tokens=256,
        forced_aligner=aligner,
        forced_aligner_kwargs=placement,
    )
    load_sec = perf_counter() - loading
    tokenizer = model.forced_aligner.aligner_processor
    words = []
    failed_chunks = 0

    def report_failure(index, error):
        nonlocal failed_chunks
        failed_chunks += 1
        print(f"Chunk {index + 1} {chunks[index]} failed: {error}", file=sys.stderr)

    def transcribe(batch):
        try:
            results = model.transcribe(
                audio=[(audio, SAMPLE_RATE) for _, audio in batch],
                language="English",
                return_time_stamps=True,
            )
            if len(results) != len(batch):
                raise ValueError("unexpected number of transcriptions")
        except Exception as error:
            if len(batch) == 1:
                report_failure(batch[0][0], error)
                return
            print(f"Batch failed, retrying individually: {error}", file=sys.stderr)
        else:
            for (index, _), result in zip(batch, results, strict=True):
                try:
                    words.extend(timed_words(result, chunks[index][0], tokenizer))
                except Exception as error:
                    report_failure(index, error)
            return

        for item in batch:
            transcribe([item])

    with sf.SoundFile(args.wav) as wav:
        if wav.samplerate != SAMPLE_RATE or wav.channels != 1 or not wav.subtype.startswith("PCM_"):
            raise ValueError("expected 16 kHz mono PCM audio")
        for offset in range(0, len(chunks), batch_size):
            batch = []
            for index in range(offset, min(offset + batch_size, len(chunks))):
                try:
                    start, end = chunks[index]
                    first = round(start * SAMPLE_RATE)
                    last = round(end * SAMPLE_RATE)
                    if not 0 <= first < last <= wav.frames:
                        raise ValueError("chunk is empty or outside the WAV")
                    wav.seek(first)
                    batch.append((index, wav.read(last - first, dtype="float32")))
                except Exception as error:
                    report_failure(index, error)
            if batch:
                transcribe(batch)

    if cuda:
        torch.cuda.synchronize()
    output = {
        "model": f"{ASR_REPO}@{ASR_REVISION}",
        "device": args.device,
        "wall_sec": round(perf_counter() - started, 3),
        "load_sec": round(load_sec, 3),
        "peak_vram_mb": torch.cuda.max_memory_allocated() / 1024**2 if cuda else None,
        "chunks": len(chunks),
        "failed_chunks": failed_chunks,
        "words": words,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(output, ensure_ascii=False, indent=2) + "\n")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""CleanFlix STT bake-off runner for the home-cluster Parakeet service.

Calls svc/parakeet's OpenAI-compatible /v1/audio/transcriptions endpoint one
chunk at a time (polite 503/Retry-After backoff, <=90 s per request). Reachable
from the desktop via:

    kpf -n parakeet svc/parakeet 8080 -- \
      'python3 /home/mauza/Projects/cleanflix/bench/stt/run_parakeet_cluster.py \
         --wav FILM.wav --chunks CHUNKS.json --out WORDS.json'
"""

from __future__ import annotations

import argparse
import io
import json
import os
import sys
import time
import urllib.error
import urllib.request
import uuid
import wave
from pathlib import Path

MODEL_NAME = "parakeet-unified-en-0.6b"
MODEL_REVISION = "fe53cd885760c96b6a5f51a0bfd362cb4584a98b"
MODEL_ID = f"{MODEL_NAME}@{MODEL_REVISION}"

MAX_CHUNK_SECONDS = 90.0
MAX_RETRIES = 10
REQUEST_TIMEOUT = 120.0


def encode_multipart(
    fields: dict[str, str], file_field: str, filename: str, data: bytes, content_type: str
) -> tuple[bytes, str]:
    boundary = f"----cleanflix-{uuid.uuid4().hex}"
    parts: list[bytes] = []
    for k, v in fields.items():
        parts.append(
            f'--{boundary}\r\nContent-Disposition: form-data; name="{k}"\r\n\r\n{v}\r\n'.encode("utf-8")
        )
    parts.append(
        f"--{boundary}\r\n"
        f'Content-Disposition: form-data; name="{file_field}"; filename="{filename}"\r\n'
        f"Content-Type: {content_type}\r\n\r\n".encode("utf-8")
    )
    parts.append(data)
    parts.append(f"\r\n--{boundary}--\r\n".encode("utf-8"))
    return b"".join(parts), f"multipart/form-data; boundary={boundary}"


def post_chunk(base_url: str, wav_bytes: bytes, chunk_idx: int) -> dict:
    url = base_url.rstrip("/") + "/v1/audio/transcriptions"
    body, content_type = encode_multipart(
        fields={"model": MODEL_NAME, "response_format": "verbose_json"},
        file_field="file",
        filename=f"chunk_{chunk_idx:05d}.wav",
        data=wav_bytes,
        content_type="audio/wav",
    )

    for attempt in range(1, MAX_RETRIES + 1):
        req = urllib.request.Request(
            url,
            data=body,
            headers={"Content-Type": content_type},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=REQUEST_TIMEOUT) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")[:300]
            if exc.code == 503 and attempt < MAX_RETRIES:
                retry_after = exc.headers.get("Retry-After")
                try:
                    wait = float(retry_after) if retry_after is not None else 2.0
                except ValueError:
                    wait = 2.0
                wait = max(1.0, min(wait, 30.0))
                print(
                    f"[parakeet_cluster] chunk {chunk_idx}: 503 busy (attempt {attempt}/{MAX_RETRIES}), "
                    f"sleeping {wait:.1f}s ({detail})",
                    file=sys.stderr,
                )
                time.sleep(wait)
                continue
            raise RuntimeError(f"HTTP {exc.code}: {detail}") from exc
        except urllib.error.URLError as exc:
            if attempt < 3:
                wait = 2.0 * attempt
                print(
                    f"[parakeet_cluster] chunk {chunk_idx}: network error ({exc}), retrying in {wait:.1f}s",
                    file=sys.stderr,
                )
                time.sleep(wait)
                continue
            raise RuntimeError(f"network error: {exc}") from exc

    raise RuntimeError(f"exhausted {MAX_RETRIES} retries on 503")


def check_health(base_url: str) -> None:
    url = base_url.rstrip("/") + "/healthz"
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            with urllib.request.urlopen(url, timeout=15.0) as resp:
                if resp.status == 200:
                    return
        except urllib.error.HTTPError as exc:
            if exc.code == 503 and attempt < MAX_RETRIES:
                time.sleep(2.0)
                continue
            raise RuntimeError(f"healthz HTTP {exc.code}") from exc
        except urllib.error.URLError as exc:
            raise RuntimeError(f"healthz unreachable at {url}: {exc}") from exc
    raise RuntimeError("service still 503 on /healthz")


def interpolate_words(text: str, start: float, end: float, offset: float) -> list[dict]:
    tokens = text.split()
    if not tokens:
        return []
    span = max(0.0, end - start)
    weights = [max(len(t), 1) for t in tokens]
    total = sum(weights)
    words: list[dict] = []
    acc = 0
    for tok, w in zip(tokens, weights):
        w_start = start + span * (acc / total)
        acc += w
        w_end = start + span * (acc / total)
        words.append(
            {
                "w": tok,
                "s": round(offset + w_start, 3),
                "e": round(offset + w_end, 3),
                "p": None,
            }
        )
    return words


def extract_words(resp: dict, offset: float, chunk_dur: float) -> list[dict]:
    # Prefer real word timestamps if the server ever exposes them.
    if resp.get("words"):
        out = []
        for item in resp["words"]:
            tok = (item.get("word") or item.get("w") or "").strip()
            if not tok:
                continue
            prob = item.get("probability", item.get("p"))
            out.append(
                {
                    "w": tok,
                    "s": round(offset + float(item["start"]), 3),
                    "e": round(offset + float(item["end"]), 3),
                    "p": round(float(prob), 4) if prob is not None else None,
                }
            )
        return out

    # Current cluster app.py (0.1.4) returns segment-level timestamps only.
    segments = resp.get("segments") or []
    if segments:
        out = []
        for seg in segments:
            if seg.get("words"):
                for item in seg["words"]:
                    tok = (item.get("word") or item.get("w") or "").strip()
                    if not tok:
                        continue
                    prob = item.get("probability", item.get("p"))
                    out.append(
                        {
                            "w": tok,
                            "s": round(offset + float(item["start"]), 3),
                            "e": round(offset + float(item["end"]), 3),
                            "p": round(float(prob), 4) if prob is not None else None,
                        }
                    )
            else:
                seg_text = (seg.get("text") or "").strip()
                if seg_text:
                    out.extend(interpolate_words(seg_text, float(seg["start"]), float(seg["end"]), offset))
        return out

    text = (resp.get("text") or "").strip()
    if text:
        return interpolate_words(text, 0.0, chunk_dur, offset)
    return []


def slice_wav_bytes(wf: wave.Wave_read, start_sec: float, end_sec: float) -> tuple[bytes, float]:
    sr = wf.getframerate()
    nframes = wf.getnframes()
    start_frame = max(0, min(nframes, round(start_sec * sr)))
    end_frame = max(start_frame, min(nframes, round(end_sec * sr)))
    wf.setpos(start_frame)
    frames = wf.readframes(end_frame - start_frame)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as out:
        out.setnchannels(wf.getnchannels())
        out.setsampwidth(wf.getsampwidth())
        out.setframerate(sr)
        out.writeframes(frames)
    return buf.getvalue(), (end_frame - start_frame) / sr


def main() -> int:
    parser = argparse.ArgumentParser(description="Transcribe chunked WAV via home-cluster Parakeet service.")
    parser.add_argument("--wav", required=True, help="Path to 16 kHz mono PCM WAV")
    parser.add_argument("--chunks", required=True, help="Path to chunks JSON ([[start, end], ...])")
    parser.add_argument("--out", required=True, help="Path to output words JSON")
    parser.add_argument("--device", default="cluster", help="Ignored (always runs on cluster)")
    parser.add_argument(
        "--url",
        default=os.environ.get("PARAKEET_URL") or os.environ.get("URL"),
        help="Cluster service base URL (defaults to $PARAKEET_URL or $URL from kpf)",
    )
    args = parser.parse_args()

    if not args.url:
        print(
            "error: no service URL; pass --url or run via: "
            "kpf -n parakeet svc/parakeet 8080 -- 'python3 run_parakeet_cluster.py ...'",
            file=sys.stderr,
        )
        return 2

    chunks = json.loads(Path(args.chunks).read_text(encoding="utf-8"))

    t_load0 = time.perf_counter()
    check_health(args.url)
    load_sec = time.perf_counter() - t_load0

    words: list[dict] = []
    failed_chunks = 0
    t_run0 = time.perf_counter()

    with wave.open(args.wav, "rb") as wf:
        for idx, (start_sec, end_sec) in enumerate(chunks):
            start_sec = float(start_sec)
            end_sec = float(end_sec)
            try:
                wav_bytes, dur = slice_wav_bytes(wf, start_sec, end_sec)
                if dur < 0.05:
                    continue
                if dur > MAX_CHUNK_SECONDS:
                    raise ValueError(f"chunk duration {dur:.2f}s exceeds {MAX_CHUNK_SECONDS:g}s server cap")
                resp = post_chunk(args.url, wav_bytes, idx)
                words.extend(extract_words(resp, start_sec, dur))
            except Exception as exc:
                failed_chunks += 1
                print(
                    f"[parakeet_cluster] chunk {idx} [{start_sec:.2f}, {end_sec:.2f}] failed: {exc}",
                    file=sys.stderr,
                )

    wall_sec = time.perf_counter() - t_run0

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    result = {
        "model": MODEL_ID,
        "device": "cluster",
        "wall_sec": round(wall_sec, 3),
        "load_sec": round(load_sec, 3),
        "peak_vram_mb": None,
        "chunks": len(chunks),
        "failed_chunks": failed_chunks,
        "words": words,
    }
    out_path.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

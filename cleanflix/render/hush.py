"""Estimate the speech in a short piece of film audio, so a mute can remove the voice and keep everything else.

Bandit v2's speech head (dialogue vs music and effects, trained on film-style mixes) exported to ONNX. Code
Apache-2.0, weights CC BY-SA 4.0. Measured in bench/hush/RESULTS-2026-12-27.md.
"""

from __future__ import annotations

import logging

import numpy as np

from cleanflix.config import Settings, cpu_budget
from cleanflix.gpu_guard import select_inference_device

log = logging.getLogger(__name__)

REPO = "rostrumstudios/bandit-v2"
REVISION = "45ebc82c605dd67b730a357ff0917cf1add6e2a6"
FILENAME = "bandit_v2_speech.onnx"

SAMPLE_RATE = 48000
# One fixed slice length keeps the model at ~1.7 GB of VRAM (8 s would take 3.8 GB)
SLICE_SEC = 4.0
VRAM_MIB = 1800

N_FFT, HOP = 2048, 512
WINDOW = np.hanning(N_FFT + 1)[:-1].astype(np.float32)
NORM = float(np.sqrt((WINDOW**2).sum()))


def _stft(x: np.ndarray) -> np.ndarray:
    padded = np.pad(x, N_FFT // 2, mode="reflect")
    frames = np.lib.stride_tricks.sliding_window_view(padded, N_FFT)[::HOP] * WINDOW
    return (np.fft.rfft(frames, axis=1) / NORM).astype(np.complex64)


def _istft(spec: np.ndarray, length: int) -> np.ndarray:
    frames = np.fft.irfft(spec * NORM, n=N_FFT, axis=1) * WINDOW
    out = np.zeros(N_FFT + HOP * (len(frames) - 1))
    weight = np.zeros_like(out)
    for i, frame in enumerate(frames):
        out[i * HOP : i * HOP + N_FFT] += frame
        weight[i * HOP : i * HOP + N_FFT] += WINDOW**2
    return (out / np.maximum(weight, 1e-8))[N_FFT // 2 : N_FFT // 2 + length].astype(np.float32)


class SpeechEstimator:
    def __init__(self, settings: Settings) -> None:
        import onnxruntime as ort
        from huggingface_hub import hf_hub_download

        path = hf_hub_download(REPO, FILENAME, revision=REVISION)
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = cpu_budget()
        opts.inter_op_num_threads = 1
        opts.log_severity_level = 3  # The exported graph warns about ScatterND on every run
        providers: list = ["CPUExecutionProvider"]
        if select_inference_device(settings, required_mib=VRAM_MIB) == "cuda":
            import torch  # noqa: F401  # Its CUDA libraries are the ones preload_dlls finds

            ort.preload_dlls()
            cuda = {"arena_extend_strategy": "kSameAsRequested", "cudnn_conv_algo_search": "HEURISTIC"}
            providers.insert(0, ("CUDAExecutionProvider", cuda))
        self._session = ort.InferenceSession(path, opts, providers=providers)
        self.device = "cuda" if "CUDAExecutionProvider" in self._session.get_providers() else "cpu"
        log.info("Voice separation runs on %s", self.device)

    def _run(self, mono: np.ndarray) -> np.ndarray:
        pad = -len(mono) % HOP
        spec = _stft(np.pad(mono, (0, pad)))
        feed = np.stack([spec.real, spec.imag], -1)[None].astype(np.float32)
        out = self._session.run(None, {"spec": feed})[0][0]
        return _istft((out[..., 0] + 1j * out[..., 1]).T, len(mono) + pad)[: len(mono)]

    def speech(self, track: np.ndarray, start: int, end: int) -> np.ndarray:
        """Speech in track[start:end] (48 kHz mono), heard with up to 1-2 s of context on both sides.

        Slices overlap by half and cross-fade, so a long window has no seams.
        """
        size = int(SLICE_SEC * SAMPLE_RATE)
        total = np.zeros(end - start, dtype=np.float32)
        weight = np.zeros(end - start, dtype=np.float32)
        ramp = 1.0 - np.abs(np.linspace(-1.0, 1.0, size, dtype=np.float32)) + 1e-3
        steps = max(1, int(np.ceil((end - start) / (size // 2))))
        for i in range(steps):
            center = start + int((i + 0.5) * (end - start) / steps)
            s0 = max(0, min(center - size // 2, len(track) - size))
            piece = np.asarray(track[s0 : s0 + size], dtype=np.float32)
            est = self._run(np.pad(piece, (0, size - len(piece))))
            lo, hi = max(start, s0), min(end, s0 + size)
            total[lo - start : hi - start] += est[lo - s0 : hi - s0] * ramp[lo - s0 : hi - s0]
            weight[lo - start : hi - start] += ramp[lo - s0 : hi - s0]
        return total / weight

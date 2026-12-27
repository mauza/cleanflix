"""GPU VRAM & overnight schedule guard so CleanFlix can share a GPU with other workloads."""

from __future__ import annotations

import os
import subprocess
from dataclasses import dataclass
from datetime import datetime

from cleanflix.config import Settings


@dataclass
class GpuStatus:
    available: bool
    name: str
    total_mib: int
    used_mib: int
    free_mib: int
    can_run_cuda: bool
    in_schedule_window: bool
    reason: str


def query_gpu_memory() -> tuple[bool, str, int, int, int]:
    """Query the GPU CUDA will use via nvidia-smi, which itself ignores CUDA_VISIBLE_DEVICES."""
    device = os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",")[0].strip()
    try:
        res = subprocess.run(
            [
                "nvidia-smi",
                *(["-i", device] if device.startswith("GPU-") else []),
                "--query-gpu=name,memory.total,memory.used,memory.free",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=5,
            check=True,
        )
        line = res.stdout.strip().splitlines()[0]
        parts = [p.strip() for p in line.split(",")]
        return True, parts[0], int(parts[1]), int(parts[2]), int(parts[3])
    except Exception:
        return False, "none", 0, 0, 0


def is_in_overnight_window(settings: Settings, now: datetime | None = None) -> bool:
    if not settings.overnight_only:
        return True
    hour = (now or datetime.now()).hour
    start = settings.overnight_start_hour
    end = settings.overnight_end_hour
    if start > end:
        # Wraps midnight, e.g. 23:00 -> 07:00
        return hour >= start or hour < end
    return start <= hour < end


def check_gpu_guard(
    settings: Settings, required_mib: int | None = None, force_now: bool = False
) -> GpuStatus:
    """Check whether a local CUDA task can safely run without colliding with other GPU workloads."""
    avail, name, total, used, free = query_gpu_memory()
    min_req = required_mib if required_mib is not None else settings.min_free_vram_mib
    in_window = True if force_now else is_in_overnight_window(settings)

    if not avail:
        return GpuStatus(
            available=False,
            name="none",
            total_mib=0,
            used_mib=0,
            free_mib=0,
            can_run_cuda=False,
            in_schedule_window=in_window,
            reason="No local NVIDIA GPU detected (will use CPU fallback)",
        )

    if not in_window:
        return GpuStatus(
            available=True,
            name=name,
            total_mib=total,
            used_mib=used,
            free_mib=free,
            can_run_cuda=False,
            in_schedule_window=False,
            reason=(
                f"Outside overnight window ({settings.overnight_start_hour:02d}:00-"
                f"{settings.overnight_end_hour:02d}:00); pass force_now=True to run immediately"
            ),
        )

    if free < min_req:
        return GpuStatus(
            available=True,
            name=name,
            total_mib=total,
            used_mib=used,
            free_mib=free,
            can_run_cuda=False,
            in_schedule_window=True,
            reason=f"Free VRAM {free} MiB < required {min_req} MiB (yielding to active GPU workload)",
        )

    return GpuStatus(
        available=True,
        name=name,
        total_mib=total,
        used_mib=used,
        free_mib=free,
        can_run_cuda=True,
        in_schedule_window=True,
        reason=f"GPU ready ({name}, {free} MiB free)",
    )


def select_inference_device(settings: Settings, required_mib: int | None = None) -> str:
    """Pick 'cuda' or 'cpu' respecting settings and live free VRAM."""
    if settings.whisper_device == "cpu":
        return "cpu"
    status = check_gpu_guard(settings, required_mib=required_mib, force_now=True)
    if settings.whisper_device == "cuda":
        return "cuda" if status.available else "cpu"
    return "cuda" if status.can_run_cuda else "cpu"

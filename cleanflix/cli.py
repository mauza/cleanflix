"""Command-line interface for CleanFlix (inspect, detect, render, clean, serve, worker)."""

from __future__ import annotations

import argparse
import ctypes
import json
import logging
import sys
from pathlib import Path

from cleanflix.config import get_settings
from cleanflix.detect.pipeline import run_detection
from cleanflix.gpu_guard import check_gpu_guard
from cleanflix.media_io import compute_clean_output_path, ffprobe_media, media_item_from_path
from cleanflix.models import FilterManifest, FilterProfile, MediaKind
from cleanflix.render.pipeline import run_render
from cleanflix.render.plan import compile_render_plan

PR_SET_THP_DISABLE = 41  # linux/prctl.h


def _progress_printer(frac: float, msg: str) -> None:
    print(f"[{int(frac * 100):3d}%] {msg}", file=sys.stderr, flush=True)


def _cmd_inspect(args: argparse.Namespace) -> int:
    settings = get_settings()
    path = Path(args.path)
    kind = MediaKind(args.kind) if args.kind else None
    item = media_item_from_path(path, kind=kind)
    out = {
        "media": item.model_dump(mode="json"),
        "planned_clean_path": compute_clean_output_path(item, settings),
        "gpu": check_gpu_guard(settings).__dict__,
    }
    if path.exists():
        probe = ffprobe_media(path)
        out["probe"] = {
            "duration_sec": probe.duration_sec,
            "video_codec": probe.video_codec,
            "resolution": f"{probe.width}x{probe.height}",
            "fps": round(probe.fps, 3),
            "is_hdr": probe.is_hdr,
            "dolby_vision_profile": probe.dolby_vision_profile,
            "audio_streams": [a.__dict__ for a in probe.audio_streams],
            "subtitle_streams": [s.__dict__ for s in probe.subtitle_streams],
        }
    print(json.dumps(out, indent=2))
    return 0


def _cmd_detect(args: argparse.Namespace) -> int:
    settings = get_settings()
    if args.no_vlm:
        settings.vlm_enabled = False
    kind = MediaKind(args.kind) if args.kind else None
    media = media_item_from_path(args.source, kind=kind)
    if args.imdb_id:
        media.imdb_id = args.imdb_id

    manifest = run_detection(
        media,
        settings,
        skip_visual=args.skip_visual,
        use_whisper=not args.srt_only,
        progress_cb=_progress_printer,
    )
    out_json = manifest.model_dump_json(indent=2)
    if args.out:
        Path(args.out).write_text(out_json, encoding="utf-8")
        print(
            f"Wrote manifest to {args.out} ({len(manifest.audio_hits)} audio, {len(manifest.visual_intervals)} visual)"
        )
    else:
        print(out_json)
    return 0


def _cmd_render(args: argparse.Namespace) -> int:
    settings = get_settings()
    if args.no_vocal_sep:
        settings.enable_vocal_separation = False
    manifest = FilterManifest.model_validate_json(Path(args.manifest).read_text(encoding="utf-8"))
    if args.source:
        manifest.media.source_path = args.source
    profile = (
        FilterProfile.model_validate_json(Path(args.profile).read_text(encoding="utf-8"))
        if args.profile
        else FilterProfile()
    )
    if args.plan_only:
        plan = compile_render_plan(manifest, profile)
        print(plan.model_dump_json(indent=2))
        return 0

    final_path, plan, _ = run_render(
        manifest,
        profile,
        settings,
        output_path=args.out,
        publish_to_plex=args.publish,
        progress_cb=_progress_printer,
    )
    print(
        f"Rendered {final_path} | muted={plan.total_muted_count} | "
        f"skipped={len(plan.skip_intervals)} ({plan.total_removed_sec:.1f}s)"
    )
    return 0


def _cmd_clean(args: argparse.Namespace) -> int:
    settings = get_settings()
    if args.no_vlm:
        settings.vlm_enabled = False
    if args.no_vocal_sep:
        settings.enable_vocal_separation = False
    kind = MediaKind(args.kind) if args.kind else None
    media = media_item_from_path(args.source, kind=kind)
    if args.imdb_id:
        media.imdb_id = args.imdb_id

    manifest = run_detection(
        media,
        settings,
        skip_visual=args.skip_visual,
        use_whisper=not args.srt_only,
        progress_cb=_progress_printer,
    )
    if args.manifest_out:
        Path(args.manifest_out).write_text(manifest.model_dump_json(indent=2), encoding="utf-8")

    profile = (
        FilterProfile.model_validate_json(Path(args.profile).read_text(encoding="utf-8"))
        if args.profile
        else FilterProfile()
    )
    final_path, plan, _ = run_render(
        manifest,
        profile,
        settings,
        output_path=args.out,
        publish_to_plex=args.publish,
        progress_cb=_progress_printer,
    )
    print(
        f"Cleaned {final_path} | muted={plan.total_muted_count} | "
        f"skipped={len(plan.skip_intervals)} ({plan.total_removed_sec:.1f}s)"
    )
    return 0


def _cmd_serve(args: argparse.Namespace) -> int:
    import uvicorn

    uvicorn.run("cleanflix.api:app", host=args.host, port=args.port, reload=args.reload)
    return 0


def main(argv: list[str] | None = None) -> int:
    if sys.platform == "linux":
        # On a nearly full machine every huge page numpy or x264 asks for stalls while the kernel makes room:
        # a two-second encode took 11 s instead of 0.2. Programs started from here inherit this.
        ctypes.CDLL(None).prctl(PR_SET_THP_DISABLE, 1, 0, 0, 0)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    parser = argparse.ArgumentParser(prog="cleanflix", description="CleanFlix VidAngel-style filter for Plex")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_ins = sub.add_parser("inspect", help="Inspect media streams, planned Plex path, and GPU status")
    p_ins.add_argument("path")
    p_ins.add_argument("--kind", choices=["movie", "episode"])
    p_ins.set_defaults(func=_cmd_inspect)

    p_det = sub.add_parser("detect", help="Run Stage 0+1A+1B detection and emit FilterManifest JSON")
    p_det.add_argument("source")
    p_det.add_argument("--out", "-o")
    p_det.add_argument("--kind", choices=["movie", "episode"])
    p_det.add_argument("--imdb-id")
    p_det.add_argument("--skip-visual", action="store_true")
    p_det.add_argument("--srt-only", action="store_true")
    p_det.add_argument("--no-vlm", action="store_true")
    p_det.set_defaults(func=_cmd_detect)

    p_ren = sub.add_parser("render", help="Render clean MKV from a saved FilterManifest")
    p_ren.add_argument("manifest")
    p_ren.add_argument("--source", help="Override source video path")
    p_ren.add_argument("--profile", help="FilterProfile JSON file")
    p_ren.add_argument("--out", "-o", help="Local output MKV path (otherwise publishes to Plex clean root)")
    p_ren.add_argument("--publish", action="store_true", help="Trigger Plex partial scan after publishing")
    p_ren.add_argument("--no-vocal-sep", action="store_true")
    p_ren.add_argument("--plan-only", action="store_true")
    p_ren.set_defaults(func=_cmd_render)

    p_cln = sub.add_parser("clean", help="Detect + render in one command")
    p_cln.add_argument("source")
    p_cln.add_argument("--out", "-o")
    p_cln.add_argument("--manifest-out")
    p_cln.add_argument("--profile")
    p_cln.add_argument("--kind", choices=["movie", "episode"])
    p_cln.add_argument("--imdb-id")
    p_cln.add_argument("--skip-visual", action="store_true")
    p_cln.add_argument("--srt-only", action="store_true")
    p_cln.add_argument("--no-vlm", action="store_true")
    p_cln.add_argument("--no-vocal-sep", action="store_true")
    p_cln.add_argument("--publish", action="store_true")
    p_cln.set_defaults(func=_cmd_clean)

    p_srv = sub.add_parser("serve", help="Run the CleanFlix FastAPI web UI & worker")
    p_srv.add_argument("--host", default="127.0.0.1")
    p_srv.add_argument("--port", type=int, default=8095)
    p_srv.add_argument("--reload", action="store_true")
    p_srv.set_defaults(func=_cmd_serve)

    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())

from __future__ import annotations

import argparse
import json
import sys
import threading
import webbrowser
from pathlib import Path

from .config import get_hardware_info
from .engine.diagnostics import analyze_image
from .engine.image_io import load_image, save_image
from .engine.pipeline import PipelineOptions, run_pipeline
from .engine.video import upscale_video
from .models_registry import download_model, import_custom_model, list_models, remove_model
from .presets import get_preset_by_name, list_presets


def _cmd_serve(args: argparse.Namespace) -> int:
    import uvicorn

    url = f"http://{args.host}:{args.port}"
    print(f"Fovara server starting at {url}")
    if args.open:
        threading.Timer(1.2, lambda: webbrowser.open(url)).start()
    uvicorn.run(
        "fovara.server:app",
        host=args.host,
        port=args.port,
        log_level="info",
    )
    return 0


def _cmd_analyze(args: argparse.Namespace) -> int:
    loaded = load_image(args.input)
    diag = analyze_image(loaded.rgb, has_alpha=loaded.alpha is not None)
    print(json.dumps(diag.to_dict(), indent=2))
    return 0


def _cmd_upscale(args: argparse.Namespace) -> int:
    opts_dict: dict[str, object] = {}
    if args.preset:
        preset = get_preset_by_name(args.preset)
        if not preset:
            print(f"Preset not found: {args.preset}", file=sys.stderr)
            return 1
        opts_dict.update(preset["options"])

    if args.model:
        opts_dict["model_id"] = args.model
    elif not args.preset:
        opts_dict["model_id"] = "auto"
    if args.scale is not None:
        opts_dict["scale_factor"] = args.scale
    if args.width is not None:
        opts_dict["target_width"] = args.width
    if args.height is not None:
        opts_dict["target_height"] = args.height
    if args.dejpeg:
        opts_dict["dejpeg"] = True
    if args.denoise is not None:
        opts_dict["denoise_strength"] = args.denoise
    if args.face_restore is not None:
        opts_dict["face_restore"] = args.face_restore > 0
        opts_dict["face_strength"] = args.face_restore
    if args.inpaint_auto:
        opts_dict["inpaint_auto"] = True
    if args.colorize:
        opts_dict["colorize"] = True
    if args.color_lock is not None:
        opts_dict["color_lock"] = args.color_lock
    if args.sharpen is not None:
        opts_dict["sharpen_amount"] = args.sharpen
    if args.auto_tone:
        opts_dict["auto_tone"] = True
    if args.dehaze is not None:
        opts_dict["dehaze"] = args.dehaze
    if args.defringe is not None:
        opts_dict["defringe"] = args.defringe
    if args.temp is not None:
        opts_dict["temperature"] = args.temp
    if args.tint is not None:
        opts_dict["tint"] = args.tint
    if args.bg_mode:
        opts_dict["bg_mode"] = args.bg_mode
    if args.bg_blur is not None:
        opts_dict["bg_blur_radius"] = args.bg_blur
    if args.bg_color:
        opts_dict["bg_color"] = args.bg_color
    if args.vignette is not None:
        opts_dict["vignette"] = args.vignette

    opts = PipelineOptions.from_dict(opts_dict)
    in_path = Path(args.input)
    loaded = load_image(in_path)
    res = run_pipeline(
        loaded.rgb,
        opts,
        alpha=loaded.alpha,
        progress_cb=lambda p, m: print(f"[{int(p * 100):3d}%] {m}", flush=True),
    )

    if args.output:
        out_target = Path(args.output)
    else:
        ext = "png" if args.format == "png16" else args.format
        out_target = in_path.with_name(f"{in_path.stem}_{opts.model_id.replace(':', '_')}.{ext}")

    saved = save_image(
        res.rgb,
        out_target,
        alpha=res.alpha,
        fmt=args.format,
        quality=args.quality,
        exif_bytes=loaded.exif_bytes,
        icc_profile=loaded.icc_profile,
        preserve_exif=not args.strip_exif,
        preserve_mtime=loaded.original_mtime if args.preserve_date else None,
    )
    print(f"Saved: {saved} ({res.output_size[0]}x{res.output_size[1]}, {res.total_ms:.0f} ms, sharpness gain {res.metrics['sharpness_gain_pct']:+.1f}%)")
    return 0


def _cmd_arena(args: argparse.Namespace) -> int:
    in_path = Path(args.input)
    loaded = load_image(in_path)
    models = [m.strip() for m in args.models.split(",") if m.strip()]
    out_dir = Path(args.output_dir) if args.output_dir else in_path.parent / f"{in_path.stem}_arena"
    out_dir.mkdir(parents=True, exist_ok=True)
    results = []
    for mid in models:
        opts = PipelineOptions(model_id=mid, scale_factor=args.scale)
        res = run_pipeline(loaded.rgb, opts)
        saved = save_image(res.rgb, out_dir / f"{in_path.stem}_{mid.replace(':', '_')}.png", fmt="png", allow_overwrite=True)
        row = {"model_id": mid, "total_ms": res.total_ms, "output_size": list(res.output_size), "sharpness_gain_pct": res.metrics["sharpness_gain_pct"], "saved": str(saved)}
        results.append(row)
        print(f"{mid:20s} | {res.total_ms:7.1f} ms | sharpness {res.metrics['sharpness_gain_pct']:+6.1f}% | {saved}")
    if args.json:
        print(json.dumps(results, indent=2))
    return 0


def _cmd_models(args: argparse.Namespace) -> int:
    if args.action == "list":
        for m in list_models(include_hidden=args.all):
            status = "INSTALLED" if m["installed"] else "available"
            print(f"{m['id']:20s} | {m['scale']}x | {m['size_mb']:6.1f} MB | {status:9s} | {m['name']}")
        return 0
    if args.action == "download":
        if not args.target:
            print("Specify model id to download", file=sys.stderr)
            return 1
        download_model(args.target, progress_cb=lambda f, d, t, msg: print(f"\r[{int(f*100):3d}%] {msg} ({d/1e6:.1f}/{t/1e6:.1f} MB)", end="", flush=True))
        print()
        return 0
    if args.action == "remove":
        if not args.target:
            print("Specify model id to remove", file=sys.stderr)
            return 1
        ok = remove_model(args.target)
        print("Removed." if ok else "Model not found on disk.")
        return 0 if ok else 1
    if args.action == "import":
        if not args.target:
            print("Specify path to .pth/.safetensors file", file=sys.stderr)
            return 1
        p = Path(args.target)
        meta = import_custom_model(p.name, p)
        print(json.dumps(meta, indent=2))
        return 0
    return 1


def _cmd_presets(_args: argparse.Namespace) -> int:
    for p in list_presets():
        kind = "built-in" if p.get("builtin") else "user"
        print(f"{p['name']:32s} [{kind}] — {p.get('description', '')}")
    return 0


def _cmd_video(args: argparse.Namespace) -> int:
    opts = PipelineOptions(model_id=args.model, scale_factor=args.scale, dejpeg=args.dejpeg)
    out = upscale_video(
        args.input,
        args.output,
        opts,
        crf=args.crf,
        progress_cb=lambda p, m: print(f"[{int(p*100):3d}%] {m}", flush=True),
    )
    print(f"Video saved: {out}")
    return 0


def _cmd_system(_args: argparse.Namespace) -> int:
    print(json.dumps(get_hardware_info().to_dict(), indent=2))
    return 0


def _cmd_bridge(args: argparse.Namespace) -> int:
    import uvicorn
    print("")
    print("  Fovara Local Workstation Bridge")
    print(f"  Listening on: http://{args.host}:{args.port}")
    print("  Hosted UI:    https://fovara.ericrolph.workers.dev (click 'Local' in topbar)")
    print("")
    uvicorn.run("fovara.server:app", host=args.host, port=args.port, reload=False, log_level="warning")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="fovara", description="Local GPU AI image upscaling & restoration studio")
    sub = parser.add_subparsers(dest="command", required=True)

    p_srv = sub.add_parser("serve", help="Start web studio server")
    p_srv.add_argument("--host", default="127.0.0.1")
    p_srv.add_argument("--port", type=int, default=8765)
    p_srv.add_argument("--open", action="store_true")
    p_srv.set_defaults(func=_cmd_serve)

    p_br = sub.add_parser("bridge", help="Run local workstation bridge for https://fovara.ericrolph.workers.dev")
    p_br.add_argument("--host", default="127.0.0.1")
    p_br.add_argument("--port", type=int, default=8765)
    p_br.set_defaults(func=_cmd_bridge)

    p_sys = sub.add_parser("system", help="Show GPU and runtime info")
    p_sys.set_defaults(func=_cmd_system)

    p_ana = sub.add_parser("analyze", help="Run Auto-Pilot diagnostics on an image")
    p_ana.add_argument("input")
    p_ana.set_defaults(func=_cmd_analyze)

    p_up = sub.add_parser("upscale", help="Upscale/restore a single image")
    p_up.add_argument("input")
    p_up.add_argument("-o", "--output")
    p_up.add_argument("--model", default=None, help="Model ID or 'auto' (default when no preset given)")
    p_up.add_argument("--preset")
    p_up.add_argument("--scale", type=float)
    p_up.add_argument("--width", type=int)
    p_up.add_argument("--height", type=int)
    p_up.add_argument("--dejpeg", action="store_true")
    p_up.add_argument("--denoise", type=float)
    p_up.add_argument("--face-restore", type=float)
    p_up.add_argument("--inpaint-auto", action="store_true")
    p_up.add_argument("--colorize", action="store_true")
    p_up.add_argument("--color-lock", type=float)
    p_up.add_argument("--sharpen", type=float)
    p_up.add_argument("--auto-tone", action="store_true", help="Apply 1-click Auto-Tone correction")
    p_up.add_argument("--dehaze", type=float, help="Dark-channel atmospheric dehaze (0..1)")
    p_up.add_argument("--defringe", type=float, help="Edge-guided chromatic aberration defringe (0..1)")
    p_up.add_argument("--temp", type=float, help="White balance temperature (-1..1)")
    p_up.add_argument("--tint", type=float, help="White balance tint (-1..1)")
    p_up.add_argument("--bg-mode", choices=["keep", "remove", "blur", "solid"], help="AI Background Studio mode")
    p_up.add_argument("--bg-blur", type=float, help="Studio bokeh blur radius (px)")
    p_up.add_argument("--bg-color", help="Solid backdrop hex color (e.g. #ffffff)")
    p_up.add_argument("--vignette", type=float, help="Radial studio vignette (-1..1)")
    p_up.add_argument("--format", default="png", choices=["png", "png16", "jpg", "webp", "tiff", "tiff16"])
    p_up.add_argument("--quality", type=int, default=92)
    p_up.add_argument("--strip-exif", action="store_true")
    p_up.add_argument("--preserve-date", action="store_true")
    p_up.set_defaults(func=_cmd_upscale)

    p_ar = sub.add_parser("arena", help="Compare multiple models on the same image")
    p_ar.add_argument("input")
    p_ar.add_argument("--models", required=True, help="Comma-separated model IDs")
    p_ar.add_argument("--scale", type=float, default=4.0)
    p_ar.add_argument("--output-dir")
    p_ar.add_argument("--json", action="store_true")
    p_ar.set_defaults(func=_cmd_arena)

    p_mod = sub.add_parser("models", help="Manage local AI models")
    p_mod.add_argument("action", choices=["list", "download", "remove", "import"])
    p_mod.add_argument("target", nargs="?")
    p_mod.add_argument("--all", action="store_true")
    p_mod.set_defaults(func=_cmd_models)

    p_pre = sub.add_parser("presets", help="List presets")
    p_pre.set_defaults(func=_cmd_presets)

    p_vid = sub.add_parser("video", help="Upscale a video via FFmpeg + GPU frames")
    p_vid.add_argument("input")
    p_vid.add_argument("-o", "--output", required=True)
    p_vid.add_argument("--model", default="general")
    p_vid.add_argument("--scale", type=float, default=2.0)
    p_vid.add_argument("--dejpeg", action="store_true")
    p_vid.add_argument("--crf", type=int, default=18)
    p_vid.set_defaults(func=_cmd_video)

    args = parser.parse_args(argv)
    return int(args.func(args))

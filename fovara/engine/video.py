from __future__ import annotations

import json
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Callable

from .image_io import load_image, save_image
from .pipeline import PipelineOptions, run_pipeline


def _probe_video(path: Path) -> dict[str, object]:
    ffprobe = shutil.which("ffprobe")
    if not ffprobe:
        raise RuntimeError("ffprobe not found on PATH. Install FFmpeg to upscale videos.")
    cmd = [
        ffprobe,
        "-v",
        "quiet",
        "-print_format",
        "json",
        "-show_streams",
        "-show_format",
        str(path),
    ]
    out = subprocess.check_output(cmd, text=True)
    return json.loads(out)


def upscale_video(
    input_path: str | Path,
    output_path: str | Path,
    options: PipelineOptions,
    *,
    crf: int = 18,
    progress_cb: Callable[[float, str], None] | None = None,
) -> Path:
    """Upscale video frame-by-frame on GPU using FFmpeg extract/remux preserving audio and framerate."""
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError("ffmpeg not found on PATH. Install FFmpeg to upscale videos.")

    in_p = Path(input_path)
    out_p = Path(output_path)
    info = _probe_video(in_p)
    vstream = next((s for s in info.get("streams", []) if s.get("codec_type") == "video"), None)
    if vstream is None:
        raise ValueError(f"No video stream found in {in_p}")
    r_fps = vstream.get("avg_frame_rate") or vstream.get("r_frame_rate") or "30/1"

    with tempfile.TemporaryDirectory(prefix="fovara_vid_") as tmp_dir:
        tmp = Path(tmp_dir)
        in_frames = tmp / "in_frames"
        out_frames = tmp / "out_frames"
        in_frames.mkdir()
        out_frames.mkdir()

        if progress_cb:
            progress_cb(0.05, "Extracting video frames...")
        subprocess.check_call(
            [ffmpeg, "-y", "-i", str(in_p), "-vsync", "0", str(in_frames / "frame_%06d.png")],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )

        frames = sorted(in_frames.glob("frame_*.png"))
        if not frames:
            raise RuntimeError("FFmpeg extracted 0 frames from input video.")

        for i, fp in enumerate(frames):
            img = load_image(fp)
            res = run_pipeline(img.rgb, options)
            save_image(res.rgb, out_frames / fp.name, fmt="png", allow_overwrite=True)
            if progress_cb:
                frac = 0.1 + 0.8 * ((i + 1) / len(frames))
                progress_cb(frac, f"Upscaled frame {i + 1}/{len(frames)}")

        if progress_cb:
            progress_cb(0.92, "Encoding output video with original audio...")
        out_p.parent.mkdir(parents=True, exist_ok=True)
        cmd = [
            ffmpeg,
            "-y",
            "-framerate",
            str(r_fps),
            "-i",
            str(out_frames / "frame_%06d.png"),
            "-i",
            str(in_p),
            "-map",
            "0:v:0",
            "-map",
            "1:a?",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-crf",
            str(int(crf)),
            "-preset",
            "medium",
            "-c:a",
            "copy",
            "-shortest",
            str(out_p),
        ]
        subprocess.check_call(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    if progress_cb:
        progress_cb(1.0, f"Saved upscaled video to {out_p}")
    return out_p

# Fovara

Local, private, GPU-accelerated AI image upscaling, restoration, diagnostics, and multi-model comparison studio. Runs in **two modes** using the exact same UI with zero accounts, subscriptions, or cloud photo uploads:

- **Live Web App (Cloudflare Workers Free Tier + Browser WebGPU):** https://fovara.ericrolph.workers.dev — static SPA + streaming CORS model proxy (`5.05 KiB` Worker) running ONNX super-resolution directly on the visitor's own GPU via `onnxruntime-web` (WebGPU with automatic WASM fallback). Photos never leave the browser.
- **Local Studio (Python + PyTorch CUDA):** Full RTX/CUDA speed (`0.42–0.71 s` for 4x), 40 Spandrel architectures, custom `.pth`/`.safetensors` models, face restoration, LaMa scratch removal, colorization, and FFmpeg video upscaling.

## Features

- **Dual-Mode GPU Inference:**
  - *Local:* PyTorch + Spandrel 0.4 runner with TF32, automatic `BF16`/`FP16` selection per architecture, and runtime GPU/CPU device switcher.
  - *Edge (Cloudflare Workers):* `onnxruntime-web` WebGPU/WASM runner with Browser Cache API persistence, Hann-blended tiling, fixed-size `256x256` De-JPEG padding, and automatic WebGPU-to-WASM kernel fallback.
- **Auto-Pilot Diagnostics:** Inspects images for 8x8 JPEG macroblocking, noise (`sigma`), sharpness, grayscale status, dust/scratch spikes, and faces (`YuNet` + Haar fallback), then suggests a pipeline with one-click apply. Works both locally and in the browser.
- **Multi-Model Arena:** Compare 2 to 4 models side by side on the same image or crop with synchronized hover zoom, runtime (`ms`), and sharpness gain.
- **Interactive Darkroom Viewport:**
  - View modes: Split wipe, Side by side, Dual magnifier Loupe (Before/After lens), Difference Heatmap (`|Enhanced - Bicubic|`), Enhanced, and Original (`Space` hold-to-peek).
  - Live progressive tile preview rendered directly on the canvas during multi-tile runs.
  - 8-handle resizable Crop box with rule-of-thirds overlay and aspect-ratio presets (`Free`, `Original`, `1:1`, `4:3`, `3:2`, `16:9`), plus rotate, flip, and straighten.
  - Scratch/Inpaint mask brush with 1-click Auto Detect backed by TorchScript LaMa (unmasked pixels stay bit-identical).
  - Protect mask brush to preserve logos, typography, and signatures against AI alteration.
  - Built-in **English / Simplified Chinese (`EN / 中文`)** interface toggle.
- **Restoration & Integrity:**
  - Real-ESRGAN General v3 continuous WDN denoise interpolation, De-JPEG (`1xDeJPG RealPLKSR` / `FBCNN`), blind denoising (`SCUNet`), FFHQ-aligned face restoration (`GFPGAN v1.4`), monochrome colorization (`SIGGRAPH17`, preserving native CIE Lab luminance), Lab color-shift lock, adaptive sharpening, film grain, presets, and batch filmstrip export.
  - **Pinned SHA-256 verification** on curated model downloads, free disk-space pre-checks, and explicit license-terms notice gate for non-commercial datasets (`GFPGAN`).
  - **HEIC/HEIF support** (`pillow-heif`) out of the box locally.
- **Custom Drop-In Models:** Import any Spandrel-compatible `.pth` or `.safetensors` checkpoint (`HAT`, `DAT`, `SPAN`, `RealPLKSR`, `SwinIR`, `ESRGAN`) directly from Model Manager or CLI.
- **Safe Atomic Exports:** PNG (8/16-bit), JPEG, WebP, and TIFF (LZW) with optional EXIF, ICC profile, and original timestamp preservation. Originals are never overwritten.
- **Video Upscaling CLI:** Frame extraction, GPU batch upscaling, and H.264 remux via FFmpeg while preserving original audio and framerate.

## Architecture

- `cloudflare/worker.ts` & `wrangler.toml` — Cloudflare Workers Static Assets deployment + allowlisted streaming CORS proxy (`/api/edge-model/:id`, zero Worker RAM buffering).
- `frontend/src/edge/webgpuEngine.ts` — Client-side `onnxruntime-web` WebGPU/WASM tiled super-resolution engine, diagnostics, heatmap, Arena, and Cache API storage.
- `frontend/src/i18n.ts` — English and Simplified Chinese translation dictionary.
- `fovara/config.py` — Data directories (`FOVARA_DATA_DIR`), runtime device switching (`FOVARA_DEVICE` / `POST /api/system/device`), disk/VRAM telemetry, atomic JSON writes.
- `fovara/models_registry.py` — Verified model catalog with pinned SHA-256 digests, disk pre-checks, license terms gating, and custom checkpoint inspection via Spandrel.
- `fovara/engine/` — Image I/O (including HEIC), diagnostics, Hann-blended tiling with OOM recovery & live previews, Spandrel LRU runner, GFPGAN face restoration, LaMa inpainting, SIGGRAPH17 colorization, optional Kandinsky ImageSR wrapper, post-processing, pipeline orchestrator, and FFmpeg video upscaling.
- `fovara/server.py` & `fovara/jobs.py` — FastAPI REST + WebSocket backend with single-worker GPU queue and live VRAM/progress/tile streaming.
- `fovara/cli.py` — Command-line companion (`python -m fovara ...`).

Model weights are **not** bundled in this repository; each model downloads on demand from its upstream publisher under its own license.

## Quick Start

### Prerequisites

- Python 3.11+ with PyTorch (CUDA recommended)
- Node.js 20+ (to build the frontend UI)
- FFmpeg (optional, required only for video upscaling)

### Install & Build

```bash
# Install Python dependencies
pip install -e ".[dev]"

# Build the frontend UI
cd frontend
npm install
npm run build
cd ..
```

On Windows, you can launch directly with:

```powershell
.\launch.ps1
```

### Usage

Web studio:

```bash
python -m fovara serve --port 8765 --open
```

CLI:

```bash
python -m fovara models list
python -m fovara models download general
python -m fovara analyze samples/compressed_landscape.jpg
python -m fovara upscale samples/compressed_landscape.jpg --model web_photo --dejpeg
python -m fovara arena samples/compressed_landscape.jpg --models general,web_photo,art
python -m fovara video input.mp4 -o output.mp4 --model general --scale 2
```

## Benchmarks (RTX 5090, CUDA 12.8)

Measured against the bundled `480x320` compressed landscape sample scaled 4x to `1920x1280`:

| Pipeline | Runtime | Notes |
|---|---|---|
| `general` 4x (end-to-end web UI) | `0.42 s` | Sharpness gain `+2258.7%` |
| `dejpeg` + `general` 4x + color lock + polish | `662.3 ms` | `upscale` stage `33.6 ms` |
| Arena 4-model comparison (`2x`–`4x`) | `~2.1 s` total | `general` 328 ms, `web_photo` 428 ms, `art` 250 ms |

Engine verification checks:
- Hann-blended tiled vs untiled PSNR: `65.11 dB`
- LaMa unmasked pixel max diff: `0.000000`
- SIGGRAPH17 Lab `L`-channel MAE: `0.089`

## Tests

```bash
python -m pytest -p no:xonsh tests -v -s
```

## Model Licensing

Code in this repository is licensed under the MIT License (`LICENSE`). Downloaded model weights remain governed by their upstream authors' licenses (for example, CC-BY-4.0, CC-BY-SA-4.0, Apache-2.0, BSD, and non-commercial dataset notices for GFPGAN). Review individual model terms before commercial use.

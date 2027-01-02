# Fovara

Local, private, GPU-accelerated AI image upscaling, restoration, diagnostics, and multi-model comparison studio. Runs in **two modes** using the exact same UI with zero accounts, subscriptions, or cloud photo uploads:

- **Live Web App (Cloudflare Workers Free Tier + Browser WebGPU):** https://fovara.ericrolph.workers.dev — installable PWA (`manifest.json`), static SPA (`COOP: same-origin` / `COEP: credentialless`, `crossOriginIsolated`) + streaming CORS model proxy (`5.77 KiB` Worker) with lazy-loaded `onnxruntime-web` (`437 kB` initial JS / `136 kB` gzip; `0` `.wasm`/`.onnx` bytes fetched at boot), fused WebGPU WGSL darkroom grading (Tone Curve 256-LUT + Vignette + Defringe + WB + Dehaze) & full-resolution 1× optical compute shaders with persistent GPU buffers and off-main-thread Web Worker fallback, AI Background Studio (`Remove` / `Bokeh` / `Solid`), end-to-end alpha preservation, instant post-AI live re-grading, client-side Protect Mask & multi-scale harmonic Scratch Inpaint, and batch ZIP export.
- **Hybrid Local Workstation Bridge (`http://127.0.0.1:8765`):** Connects the hosted Cloudflare Workers UI directly to a local workstation (`fovara bridge --port 8765` or `.\launch-bridge.ps1`) via Chrome Private Network Access (PNA) with automatic `Browser → Local` image handoff when you want top-25% workstation power: RTX/CUDA speed (`0.44 s` on `2048×1365` RGBA), 40 Spandrel architectures, `NAFNet` neural blind deblur, `U²-Netp` subject masking, Camera RAW (`rawpy`), true 16-bit RGB PNG/TIFF I/O, GFPGAN face restoration, LaMa scratch removal, SIGGRAPH17 colorization, HEIC, and FFmpeg video upscaling.

## Features

- **Optical Sharpening & Blind Deconvolution (RSI-Verified):**
  - Available identically in Python (`fovara/engine/sharpen.py`) and zero-dependency browser TypeScript (`frontend/src/edge/opticalSharpen.ts`).
  - Operates on perceptual luminance (`CIE Lab L*` locally / Rec.709 `Y` with additive chroma preservation in browser) to prevent color fringing.
  - Automatic blur estimator (`deblur_mode="auto"`), noise-adaptive frequency-domain Wiener deconvolution (`defocus`), directional line-PSF Richardson-Lucy (`motion`), 3-band multi-scale crispness (`micro_detail`, `sharpen_amount`, midtone-weighted `clarity`), Immerkaer noise-adaptive Sobel edge masking, and 3×3 local-range `halo_guard` clamping.
  - Ships with zero-download 1× presets: **`Pro Optical Sharpen 1x (Zero Halo)`** and **`De-Blur & Crisp Photo 1x`**.
- **Hybrid Cloudflare Workers ↔ Local Workstation Bridge:**
  - Topbar **`Browser` | `Local`** engine switcher silently probes `GET /api/bridge/ping` (`1.2 s` timeout) with Chrome Private Network Access (`Access-Control-Allow-Private-Network: true`) CORS preflight handling.
  - Gracefully stays in Browser mode when no local server is running, and accepts a custom local URL with one-click reconnect.
- **Dual-Mode GPU Inference:**
  - *Local:* PyTorch + Spandrel 0.4 runner with TF32, automatic `BF16`/`FP16` selection per architecture, and runtime GPU/CPU device switcher.
  - *Edge (Cloudflare Workers):* `onnxruntime-web` WebGPU/WASM runner with Browser Cache API persistence, Hann-blended tiling, fixed-size `256x256` De-JPEG padding, and automatic WebGPU-to-WASM kernel fallback.
- **Autopilot 2.0 (`model_id="auto"`):**
  - Default mode automatically routes each image individually (single, CLI `--model auto`, and mixed-folder batch queues) to the best model and scale factor: high-resolution clean images (`>= 1800 px` local / `>= 1600 px` browser) → `Optical Sharpen 1× (Zero Halo)`, text/UI screenshots → `Text & UI 2×`, anime/illustrations → `Art & Anime`, and compressed web photos → `Swin2SR` / `Web Photo`.
  - Transparent inline readout (`Auto → ...`) explains the choice and lets you click **`Customize`** or pick any model/scale manually at any time — backed by 30-step **Undo/Redo** (`Ctrl+Z` / `Ctrl+Y` / `Ctrl+Shift+Z`) and **Reset**.
- **Auto-Pilot Diagnostics:** Inspects images for 8x8 JPEG macroblocking, noise (`sigma`), sharpness, grayscale status, dust/scratch spikes, and faces (`YuNet` + Haar fallback), then suggests a pipeline with one-click apply. Works both locally and in the browser.
- **Multi-Model Arena (with Optical 1× Shootout):** Compare 2 to 4 models — including **`Optical Sharpen 1× (Zero Halo)`** head-to-head against AI models — on the same image or crop with synchronized `2.8×` hover zoom, **`Recommended`** winner badge, runtime (`ms`), and sharpness gain.
- **Fovara 3.0 Studio Workflow & Background Studio:**
  - **AI Background Studio (`U²-Netp` cached mask):** Switch seamlessly between **`Keep`**, **`Remove`** (transparent cutout + edge decontamination), **`Bokeh`** (studio blur radius slider), and **`Solid`** (5 quick studio swatches + color picker) locally or in the browser.
  - **Interactive Spline Tone Curve & Vignette:** Draggable 5-point Fritsch-Carlson monotone-cubic spline (`Linear`, `Soft S`, `Punchy`, `Matte`, `Lift` with active preset indicator), evaluated identically via 256-LUT on GPU WGSL and Python, plus radial studio **`Vignette`** (`-100%..+100%`).
  - **Look Snapshots & Non-Destructive Queue:** Per-image **Look Snapshots** (`+ Save look` / reactive `Look 1 ↔ 造型 1`), per-image remembered settings across the batch queue, **`Sync all`** parameter push, hover **`×`** item removal, **1-Click `Auto-level`** horizon straightening in Crop (starts at full `100%` frame), **Deliverable Size Presets** (`4K`, `IG 4:5`, `YT 16:9`, `2K 1:1`, `8×10 Print`), and live **Export File-Size Estimator** (`~X.X MB`).
- **Production Photo-Finishing & Darkroom Physics (Fovara 2.0):**
  - **1-Click `Auto-Tone`** estimator (`POST /api/images/{id}/auto-tone` + browser parity + `--auto-tone` CLI), luminance-preserving **White Balance (`Temperature` / `Tint`)**, fast Dark-Channel Prior **`Dehaze`**, edge-guided Chromatic Aberration **`Defringe (CA)`**, smooth **`Shadows`**, **`Highlights`**, **`Vibrance`**, Exposure, Contrast, Color Lock, and Film Grain.
  - **Live RGB + Luminance Histogram** with Shadow/Highlight clipping `%`, toggleable **Clipping Overlay (`J`)**, and **Quality Scorecard** (`+gain%`, `DR`, `MP`, `Zero-Halo`).
  - **Fused GPU-Resident Re-Grading:** Persistent WebGPU input buffers + `AI_BASE_CACHE` re-grade `1×` or post-AI results live without re-running upscaling.
  - **Power UX & Export:** **`Ctrl+K` Command Palette**, **`Copy` PNG to clipboard (`Ctrl+Shift+C`)**, **`Export split card`** (Before/After showcase PNG), keyboard view shortcuts (`1–6`), client-side **Protect Mask**, and multi-scale harmonic **Scratch Inpaint** in Browser mode.
  - **100% Static + Mid-Flight `中文`:** Localized progress HUD, Command Palette, diagnostics, Model Manager, and Arena.
- **Interactive Darkroom Viewport:**
  - View modes: Split wipe, Side by side, Dual magnifier Loupe (Before/After lens), Difference Heatmap (`|Enhanced - Bicubic|`), Enhanced, and Original (`Space` hold-to-peek).
  - Live progressive tile preview rendered directly on the canvas during multi-tile runs.
  - 8-handle resizable Crop box with rule-of-thirds overlay and aspect-ratio presets (`Free`, `Original`, `1:1`, `4:3`, `3:2`, `16:9`), plus rotate, flip, and straighten.
  - Scratch/Inpaint mask brush with 1-click Auto Detect backed by TorchScript LaMa (unmasked pixels stay bit-identical).
  - Protect mask brush to preserve logos, typography, and signatures against AI alteration.
  - Full **English / Simplified Chinese (`EN / 中文`)** interface toggle across workspace, diagnostics, Model Manager, and Arena.
- **Restoration & Integrity:**
  - Real-ESRGAN General v3 continuous WDN denoise interpolation, De-JPEG (`1xDeJPG RealPLKSR` / `FBCNN`), blind denoising (`SCUNet`), FFHQ-aligned face restoration (`GFPGAN v1.4`), monochrome colorization (`SIGGRAPH17`, preserving native CIE Lab luminance), Lab color-shift lock, adaptive sharpening, film grain, presets, and batch filmstrip export.
  - **Pinned SHA-256 verification** on curated model downloads (including `NAFNet-GoPro-width32.pth` and `u2netp.onnx`), free disk-space pre-checks, and explicit license-terms notice gate for non-commercial datasets (`GFPGAN`).
  - **Camera RAW & True 16-bit RGB:** `rawpy` (`.DNG`, `.CR2`, `.CR3`, `.NEF`, `.ARW`, `.RAF`, `.ORF`, `.RW2`, `.PEF`, `.SRW`), true 16-bit RGB/RGBA PNG and TIFF loading (`tifffile` / OpenCV `IMREAD_UNCHANGED`), 16-bit PNG & TIFF export, plus **HEIC/HEIF** (`pillow-heif`).
  - **Neural Blind Deblur & Subject-Only Masking:** Optional `NAFNet GoPro w32` (MIT, `+6.11 dB` on motion blur) and `U²-Netp` salient-subject masking (Apache-2.0, protects portrait bokeh backgrounds) in both Local PyTorch/ONNX and Browser WebGPU/WASM modes.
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

## Optical Sharpening Benchmarks (Governed RSI Campaign)

Measured with a SHA-256-locked evaluator (`rsi_campaign/verifier/evaluate.py`, `k=3` seeds) using `rsi-harness-governor` and `sim-harness-optimizer`. Active frozen variant: **`r7_s1`**.

### Development Split (`10` tasks, `pass^3`)

| Variant | `pass^3` | Mean PSNR Gain | Mean SSIM Gain | Max Halo Overshoot | Flat Noise Amp | CPU Latency |
|---|---:|---:|---:|---:|---:|---:|
| `baseline` | `2/10` | `+0.31 dB` | `+0.0058` | `0.0524` | `1.0972` | `26.8 ms` |
| `r1_s1` | `5/10` | `+2.49 dB` | `+0.0307` | `0.0080` | `0.9991` | `31.3 ms` |
| `r2_s1` | `6/10` | `+1.73 dB` | `+0.0289` | `0.0322` | `0.9991` | `132.5 ms` |
| `r3_s1` | `9/10` | `+3.23 dB` | `+0.0457` | `0.0247` | `0.9991` | `96.4 ms` |
| `r6_s1` | `9/10` | `+3.53 dB` | `+0.0495` | `0.0247` | `0.9991` | `82.4 ms` |
| **`r7_s1` (final)** | **`10/10`** | **`+3.85 dB`** | **`+0.0514`** | **`0.0247`** | **`0.9991`** | **`83.4 ms`** |

*(Rounds 4 and 5 were rejected and rolled back by the Pareto/latency gate; see `rsi_campaign/campaign_report.md`.)*

### Disjoint Held-Out Audit (`6` unseen tasks, `pass^3` — read-only, never tuned on)

| Task | Result | Key Metric |
|---|---|---|
| `ho_defocus_19` | **PASS** | `+10.66 dB` PSNR, `+0.0283` SSIM |
| `ho_motion_m37` | **PASS** | `+5.30 dB` PSNR, `+0.0337` SSIM |
| `ho_iso8000` | **PASS** | `0.9992` flat noise amp (`≤ 1.12`) |
| `ho_serif_edge` | **PASS** | `+3.82 dB` PSNR, `+0.0088` SSIM |
| `ho_foliage_micro` | **PASS** | `+9.48 dB` PSNR, `+0.0621` SSIM |
| `ho_color_chart` | **PASS** | `0.0548` chroma drift (`≤ 0.15`) |
| **Overall** | **`6/6`** | **`+7.31 dB` mean PSNR, `+0.0332` mean SSIM, `0.9994` noise amp** |

*Audit note: The locked file `rsi_campaign/data/held_out_fixtures.py` contained an undefined variable typo (`ho_mot_gt` instead of `mot_gt` on line 82). To keep all SHA-256 locks intact (`rsi_gate.py check-locks`), the audit ran via the standalone read-only script `rsi_campaign/verifier/run_held_out_audit.py` with the exact same fixture geometry.*

### Hybrid Cloudflare Workers ↔ Local Workstation Guide

1. Open **https://fovara.ericrolph.workers.dev** on any modern Chrome/Edge/Safari/Firefox browser. By default it runs in **Browser** mode (zero upload, instant 1× optical sharpening/deblurring, and WebGPU/WASM ONNX upscaling).
2. On a workstation with a dedicated GPU or fast multi-core CPU, start the local engine:
   ```bash
   python -m fovara serve --port 8765
   ```
3. In the hosted web app's topbar, click **`Local`** (the green dot lights up once `/api/bridge/ping` responds over Chrome PNA). All API calls, WebSocket progress, live tile previews, and exports route directly to `http://127.0.0.1:8765` while keeping the hosted UI. Switch back to **`Browser`** at any time.

## Benchmarks (RTX 5090, CUDA 12.8)

Measured against the bundled `480x320` compressed landscape sample scaled 4x to `1920x1280`:

| Pipeline | Runtime | Notes |
|---|---|---|
| `general` 4x (end-to-end web UI) | `0.42 s` | Sharpness gain `+2258.7%` |
| `dejpeg` + `general` 4x + color lock + polish | `536.0 ms` | `upscale` stage `28.7 ms`, `+3574.1%` sharpness |
| `Pro Optical Sharpen 1x` (browser, zero download) | `1.23 s` | `+634.7%` sharpness on `480×320` live QA |
| `Pro Optical Sharpen 1x` (browser `2048×1365` RGBA) | `1.26 s` | `+268.0%` sharpness, full native res, alpha intact |
| `Subject-Only Sharpen 1x` (browser `2048×1365` RGBA) | `1.39 s` | `+54.0%` subject gain, `U²-Netp` bokeh protected |
| `Local Bridge 1x` (RTX 5090 CUDA, `2048×1365` RGBA) | `0.44 s` | `+382.6%` sharpness over Chrome PNA |
| `NAFNet GoPro w32` neural blind deblur | — | `37.08 → 43.19 dB` (`+6.11 dB`) |
| `12 MP (4000×3000)` optical sharpen + Wiener (CPU) | `1.98–2.32 s` | Full native resolution, zero GPU required |
| Arena 4-model comparison (`2x`–`4x`) | `~2.1 s` total | `general` 328 ms, `web_photo` 428 ms, `art` 250 ms |

Engine verification checks:
- Hann-blended tiled vs untiled PSNR: `65.11 dB`
- LaMa unmasked pixel max diff: `0.000000`
- SIGGRAPH17 Lab `L`-channel MAE: `0.089`

## Tests & Live QA

```bash
python -m pytest -p no:xonsh tests -v -s
```

- **Backend suite:** `25/25 passed` (includes Tone Curve LUT + Vignette, Background Studio `remove`/`blur`/`solid`, `/api/enhance` with `bg_mode`/`vignette`/`tone_curve`, `defringe`, `dehaze`, `white_balance_and_auto_tone`, `/api/images/{id}/auto-tone`, Autopilot archetype routing, Arena `"none"` shootout, mixed-folder `model_id="auto"` batch routing, SHA-256 integrity, `12 MP` CPU optical latency `1984.5 ms`, and legacy-brand scrub check).
- **Governed RSI locks:** `Locks intact: 2 immutable, 1 held-out`.
- **Live Chrome QA (Cloudflare Workers + RTX 5090 bridge, Fovara 3.0):** **`59.0 / 60`** across Boot/COI/PWA/Lazy Bundle (`10/10`), Faster Browser Optical & Autopilot (`10/10`), Studio Tools (`10/10`), Per-Image Queue / `Sync all` / `Ctrl+K` / Bridge Auto-Restore (`9.5/10`), Reactive `100% 中文` Localization (`10/10`), and Visual Polish & Layout at `1280×800` (`9.5/10`).

## Model Licensing

Code in this repository is licensed under the MIT License (`LICENSE`). Downloaded model weights remain governed by their upstream authors' licenses (for example, CC-BY-4.0, CC-BY-SA-4.0, Apache-2.0, BSD, and non-commercial dataset notices for GFPGAN). Review individual model terms before commercial use.

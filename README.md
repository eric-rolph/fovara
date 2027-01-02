# Fovara

Upscale, deblur, retouch, and compare photos right in your browser using WebGPU, with no account and no cloud upload. When you want faster CUDA throughput, Camera RAW, or batch video upscaling, connect the same UI to your own machine.

**[Open Fovara in your browser](https://fovara.ericrolph.workers.dev)** · [Run locally](#run-locally) · [Model licensing](#model-licensing)

[![Fovara browser studio showing the split wipe editor on a restored alpine landscape with darkroom controls on the right](docs/studio-preview.jpg)](https://fovara.ericrolph.workers.dev)

## Try it

1. Open [fovara.ericrolph.workers.dev](https://fovara.ericrolph.workers.dev) in Chrome, Edge, Safari, or Firefox.
2. Drop a photo, paste a screenshot (`Ctrl+V`), or click one of the four built-in sample cards.
3. Keep **Auto** selected to pick a matching model and scale, drag the split wipe to compare, or open **Arena** to run 2–4 models side by side.

## Before and after

Results from the bundled test images in `samples/` and `samples/showcase/`:

| Sample | Original | After Fovara |
| --- | --- | --- |
| **Compressed landscape** (`De-JPEG + Web Photo 4×`) | ![Original compressed alpine cabin photo](samples/compressed_landscape.jpg) | ![Restored 4x alpine cabin photo](samples/showcase/compressed_landscape_after.jpg) |
| **Vintage scratched B&W** (`LaMa + Colorize 2×`) | ![Original scratched black and white Paris cafe photo](samples/vintage_scratched_bw.png) | ![Scratches removed and restored cafe photo](samples/showcase/vintage_scratched_bw_after.jpg) |
| **Cel illustration** (`Art & Anime 4×`) | ![Original cel-shaded streetcar illustration](samples/cel_illustration.png) | ![Upscaled 4x cel-shaded streetcar illustration](samples/showcase/cel_illustration_after.jpg) |

## What it does

### Upscaling & restoration
- **Autopilot routing (`model_id="auto"`):** picks a matching model and scale per image (single, CLI, and mixed-folder batches), with an inline readout and one-click override plus 30-step Undo/Redo.
- **Browser WebGPU & local PyTorch models:** Real-ESRGAN General v3 (continuous denoise slider), Swin2SR / Web Photo, Crisp UI 2×, Art & Anime 4×, De-JPEG (`1xDeJPG RealPLKSR` / `FBCNN`), `SCUNet` blind denoising, `GFPGAN v1.4` face restoration, and `SIGGRAPH17` monochrome colorization.
- **Optical sharpening & blind deblur:** identical luminance-space pipeline in Python and TypeScript with automatic blur detection, Wiener deconvolution (`defocus`), directional Richardson-Lucy (`motion`), edge masking, and 3×3 halo clamping, plus optional `NAFNet GoPro w32` neural deblur.
- **LaMa eraser & protect mask:** remove scratches or objects in both local PyTorch and browser modes (unmasked pixels stay bit-identical), or paint a protect mask over text, logos, and signatures.
- **Multi-Model Arena:** run 2–4 models — including `Optical Sharpen 1× (Zero Halo)` — on the same crop with synchronized `2.8×` hover zoom, runtime (`ms`), and sharpness gain.

### Color, tone & relighting
- **Tone & color grading:** 4-channel monotone-cubic curves (`RGB`, `R`, `G`, `B`), 3-way color wheels (lift/gamma/gain), 3-way split toning, 8-band HSL, studio 3D `.cube` LUTs, film looks, halation/bloom, Color Match (`MKL 3×3`), frequency separation, and 1-click Auto-Tone.
- **Optics & depth:** Studio Relight (`IC-Light` / interactive orb), `Depth Anything V2` bokeh, Dehaze, chromatic-aberration Defringe, Lens/Keystone correction, YCbCr denoise, and CMYK soft-proofing.
- **Scopes & viewport:** Split wipe, Side by side, Dual Loupe, Difference Heatmap, RGB + Luminance Histogram with clipping overlay (`J`), RGB Parade, Waveform, Vectorscope, Gallery Frames, crop/straighten (`Auto-level`), `Ctrl+K` Command Palette, and EN / 中文 interface toggle.

### Masking & export
- **AI Background Studio:** switch between `Keep`, `Remove` (transparent cutout), `Bokeh`, and `Solid` backgrounds using cached `U²-Netp` or `BiRefNet` masks.
- **Local selections:** multi-point Magic Select (`SlimSAM`), plus radial and graduated ND local masks.
- **Export formats:** 8/16-bit PNG and TIFF (LZW), JPEG, WebP, 2-layer PSD export, embedded PNG recipes, clipboard copy (`Ctrl+Shift+C`), Before/After split showcase card, deliverable size presets (`4K`, `IG 4:5`, `YT 16:9`, `2K 1:1`, `8×10`), and batch ZIP export. Originals are never overwritten.

### Optional local workstation bridge
Click **Local** in the topbar to connect the hosted web app directly to `http://127.0.0.1:8765` over Chrome Private Network Access (no file re-upload). Local mode adds:
- RTX/CUDA speed with PyTorch + Spandrel 0.4 (TF32, automatic `BF16`/`FP16`)
- Drop-in custom `.pth` / `.safetensors` checkpoints (`HAT`, `DAT`, `SPAN`, `RealPLKSR`, `SwinIR`, `ESRGAN`)
- Camera RAW (`rawpy`: `.DNG`, `.CR2`, `.CR3`, `.NEF`, `.ARW`, `.RAF`, `.ORF`, `.RW2`, `.PEF`, `.SRW`), true 16-bit RGB I/O, and HEIC/HEIF
- Optional `SeedVR2` generative helper and FFmpeg video upscaling CLI

Downloaded model weights are SHA-256 verified against pinned digests, with disk-space pre-checks and a license notice gate for non-commercial dataset models (`GFPGAN`).

## Run locally

Requires Python 3.11+ (CUDA recommended for local GPU inference), Node.js 20+ for the frontend build, and optional FFmpeg for video upscaling.

```bash
pip install -e ".[dev]"

cd frontend
npm install
npm run build
cd ..

python -m fovara serve --port 8765 --open
```

On Windows, run `.\launch.ps1` after installing dependencies.

### CLI examples

```bash
python -m fovara models list
python -m fovara models download general
python -m fovara analyze samples/compressed_landscape.jpg
python -m fovara upscale samples/compressed_landscape.jpg --model web_photo --dejpeg
python -m fovara arena samples/compressed_landscape.jpg --models general,web_photo,art
python -m fovara video input.mp4 -o output.mp4 --model general --scale 2
```

## Benchmarks

### Optical sharpening (governed RSI evaluation, `k=3` seeds)

Frozen variant `r7_s1` evaluated with SHA-256-locked scripts in `rsi_campaign/`:

- **Development split (10 tasks, `pass^3`):** `10/10` (up from `2/10` baseline), `+3.85 dB` mean PSNR gain, `+0.0514` mean SSIM gain, `0.0247` max halo overshoot, `0.9991` flat noise amp, `83.4 ms` CPU.
- **Held-out audit (6 unseen tasks, `pass^3`):** `6/6`, `+7.31 dB` mean PSNR gain, `+0.0332` mean SSIM gain, `0.9994` noise amp.

### RTX 5090 (CUDA 12.8) & browser timings

| Pipeline | Runtime | Notes |
| --- | --- | --- |
| `general` 4× (web UI, `480×320 → 1920×1280`) | `0.42 s` | Sharpness gain `+2258.7%` |
| `dejpeg` + `general` 4× + color lock + polish | `536.0 ms` | Upscale stage `28.7 ms` |
| `Pro Optical Sharpen 1×` (browser, `2048×1365` RGBA) | `1.26 s` | Native res, alpha intact |
| `Subject-Only Sharpen 1×` (browser, `2048×1365` RGBA) | `1.39 s` | `U²-Netp` bokeh protected |
| `Local Bridge 1×` (CUDA, `2048×1365` RGBA) | `0.44 s` | Over Chrome PNA |
| `NAFNet GoPro w32` neural blind deblur | — | `37.08 → 43.19 dB` (`+6.11 dB`) |
| `12 MP (4000×3000)` optical sharpen + Wiener (CPU) | `1.98–2.32 s` | No GPU required |

Engine checks: Hann-blended tiled vs untiled PSNR `65.11 dB`, LaMa unmasked pixel max diff `0.000000`, `SIGGRAPH17` Lab `L`-channel MAE `0.089`.

## Architecture

- `cloudflare/worker.ts` & `wrangler.toml` — Cloudflare Workers static assets + allowlisted model proxy (`/api/edge-model/:id`).
- `frontend/src/edge/` — WebGPU/WASM `onnxruntime-web` engine, WGSL darkroom/optical shaders, 3D LUTs, LaMa browser inpaint, PNG recipes, and diagnostics.
- `frontend/src/components/` — Viewport canvas, Histogram/Parade/Waveform/Vectorscope scopes, Tone Curves, Color Wheels, and Relight Orb.
- `frontend/src/i18n.ts` — English and Simplified Chinese translations.
- `fovara/engine/` — Image I/O, diagnostics, tiling, Spandrel runner, GFPGAN, LaMa, SIGGRAPH17, Depth Anything V2, SlimSAM, Relight, SeedVR2, post-processing, and FFmpeg video pipeline.
- `fovara/server.py` & `fovara/jobs.py` — FastAPI REST + WebSocket server with single-worker GPU queue and live tile streaming.
- `fovara/cli.py` — CLI companion (`python -m fovara ...`).

Model weights are not bundled in this repository; each model downloads on demand from its upstream publisher under its own license.

## Tests

```bash
python -m pytest -p no:xonsh tests -v -s
```

## Model licensing

Code in this repository is licensed under the MIT License ([LICENSE](LICENSE)). Downloaded model weights remain governed by their upstream authors' licenses (CC-BY-4.0, CC-BY-SA-4.0, Apache-2.0, BSD, and non-commercial dataset notices for GFPGAN). Review individual model terms before commercial use.

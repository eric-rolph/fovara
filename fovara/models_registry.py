from __future__ import annotations

import hashlib
import os
import shutil
import threading
import urllib.request
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable

from .config import get_custom_models_dir, get_models_dir

CUSTOM_EXTS = {".pth", ".safetensors", ".ckpt", ".pt"}


@dataclass(frozen=True)
class ModelFile:
    filename: str
    url: str
    approx_bytes: int = 0
    sha256: str | None = None


@dataclass(frozen=True)
class ModelSpec:
    id: str
    name: str
    category: str  # "photo" | "web" | "art" | "text" | "restore" | "generative" | "custom"
    backend: str  # "spandrel" | "gfpgan" | "lama" | "colorize" | "kandinsky"
    scale: int
    arch: str
    description: str
    best_for: str
    license: str
    files: tuple[ModelFile, ...]
    repo_id: str | None = None
    supports_denoise_blend: bool = False
    companion_id: str | None = None
    hidden_in_picker: bool = False
    min_vram_gb: float = 2.0
    tags: tuple[str, ...] = field(default_factory=tuple)
    requires_terms_acceptance: bool = False
    terms_notice: str = ""


MODEL_SPECS: dict[str, ModelSpec] = {
    "general": ModelSpec(
        id="general",
        name="General v3",
        category="photo",
        backend="spandrel",
        scale=4,
        arch="Compact (SRVGGNet)",
        description="Fast everyday 4x upscaler with continuous denoise interpolation using its companion WDN weights.",
        best_for="Slightly soft photos, quick batches, low-latency previews",
        license="BSD-3-Clause (code)",
        files=(
            ModelFile(
                filename="realesr-general-x4v3.pth",
                url="https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.5.0/realesr-general-x4v3.pth",
                approx_bytes=4_885_111,
                sha256="8dc7edb9ac80ccdc30c3a5dca6616509367f05fbc184ad95b731f05bece96292",
            ),
        ),
        supports_denoise_blend=True,
        companion_id="general_wdn",
        tags=("fast", "denoise-slider"),
    ),
    "general_wdn": ModelSpec(
        id="general_wdn",
        name="General v3 WDN",
        category="photo",
        backend="spandrel",
        scale=4,
        arch="Compact (SRVGGNet)",
        description="Denoising companion weights blended continuously with General v3.",
        best_for="Paired automatically with General v3 denoise slider",
        license="BSD-3-Clause (code)",
        files=(
            ModelFile(
                filename="realesr-general-wdn-x4v3.pth",
                url="https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.5.0/realesr-general-wdn-x4v3.pth",
                approx_bytes=4_885_111,
                sha256="1641f8c4464b9f097c9fdda5589273713f67cf59f3d909e0bd688f0cee269dca",
            ),
        ),
        hidden_in_picker=True,
    ),
    "photo_pro": ModelSpec(
        id="photo_pro",
        name="Photo Pro (DAT2)",
        category="photo",
        backend="spandrel",
        scale=4,
        arch="DAT2",
        description="High-fidelity Dual Aggregation Transformer trained for natural textures like fur, foliage, and grain.",
        best_for="DSLR photos, landscapes, wildlife, noisy real-world shots",
        license="CC-BY-4.0",
        files=(
            ModelFile(
                filename="4xBHI_dat2_real.safetensors",
                url="https://huggingface.co/Phips/4xBHI_dat2_real/resolve/main/4xBHI_dat2_real.safetensors",
                approx_bytes=140_000_000,
            ),
        ),
        min_vram_gb=4.0,
        tags=("detailed", "transformer"),
    ),
    "photo_fast": ModelSpec(
        id="photo_fast",
        name="Real-ESRGAN x4plus",
        category="photo",
        backend="spandrel",
        scale=4,
        arch="RRDBNet",
        description="Classic photographic RRDBNet upscaler with smooth natural tonal gradients.",
        best_for="General photography, portraits, vintage scans",
        license="BSD-3-Clause (code)",
        files=(
            ModelFile(
                filename="RealESRGAN_x4plus.pth",
                url="https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.0/RealESRGAN_x4plus.pth",
                approx_bytes=67_040_000,
            ),
        ),
        tags=("classic", "smooth"),
    ),
    "photo_ultrasharp": ModelSpec(
        id="photo_ultrasharp",
        name="UltraSharp 4x",
        category="photo",
        backend="spandrel",
        scale=4,
        arch="ESRGAN",
        description="Crisp community favorite tuned for sharp edges and rich micro-contrast without waxy smoothing.",
        best_for="Product photography, architecture, textures, wallpapers",
        license="Open community weights",
        files=(
            ModelFile(
                filename="4x-UltraSharp.pth",
                url="https://huggingface.co/Kim2091/UltraSharp/resolve/main/4x-UltraSharp.pth",
                approx_bytes=67_000_000,
            ),
        ),
        tags=("crisp", "popular"),
    ),
    "web_photo": ModelSpec(
        id="web_photo",
        name="Web Photo (RealPLKSR)",
        category="web",
        backend="spandrel",
        scale=4,
        arch="RealPLKSR",
        description="Modern large-kernel super-resolution tuned to recover downscaled and recompressed web photos.",
        best_for="Social media images, web downloads, messaging JPEGs",
        license="CC-BY-4.0",
        files=(
            ModelFile(
                filename="4xNomosWebPhoto_RealPLKSR.safetensors",
                url="https://huggingface.co/Phips/4xNomosWebPhoto_RealPLKSR/resolve/main/4xNomosWebPhoto_RealPLKSR.safetensors",
                approx_bytes=29_590_440,
                sha256="9be0228f98156a100d6636d99b373ed2785b999723f9adc4cca504329ab157f2",
            ),
        ),
        tags=("recommended", "decompress"),
    ),
    "web_photo_dat2": ModelSpec(
        id="web_photo_dat2",
        name="Web Photo v4 (DAT2)",
        category="web",
        backend="spandrel",
        scale=4,
        arch="DAT2",
        description="Transformer-class web photo restorer for stubbornly degraded and resized internet images.",
        best_for="Heavily compressed web JPEGs, thumbnails, low-res portraits",
        license="CC-BY-4.0",
        files=(
            ModelFile(
                filename="4xRealWebPhoto_v4_dat2.safetensors",
                url="https://huggingface.co/Phips/4xRealWebPhoto_v4_dat2/resolve/main/4xRealWebPhoto_v4_dat2.safetensors",
                approx_bytes=140_000_000,
            ),
        ),
        min_vram_gb=4.0,
        tags=("transformer", "decompress"),
    ),
    "art": ModelSpec(
        id="art",
        name="Art & Anime v3",
        category="art",
        backend="spandrel",
        scale=4,
        arch="Compact (SRVGGNet)",
        description="Ultra-fast line-art and cel-shading upscaler that preserves flat fills and crisp ink outlines.",
        best_for="Anime, manga, cartoons, vector-style illustrations",
        license="BSD-3-Clause (code)",
        files=(
            ModelFile(
                filename="realesr-animevideov3.pth",
                url="https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.5.0/realesr-animevideov3.pth",
                approx_bytes=2_504_012,
                sha256="b8a8376811077954d82ca3fcf476f1ac3da3e8a68a4f4d71363008000a18b75d",
            ),
        ),
        tags=("fast", "lines"),
    ),
    "text": ModelSpec(
        id="text",
        name="Monochrome Document & Text 2x",
        category="text",
        backend="spandrel",
        scale=2,
        arch="RealPLKSR",
        description="Purpose-built 2x upscaler for B&W scanned documents, PDFs, and monochrome book text (for colorful UI screenshots use Optical 1x/2x).",
        best_for="B&W scans, PDFs, monochrome documents",
        license="CC-BY-SA-4.0",
        files=(
            ModelFile(
                filename="2x_Text2HD_v.1-RealPLKSR.pth",
                url="https://github.com/starinspace/StarinspaceUpscale/releases/download/Models/2x_Text2HD_v.1-RealPLKSR.pth",
                approx_bytes=29_580_290,
                sha256="1aeb4f5816fa2fd302a2c8aef49c3252cc14a5e22c4d9359f5c266a823ceb269",
            ),
        ),
        tags=("2x", "crisp-text"),
    ),
    "balanced_2x": ModelSpec(
        id="balanced_2x",
        name="Balanced 2x",
        category="photo",
        backend="spandrel",
        scale=2,
        arch="Compact (SRVGGNet)",
        description="Lightweight multi-JPEG 2x upscaler ideal when 4x would overshoot the target print or display size.",
        best_for="Subtle 2x enlargement, compressed photos, fast video frames",
        license="CC-BY-4.0",
        files=(
            ModelFile(
                filename="2xNomosUni_compact_multijpg.pth",
                url="https://github.com/Phhofm/models/releases/download/2xNomosUni_compact_multijpg/2xNomosUni_compact_multijpg.pth",
                approx_bytes=5_000_000,
            ),
        ),
        tags=("2x", "fast"),
    ),
    "vhs_restore": ModelSpec(
        id="vhs_restore",
        name="VHS & Analog 2x",
        category="restore",
        backend="spandrel",
        scale=2,
        arch="RealPLKSR",
        description="Cleans analog softness, tape ringing, and dot crawl while doubling resolution.",
        best_for="VHS captures, camcorder stills, vintage broadcast frames",
        license="CC-BY-SA-4.0",
        files=(
            ModelFile(
                filename="2xVHS2HD-RealPLKSR.pth",
                url="https://github.com/starinspace/StarinspaceUpscale/releases/download/Models/2xVHS2HD-RealPLKSR.pth",
                approx_bytes=30_000_000,
            ),
        ),
        tags=("2x", "analog"),
    ),
    "dejpeg": ModelSpec(
        id="dejpeg",
        name="De-JPEG (RealPLKSR)",
        category="restore",
        backend="spandrel",
        scale=1,
        arch="RealPLKSR",
        description="Removes 8x8 JPEG macroblocking and ringing before upscaling without changing image dimensions.",
        best_for="Pre-pass for heavily compressed JPEGs",
        license="CC-BY-4.0",
        files=(
            ModelFile(
                filename="1xDeJPG_realplksr_otf.safetensors",
                url="https://github.com/Phhofm/models/releases/download/1xDeJPG_realplksr_otf/1xDeJPG_realplksr_otf.safetensors",
                approx_bytes=29_486_580,
                sha256="bfc0b9a1163bf20eb18479e1f4faa0ece1b4d5ce59759be8b843d6ef32d1890f",
            ),
        ),
        hidden_in_picker=True,
    ),
    "fbcnn": ModelSpec(
        id="fbcnn",
        name="FBCNN JPEG Repair",
        category="restore",
        backend="spandrel",
        scale=1,
        arch="FBCNN",
        description="Flexible blind JPEG artifact remover with controllable quality factor.",
        best_for="Severe JPEG compression with tunable repair strength",
        license="MIT",
        files=(
            ModelFile(
                filename="fbcnn_color.pth",
                url="https://github.com/jiaxi-jiang/FBCNN/releases/download/v1.0/fbcnn_color.pth",
                approx_bytes=288_000_000,
            ),
        ),
        hidden_in_picker=True,
    ),
    "denoise": ModelSpec(
        id="denoise",
        name="SCUNet Denoise",
        category="restore",
        backend="spandrel",
        scale=1,
        arch="SCUNet",
        description="Blind real-world Swin-Conv-UNet denoiser that strips sensor chroma/luma noise while preserving detail.",
        best_for="High-ISO night shots, grainy film scans",
        license="Apache-2.0",
        files=(
            ModelFile(
                filename="scunet_color_real_psnr.pth",
                url="https://github.com/cszn/KAIR/releases/download/v1.0/scunet_color_real_psnr.pth",
                approx_bytes=72_000_000,
            ),
        ),
        hidden_in_picker=True,
    ),
    "face_restore": ModelSpec(
        id="face_restore",
        name="GFPGAN v1.4 + YuNet",
        category="restore",
        backend="gfpgan",
        scale=1,
        arch="GFPGANv1Clean + YuNet",
        description="Detects and aligns faces to canonical 512x512 FFHQ crops, restores crisp facial features, and blends softly back.",
        best_for="Blurry portraits, group photos, vintage family prints",
        license="Apache-2.0 / Non-commercial FFHQ training data notice",
        files=(
            ModelFile(
                filename="GFPGANv1.4.pth",
                url="https://github.com/TencentARC/GFPGAN/releases/download/v1.3.0/GFPGANv1.4.pth",
                approx_bytes=348_632_874,
                sha256="e2cd4703ab14f4d01fd1383a8a8b266f9a5833dacee8e6a79d3bf21a1b6be5ad",
            ),
            ModelFile(
                filename="face_detection_yunet_2023mar.onnx",
                url="https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx",
                approx_bytes=232_589,
                sha256="8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4",
            ),
        ),
        hidden_in_picker=True,
        requires_terms_acceptance=True,
        terms_notice="GFPGAN v1.4 was trained on the FFHQ dataset, which is licensed for non-commercial research/personal use only. By downloading, you acknowledge you will verify licensing for your intended use.",
    ),
    "inpaint_lama": ModelSpec(
        id="inpaint_lama",
        name="LaMa Dust & Scratches",
        category="restore",
        backend="lama",
        scale=1,
        arch="LaMa (FFC TorchScript)",
        description="Resolution-robust Fourier-convolution inpainter that erases film dust, scratches, and painted masks cleanly.",
        best_for="Film scans, creased prints, object/blemish removal",
        license="Apache-2.0",
        files=(
            ModelFile(
                filename="big-lama.pt",
                url="https://github.com/Sanster/models/releases/download/add_big_lama/big-lama.pt",
                approx_bytes=205_669_692,
                sha256="344c77bbcb158f17dd143070d1e789f38a66c04202311ae3a258ef66667a9ea9",
            ),
        ),
        hidden_in_picker=True,
    ),
    "colorize": ModelSpec(
        id="colorize",
        name="SIGGRAPH17 Colorize",
        category="restore",
        backend="colorize",
        scale=1,
        arch="SIGGRAPHGenerator",
        description="Real-time Lab chrominance prediction preserving the exact native luminance and sharpness of black-and-white photos.",
        best_for="Archival monochrome photos and scanned film",
        license="BSD-2-Clause",
        files=(
            ModelFile(
                filename="siggraph17-df00044c.pth",
                url="https://colorizers.s3.us-east-2.amazonaws.com/siggraph17-df00044c.pth",
                approx_bytes=136_787_426,
                sha256="df00044c0a4d7c3edcecf6f75437ce346a66e7a42612d9b968e1a7e17dbc6f66",
            ),
        ),
        hidden_in_picker=True,
    ),
    "fine_detail": ModelSpec(
        id="fine_detail",
        name="Fine Detail (Kandinsky 2.0)",
        category="generative",
        backend="kandinsky",
        scale=4,
        arch="Diffusion Transformer (1-step)",
        description="Optional generative 1-step ImageSR diffusion that synthesizes realistic hair, skin, and micro-texture (requires kandinsky-image-sr package).",
        best_for="Creative texture synthesis on heavily degraded portraits",
        license="MIT (model) / Apache-2.0 (VAE)",
        files=(),
        repo_id="kandinskylab/Kandinsky-ImageSR-2.0",
        min_vram_gb=8.0,
        tags=("generative", "optional"),
    ),
    "nafnet_deblur": ModelSpec(
        id="nafnet_deblur",
        name="NAFNet Blind Deblur",
        category="restore",
        backend="spandrel",
        scale=1,
        arch="NAFNet (GoPro w32)",
        description="Neural blind deblurring network trained on real motion blur and camera shake (1x native resolution).",
        best_for="Hand-shake blur, missed focus, fast-moving subjects",
        license="MIT",
        files=(
            ModelFile(
                filename="NAFNet-GoPro-width32.pth",
                url="https://huggingface.co/nyanko7/nafnet-models/resolve/main/NAFNet-GoPro-width32.pth",
                approx_bytes=68_671_121,
                sha256="19394e6155d12ef6371d1d57496f87f0ec88f92bdffa27c0792690722d5d1a5c",
            ),
        ),
        min_vram_gb=2.0,
        tags=("deblur", "neural", "mit"),
    ),
    "subject_mask": ModelSpec(
        id="subject_mask",
        name="Subject Mask (U2-Netp)",
        category="restore",
        backend="onnx",
        scale=1,
        arch="U2NetP (ONNX)",
        description="Lightweight salient-subject detector that isolates portraits and foreground objects to protect bokeh.",
        best_for="Portrait subject sharpening without sharpening blurred backgrounds",
        license="Apache-2.0",
        files=(
            ModelFile(
                filename="u2netp.onnx",
                url="https://github.com/danielgatis/rembg/releases/download/v0.0.0/u2netp.onnx",
                approx_bytes=4_574_861,
                sha256="309c8469258dda742793dce0ebea8e6dd393174f89934733ecc8b14c76f4ddd8",
            ),
        ),
        hidden_in_picker=True,
        min_vram_gb=1.0,
        tags=("mask", "bokeh-safe", "apache-2.0"),
    ),
    "depth_anything": ModelSpec(
        id="depth_anything",
        name="Depth Anything V2 Small",
        category="restore",
        backend="onnx",
        scale=1,
        arch="ViT-S (INT8 ONNX)",
        description="Monocular depth estimator powering optical Depth Bokeh, click-to-refocus, and 3D depth-normal relighting.",
        best_for="Depth-aware circular bokeh and directional studio relighting",
        license="Apache-2.0",
        files=(
            ModelFile(
                filename="depth_anything_v2_small_q8.onnx",
                url="https://huggingface.co/onnx-community/depth-anything-v2-small/resolve/main/onnx/model_quantized.onnx",
                approx_bytes=27_258_801,
            ),
        ),
        hidden_in_picker=True,
        min_vram_gb=1.0,
        tags=("depth", "bokeh", "relight", "apache-2.0"),
    ),
    "birefnet": ModelSpec(
        id="birefnet",
        name="BiRefNet Lite (Hair-Level Cutout)",
        category="restore",
        backend="onnx",
        scale=1,
        arch="BiRefNet Lite (FP16 ONNX)",
        description="Commercial-grade high-resolution matting model for hair strands, fine fur, and semi-transparent edges.",
        best_for="Pro cutouts, portrait bokeh, and product isolation",
        license="MIT",
        files=(
            ModelFile(
                filename="birefnet_lite_fp16.onnx",
                url="https://huggingface.co/onnx-community/BiRefNet_lite/resolve/main/onnx/model_fp16.onnx",
                approx_bytes=114_538_000,
            ),
        ),
        hidden_in_picker=True,
        min_vram_gb=2.0,
        tags=("mask", "cutout", "pro", "mit"),
    ),
    "sam_slimsam": ModelSpec(
        id="sam_slimsam",
        name="SlimSAM (1-Click AI Select)",
        category="restore",
        backend="onnx",
        scale=1,
        arch="SlimSAM-77 (INT8 ONNX)",
        description="Fast semantic click-to-select segmentation encoder and decoder for 1-click object erase or protect masking.",
        best_for="Snapping crisp masks around people, cars, logos, or signs",
        license="Apache-2.0",
        files=(
            ModelFile(
                filename="slimsam_77_encoder_q8.onnx",
                url="https://huggingface.co/Xenova/slimsam-77-uniform/resolve/main/onnx/vision_encoder_quantized.onnx",
                approx_bytes=8_882_000,
            ),
            ModelFile(
                filename="slimsam_77_decoder_q8.onnx",
                url="https://huggingface.co/Xenova/slimsam-77-uniform/resolve/main/onnx/prompt_encoder_mask_decoder_quantized.onnx",
                approx_bytes=4_908_000,
            ),
        ),
        hidden_in_picker=True,
        min_vram_gb=1.0,
        tags=("sam", "select", "mask", "apache-2.0"),
    ),
    "iclight_fc": ModelSpec(
        id="iclight_fc",
        name="IC-Light FC (Neural Relight)",
        category="restore",
        backend="iclight",
        scale=1,
        arch="SD1.5 UNet Delta (IC-Light)",
        description="Optional neural foreground relighting model guided by the 2D studio light orb with frequency-preserved texture.",
        best_for="Photorealistic studio relighting on portraits and products (Local GPU)",
        license="Apache-2.0",
        files=(
            ModelFile(
                filename="iclight_sd15_fc.safetensors",
                url="https://huggingface.co/lllyasviel/ic-light/resolve/main/iclight_sd15_fc.safetensors",
                approx_bytes=1_719_150_000,
            ),
        ),
        hidden_in_picker=True,
        min_vram_gb=6.0,
        tags=("relight", "neural", "local-gpu", "apache-2.0"),
    ),
    "seedvr2_3b": ModelSpec(
        id="seedvr2_3b",
        name="SeedVR2 3B (Diffusion SR)",
        category="generative",
        backend="seedvr2",
        scale=4,
        arch="SeedVR2 DiT 3B (FP8)",
        description="Diffusion micro-detail restoration model with Realism vs Fidelity blending and per-pixel Lab color lock (Local GPU).",
        best_for="Severely degraded photos needing natural fabric, hair, and foliage reconstruction",
        license="Apache-2.0",
        files=(
            ModelFile(
                filename="seedvr2_ema_3b_fp8_e4m3fn.safetensors",
                url="https://huggingface.co/numz/SeedVR2_comfyUI/resolve/main/seedvr2_ema_3b_fp8_e4m3fn.safetensors",
                approx_bytes=3_472_940_000,
            ),
        ),
        min_vram_gb=12.0,
        tags=("generative", "diffusion", "seedvr2", "local-gpu"),
    ),
    "fine_detail_flash": ModelSpec(
        id="fine_detail_flash",
        name="Fine Detail Flash",
        category="generative",
        backend="kandinsky",
        scale=4,
        arch="Diffusion Transformer (Light)",
        description="Lighter 1-step generative super-resolution checkpoint for faster synthesis.",
        best_for="Faster generative texture reconstruction",
        license="MIT (model) / Apache-2.0 (VAE)",
        files=(),
        repo_id="kandinskylab/Kandinsky-ImageSR-2.0-Flash",
        min_vram_gb=6.0,
        tags=("generative", "optional"),
    ),
}

# Cache inspected custom model metadata keyed by (path, mtime_ns, size)
_CUSTOM_META_CACHE: dict[tuple[str, int, int], dict[str, Any]] = {}


def get_model_file_paths(model_id: str) -> list[Path]:
    if model_id in MODEL_SPECS:
        base = get_models_dir()
        return [base / f.filename for f in MODEL_SPECS[model_id].files]
    if model_id.startswith("custom:"):
        fname = model_id.split("custom:", 1)[1]
        p = get_custom_models_dir() / fname
        return [p]
    return []


def _check_hf_repo_non_zero(repo_id: str) -> tuple[bool, int]:
    """Ensure cached HuggingFace snapshot has real non-zero weight files."""
    cache_home = Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface")) / "hub"
    slug = "models--" + repo_id.replace("/", "--")
    repo_dir = cache_home / slug
    snaps_dir = repo_dir / "snapshots"
    if not snaps_dir.exists():
        return False, 0
    weight_files = [
        p for p in snaps_dir.rglob("*")
        if (p.is_file() or p.is_symlink()) and p.suffix in {".safetensors", ".bin", ".pt", ".pth"}
    ]
    if not weight_files:
        return False, 0
    total = 0
    for wf in weight_files:
        try:
            real = wf.resolve()
            sz = real.stat().st_size
        except OSError:
            return False, 0
        if sz == 0:
            return False, 0
        total += sz
    return True, total


def is_model_installed(model_id: str) -> bool:
    if model_id.startswith("custom:"):
        paths = get_model_file_paths(model_id)
        return bool(paths) and paths[0].is_file() and paths[0].stat().st_size > 1024
    spec = MODEL_SPECS.get(model_id)
    if spec is None:
        return False
    if spec.backend == "kandinsky":
        try:
            import kandinsky_image_sr  # noqa: F401
        except Exception:
            return False
        if not spec.repo_id:
            return False
        ok, _ = _check_hf_repo_non_zero(spec.repo_id)
        return ok
    paths = get_model_file_paths(model_id)
    return bool(paths) and all(p.is_file() and p.stat().st_size > 1024 for p in paths)


def _installed_bytes(model_id: str) -> int:
    spec = MODEL_SPECS.get(model_id)
    if spec and spec.backend == "kandinsky" and spec.repo_id:
        _, total = _check_hf_repo_non_zero(spec.repo_id)
        return total
    total = 0
    for p in get_model_file_paths(model_id):
        if p.is_file():
            total += p.stat().st_size
    return total


def inspect_custom_model_file(path: Path) -> dict[str, Any]:
    stat = path.stat()
    key = (str(path), stat.st_mtime_ns, stat.st_size)
    if key in _CUSTOM_META_CACHE:
        return _CUSTOM_META_CACHE[key]
    meta: dict[str, Any] = {
        "valid": False,
        "arch": "Unknown",
        "scale": 4,
        "input_channels": 3,
        "output_channels": 3,
        "supports_half": False,
        "supports_bfloat16": False,
        "purpose": "SR",
        "error": None,
    }
    try:
        from spandrel import ImageModelDescriptor, ModelLoader

        desc = ModelLoader().load_from_file(str(path))
        if isinstance(desc, ImageModelDescriptor):
            meta.update(
                {
                    "valid": True,
                    "arch": desc.architecture.name,
                    "scale": int(desc.scale),
                    "input_channels": int(desc.input_channels),
                    "output_channels": int(desc.output_channels),
                    "supports_half": bool(desc.supports_half),
                    "supports_bfloat16": bool(desc.supports_bfloat16),
                    "purpose": str(desc.purpose),
                }
            )
        else:
            meta["error"] = f"Unsupported descriptor type: {type(desc).__name__}"
        del desc
    except Exception as exc:
        meta["error"] = str(exc)
    _CUSTOM_META_CACHE[key] = meta
    return meta


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest().lower()


def verify_model_sha256(model_id: str) -> tuple[bool, list[str]]:
    """Verify pinned SHA-256 digests for all files belonging to a built-in model."""
    spec = MODEL_SPECS.get(model_id)
    if spec is None:
        return False, [f"Unknown model id: {model_id}"]
    base = get_models_dir()
    errors: list[str] = []
    for mf in spec.files:
        p = base / mf.filename
        if not p.is_file():
            errors.append(f"Missing file: {mf.filename}")
            continue
        if mf.sha256:
            actual = _sha256_file(p)
            if actual != mf.sha256.lower():
                errors.append(f"SHA-256 mismatch for {mf.filename}: expected {mf.sha256[:12]}..., got {actual[:12]}...")
    return len(errors) == 0, errors


def list_models(include_hidden: bool = True) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    for spec in MODEL_SPECS.values():
        if not include_hidden and spec.hidden_in_picker:
            continue
        installed = is_model_installed(spec.id)
        size_bytes = _installed_bytes(spec.id) if installed else sum(f.approx_bytes for f in spec.files)
        extra: dict[str, Any] = {}
        if spec.backend == "kandinsky":
            try:
                import kandinsky_image_sr  # noqa: F401
                pkg_ok = True
            except Exception:
                pkg_ok = False
            hf_ok, hf_bytes = _check_hf_repo_non_zero(spec.repo_id or "")
            extra["package_installed"] = pkg_ok
            extra["weights_cached"] = hf_ok
            if hf_bytes:
                size_bytes = hf_bytes
        sha_pinned = bool(spec.files) and all(bool(f.sha256) for f in spec.files)
        row = asdict(spec)
        row.update(
            {
                "installed": installed,
                "size_bytes": size_bytes,
                "size_mb": round(size_bytes / (1024 * 1024), 1),
                "is_custom": False,
                "sha256_pinned": sha_pinned,
                **extra,
            }
        )
        items.append(row)

    # Scan custom drop-in models
    custom_dir = get_custom_models_dir()
    for p in sorted(custom_dir.iterdir()):
        if not p.is_file() or p.suffix.lower() not in CUSTOM_EXTS:
            continue
        stat = p.stat()
        cid = f"custom:{p.name}"
        meta = inspect_custom_model_file(p)
        items.append(
            {
                "id": cid,
                "name": p.stem,
                "category": "custom",
                "backend": "spandrel",
                "scale": meta["scale"],
                "arch": meta["arch"],
                "description": f"Custom drop-in {meta['arch']} model ({p.name})."
                if meta["valid"]
                else f"Invalid custom model: {meta['error']}",
                "best_for": "User-imported Spandrel-compatible weights",
                "license": "User supplied",
                "files": [{"filename": p.name, "url": "", "approx_bytes": stat.st_size}],
                "repo_id": None,
                "supports_denoise_blend": False,
                "companion_id": None,
                "hidden_in_picker": not meta["valid"],
                "min_vram_gb": 2.0,
                "tags": ["custom"],
                "installed": bool(meta["valid"]),
                "size_bytes": stat.st_size,
                "size_mb": round(stat.st_size / (1024 * 1024), 1),
                "is_custom": True,
                "custom_meta": meta,
            }
        )
    return items


def download_model(
    model_id: str,
    progress_cb: Callable[[float, int, int, str], None] | None = None,
    cancel_event: threading.Event | None = None,
) -> list[Path]:
    spec = MODEL_SPECS.get(model_id)
    if spec is None:
        raise ValueError(f"Unknown model id: {model_id}")

    if spec.backend == "kandinsky":
        raise RuntimeError(
            f"{spec.name} requires the optional 'kandinsky-image-sr' package "
            "(pip install git+https://github.com/kandinskylab/kandinsky-image-sr.git) "
            "and a full download of the HuggingFace weights."
        )

    models_dir = get_models_dir()
    total_expected = sum(max(1, f.approx_bytes) for f in spec.files)
    missing_bytes = sum(
        max(1, f.approx_bytes)
        for f in spec.files
        if not ((models_dir / f.filename).is_file() and (models_dir / f.filename).stat().st_size > 1024)
    )
    if missing_bytes > 0:
        free_bytes = shutil.disk_usage(models_dir).free
        required = max(50 * 1024 * 1024, int(missing_bytes * 1.5))
        if free_bytes < required:
            raise RuntimeError(
                f"Insufficient disk space in {models_dir}: need {required / (1024 * 1024):.0f} MB free, "
                f"have {free_bytes / (1024 * 1024):.0f} MB free."
            )
    done_before = 0
    saved: list[Path] = []

    for mf in spec.files:
        dest = models_dir / mf.filename
        if dest.is_file() and dest.stat().st_size > 1024:
            if mf.sha256:
                actual = _sha256_file(dest)
                if actual != mf.sha256.lower():
                    raise RuntimeError(
                        f"Existing file {mf.filename} failed SHA-256 verification "
                        f"(expected {mf.sha256[:12]}..., got {actual[:12]}...)."
                    )
            done_before += dest.stat().st_size
            saved.append(dest)
            if progress_cb:
                progress_cb(min(0.99, done_before / max(total_expected, done_before)), done_before, max(total_expected, done_before), f"Verified {mf.filename}")
            continue

        tmp = dest.with_suffix(dest.suffix + ".part")
        req = urllib.request.Request(
            mf.url,
            headers={"User-Agent": "Fovara/1.0 (+local-desktop)"},
        )
        hasher = hashlib.sha256()
        try:
            with urllib.request.urlopen(req, timeout=60) as resp:
                if resp.status >= 400:
                    raise RuntimeError(f"HTTP {resp.status} downloading {mf.filename}")
                content_len = int(resp.headers.get("Content-Length") or mf.approx_bytes or 0)
                file_done = 0
                file_total = max(content_len, 1)
                with open(tmp, "wb") as out:
                    while True:
                        if cancel_event and cancel_event.is_set():
                            raise InterruptedError("Download cancelled")
                        chunk = resp.read(256 * 1024)
                        if not chunk:
                            break
                        out.write(chunk)
                        hasher.update(chunk)
                        file_done += len(chunk)
                        if progress_cb:
                            est_total = max(total_expected, done_before + file_total)
                            cur = done_before + file_done
                            frac = min(0.99, cur / max(est_total, 1))
                            progress_cb(frac, cur, est_total, f"Downloading {mf.filename}")
            if not tmp.is_file() or tmp.stat().st_size < 1024:
                raise RuntimeError(f"Downloaded file {mf.filename} is empty or truncated")
            if mf.sha256:
                digest = hasher.hexdigest().lower()
                if digest != mf.sha256.lower():
                    raise RuntimeError(
                        f"SHA-256 verification failed for {mf.filename}: "
                        f"expected {mf.sha256[:12]}..., got {digest[:12]}..."
                    )
            os.replace(tmp, dest)
            done_before += dest.stat().st_size
            saved.append(dest)
        except Exception:
            if tmp.exists():
                try:
                    tmp.unlink()
                except OSError:
                    pass
            raise

    if progress_cb:
        progress_cb(1.0, done_before, done_before, f"Installed {spec.name}")
    return saved


def remove_model(model_id: str) -> bool:
    paths = get_model_file_paths(model_id)
    if not paths:
        return False
    removed = False
    for p in paths:
        if p.is_file():
            p.unlink()
            removed = True
    return removed


def import_custom_model(filename: str, source_path: Path) -> dict[str, Any]:
    safe_name = Path(filename).name
    if Path(safe_name).suffix.lower() not in CUSTOM_EXTS:
        raise ValueError(f"Unsupported model extension. Allowed: {', '.join(sorted(CUSTOM_EXTS))}")
    dest = get_custom_models_dir() / safe_name
    tmp = dest.with_suffix(dest.suffix + ".part")
    shutil.copyfile(source_path, tmp)
    meta = inspect_custom_model_file(tmp)
    if not meta["valid"]:
        tmp.unlink(missing_ok=True)
        raise ValueError(f"Spandrel could not validate model weights: {meta['error']}")
    os.replace(tmp, dest)
    # Invalidate cache for old tmp key and warm final key
    inspect_custom_model_file(dest)
    return {
        "id": f"custom:{safe_name}",
        "name": dest.stem,
        "filename": safe_name,
        **meta,
    }

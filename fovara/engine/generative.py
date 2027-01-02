from __future__ import annotations

import threading
from typing import Any

import numpy as np
import torch
from PIL import Image

from ..config import get_device
from ..models_registry import MODEL_SPECS, is_model_installed

_LOCK = threading.Lock()
_PIPE_CACHE: tuple[str, Any] | None = None


def run_generative_imagesr(
    rgb: np.ndarray,
    model_id: str,
    *,
    upscale_factor: int = 4,
    creativity: int = 4,
    device: torch.device | None = None,
) -> np.ndarray:
    """Lazy wrapper for optional Kandinsky ImageSR 2.0 / Flash 1-step diffusion models."""
    global _PIPE_CACHE
    spec = MODEL_SPECS.get(model_id)
    if spec is None or spec.backend != "kandinsky" or not spec.repo_id:
        raise ValueError(f"Unknown generative model: {model_id}")

    try:
        from kandinsky_image_sr import KandinskyImageSRPipeline
    except Exception as exc:
        raise RuntimeError(
            "Generative Fine Detail mode requires 'kandinsky-image-sr'. Install with: "
            "C:\\Python313\\python.exe -m pip install git+https://github.com/kandinskylab/kandinsky-image-sr.git"
        ) from exc

    if not is_model_installed(model_id):
        raise FileNotFoundError(
            f"{spec.name} weights are missing or incomplete in HuggingFace cache ({spec.repo_id})."
        )

    dev = device or get_device()
    with _LOCK:
        if _PIPE_CACHE is None or _PIPE_CACHE[0] != spec.repo_id:
            dtype = torch.bfloat16 if (dev.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float32
            pipe = KandinskyImageSRPipeline.from_pretrained(spec.repo_id, dtype=dtype).to(str(dev))
            _PIPE_CACHE = (spec.repo_id, pipe)
        pipe = _PIPE_CACHE[1]

    pil_in = Image.fromarray(np.clip(np.rint(rgb * 255.0), 0, 255).astype(np.uint8), mode="RGB")
    factor = int(upscale_factor) if int(upscale_factor) in (1, 2, 4) else 4
    creat = int(max(0, min(8, creativity)))
    out_pil = pipe(pil_in, upscale_factor=factor, creativity=creat).images[0]
    arr = np.array(out_pil.convert("RGB"), dtype=np.float32) / 255.0
    return np.ascontiguousarray(np.clip(arr, 0.0, 1.0), dtype=np.float32)


def run_seedvr2_upscale(
    rgb: np.ndarray,
    *,
    upscale_factor: int = 4,
    creativity: int = 4,
    device: torch.device | None = None,
) -> np.ndarray:
    """Lazy wrapper for SeedVR2 3B FP8 diffusion micro-detail super-resolution with Lab color lock."""
    from ..models_registry import get_model_file_paths
    from .postprocess import apply_color_lock

    if not is_model_installed("seedvr2_3b"):
        raise FileNotFoundError(
            "SeedVR2 3B weights are not downloaded yet. Open Model Manager to download 'seedvr2_ema_3b_fp8_e4m3fn.safetensors'."
        )

    try:
        import seedvr2  # type: ignore[import-not-found]
    except Exception as exc:
        raise RuntimeError(
            "SeedVR2 3B diffusion upscaling requires the optional 'seedvr2' DiT runner package. "
            "Install it in your local CUDA environment or choose a Spandrel model (e.g. Photo Pro DAT2)."
        ) from exc

    paths = get_model_file_paths("seedvr2_3b")
    ckpt_path = next((p for p in paths if p.suffix == ".safetensors" and p.is_file()), None)
    if ckpt_path is None:
        raise FileNotFoundError("SeedVR2 3B checkpoint file is missing on disk.")

    dev = device or get_device()
    pil_in = Image.fromarray(np.clip(np.rint(rgb * 255.0), 0, 255).astype(np.uint8), mode="RGB")
    factor = int(upscale_factor) if int(upscale_factor) in (1, 2, 4) else 4
    creat = int(max(0, min(8, creativity)))
    out_pil = seedvr2.upscale(
        pil_in,
        checkpoint_path=str(ckpt_path),
        scale=factor,
        creativity=creat,
        device=str(dev),
    )
    arr = np.array(out_pil.convert("RGB"), dtype=np.float32) / 255.0
    # Bake in per-pixel Lab color lock proportional to Fidelity <-> Realism slider
    lock_strength = float(np.clip(1.0 - (creat / 12.0), 0.3, 1.0))
    arr = apply_color_lock(np.clip(arr, 0.0, 1.0), rgb, strength=lock_strength)
    return np.ascontiguousarray(np.clip(arr, 0.0, 1.0), dtype=np.float32)

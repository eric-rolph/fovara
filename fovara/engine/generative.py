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

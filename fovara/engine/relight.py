"""Optional neural IC-Light foreground relighting with frequency-preserved texture & depth fallback."""

from __future__ import annotations

import threading
from typing import Any

import cv2
import numpy as np

from ..config import get_device
from ..models_registry import get_model_file_paths, is_model_installed
from .postprocess import apply_frequency_separation, apply_studio_relight

_LOCK = threading.Lock()
_PIPE_CACHE: Any = None


def build_iclight_gradient_map(
    h: int,
    w: int,
    lx: float = 0.45,
    ly: float = -0.45,
    warmth: float = 0.25,
) -> np.ndarray:
    """Build a smooth directional studio illumination map float32 [H, W, 3] in [0, 1]."""
    yy = np.linspace(-1.0, 1.0, h, dtype=np.float32)[:, None]
    xx = np.linspace(-1.0, 1.0, w, dtype=np.float32)[None, :]
    d2 = (xx - float(lx)) ** 2 + (yy - float(ly)) ** 2
    falloff = np.exp(-d2 * 0.85)
    # Soft key side boost across the light direction axis
    proj = np.clip(0.5 + 0.5 * (xx * float(lx) + yy * float(ly)), 0.0, 1.0)
    lum = np.clip(0.18 + 0.82 * (0.65 * falloff + 0.35 * proj), 0.0, 1.0)[:, :, None]

    wm = float(np.clip(warmth, -1.0, 1.0))
    t_warm = np.array([1.0, 0.88, 0.72], dtype=np.float32)
    t_cool = np.array([0.72, 0.86, 1.0], dtype=np.float32)
    alpha = 0.5 * (wm + 1.0)
    tint = (t_cool * (1.0 - alpha) + t_warm * alpha).reshape(1, 1, 3)
    return np.ascontiguousarray(np.clip(lum * tint, 0.0, 1.0), dtype=np.float32)


def run_iclight_relight(
    rgb: np.ndarray,
    *,
    lx: float = 0.45,
    ly: float = -0.45,
    warmth: float = 0.25,
    strength: float = 0.5,
    mask: np.ndarray | None = None,
    depth_map: np.ndarray | None = None,
) -> tuple[np.ndarray, bool]:
    """Run neural IC-Light FC relighting when weights + SD1.5 base pipeline are installed locally.

    Falls back cleanly to 3D Depth-Normal Studio Relight if optional weights/diffusers aren't ready.
    Returns `(relit_rgb, used_neural_iclight)`.
    """
    global _PIPE_CACHE
    s = float(np.clip(strength, 0.0, 1.0))
    if s <= 0.005:
        return rgb, False

    if not is_model_installed("iclight_fc"):
        out = apply_studio_relight(rgb, depth_map=depth_map, strength=s, lx=lx, ly=ly, warmth=warmth)
        return out, False

    try:
        import torch
        from diffusers import AutoencoderKL, DDIMScheduler, StableDiffusionImg2ImgPipeline, UNet2DConditionModel
        from PIL import Image
        from safetensors.torch import load_file
    except Exception:
        out = apply_studio_relight(rgb, depth_map=depth_map, strength=s, lx=lx, ly=ly, warmth=warmth)
        return out, False

    paths = get_model_file_paths("iclight_fc")
    delta_path = next((p for p in paths if p.suffix == ".safetensors" and p.is_file()), None)
    if delta_path is None:
        out = apply_studio_relight(rgb, depth_map=depth_map, strength=s, lx=lx, ly=ly, warmth=warmth)
        return out, False

    dev = get_device()
    try:
        with _LOCK:
            if _PIPE_CACHE is None:
                base_id = "runwayml/stable-diffusion-v1-5"
                dtype = torch.float16 if dev.type == "cuda" else torch.float32
                unet = UNet2DConditionModel.from_pretrained(base_id, subfolder="unet", local_files_only=True, torch_dtype=dtype)
                # Expand conv_in from 4 to 8 channels (latents + foreground latent) per IC-Light spec
                with torch.no_grad():
                    new_conv = torch.nn.Conv2d(8, unet.conv_in.out_channels, kernel_size=3, padding=1)
                    new_conv.weight.zero_()
                    new_conv.weight[:, :4, :, :].copy_(unet.conv_in.weight)
                    new_conv.bias.copy_(unet.conv_in.bias)
                    unet.conv_in = new_conv
                delta = load_file(str(delta_path))
                unet_sd = unet.state_dict()
                for k, v in delta.items():
                    if k in unet_sd and unet_sd[k].shape == v.shape:
                        unet_sd[k] = (unet_sd[k].float() + v.float()).to(dtype=dtype)
                unet.load_state_dict(unet_sd, strict=False)
                vae = AutoencoderKL.from_pretrained(base_id, subfolder="vae", local_files_only=True, torch_dtype=dtype)
                scheduler = DDIMScheduler.from_pretrained(base_id, subfolder="scheduler", local_files_only=True)
                pipe = StableDiffusionImg2ImgPipeline.from_pretrained(
                    base_id, unet=unet, vae=vae, scheduler=scheduler, safety_checker=None, local_files_only=True, torch_dtype=dtype
                ).to(str(dev))
                _PIPE_CACHE = pipe
            pipe = _PIPE_CACHE

        h, w = rgb.shape[:2]
        grad_map = build_iclight_gradient_map(h, w, lx=lx, ly=ly, warmth=warmth)
        init_arr = np.clip(grad_map * 0.55 + rgb * 0.45, 0.0, 1.0)
        init_pil = Image.fromarray(np.rint(init_arr * 255.0).astype(np.uint8), mode="RGB")
        warm_prompt = "warm golden studio key light, soft shadows, photorealistic" if warmth > 0.15 else (
            "cool crisp daylight studio rim light, photorealistic" if warmth < -0.15 else "balanced softbox studio lighting, photorealistic"
        )
        out_pil = pipe(
            prompt=warm_prompt,
            image=init_pil,
            strength=float(np.clip(0.35 + s * 0.45, 0.25, 0.85)),
            num_inference_steps=16,
            guidance_scale=2.0,
        ).images[0]
        relit = np.array(out_pil.convert("RGB").resize((w, h), Image.Resampling.LANCZOS), dtype=np.float32) / 255.0
        # Re-inject original high-frequency texture via Frequency Separation so pores/text never turn waxy
        relit = apply_frequency_separation(relit, reference=rgb, skin_smooth=0.0, texture_guard=0.85)
        if mask is not None and mask.shape[:2] == (h, w):
            m3 = np.clip(mask.astype(np.float32), 0.0, 1.0)[:, :, None]
            relit = rgb * (1.0 - m3 * s) + relit * (m3 * s)
        else:
            relit = rgb * (1.0 - s) + relit * s
        return np.ascontiguousarray(np.clip(relit, 0.0, 1.0), dtype=np.float32), True
    except Exception:
        out = apply_studio_relight(rgb, depth_map=depth_map, strength=s, lx=lx, ly=ly, warmth=warmth)
        return out, False

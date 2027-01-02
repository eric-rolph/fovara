from __future__ import annotations

import math
from typing import Any

import cv2
import numpy as np

from .sharpen import SharpenOptions, apply_optical_sharpen


def apply_pre_edits(
    rgb: np.ndarray,
    alpha: np.ndarray | None,
    *,
    crop: dict[str, float] | None = None,
    rotate_deg: int = 0,
    straighten_deg: float = 0.0,
    flip_h: bool = False,
    flip_v: bool = False,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Apply normalized crop, 90-deg rotation, straighten angle, and flips."""
    out = rgb
    a = alpha

    if crop:
        h, w = out.shape[:2]
        x0 = int(round(max(0.0, min(0.99, float(crop.get("x", 0.0)))) * w))
        y0 = int(round(max(0.0, min(0.99, float(crop.get("y", 0.0)))) * h))
        cw = int(round(max(0.01, min(1.0, float(crop.get("w", 1.0)))) * w))
        ch = int(round(max(0.01, min(1.0, float(crop.get("h", 1.0)))) * h))
        x1 = max(x0 + 1, min(w, x0 + cw))
        y1 = max(y0 + 1, min(h, y0 + ch))
        out = np.ascontiguousarray(out[y0:y1, x0:x1, :])
        if a is not None:
            a = np.ascontiguousarray(a[y0:y1, x0:x1])

    rot = int(rotate_deg) % 360
    if rot == 90:
        out = np.ascontiguousarray(np.rot90(out, k=3))
        if a is not None:
            a = np.ascontiguousarray(np.rot90(a, k=3))
    elif rot == 180:
        out = np.ascontiguousarray(np.rot90(out, k=2))
        if a is not None:
            a = np.ascontiguousarray(np.rot90(a, k=2))
    elif rot == 270:
        out = np.ascontiguousarray(np.rot90(out, k=1))
        if a is not None:
            a = np.ascontiguousarray(np.rot90(a, k=1))

    if abs(straighten_deg) > 0.05:
        angle = max(-45.0, min(45.0, float(straighten_deg)))
        h, w = out.shape[:2]
        center = (w * 0.5, h * 0.5)
        mat = cv2.getRotationMatrix2D(center, angle, 1.0)
        out = cv2.warpAffine(out, mat, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT_101)
        if a is not None:
            a = cv2.warpAffine(a, mat, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0.0)
        # Auto-inscribed crop to remove rotated corners cleanly
        rad = math.radians(abs(angle))
        sin_a, cos_a = math.sin(rad), math.cos(rad)
        if w > h:
            w_new = int(w * cos_a - h * sin_a)
            h_new = int(h * cos_a - w * sin_a)
        else:
            w_new = int(w * cos_a - h * sin_a)
            h_new = int(h * cos_a - w * sin_a)
        if w_new > w * 0.4 and h_new > h * 0.4:
            cx, cy = w // 2, h // 2
            x0, x1 = max(0, cx - w_new // 2), min(w, cx + w_new // 2)
            y0, y1 = max(0, cy - h_new // 2), min(h, cy + h_new // 2)
            out = np.ascontiguousarray(out[y0:y1, x0:x1, :])
            if a is not None:
                a = np.ascontiguousarray(a[y0:y1, x0:x1])

    if flip_h:
        out = np.ascontiguousarray(out[:, ::-1, :])
        if a is not None:
            a = np.ascontiguousarray(a[:, ::-1])
    if flip_v:
        out = np.ascontiguousarray(out[::-1, :, :])
        if a is not None:
            a = np.ascontiguousarray(a[::-1, :])

    return out, a


def resize_to_target(
    rgb: np.ndarray,
    alpha: np.ndarray | None,
    *,
    target_w: int,
    target_h: int,
) -> tuple[np.ndarray, np.ndarray | None]:
    h, w = rgb.shape[:2]
    tw = max(1, int(target_w))
    th = max(1, int(target_h))
    if tw == w and th == h:
        return rgb, alpha
    interp = cv2.INTER_AREA if (tw < w or th < h) else cv2.INTER_LANCZOS4
    out = cv2.resize(rgb, (tw, th), interpolation=interp)
    out = np.ascontiguousarray(np.clip(out, 0.0, 1.0), dtype=np.float32)
    a_out = None
    if alpha is not None:
        a_out = cv2.resize(alpha, (tw, th), interpolation=interp)
        a_out = np.ascontiguousarray(np.clip(a_out, 0.0, 1.0), dtype=np.float32)
    return out, a_out


def apply_color_lock(enhanced: np.ndarray, reference: np.ndarray, strength: float = 0.0) -> np.ndarray:
    """Match mean/std of CIE Lab color channels to the upscaled original to prevent hue/skin drift."""
    s = float(np.clip(strength, 0.0, 1.0))
    if s <= 0.01:
        return enhanced
    if reference.shape[:2] != enhanced.shape[:2]:
        ref = cv2.resize(reference, (enhanced.shape[1], enhanced.shape[0]), interpolation=cv2.INTER_CUBIC)
    else:
        ref = reference

    lab_e = cv2.cvtColor(enhanced.astype(np.float32), cv2.COLOR_RGB2Lab)
    lab_r = cv2.cvtColor(ref.astype(np.float32), cv2.COLOR_RGB2Lab)

    lab_m = lab_e.copy()
    for ch in (1, 2):  # Match a/b chroma strongly, keep AI crispness on L
        mu_e, sd_e = float(lab_e[:, :, ch].mean()), float(lab_e[:, :, ch].std()) + 1e-4
        mu_r, sd_r = float(lab_r[:, :, ch].mean()), float(lab_r[:, :, ch].std()) + 1e-4
        matched = (lab_e[:, :, ch] - mu_e) * np.clip(sd_r / sd_e, 0.65, 1.45) + mu_r
        lab_m[:, :, ch] = lab_e[:, :, ch] * (1.0 - s) + matched * s

    # Subtle L mean match only (no variance crushing)
    l_shift = float(lab_r[:, :, 0].mean() - lab_e[:, :, 0].mean())
    lab_m[:, :, 0] = np.clip(lab_e[:, :, 0] + l_shift * s * 0.5, 0.0, 100.0)

    rgb_out = cv2.cvtColor(lab_m, cv2.COLOR_Lab2RGB)
    return np.ascontiguousarray(np.clip(rgb_out, 0.0, 1.0), dtype=np.float32)


def apply_detail_protect_mask(
    enhanced: np.ndarray,
    reference: np.ndarray,
    protect_mask_u8: np.ndarray,
) -> np.ndarray:
    """Blend crisp Lanczos reference back inside user-painted protected regions (text/logos)."""
    h, w = enhanced.shape[:2]
    m = cv2.resize(protect_mask_u8, (w, h), interpolation=cv2.INTER_LINEAR).astype(np.float32) / 255.0
    m = cv2.GaussianBlur(m, (0, 0), sigmaX=1.5)
    m = np.clip(m, 0.0, 1.0)
    if float(m.max()) <= 0.01:
        return enhanced
    ref = cv2.resize(reference, (w, h), interpolation=cv2.INTER_LANCZOS4) if reference.shape[:2] != (h, w) else reference
    a3 = m[:, :, None]
    return np.ascontiguousarray(np.clip(enhanced * (1.0 - a3) + ref * a3, 0.0, 1.0), dtype=np.float32)


def apply_polish(
    rgb: np.ndarray,
    *,
    sharpen_amount: float = 0.0,
    sharpen_radius: float = 1.1,
    deblur_mode: str = "off",
    deblur_radius: float = 1.4,
    deblur_angle: float = 0.0,
    deblur_iterations: int = 8,
    micro_detail: float = 0.0,
    clarity: float = 0.0,
    edge_masking: float = 0.0,
    halo_guard: float = 0.0,
    luminance_only: bool = True,
    film_grain: float = 0.0,
    exposure: float = 0.0,  # -1..1 stops
    contrast: float = 0.0,  # -1..1
    shadows: float = 0.0,  # -1..1 smooth shadow recovery
    highlights: float = 0.0,  # -1..1 smooth highlight recovery
    vibrance: float = 0.0,  # -1..1
    seed: int = 42,
) -> np.ndarray:
    out = rgb.astype(np.float32)

    # Exposure
    if abs(exposure) > 0.005:
        gain = float(2.0 ** np.clip(exposure, -2.0, 2.0))
        out = out * gain

    # Smooth luminance-weighted Shadows & Highlights recovery (zero midtone crush)
    if abs(shadows) > 0.005 or abs(highlights) > 0.005:
        out = np.clip(out, 0.0, 1.0)
        lum = 0.2126 * out[..., 0:1] + 0.7152 * out[..., 1:2] + 0.0722 * out[..., 2:3]
        delta_t = np.zeros_like(lum)
        if abs(shadows) > 0.005:
            sh = float(np.clip(shadows, -1.0, 1.0))
            w_sh = np.power(np.clip(1.0 - lum, 0.0, 1.0), 2.2)
            delta_t += sh * 0.28 * w_sh
        if abs(highlights) > 0.005:
            hi = float(np.clip(highlights, -1.0, 1.0))
            w_hi = np.power(np.clip(lum, 0.0, 1.0), 2.2)
            delta_t += hi * 0.28 * w_hi
        out = out + delta_t

    # Contrast around mid-grey
    if abs(contrast) > 0.005:
        factor = 1.0 + float(np.clip(contrast, -0.8, 0.8)) * 0.75
        out = (out - 0.5) * factor + 0.5

    # Optical Sharpen & Deconvolution
    if (
        sharpen_amount > 0.005
        or micro_detail > 0.005
        or clarity > 0.005
        or deblur_mode != "off"
    ):
        s_opts = SharpenOptions(
            deblur_mode=deblur_mode,
            deblur_radius=deblur_radius,
            deblur_angle=deblur_angle,
            deblur_iterations=deblur_iterations,
            sharpen_amount=sharpen_amount,
            sharpen_radius=sharpen_radius,
            micro_detail=micro_detail,
            clarity=clarity,
            edge_masking=edge_masking,
            halo_guard=halo_guard,
            luminance_only=luminance_only,
        )
        out, _ = apply_optical_sharpen(np.clip(out, 0.0, 1.0), s_opts)

    # Vibrance (boosts less-saturated colors more gently than saturation)
    if abs(vibrance) > 0.005:
        v = float(np.clip(vibrance, -1.0, 1.0))
        mx = out.max(axis=2, keepdims=True)
        mn = out.min(axis=2, keepdims=True)
        sat = mx - mn
        lum = (0.299 * out[..., 0:1] + 0.587 * out[..., 1:2] + 0.114 * out[..., 2:3])
        boost = 1.0 + v * (1.0 - sat) * 0.8
        out = lum + (out - lum) * boost

    # Subtle organic luminance film grain
    if film_grain > 0.005:
        rng = np.random.default_rng(seed)
        g_amp = float(np.clip(film_grain, 0.0, 1.0)) * 0.035
        noise = rng.normal(0.0, g_amp, size=(out.shape[0], out.shape[1], 1)).astype(np.float32)
        # Stronger in midtones than pure black/white
        lum = 0.299 * out[..., 0:1] + 0.587 * out[..., 1:2] + 0.114 * out[..., 2:3]
        weight = 1.0 - np.abs(lum - 0.5) * 1.4
        out = out + noise * np.clip(weight, 0.25, 1.0)

    return np.ascontiguousarray(np.clip(out, 0.0, 1.0), dtype=np.float32)


def compute_sharpness(rgb: np.ndarray) -> float:
    gray = cv2.cvtColor(np.clip(rgb * 255.0, 0, 255).astype(np.uint8), cv2.COLOR_RGB2GRAY)
    lap = cv2.Laplacian(gray, cv2.CV_32F)
    return float(np.var(lap))


def make_difference_heatmap(enhanced: np.ndarray, baseline: np.ndarray) -> np.ndarray:
    """Compute color-mapped absolute difference |enhanced - bicubic_baseline| (inferno colormap, RGB float32)."""
    h, w = enhanced.shape[:2]
    if baseline.shape[:2] != (h, w):
        base = cv2.resize(baseline, (w, h), interpolation=cv2.INTER_CUBIC)
    else:
        base = baseline
    diff = np.mean(np.abs(enhanced - base), axis=2)
    # Amplify modestly so micro-detail gains pop clearly in darkroom view
    norm = np.clip(diff * 5.5, 0.0, 1.0)
    u8 = (norm * 255.0).astype(np.uint8)
    bgr = cv2.applyColorMap(u8, cv2.COLORMAP_INFERNO)
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    return np.ascontiguousarray(rgb, dtype=np.float32)


def compute_target_dimensions(
    src_w: int,
    src_h: int,
    *,
    scale_factor: float | None = 4.0,
    target_width: int | None = None,
    target_height: int | None = None,
) -> tuple[int, int]:
    if target_width and target_height:
        return max(1, int(target_width)), max(1, int(target_height))
    if target_width:
        ratio = float(target_width) / max(1, src_w)
        return max(1, int(target_width)), max(1, int(round(src_h * ratio)))
    if target_height:
        ratio = float(target_height) / max(1, src_h)
        return max(1, int(round(src_w * ratio))), max(1, int(target_height))
    sf = float(scale_factor) if scale_factor is not None else 4.0
    sf = max(0.25, min(8.0, sf))
    return max(1, int(round(src_w * sf))), max(1, int(round(src_h * sf)))

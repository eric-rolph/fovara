from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import cv2
import numpy as np

from ..models_registry import is_model_installed
from .blind_deblur import estimate_blur_profile
from .face_restore import detect_faces
from .postprocess import estimate_auto_tone


@dataclass
class ImageDiagnostics:
    width: int
    height: int
    megapixels: float
    jpeg_blockiness: float  # 0..100
    noise_sigma: float  # 0..50
    sharpness_score: float  # 0..100
    is_grayscale: bool
    has_alpha: bool
    content_type: str  # "photo" | "web_photo" | "art_anime" | "text_ui" | "scanned_vintage"
    faces: list[dict[str, Any]]
    scratch_score: float  # 0..100
    blur_profile: dict[str, Any]
    recommended_pipeline: dict[str, Any]
    reasons: list[str]
    color_cast: str = "neutral"  # "neutral" | "warm" | "cool" | "magenta" | "green"
    haze_score: float = 0.0  # 0..100
    dynamic_range: float = 100.0  # 0..100
    auto_tone_recipe: dict[str, float] | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _estimate_jpeg_blockiness(gray: np.ndarray) -> float:
    h, w = gray.shape
    if h < 32 or w < 32:
        return 0.0
    dx = np.abs(np.diff(gray, axis=1))
    dy = np.abs(np.diff(gray, axis=0))

    # 8x8 block boundaries are indices 7, 15, 23...
    bx_mask = np.zeros(dx.shape[1], dtype=bool)
    bx_mask[7::8] = True
    by_mask = np.zeros(dy.shape[0], dtype=bool)
    by_mask[7::8] = True

    if not bx_mask.any() or not by_mask.any():
        return 0.0

    b_mean = 0.5 * (float(dx[:, bx_mask].mean()) + float(dy[by_mask, :].mean()))
    i_mean = 0.5 * (float(dx[:, ~bx_mask].mean()) + float(dy[~by_mask, :].mean()))
    ratio = b_mean / max(i_mean, 1e-5)
    # ratio ~1.0 means no blocking; 1.25+ is noticeable JPEG blocking
    score = (ratio - 1.0) * 180.0
    return float(np.clip(score, 0.0, 100.0))


def _estimate_noise_sigma(gray: np.ndarray) -> float:
    # Immerkaer fast noise variance estimation kernel
    kernel = np.array(
        [[1, -2, 1], [-2, 4, -2], [1, -2, 1]],
        dtype=np.float32,
    )
    h, w = gray.shape
    if h < 16 or w < 16:
        return 0.0
    conv = cv2.filter2D(gray * 255.0, cv2.CV_32F, kernel)
    sigma = float(np.median(np.abs(conv)) * 1.4826 / 6.0)
    return float(np.clip(sigma, 0.0, 50.0))


def _estimate_sharpness(gray: np.ndarray) -> float:
    lap = cv2.Laplacian(gray * 255.0, cv2.CV_32F)
    var = float(np.var(lap))
    # Log-mapped to a friendly 0..100 scale
    score = (np.log1p(var) / np.log1p(2500.0)) * 100.0
    return float(np.clip(score, 0.0, 100.0))


def _estimate_scratch_score(gray: np.ndarray) -> float:
    u8 = np.clip(gray * 255.0, 0, 255).astype(np.uint8)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    wth = cv2.morphologyEx(u8, cv2.MORPH_TOPHAT, kernel)
    bth = cv2.morphologyEx(u8, cv2.MORPH_BLACKHAT, kernel)
    combined = np.maximum(wth, bth)
    extreme = float(np.mean(combined > 48) * 100.0)
    return float(np.clip(extreme * 12.0, 0.0, 100.0))


def _detect_grayscale(rgb: np.ndarray) -> bool:
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    max_chroma = np.maximum(np.maximum(np.abs(r - g), np.abs(g - b)), np.abs(r - b))
    mild_ratio = float(np.mean(max_chroma > 0.04))
    vivid_ratio = float(np.mean(max_chroma > 0.14))
    return bool(mild_ratio < 0.015 and vivid_ratio < 0.0008)


def _classify_content(
    rgb: np.ndarray,
    gray: np.ndarray,
    is_gray: bool,
    blockiness: float,
    sharpness: float,
    scratch_score: float,
) -> tuple[str, list[str]]:
    reasons: list[str] = []
    # Quantize to 6-bit per channel to measure color sparsity
    q = (np.clip(rgb, 0.0, 1.0) * 15.0).astype(np.uint8)
    # Sample up to 65k pixels for speed
    flat_q = q.reshape(-1, 3)
    if flat_q.shape[0] > 65536:
        step = max(1, flat_q.shape[0] // 65536)
        flat_q = flat_q[::step]
    codes = (flat_q[:, 0].astype(np.int32) << 8) | (flat_q[:, 1].astype(np.int32) << 4) | flat_q[:, 2].astype(np.int32)
    unique_ratio = len(np.unique(codes)) / max(1, len(codes))

    # Flat-region ratio (very low local gradient)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    grad = np.hypot(gx, gy)
    flat_ratio = float(np.mean(grad < 0.04))
    hard_edge_ratio = float(np.mean(grad > 0.65))

    # Check if light/dark UI background dominates
    bg_dominant = float(np.mean(gray > 0.90)) > 0.45 or float(np.mean(gray < 0.12)) > 0.45

    if is_gray and bg_dominant and flat_ratio > 0.65 and hard_edge_ratio > 0.015:
        reasons.append("High-contrast monochrome document or text scan detected")
        return "text_ui", reasons

    if is_gray and scratch_score > 14.0:
        reasons.append("Monochrome scan with visible dust/scratch spikes detected")
        return "scanned_vintage", reasons

    if bg_dominant and flat_ratio > 0.62 and unique_ratio < 0.14 and hard_edge_ratio > 0.012:
        reasons.append("Flat UI background with crisp typography edges detected")
        return "text_ui", reasons

    if (not is_gray) and flat_ratio > 0.56 and unique_ratio < 0.22 and sharpness > 18.0:
        reasons.append("Large flat color regions and sparse palette suggest illustration or anime")
        return "art_anime", reasons

    if is_gray:
        reasons.append("Grayscale photography detected — colorization available")
        return "scanned_vintage", reasons

    if blockiness >= 18.0:
        reasons.append(f"Significant 8x8 JPEG macroblocking detected (score {blockiness:.0f}/100)")
        return "web_photo", reasons

    if max(rgb.shape[0], rgb.shape[1]) <= 1280 and blockiness >= 10.0:
        reasons.append("Low-resolution compressed web image detected")
        return "web_photo", reasons

    reasons.append("Natural photographic texture distribution detected")
    return "photo", reasons


def analyze_image(rgb: np.ndarray, has_alpha: bool = False) -> ImageDiagnostics:
    h, w = rgb.shape[:2]
    # Work on a downscaled proxy for very large images (>1600px) so diagnostics stays <100ms
    scale = min(1.0, 1400.0 / max(h, w))
    if scale < 1.0:
        proxy = cv2.resize(rgb, (max(1, int(w * scale)), max(1, int(h * scale))), interpolation=cv2.INTER_AREA)
    else:
        proxy = rgb

    gray = cv2.cvtColor(proxy, cv2.COLOR_RGB2GRAY).astype(np.float32)
    blockiness = _estimate_jpeg_blockiness(gray)
    noise_sigma = _estimate_noise_sigma(gray)
    sharpness = _estimate_sharpness(gray)
    scratch_score = _estimate_scratch_score(gray)
    is_gray = _detect_grayscale(proxy)
    content_type, reasons = _classify_content(proxy, gray, is_gray, blockiness, sharpness, scratch_score)
    blur_profile = estimate_blur_profile(proxy)

    # Detect faces on original proxy (RGB uint8)
    raw_faces = detect_faces(proxy)
    inv_scale = 1.0 / scale
    faces = []
    for i, f in enumerate(raw_faces):
        x, y, fw, fh = f["bbox"]
        faces.append(
            {
                "index": i,
                "bbox": [round(x * inv_scale, 1), round(y * inv_scale, 1), round(fw * inv_scale, 1), round(fh * inv_scale, 1)],
                "score": round(float(f["score"]), 3),
                "detector": f["detector"],
            }
        )

    # Build intelligent recommendation grounded in installed models
    def pick(preferred: list[str], fallback: str = "general") -> str:
        for mid in preferred:
            if is_model_installed(mid):
                return mid
        return fallback

    if content_type == "text_ui":
        if not is_gray:
            rec_model = "none"
            rec_scale = 1 if (max(h, w) >= 960 and blockiness < 20.0) else 2
        elif max(h, w) >= 1400 and blockiness < 20.0:
            rec_model = "none"
            rec_scale = 1
        else:
            rec_model = pick(["text", "none"])
            rec_scale = 2
    elif content_type == "art_anime":
        rec_model = pick(["art", "general"])
        rec_scale = 4 if max(h, w) < 1600 else 1
    elif content_type == "web_photo":
        if max(h, w) >= 1800 and blockiness < 18.0 and noise_sigma < 10.0:
            rec_model = "none"
            rec_scale = 1
        else:
            rec_model = pick(["web_photo", "web_photo_dat2", "general"])
            rec_scale = 4
    elif content_type == "scanned_vintage":
        rec_model = pick(["photo_pro", "photo_fast", "web_photo", "general"])
        rec_scale = 4 if max(h, w) <= 1200 else 2
    else:
        if max(h, w) >= 1800 and blockiness < 18.0 and noise_sigma < 10.0:
            rec_model = "none"
            rec_scale = 1
        else:
            rec_model = pick(["photo_pro", "web_photo", "photo_fast", "general"])
            rec_scale = 4 if max(h, w) <= 1200 else 2

    # High-res photo routing: prefer optical 1x zero-halo sharpening (or NAFNet on confident motion blur)
    use_optical_1x = rec_model == "none" and rec_scale == 1
    is_color_ui = content_type == "text_ui" and not is_gray
    dejpeg = (
        ((not use_optical_1x) and blockiness >= 35.0 and is_model_installed("dejpeg"))
        if content_type == "text_ui"
        else ((not use_optical_1x) and blockiness >= 14.0 and is_model_installed("dejpeg"))
    )
    denoise_strength = float(np.clip((noise_sigma - 3.5) / 14.0, 0.0, 0.85)) if rec_model == "general" else 0.0
    scunet_denoise = noise_sigma >= 8.5 and rec_model != "general" and is_model_installed("denoise")
    face_restore = len(faces) > 0 and content_type in ("photo", "web_photo", "scanned_vintage") and is_model_installed("face_restore")
    inpaint_auto = content_type == "scanned_vintage" and scratch_score >= 16.0 and is_model_installed("inpaint_lama")
    colorize = is_gray and content_type == "scanned_vintage" and is_model_installed("colorize")

    rec_ai_deblur = False
    rec_deblur_mode = "off"
    rec_deblur_radius = 1.4
    rec_deblur_angle = 0.0
    allow_auto_deblur = content_type not in ("text_ui", "art_anime") and sharpness < 55.0
    if allow_auto_deblur:
        if blur_profile["blur_type"] == "motion":
            if use_optical_1x and float(blur_profile.get("confidence", 0.0)) >= 0.72 and is_model_installed("nafnet_deblur"):
                rec_deblur_mode = "ai"
                rec_ai_deblur = True
            else:
                rec_deblur_mode = "motion"
                rec_deblur_radius = float(blur_profile["motion_length_px"])
                rec_deblur_angle = float(blur_profile["motion_angle_deg"])
        elif blur_profile["blur_type"] == "defocus":
            rec_deblur_mode = "defocus"
            rec_deblur_radius = float(blur_profile["defocus_radius"])
        elif use_optical_1x:
            rec_deblur_mode = "auto"

    if is_color_ui:
        reasons.insert(
            0,
            "Colorful UI / typography detected — Zero-Halo Optical sharpening preserves exact button colors and small words without AI hallucination",
        )
    elif use_optical_1x:
        reasons.insert(0, "High-resolution clean image — Optical Sharpen 1x preserves native detail with zero AI hallucination")
    if len(faces) > 0:
        reasons.append(f"Detected {len(faces)} face{'s' if len(faces) != 1 else ''} — face restoration recommended")
    if noise_sigma >= 8.5:
        reasons.append(f"Elevated sensor/film noise detected (sigma {noise_sigma:.1f})")
    if dejpeg:
        reasons.append("Pre-pass De-JPEG enabled to suppress block artifacts")
    if inpaint_auto:
        reasons.append("High-contrast dust/scratch spikes detected — auto LaMa repair recommended")
    if colorize:
        reasons.append("Optional B&W colorization available")
    if rec_ai_deblur:
        reasons.append("Strong motion blur detected — NAFNet blind deblur recommended")
    elif allow_auto_deblur and blur_profile["blur_type"] == "motion":
        reasons.append(
            f"Directional motion blur detected ({blur_profile['motion_angle_deg']:+.0f} deg, ~{blur_profile['motion_length_px']:.0f} px)"
        )
    elif allow_auto_deblur and blur_profile["blur_type"] == "defocus":
        reasons.append(f"Lens defocus softness detected (est. r={blur_profile['defocus_radius']:.1f})")

    if is_color_ui:
        rec_color_lock = 0.0 if rec_scale == 1 else 0.85
        rec_sharpen = 0.32 if rec_scale == 1 else 0.38
        rec_micro = 0.12 if rec_scale == 1 else 0.14
        rec_clarity = 0.0
        rec_halo = 0.94
    else:
        rec_color_lock = 0.0 if use_optical_1x else (0.45 if not is_gray and content_type in ("photo", "web_photo") else 0.0)
        rec_sharpen = 0.45 if use_optical_1x else (0.18 if sharpness < 35.0 else 0.08)
        rec_micro = 0.30 if use_optical_1x else 0.0
        rec_clarity = 0.15 if use_optical_1x else 0.0
        rec_halo = 0.94 if content_type == "text_ui" else (0.92 if use_optical_1x else 0.88)

    rec_denoise_luma = 0.0
    rec_denoise_chroma = 0.0
    if content_type in ("photo", "web_photo") and (not is_gray) and noise_sigma >= 5.5 and (use_optical_1x or rec_model == "none"):
        rec_denoise_chroma = round(float(np.clip((noise_sigma - 4.0) / 14.0, 0.2, 0.65)), 2)
        rec_denoise_luma = round(float(np.clip((noise_sigma - 5.0) / 22.0, 0.1, 0.38)), 2)

    rec = {
        "model_id": rec_model,
        "scale_factor": rec_scale,
        "dejpeg": dejpeg,
        "denoise_strength": round(denoise_strength, 2),
        "denoise_luma": rec_denoise_luma,
        "denoise_chroma": rec_denoise_chroma,
        "scunet_denoise": scunet_denoise,
        "face_restore": face_restore,
        "face_strength": 0.72 if face_restore else 0.0,
        "inpaint_auto": inpaint_auto,
        "scratch_sensitivity": 0.55,
        "colorize": colorize,
        "colorize_vibrance": 1.0,
        "color_lock": rec_color_lock,
        "deblur_mode": rec_deblur_mode,
        "deblur_radius": rec_deblur_radius,
        "deblur_angle": rec_deblur_angle,
        "ai_deblur": rec_ai_deblur,
        "sharpen_amount": rec_sharpen,
        "micro_detail": rec_micro,
        "clarity": rec_clarity,
        "edge_masking": 0.015,
        "halo_guard": rec_halo,
        "luminance_only": True,
        "split_shadow_sat": 0.0,
        "split_highlight_sat": 0.0,
    }

    auto_tone_recipe = estimate_auto_tone(proxy)
    lum_p = 0.2126 * proxy[..., 0] + 0.7152 * proxy[..., 1] + 0.0722 * proxy[..., 2]
    lp02, lp98 = [float(x) for x in np.percentile(lum_p, [2.0, 98.0])]
    dynamic_range = float(np.clip((lp98 - lp02) * 100.0, 0.0, 100.0))
    haze_score = float(np.clip((float(np.percentile(np.min(proxy, axis=2), 50)) - 0.12) * 200.0, 0.0, 100.0))
    t_val = auto_tone_recipe.get("temperature", 0.0)
    ti_val = auto_tone_recipe.get("tint", 0.0)
    if abs(t_val) >= abs(ti_val) and abs(t_val) >= 0.08:
        color_cast = "cool" if t_val > 0 else "warm"
    elif abs(ti_val) >= 0.08:
        color_cast = "green" if ti_val > 0 else "magenta"
    else:
        color_cast = "neutral"

    return ImageDiagnostics(
        width=w,
        height=h,
        megapixels=round((w * h) / 1_000_000.0, 2),
        jpeg_blockiness=round(blockiness, 1),
        noise_sigma=round(noise_sigma, 2),
        sharpness_score=round(sharpness, 1),
        is_grayscale=is_gray,
        has_alpha=has_alpha,
        content_type=content_type,
        faces=faces,
        scratch_score=round(scratch_score, 1),
        blur_profile=blur_profile,
        recommended_pipeline=rec,
        reasons=reasons,
        color_cast=color_cast,
        haze_score=round(haze_score, 1),
        dynamic_range=round(dynamic_range, 1),
        auto_tone_recipe=auto_tone_recipe,
    )

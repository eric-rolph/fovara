from __future__ import annotations

import json
from typing import Any

from .config import atomic_write_json, get_presets_path

BUILTIN_PRESETS: list[dict[str, Any]] = [
    {
        "name": "Pro Optical Sharpen 1x (Zero Halo)",
        "builtin": True,
        "description": "Zero-download 1x CIE Lab optical sharpening with auto-blur deconvolution, noise-safe edge masking, and halo guard.",
        "options": {
            "model_id": "none",
            "scale_factor": 1.0,
            "dejpeg": False,
            "denoise_strength": 0.0,
            "scunet_denoise": False,
            "face_restore": False,
            "face_strength": 0.0,
            "inpaint_auto": False,
            "scratch_sensitivity": 0.55,
            "colorize": False,
            "colorize_vibrance": 1.0,
            "color_lock": 0.0,
            "deblur_mode": "auto",
            "deblur_radius": 1.4,
            "deblur_angle": 0.0,
            "deblur_iterations": 7,
            "sharpen_amount": 0.45,
            "sharpen_radius": 1.1,
            "micro_detail": 0.35,
            "clarity": 0.2,
            "edge_masking": 0.015,
            "halo_guard": 0.92,
            "luminance_only": True,
            "film_grain": 0.0,
        },
    },
    {
        "name": "De-Blur & Crisp Photo 1x",
        "builtin": True,
        "description": "Fast 1x defocus deconvolution using noise-adaptive Wiener filtering on luminance plus gentle micro-detail recovery.",
        "options": {
            "model_id": "none",
            "scale_factor": 1.0,
            "dejpeg": False,
            "denoise_strength": 0.0,
            "scunet_denoise": False,
            "face_restore": False,
            "face_strength": 0.0,
            "inpaint_auto": False,
            "scratch_sensitivity": 0.55,
            "colorize": False,
            "colorize_vibrance": 1.0,
            "color_lock": 0.0,
            "deblur_mode": "defocus",
            "deblur_radius": 1.5,
            "deblur_angle": 0.0,
            "deblur_iterations": 8,
            "sharpen_amount": 0.35,
            "sharpen_radius": 1.1,
            "micro_detail": 0.25,
            "clarity": 0.15,
            "edge_masking": 0.015,
            "halo_guard": 0.9,
            "luminance_only": True,
            "film_grain": 0.0,
        },
    },
    {
        "name": "AI Blind Deblur 1x (NAFNet)",
        "builtin": True,
        "description": "Neural motion-blur and missed-focus recovery at native 1x resolution via NAFNet (MIT).",
        "options": {
            "model_id": "none",
            "scale_factor": 1.0,
            "dejpeg": False,
            "denoise_strength": 0.0,
            "scunet_denoise": False,
            "face_restore": False,
            "face_strength": 0.0,
            "inpaint_auto": False,
            "scratch_sensitivity": 0.55,
            "colorize": False,
            "colorize_vibrance": 1.0,
            "color_lock": 0.25,
            "deblur_mode": "ai",
            "ai_deblur": True,
            "sharpen_amount": 0.12,
            "sharpen_radius": 1.0,
            "micro_detail": 0.15,
            "clarity": 0.08,
            "edge_masking": 0.015,
            "halo_guard": 0.92,
            "luminance_only": True,
            "film_grain": 0.0,
        },
    },
    {
        "name": "Portrait Subject Sharpen 1x (Bokeh Safe)",
        "builtin": True,
        "description": "Isolates the foreground subject with U2-Netp so optical sharpening keeps portrait bokeh completely smooth.",
        "options": {
            "model_id": "none",
            "scale_factor": 1.0,
            "dejpeg": False,
            "denoise_strength": 0.0,
            "scunet_denoise": False,
            "face_restore": False,
            "face_strength": 0.0,
            "inpaint_auto": False,
            "scratch_sensitivity": 0.55,
            "colorize": False,
            "colorize_vibrance": 1.0,
            "color_lock": 0.0,
            "deblur_mode": "auto",
            "sharpen_amount": 0.5,
            "sharpen_radius": 1.1,
            "micro_detail": 0.35,
            "clarity": 0.18,
            "edge_masking": 0.015,
            "halo_guard": 0.92,
            "luminance_only": True,
            "subject_mask_only": True,
            "subject_feather": 10.0,
            "film_grain": 0.0,
        },
    },
    {
        "name": "Natural Photo 4x",
        "builtin": True,
        "description": "Balanced photographic 4x enlargement with subtle color lock and light edge sharpening.",
        "options": {
            "model_id": "general",
            "scale_factor": 4.0,
            "dejpeg": False,
            "denoise_strength": 0.25,
            "scunet_denoise": False,
            "face_restore": False,
            "face_strength": 0.7,
            "inpaint_auto": False,
            "scratch_sensitivity": 0.55,
            "colorize": False,
            "colorize_vibrance": 1.0,
            "color_lock": 0.4,
            "sharpen_amount": 0.12,
            "film_grain": 0.0,
        },
    },
    {
        "name": "Ultra Detail Photo 4x",
        "builtin": True,
        "description": "High-fidelity DAT2 transformer upscaling for foliage, textures, and crisp DSLR originals.",
        "options": {
            "model_id": "photo_pro",
            "scale_factor": 4.0,
            "dejpeg": False,
            "denoise_strength": 0.0,
            "scunet_denoise": False,
            "face_restore": False,
            "face_strength": 0.65,
            "inpaint_auto": False,
            "scratch_sensitivity": 0.55,
            "colorize": False,
            "colorize_vibrance": 1.0,
            "color_lock": 0.45,
            "sharpen_amount": 0.1,
            "film_grain": 0.04,
        },
    },
    {
        "name": "Web / Compressed Rescue",
        "builtin": True,
        "description": "Strips JPEG macroblocking first, then reconstructs crisp detail with RealPLKSR.",
        "options": {
            "model_id": "web_photo",
            "scale_factor": 4.0,
            "dejpeg": True,
            "denoise_strength": 0.0,
            "scunet_denoise": False,
            "face_restore": False,
            "face_strength": 0.65,
            "inpaint_auto": False,
            "scratch_sensitivity": 0.55,
            "colorize": False,
            "colorize_vibrance": 1.0,
            "color_lock": 0.5,
            "sharpen_amount": 0.14,
            "film_grain": 0.0,
        },
    },
    {
        "name": "Anime & Illustration 4x",
        "builtin": True,
        "description": "Clean ink outlines and smooth flat color fills without ringing artifacts.",
        "options": {
            "model_id": "art",
            "scale_factor": 4.0,
            "dejpeg": False,
            "denoise_strength": 0.0,
            "scunet_denoise": False,
            "face_restore": False,
            "face_strength": 0.0,
            "inpaint_auto": False,
            "scratch_sensitivity": 0.55,
            "colorize": False,
            "colorize_vibrance": 1.0,
            "color_lock": 0.25,
            "sharpen_amount": 0.18,
            "film_grain": 0.0,
        },
    },
    {
        "name": "Crisp Text & UI 2x",
        "builtin": True,
        "description": "Zero-halo optical 2x sharpening with per-pixel chroma lock so UI button colors and small words stay exact.",
        "options": {
            "model_id": "none",
            "scale_factor": 2.0,
            "dejpeg": False,
            "deblur_mode": "off",
            "denoise_strength": 0.0,
            "scunet_denoise": False,
            "face_restore": False,
            "face_strength": 0.0,
            "inpaint_auto": False,
            "scratch_sensitivity": 0.55,
            "colorize": False,
            "colorize_vibrance": 1.0,
            "color_lock": 0.85,
            "sharpen_amount": 0.38,
            "micro_detail": 0.14,
            "clarity": 0.0,
            "edge_masking": 0.015,
            "halo_guard": 0.94,
            "luminance_only": True,
            "film_grain": 0.0,
        },
    },
    {
        "name": "Vintage Film Restore & Colorize",
        "builtin": True,
        "description": "Removes dust & scratches with LaMa, upscales, and colorizes monochrome film.",
        "options": {
            "model_id": "web_photo",
            "scale_factor": 4.0,
            "dejpeg": False,
            "denoise_strength": 0.0,
            "scunet_denoise": False,
            "face_restore": True,
            "face_strength": 0.65,
            "inpaint_auto": True,
            "scratch_sensitivity": 0.58,
            "colorize": True,
            "colorize_vibrance": 1.05,
            "color_lock": 0.0,
            "sharpen_amount": 0.08,
            "film_grain": 0.08,
        },
    },
    {
        "name": "Portrait Studio + Faces",
        "builtin": True,
        "description": "Upscaling paired with aligned FFHQ GFPGAN v1.4 face restoration and natural skin lock.",
        "options": {
            "model_id": "web_photo",
            "scale_factor": 4.0,
            "dejpeg": True,
            "denoise_strength": 0.0,
            "scunet_denoise": False,
            "face_restore": True,
            "face_strength": 0.78,
            "inpaint_auto": False,
            "scratch_sensitivity": 0.55,
            "colorize": False,
            "colorize_vibrance": 1.0,
            "color_lock": 0.55,
            "sharpen_amount": 0.08,
            "film_grain": 0.03,
        },
    },
]


def _load_user_presets() -> list[dict[str, Any]]:
    path = get_presets_path()
    if not path.is_file():
        return []
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(raw, list):
            return [p for p in raw if isinstance(p, dict) and p.get("name")]
    except Exception:
        pass
    return []


def list_presets() -> list[dict[str, Any]]:
    user = [{**p, "builtin": False} for p in _load_user_presets()]
    return BUILTIN_PRESETS + user


def get_preset_by_name(name: str) -> dict[str, Any] | None:
    target = name.strip().lower()
    for p in list_presets():
        if p["name"].strip().lower() == target:
            return p
    return None


def save_user_preset(name: str, options: dict[str, Any], description: str = "") -> dict[str, Any]:
    clean = name.strip()
    if not clean:
        raise ValueError("Preset name cannot be empty")
    if any(b["name"].strip().lower() == clean.lower() for b in BUILTIN_PRESETS):
        raise ValueError(f"Cannot overwrite built-in preset '{clean}'")
    items = _load_user_presets()
    entry = {"name": clean, "description": description.strip(), "options": options, "builtin": False}
    updated = [p for p in items if p["name"].strip().lower() != clean.lower()]
    updated.append(entry)
    atomic_write_json(get_presets_path(), updated)
    return entry


def delete_user_preset(name: str) -> bool:
    clean = name.strip().lower()
    items = _load_user_presets()
    kept = [p for p in items if p["name"].strip().lower() != clean]
    if len(kept) == len(items):
        return False
    atomic_write_json(get_presets_path(), kept)
    return True

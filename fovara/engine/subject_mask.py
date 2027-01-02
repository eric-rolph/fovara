"""Subject-aware foreground segmentation mask using U2-Netp (Apache-2.0, ONNX)."""

from __future__ import annotations

import threading
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from ..config import get_device
from ..models_registry import get_model_file_paths, is_model_installed

_LOCK = threading.Lock()
_SESSION: Any = None
_SESSION_PATH: Path | None = None

_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def _get_session() -> Any:
    global _SESSION, _SESSION_PATH
    paths = get_model_file_paths("subject_mask")
    onnx_path = next((p for p in paths if p.name.endswith(".onnx") and p.is_file()), None)
    if onnx_path is None:
        raise FileNotFoundError("subject_mask (u2netp.onnx) is not installed.")
    with _LOCK:
        if _SESSION is not None and _SESSION_PATH == onnx_path:
            return _SESSION
        import onnxruntime as ort

        avail = ort.get_available_providers()
        dev = get_device()
        providers = []
        if dev.type == "cuda" and "CUDAExecutionProvider" in avail:
            providers.append("CUDAExecutionProvider")
        providers.append("CPUExecutionProvider")
        _SESSION = ort.InferenceSession(str(onnx_path), providers=providers)
        _SESSION_PATH = onnx_path
        return _SESSION


def compute_subject_mask(rgb: np.ndarray, feather_px: float = 8.0) -> np.ndarray:
    """Compute a smooth foreground subject mask in float32 [H, W] within [0, 1].

    Preserves creamy bokeh backgrounds untouched when sharpening portraits or products.
    """
    if not is_model_installed("subject_mask"):
        return np.ones(rgb.shape[:2], dtype=np.float32)

    h, w = rgb.shape[:2]
    sess = _get_session()
    in_name = sess.get_inputs()[0].name

    inp = cv2.resize(np.clip(rgb, 0.0, 1.0).astype(np.float32), (320, 320), interpolation=cv2.INTER_AREA)
    # ImageNet normalization
    norm = (inp - _MEAN) / _STD
    tensor = np.transpose(norm, (2, 0, 1))[None, ...].astype(np.float32)

    outputs = sess.run(None, {in_name: tensor})
    pred = np.squeeze(outputs[0]).astype(np.float32)
    mn, mx = float(pred.min()), float(pred.max())
    if mx - mn > 1e-6:
        pred = (pred - mn) / (mx - mn)
    else:
        pred = np.zeros_like(pred)

    mask = cv2.resize(pred, (w, h), interpolation=cv2.INTER_LINEAR)
    mask = np.clip(mask, 0.0, 1.0)
    if feather_px > 0.5:
        sig = max(0.5, float(feather_px) * 0.45)
        mask = cv2.GaussianBlur(mask, (0, 0), sigmaX=sig, borderType=cv2.BORDER_REFLECT_101)
    return np.ascontiguousarray(np.clip(mask, 0.0, 1.0), dtype=np.float32)


def _parse_hex_rgb(hex_color: str) -> np.ndarray:
    s = (hex_color or "").strip().lstrip("#")
    if len(s) == 3:
        s = "".join(c * 2 for c in s)
    if len(s) != 6:
        return np.array([1.0, 1.0, 1.0], dtype=np.float32)
    try:
        r = int(s[0:2], 16) / 255.0
        g = int(s[2:4], 16) / 255.0
        b = int(s[4:6], 16) / 255.0
        return np.array([r, g, b], dtype=np.float32)
    except ValueError:
        return np.array([1.0, 1.0, 1.0], dtype=np.float32)


def apply_background_studio(
    rgb: np.ndarray,
    alpha: np.ndarray | None,
    mask: np.ndarray,
    *,
    bg_mode: str = "keep",
    bg_blur_radius: float = 14.0,
    bg_color: str = "#ffffff",
) -> tuple[np.ndarray, np.ndarray | None]:
    """Apply AI Background Studio composite using a salient-subject mask [H, W] in [0, 1]."""
    mode = (bg_mode or "keep").lower()
    if mode == "keep":
        return rgb, alpha

    h, w = rgb.shape[:2]
    m = cv2.resize(mask.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR) if mask.shape[:2] != (h, w) else mask.astype(np.float32)
    m = np.clip(m, 0.0, 1.0)
    m3 = m[:, :, None]

    if mode == "remove":
        out_rgb = rgb.astype(np.float32).copy()
        # Subtle edge color decontamination on semi-transparent boundary pixels
        edge = (m > 0.12) & (m < 0.88)
        if np.any(edge):
            fg_core = (m >= 0.85).astype(np.float32)
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
            w_dil = cv2.dilate(fg_core, kernel)
            sum_rgb = cv2.GaussianBlur(out_rgb * fg_core[:, :, None], (0, 0), sigmaX=3.5)
            sum_w = cv2.GaussianBlur(fg_core, (0, 0), sigmaX=3.5)[:, :, None]
            valid = (w_dil[:, :, None] > 0.01) & (sum_w > 0.05)
            est_fg = np.where(valid, sum_rgb / np.maximum(sum_w, 1e-4), out_rgb)
            blend = np.clip((0.88 - m[edge]) / 0.76, 0.0, 1.0)[:, None] * 0.55
            out_rgb[edge] = out_rgb[edge] * (1.0 - blend) + est_fg[edge] * blend
        out_alpha = (alpha.astype(np.float32) * m) if alpha is not None else m
        return np.ascontiguousarray(np.clip(out_rgb, 0.0, 1.0), dtype=np.float32), np.ascontiguousarray(np.clip(out_alpha, 0.0, 1.0), dtype=np.float32)

    if mode == "blur":
        sigma = max(1.0, float(bg_blur_radius) * 0.75)
        bg = cv2.GaussianBlur(rgb.astype(np.float32), (0, 0), sigmaX=sigma, borderType=cv2.BORDER_REFLECT_101)
        out_rgb = rgb.astype(np.float32) * m3 + bg * (1.0 - m3)
        return np.ascontiguousarray(np.clip(out_rgb, 0.0, 1.0), dtype=np.float32), alpha

    if mode == "solid":
        col = _parse_hex_rgb(bg_color).reshape(1, 1, 3)
        out_rgb = rgb.astype(np.float32) * m3 + col * (1.0 - m3)
        return np.ascontiguousarray(np.clip(out_rgb, 0.0, 1.0), dtype=np.float32), alpha

    return rgb, alpha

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

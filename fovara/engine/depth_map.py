"""Monocular depth estimation using Depth Anything V2 Small (Apache-2.0, INT8 ONNX)."""

from __future__ import annotations

import hashlib
import threading
from collections import OrderedDict
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from ..config import get_device
from ..models_registry import get_model_file_paths, is_model_installed

_LOCK = threading.Lock()
_SESSION: Any = None
_SESSION_PATH: Path | None = None
_DEPTH_CACHE: OrderedDict[str, np.ndarray] = OrderedDict()
_MAX_CACHE = 4

_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def _get_session() -> Any:
    global _SESSION, _SESSION_PATH
    paths = get_model_file_paths("depth_anything")
    onnx_path = next((p for p in paths if p.name.endswith(".onnx") and p.is_file()), None)
    if onnx_path is None:
        raise FileNotFoundError("depth_anything (depth_anything_v2_small_q8.onnx) is not installed.")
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


def _depth_cache_key(rgb: np.ndarray, input_size: int) -> str:
    h, w = rgb.shape[:2]
    sample = rgb[:: max(1, h // 16), :: max(1, w // 16)].tobytes()
    digest = hashlib.blake2b(sample, digest_size=8).hexdigest()
    return f"{w}x{h}:{input_size}:{digest}"


def compute_depth_map(
    rgb: np.ndarray,
    *,
    input_size: int = 392,
    use_cache: bool = True,
) -> np.ndarray | None:
    """Estimate a normalized float32 depth map [H, W] in [0, 1] (1.0 = near, 0.0 = far).

    Returns None when the `depth_anything` ONNX model is not installed locally.
    """
    if not is_model_installed("depth_anything"):
        return None

    # Snap input_size to multiple of 14 required by ViT-S Depth Anything V2
    sz = max(140, (int(input_size) // 14) * 14)
    key = _depth_cache_key(rgb, sz)
    if use_cache:
        with _LOCK:
            cached = _DEPTH_CACHE.get(key)
            if cached is not None:
                _DEPTH_CACHE.move_to_end(key)
                return cached

    h, w = rgb.shape[:2]
    sess = _get_session()
    in_name = sess.get_inputs()[0].name

    inp = cv2.resize(np.clip(rgb, 0.0, 1.0).astype(np.float32), (sz, sz), interpolation=cv2.INTER_AREA)
    norm = (inp - _MEAN) / _STD
    tensor = np.transpose(norm, (2, 0, 1))[None, ...].astype(np.float32)

    pred = np.squeeze(sess.run(None, {in_name: tensor})[0]).astype(np.float32)
    mn, mx = float(pred.min()), float(pred.max())
    if mx - mn > 1e-6:
        pred = (pred - mn) / (mx - mn)
    else:
        pred = np.zeros_like(pred)

    depth = cv2.resize(pred, (w, h), interpolation=cv2.INTER_LINEAR)
    depth = np.ascontiguousarray(np.clip(depth, 0.0, 1.0), dtype=np.float32)

    if use_cache:
        with _LOCK:
            _DEPTH_CACHE[key] = depth
            _DEPTH_CACHE.move_to_end(key)
            while len(_DEPTH_CACHE) > _MAX_CACHE:
                _DEPTH_CACHE.popitem(last=False)
    return depth


def clear_depth_cache() -> None:
    with _LOCK:
        _DEPTH_CACHE.clear()

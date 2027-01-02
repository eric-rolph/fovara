"""Semantic 1-click object selection using SlimSAM-77 (Apache-2.0, INT8 ONNX)."""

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
_ENC_SESSION: Any = None
_DEC_SESSION: Any = None
_ENC_PATH: Path | None = None
_DEC_PATH: Path | None = None
_EMBED_CACHE: OrderedDict[str, tuple[np.ndarray, np.ndarray, int, int]] = OrderedDict()
_MAX_CACHE = 4

_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
_SAM_SIZE = 1024


def _providers() -> list[str]:
    import onnxruntime as ort

    avail = ort.get_available_providers()
    dev = get_device()
    providers = []
    if dev.type == "cuda" and "CUDAExecutionProvider" in avail:
        providers.append("CUDAExecutionProvider")
    providers.append("CPUExecutionProvider")
    return providers


def _get_sessions() -> tuple[Any, Any]:
    global _ENC_SESSION, _DEC_SESSION, _ENC_PATH, _DEC_PATH
    paths = get_model_file_paths("sam_slimsam")
    enc_path = next((p for p in paths if "encoder" in p.name and p.is_file()), None)
    dec_path = next((p for p in paths if "decoder" in p.name and p.is_file()), None)
    if enc_path is None or dec_path is None:
        raise FileNotFoundError("sam_slimsam (SlimSAM-77 encoder + decoder ONNX) is not installed.")
    with _LOCK:
        if _ENC_SESSION is not None and _DEC_SESSION is not None and _ENC_PATH == enc_path and _DEC_PATH == dec_path:
            return _ENC_SESSION, _DEC_SESSION
        import onnxruntime as ort

        provs = _providers()
        _ENC_SESSION = ort.InferenceSession(str(enc_path), providers=provs)
        _DEC_SESSION = ort.InferenceSession(str(dec_path), providers=provs)
        _ENC_PATH = enc_path
        _DEC_PATH = dec_path
        return _ENC_SESSION, _DEC_SESSION


def _prepare_sam_input(rgb: np.ndarray) -> tuple[np.ndarray, int, int]:
    """Aspect-preserving resize to longest edge 1024, ImageNet normalize, zero-pad to 1024x1024."""
    h, w = rgb.shape[:2]
    scale = float(_SAM_SIZE) / float(max(1, max(w, h)))
    res_w = max(1, min(_SAM_SIZE, int(round(w * scale))))
    res_h = max(1, min(_SAM_SIZE, int(round(h * scale))))
    resized = cv2.resize(np.clip(rgb, 0.0, 1.0).astype(np.float32), (res_w, res_h), interpolation=cv2.INTER_LINEAR)
    norm = (resized - _MEAN) / _STD
    canvas = np.zeros((_SAM_SIZE, _SAM_SIZE, 3), dtype=np.float32)
    canvas[:res_h, :res_w, :] = norm
    tensor = np.transpose(canvas, (2, 0, 1))[None, ...].astype(np.float32)
    return tensor, res_w, res_h


def decode_sam_logits(
    iou_scores: np.ndarray,
    pred_masks: np.ndarray,
    res_w: int,
    res_h: int,
    orig_w: int,
    orig_h: int,
) -> tuple[np.ndarray, float]:
    """Pick the highest-IoU mask, crop the valid unpadded sub-rect, threshold > 0, and resize."""
    scores = np.squeeze(iou_scores).astype(np.float32).reshape(-1)
    best_idx = int(np.argmax(scores))
    best_iou = float(scores[best_idx])
    masks = np.asarray(pred_masks, dtype=np.float32)
    if masks.ndim == 5:
        logits = masks[0, 0, best_idx]
    elif masks.ndim == 4:
        logits = masks[0, best_idx]
    else:
        logits = masks[best_idx]
    mh, mw = logits.shape[:2]
    crop_w = max(1, min(mw, int(round(res_w * (mw / float(_SAM_SIZE))))))
    crop_h = max(1, min(mh, int(round(res_h * (mh / float(_SAM_SIZE))))))
    valid = logits[:crop_h, :crop_w]
    binary = (valid > 0.0).astype(np.uint8) * 255
    mask_u8 = cv2.resize(binary, (orig_w, orig_h), interpolation=cv2.INTER_LINEAR)
    mask_u8 = np.where(mask_u8 >= 128, 255, 0).astype(np.uint8)
    return np.ascontiguousarray(mask_u8), best_iou


def _embed_cache_key(rgb: np.ndarray, image_key: str) -> str:
    if image_key:
        return f"{image_key}:{rgb.shape[1]}x{rgb.shape[0]}"
    h, w = rgb.shape[:2]
    sample = rgb[:: max(1, h // 16), :: max(1, w // 16)].tobytes()
    return f"{w}x{h}:{hashlib.blake2b(sample, digest_size=8).hexdigest()}"


def normalize_sam_points(
    rx: float,
    ry: float,
    points: list[dict[str, Any]] | None = None,
) -> tuple[list[tuple[float, float]], list[int]]:
    """Normalize single or multi-point foreground(1)/background(0) SAM prompts into clamped lists."""
    coords: list[tuple[float, float]] = []
    labels: list[int] = []
    if points:
        for p in points[:12]:
            if not isinstance(p, dict):
                continue
            px = float(np.clip(float(p.get("x", rx)), 0.0, 1.0))
            py = float(np.clip(float(p.get("y", ry)), 0.0, 1.0))
            lbl = 0 if int(p.get("label", 1)) == 0 else 1
            coords.append((px, py))
            labels.append(lbl)
    if not coords:
        coords.append((float(np.clip(rx, 0.0, 1.0)), float(np.clip(ry, 0.0, 1.0))))
        labels.append(1)
    return coords, labels


def compute_sam_point_mask(
    rgb: np.ndarray,
    rx: float,
    ry: float,
    *,
    image_key: str = "",
    points: list[dict[str, Any]] | None = None,
) -> tuple[np.ndarray, float]:
    """Run SlimSAM-77 on a normalized foreground click `(rx, ry)` in [0, 1].

    Caches image embeddings per image so subsequent clicks decode in <30 ms.
    Returns `(mask_u8 [H, W] with 0/255, best_iou)`.
    """
    if not is_model_installed("sam_slimsam"):
        raise FileNotFoundError("sam_slimsam is not installed.")
    enc, dec = _get_sessions()
    h, w = rgb.shape[:2]
    key = _embed_cache_key(rgb, image_key)

    with _LOCK:
        cached = _EMBED_CACHE.get(key)
        if cached is not None:
            _EMBED_CACHE.move_to_end(key)

    if cached is None:
        tensor, res_w, res_h = _prepare_sam_input(rgb)
        emb, pos = enc.run(None, {"pixel_values": tensor})
        cached = (emb, pos, res_w, res_h)
        with _LOCK:
            _EMBED_CACHE[key] = cached
            _EMBED_CACHE.move_to_end(key)
            while len(_EMBED_CACHE) > _MAX_CACHE:
                _EMBED_CACHE.popitem(last=False)

    emb, pos, res_w, res_h = cached
    norm_coords, norm_labels = normalize_sam_points(rx, ry, points)
    pts_scaled = [[px * float(res_w), py * float(res_h)] for px, py in norm_coords]
    pts = np.array([[pts_scaled]], dtype=np.float32)
    lbl = np.array([[norm_labels]], dtype=np.int64)
    iou_scores, pred_masks = dec.run(
        None,
        {
            "input_points": pts,
            "input_labels": lbl,
            "image_embeddings": emb,
            "image_positional_embeddings": pos,
        },
    )
    return decode_sam_logits(iou_scores, pred_masks, res_w, res_h, w, h)


def clear_sam_cache() -> None:
    with _LOCK:
        _EMBED_CACHE.clear()

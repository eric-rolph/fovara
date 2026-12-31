from __future__ import annotations

import threading

import cv2
import numpy as np
import torch

from ..config import get_device
from ..models_registry import get_model_file_paths, is_model_installed

_LOCK = threading.Lock()
_LAMA_CACHE: tuple[torch.jit.ScriptModule, torch.device] | None = None


def detect_dust_and_scratches(rgb: np.ndarray, sensitivity: float = 0.55) -> np.ndarray:
    """Morphological white/black top-hat + median residual dust/scratch detector.

    Returns uint8 binary mask [H, W] with 255 on detected defects and 0 elsewhere.
    """
    sens = float(np.clip(sensitivity, 0.1, 1.0))
    gray = cv2.cvtColor(np.clip(np.rint(rgb * 255.0), 0, 255).astype(np.uint8), cv2.COLOR_RGB2GRAY)

    # Multi-scale top-hat captures both thin hairlines/scratches and dust specks
    k_small = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    k_med = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    wth = np.maximum(cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, k_small), cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, k_med))
    bth = np.maximum(cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, k_small), cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, k_med))
    spike = np.maximum(wth, bth)

    # Local median residual suppresses false positives in high-frequency foliage/texture
    med = cv2.medianBlur(gray, 5)
    residual = cv2.absdiff(gray, med)

    # Combine spike and residual; higher sensitivity lowers threshold
    spike_thresh = int(np.interp(sens, [0.1, 1.0], [92, 26]))
    res_thresh = int(np.interp(sens, [0.1, 1.0], [56, 16]))

    mask = ((spike >= spike_thresh) & (residual >= res_thresh)).astype(np.uint8) * 255

    # Remove tiny isolated single-pixel sensor noise if not part of a dust speck or line
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    clean = np.zeros_like(mask)
    h, w = gray.shape
    max_defect_area = max(400, int(h * w * 0.02))
    for lbl in range(1, num_labels):
        area = int(stats[lbl, cv2.CC_STAT_AREA])
        if 2 <= area <= max_defect_area:
            clean[labels == lbl] = 255

    # Slight dilation ensures LaMa has clean surrounding context beyond scratch halo
    dil_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    clean = cv2.dilate(clean, dil_k, iterations=1)
    return clean


def _get_lama(device: torch.device) -> torch.jit.ScriptModule:
    global _LAMA_CACHE
    with _LOCK:
        if _LAMA_CACHE is not None and _LAMA_CACHE[1] == device:
            return _LAMA_CACHE[0]
        if not is_model_installed("inpaint_lama"):
            raise FileNotFoundError("LaMa inpainting model (big-lama.pt) is not installed.")
        path = get_model_file_paths("inpaint_lama")[0]
        model = torch.jit.load(str(path), map_location=device)
        model.eval()
        _LAMA_CACHE = (model, device)
        return model


def inpaint_lama(
    rgb: np.ndarray,
    mask_u8: np.ndarray,
    *,
    device: torch.device | None = None,
    feather_px: int = 2,
) -> np.ndarray:
    """Inpaint masked region (mask_u8 > 127) via TorchScript LaMa.

    Untouched pixels outside the feathered mask remain strictly identical to input.
    """
    h, w = rgb.shape[:2]
    if mask_u8.shape[:2] != (h, w):
        mask_u8 = cv2.resize(mask_u8, (w, h), interpolation=cv2.INTER_NEAREST)

    bin_mask = (mask_u8 > 127).astype(np.float32)
    if float(bin_mask.sum()) < 1.0:
        return rgb

    dev = device or get_device()
    model = _get_lama(dev)

    # Pad to multiple of 8 (reflect for image, constant 0 for mask)
    pad_h = (8 - h % 8) % 8
    pad_w = (8 - w % 8) % 8
    if pad_h or pad_w:
        img_pad = cv2.copyMakeBorder(rgb, 0, pad_h, 0, pad_w, cv2.BORDER_REFLECT_101)
        m_pad = cv2.copyMakeBorder(bin_mask, 0, pad_h, 0, pad_w, cv2.BORDER_CONSTANT, value=0.0)
    else:
        img_pad = rgb
        m_pad = bin_mask

    t_img = torch.from_numpy(np.ascontiguousarray(img_pad.transpose(2, 0, 1))).unsqueeze(0).to(device=dev, dtype=torch.float32)
    t_mask = torch.from_numpy(np.ascontiguousarray(m_pad)).unsqueeze(0).unsqueeze(0).to(device=dev, dtype=torch.float32)

    with torch.inference_mode():
        out_t = model(t_img, t_mask)

    pred = out_t.squeeze(0).detach().float().cpu().numpy().transpose(1, 2, 0)
    pred = pred[:h, :w, :]
    # Defensive normalization if TorchScript wrapper emits [0, 255]
    if float(pred.max()) > 1.5:
        pred = pred / 255.0
    pred = np.clip(pred, 0.0, 1.0)

    # Blend strictly inside mask; optional tiny feather keeps borders seamless
    if feather_px > 0:
        alpha = cv2.GaussianBlur(bin_mask, (0, 0), sigmaX=float(feather_px) * 0.65)
        alpha = np.where(bin_mask > 0.5, 1.0, alpha)
        alpha = np.clip(alpha, 0.0, 1.0)
        # Guarantee zero bleed outside a tight 2*feather radius
        allow = cv2.dilate((bin_mask > 0.5).astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (feather_px * 2 + 1, feather_px * 2 + 1)))
        alpha = alpha * allow.astype(np.float32)
    else:
        alpha = bin_mask

    a3 = alpha[:, :, None]
    result = rgb * (1.0 - a3) + pred * a3
    # Ensure exact bit-identity where alpha == 0
    zero_mask = alpha == 0.0
    result[zero_mask] = rgb[zero_mask]
    return np.ascontiguousarray(np.clip(result, 0.0, 1.0), dtype=np.float32)


def unload_lama_model() -> None:
    global _LAMA_CACHE
    with _LOCK:
        _LAMA_CACHE = None
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

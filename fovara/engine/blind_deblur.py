"""Blind blur-type, isotropic defocus radius, and directional motion-angle estimator."""

from __future__ import annotations

import math
from typing import Any

import cv2
import numpy as np


def estimate_blur_profile(rgb: np.ndarray) -> dict[str, Any]:
    """Classify image blur as 'sharp' | 'defocus' | 'motion' and estimate parameters.

    Uses edge-percentile Laplacian/Sobel sharpness ratio (invariant to flat backgrounds)
    plus structure-tensor anisotropy on strong edges so axis-aligned architecture and
    isotropic defocus are never misclassified as motion blur.
    """
    src = np.clip(rgb, 0.0, 1.0).astype(np.float32)
    h, w = src.shape[:2]
    gray = cv2.cvtColor(src, cv2.COLOR_RGB2GRAY) if src.ndim == 3 else src

    if max(h, w) > 512:
        sc = 512.0 / max(h, w)
        proxy = cv2.resize(gray, (max(32, int(w * sc)), max(32, int(h * sc))), interpolation=cv2.INTER_AREA)
    else:
        proxy = gray

    ph, pw = proxy.shape
    if ph < 24 or pw < 24:
        return {
            "blur_type": "sharp",
            "defocus_radius": 0.0,
            "motion_angle_deg": 0.0,
            "motion_length_px": 0.0,
            "anisotropy": 0.0,
            "edge_sharpness_ratio": 1.0,
            "confidence": 0.0,
        }

    # Immerkaer noise estimate so high-ISO grain does not masquerade as sharpness
    nk = np.array([[1, -2, 1], [-2, 4, -2], [1, -2, 1]], dtype=np.float32)
    noise_sigma = float(np.median(np.abs(cv2.filter2D(proxy, cv2.CV_32F, nk))) * 1.4826 / 6.0)

    gx = cv2.Sobel(proxy, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(proxy, cv2.CV_32F, 0, 1, ksize=3)
    grad_mag = np.hypot(gx, gy)
    lap_abs = np.abs(cv2.Laplacian(proxy, cv2.CV_32F))

    g_p98 = float(np.percentile(grad_mag, 98)) + 1e-5
    l_p98 = float(np.percentile(lap_abs, 98))
    edge_ratio = max(0.0, (l_p98 / g_p98) - noise_sigma * 6.0)

    # Map edge_ratio (0.06=strong defocus .. 0.48=crisp) -> defocus sigma (1.9 .. 0.5)
    est_defocus = float(np.clip(2.05 - edge_ratio * 3.4, 0.5, 2.5))

    # Structure tensor on top 15% strongest edges detects directional motion blur cleanly
    edge_cut = float(np.percentile(grad_mag, 85))
    mask = grad_mag >= max(1e-4, edge_cut)
    if np.count_nonzero(mask) > 24:
        gxm = gx[mask]
        gym = gy[mask]
    else:
        gxm = gx.ravel()
        gym = gy.ravel()
    jxx = float(np.mean(gxm * gxm))
    jyy = float(np.mean(gym * gym))
    jxy = float(np.mean(gxm * gym))

    trace = jxx + jyy + 1e-9
    det_term = math.sqrt(max(0.0, (jxx - jyy) ** 2 + 4.0 * jxy * jxy))
    lam1 = 0.5 * (trace + det_term)
    lam2 = max(1e-9, 0.5 * (trace - det_term))
    st_aniso = float((lam1 - lam2) / (lam1 + lam2))

    # Minimum-eigenvalue eigenvector points along the motion-blur smear direction
    grad_dom_rad = 0.5 * math.atan2(2.0 * jxy, jxx - jyy)
    motion_deg = math.degrees(grad_dom_rad + math.pi * 0.5)
    while motion_deg > 90.0:
        motion_deg -= 180.0
    while motion_deg < -90.0:
        motion_deg += 180.0

    # Directional motion blur: soft edges AND strong gradient anisotropy
    if edge_ratio < 0.36 and st_aniso >= 0.45:
        est_len = float(np.clip(3.0 + (0.40 - edge_ratio) * 32.0, 3.0, 13.0))
        return {
            "blur_type": "motion",
            "defocus_radius": round(est_defocus, 2),
            "motion_angle_deg": round(motion_deg, 1),
            "motion_length_px": round(est_len, 1),
            "anisotropy": round(st_aniso, 3),
            "edge_sharpness_ratio": round(edge_ratio, 3),
            "confidence": round(min(1.0, st_aniso * 1.1), 2),
        }

    # Isotropic lens defocus
    if edge_ratio < 0.34:
        return {
            "blur_type": "defocus",
            "defocus_radius": round(est_defocus, 2),
            "motion_angle_deg": 0.0,
            "motion_length_px": 0.0,
            "anisotropy": round(st_aniso, 3),
            "edge_sharpness_ratio": round(edge_ratio, 3),
            "confidence": round(min(1.0, (0.38 - edge_ratio) * 3.0), 2),
        }

    return {
        "blur_type": "sharp",
        "defocus_radius": round(est_defocus, 2),
        "motion_angle_deg": 0.0,
        "motion_length_px": 0.0,
        "anisotropy": round(st_aniso, 3),
        "edge_sharpness_ratio": round(edge_ratio, 3),
        "confidence": round(min(1.0, (edge_ratio - 0.30) * 3.2), 2),
    }

"""Disjoint sealed held-out fixtures for Fovara optical sharpening RSI audit."""

from __future__ import annotations

import math
import cv2
import numpy as np


def _motion_kernel(length: int, angle_deg: float) -> np.ndarray:
    k = max(3, int(length) | 1)
    canvas = np.zeros((k, k), dtype=np.float32)
    c = k // 2
    rad = math.radians(angle_deg)
    dx = math.cos(rad) * (k - 1) * 0.45
    dy = math.sin(rad) * (k - 1) * 0.45
    cv2.line(
        canvas,
        (int(round(c - dx)), int(round(c - dy))),
        (int(round(c + dx)), int(round(c + dy))),
        1.0,
        1,
        cv2.LINE_AA,
    )
    return canvas / max(1e-6, float(canvas.sum()))


def build_held_out_fixtures(seed: int = 0) -> dict[str, dict]:
    rng = np.random.default_rng(9000 + seed)

    # ho_defocus_19: concentric botanical rings + radial spokes
    h, w = 384, 384
    y, x = np.mgrid[0:h, 0:w].astype(np.float32)
    r = np.hypot(x - w / 2, y - h / 2)
    ang = np.arctan2(y - h / 2, x - w / 2)
    ring = 0.5 + 0.36 * np.sin(r * 0.38) * np.cos(ang * 6.0)
    ho_def_gt = np.stack([ring * 0.92, ring * 1.0, ring * 0.85], axis=-1).clip(0.05, 0.95).astype(np.float32)
    ho_def_in = np.clip(
        cv2.GaussianBlur(ho_def_gt, (0, 0), sigmaX=1.9) + rng.normal(0.0, 0.003, ho_def_gt.shape).astype(np.float32),
        0.0,
        1.0,
    )

    # ho_motion_m37: facade grid blurred at -37 deg, length 9
    mot_gt = np.full((384, 384, 3), 0.72, dtype=np.float32)
    for gx in range(32, 352, 48):
        for gy in range(32, 352, 48):
            cv2.rectangle(mot_gt, (gx, gy), (gx + 32, gy + 32), (0.16, 0.22, 0.32), -1)
            cv2.circle(mot_gt, (gx + 16, gy + 16), 8, (0.90, 0.84, 0.70), -1)
    ho_mot_in = np.clip(
        cv2.filter2D(mot_gt, -1, _motion_kernel(9, -37.0), borderType=cv2.BORDER_REFLECT_101)
        + rng.normal(0.0, 0.003, mot_gt.shape).astype(np.float32),
        0.0,
        1.0,
    )

    # ho_iso8000: severe noise sigma=15/255 with crisp silhouette
    iso_clean = np.full((320, 320, 3), (0.28, 0.34, 0.42), dtype=np.float32)
    cv2.circle(iso_clean, (160, 225), 62, (0.85, 0.76, 0.64), -1)
    ho_iso_in = np.clip(iso_clean + rng.normal(0.0, 15.0 / 255.0, iso_clean.shape).astype(np.float32), 0.0, 1.0)

    # ho_serif_edge: high-contrast diagonal backlit serif typography
    serif_gt = np.full((320, 480, 3), 240, dtype=np.uint8)
    cv2.putText(serif_gt, "ARCHIVAL PRINT", (34, 118), cv2.FONT_HERSHEY_COMPLEX, 1.25, (14, 16, 20), 2, cv2.LINE_AA)
    cv2.putText(serif_gt, "Detail test 1968", (34, 212), cv2.FONT_HERSHEY_COMPLEX, 1.05, (20, 22, 26), 1, cv2.LINE_AA)
    ho_serif_gt = serif_gt.astype(np.float32) / 255.0
    ho_serif_in = cv2.GaussianBlur(ho_serif_gt, (0, 0), sigmaX=1.3)

    # ho_foliage_micro: diagonal multi-frequency texture
    fol = 0.46 + 0.16 * np.sin((x + y) * 0.52) + 0.12 * np.cos((x - y) * 0.44)
    ho_fol_gt = np.stack([fol * 0.72, fol * 1.05, fol * 0.68], axis=-1).clip(0.05, 0.95).astype(np.float32)
    ho_fol_in = cv2.GaussianBlur(ho_fol_gt, (0, 0), sigmaX=1.25)

    # ho_color_chart: sharp saturated boundary test
    ho_cc_gt = np.full((256, 256, 3), (0.90, 0.90, 0.90), dtype=np.float32)
    cv2.rectangle(ho_cc_gt, (32, 32), (128, 224), (0.88, 0.24, 0.62), -1)
    cv2.rectangle(ho_cc_gt, (128, 32), (224, 224), (0.14, 0.72, 0.80), -1)
    ho_cc_in = cv2.GaussianBlur(ho_cc_gt, (0, 0), sigmaX=1.2)

    return {
        "ho_defocus_19": {"input": ho_def_in, "gt": ho_def_gt, "blur_radius": 1.9},
        "ho_motion_m37": {"input": ho_mot_in, "gt": ho_mot_gt, "angle": -37.0, "length": 9.0},
        "ho_iso8000": {"input": ho_iso_in, "clean": iso_clean},
        "ho_serif_edge": {"input": ho_serif_in, "gt": ho_serif_gt},
        "ho_foliage_micro": {"input": ho_fol_in, "gt": ho_fol_gt},
        "ho_color_chart": {"input": ho_cc_in, "gt": ho_cc_gt},
    }

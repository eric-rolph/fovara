"""Deterministic dev fixtures for Fovara optical sharpening RSI benchmark."""

from __future__ import annotations

import math
import cv2
import numpy as np


def make_motion_kernel(length: int, angle_deg: float) -> np.ndarray:
    k = max(3, int(length) | 1)
    canvas = np.zeros((k, k), dtype=np.float32)
    c = k // 2
    rad = math.radians(angle_deg)
    dx = math.cos(rad) * (k - 1) * 0.45
    dy = math.sin(rad) * (k - 1) * 0.45
    p1 = (int(round(c - dx)), int(round(c - dy)))
    p2 = (int(round(c + dx)), int(round(c + dy)))
    cv2.line(canvas, p1, p2, 1.0, 1, cv2.LINE_AA)
    s = float(canvas.sum())
    if s < 1e-6:
        canvas[c, c] = 1.0
        s = 1.0
    return canvas / s


def _make_portrait_like(h: int = 384, w: int = 384) -> np.ndarray:
    y, x = np.mgrid[0:h, 0:w].astype(np.float32)
    bg = np.stack([
        0.18 + 0.14 * (y / h),
        0.22 + 0.16 * (x / w),
        0.30 + 0.12 * (1.0 - y / h),
    ], axis=-1)
    img = bg.copy()
    # Soft studio shoulders + face oval + eyes + brows + hair strands
    cv2.ellipse(img, (w // 2, int(h * 0.88)), (120, 95), 0, 0, 360, (0.16, 0.20, 0.28), -1)
    cv2.ellipse(img, (w // 2, int(h * 0.44)), (78, 102), 0, 0, 360, (0.78, 0.62, 0.50), -1)
    # Eyes with crisp specular catchlights
    for ex in (w // 2 - 28, w // 2 + 28):
        cv2.ellipse(img, (ex, int(h * 0.41)), (13, 8), 0, 0, 360, (0.94, 0.94, 0.95), -1)
        cv2.circle(img, (ex, int(h * 0.41)), 6, (0.18, 0.26, 0.22), -1)
        cv2.circle(img, (ex, int(h * 0.41)), 3, (0.04, 0.04, 0.05), -1)
        cv2.circle(img, (ex - 2, int(h * 0.41) - 2), 1, (1.0, 1.0, 1.0), -1)
        cv2.ellipse(img, (ex, int(h * 0.365)), (17, 4), 0, 190, 350, (0.18, 0.12, 0.08), 2)
    # Lips & nose bridge
    cv2.line(img, (w // 2, int(h * 0.41)), (w // 2, int(h * 0.50)), (0.64, 0.48, 0.38), 2)
    cv2.ellipse(img, (w // 2, int(h * 0.57)), (22, 8), 0, 0, 180, (0.68, 0.34, 0.34), -1)
    # Fine hair lines for micro-contrast recovery
    for off in range(-68, 72, 6):
        cv2.line(img, (w // 2 + off, int(h * 0.14)), (w // 2 + int(off * 1.15), int(h * 0.32)), (0.18, 0.13, 0.09), 1)
    return np.ascontiguousarray(np.clip(img, 0.0, 1.0), dtype=np.float32)


def _make_architecture(h: int = 384, w: int = 384) -> np.ndarray:
    img = np.full((h, w, 3), (0.68, 0.78, 0.88), dtype=np.float32)
    # High-contrast backlit roofline + window mullions
    cv2.rectangle(img, (40, 120), (340, 360), (0.14, 0.16, 0.20), -1)
    for row in range(140, 340, 36):
        for col in range(62, 325, 42):
            cv2.rectangle(img, (col, row), (col + 26, row + 24), (0.86, 0.88, 0.90), -1)
            cv2.line(img, (col + 13, row), (col + 13, row + 24), (0.16, 0.18, 0.22), 2)
            cv2.line(img, (col, row + 12), (col + 26, row + 12), (0.16, 0.18, 0.22), 2)
    # Crisp brick-like micro lines
    for ry in range(125, 360, 8):
        cv2.line(img, (40, ry), (340, ry), (0.20, 0.22, 0.26), 1)
    return np.ascontiguousarray(np.clip(img, 0.0, 1.0), dtype=np.float32)


def _make_micro_texture(h: int = 384, w: int = 384) -> np.ndarray:
    y, x = np.mgrid[0:h, 0:w].astype(np.float32)
    base = 0.48 + 0.14 * np.sin(x * 0.42 + 0.4 * np.sin(y * 0.12)) + 0.12 * np.cos(y * 0.37)
    fine = 0.08 * np.sin(x * 1.15) * np.cos(y * 1.05)
    g = np.clip(base + fine, 0.05, 0.95)
    img = np.stack([g * 0.96, g * 1.02, g * 0.88], axis=-1)
    return np.ascontiguousarray(img, dtype=np.float32)


def _make_chroma_edges(h: int = 320, w: int = 320) -> np.ndarray:
    img = np.full((h, w, 3), (0.82, 0.66, 0.54), dtype=np.float32)  # warm skin-like base
    colors = [
        (0.88, 0.18, 0.18),
        (0.16, 0.66, 0.26),
        (0.18, 0.36, 0.86),
        (0.92, 0.78, 0.16),
    ]
    for i, c in enumerate(colors):
        x0 = 28 + i * 68
        cv2.rectangle(img, (x0, 60), (x0 + 52, 260), c, -1)
    return np.ascontiguousarray(img, dtype=np.float32)


def _make_typography(h: int = 320, w: int = 480) -> np.ndarray:
    u8 = np.full((h, w, 3), 246, dtype=np.uint8)
    cv2.putText(u8, "FOVARA OPTICS BENCH", (28, 72), cv2.FONT_HERSHEY_SIMPLEX, 1.05, (20, 24, 30), 2, cv2.LINE_AA)
    cv2.putText(u8, "Halo-free luminance sharpening", (28, 134), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (32, 38, 48), 2, cv2.LINE_AA)
    cv2.putText(u8, "0123456789 ABCDEFGH abcdefgh", (28, 198), cv2.FONT_HERSHEY_COMPLEX, 0.72, (18, 22, 28), 1, cv2.LINE_AA)
    cv2.putText(u8, "Fine detail: 1/250s f/2.8 ISO 400", (28, 256), cv2.FONT_HERSHEY_SIMPLEX, 0.68, (40, 44, 52), 1, cv2.LINE_AA)
    return u8.astype(np.float32) / 255.0


def build_dev_fixtures(seed: int = 0) -> dict[str, dict]:
    rng = np.random.default_rng(1000 + seed)

    portrait_gt = _make_portrait_like()
    portrait_blur = cv2.GaussianBlur(portrait_gt, (0, 0), sigmaX=1.55)
    portrait_in = np.clip(portrait_blur + rng.normal(0.0, 0.004, portrait_gt.shape).astype(np.float32), 0.0, 1.0)

    arch_gt = _make_architecture()
    k_motion = make_motion_kernel(7, 25.0)
    arch_blur = cv2.filter2D(arch_gt, -1, k_motion, borderType=cv2.BORDER_REFLECT_101)
    arch_in = np.clip(arch_blur + rng.normal(0.0, 0.003, arch_gt.shape).astype(np.float32), 0.0, 1.0)

    # Hard backlit high-contrast edge for halo testing
    edge_in = np.zeros((320, 320, 3), dtype=np.float32)
    edge_in[:, 160:, :] = 0.88
    edge_in[:, :160, :] = 0.12
    edge_in = cv2.GaussianBlur(edge_in, (0, 0), sigmaX=1.1)

    # High-ISO noisy image with flat sky region (y < 140) and sharp tower (y >= 160)
    iso_clean = np.full((320, 320, 3), (0.34, 0.48, 0.68), dtype=np.float32)
    cv2.rectangle(iso_clean, (110, 165), (210, 310), (0.14, 0.14, 0.16), -1)
    cv2.rectangle(iso_clean, (135, 190), (185, 235), (0.86, 0.82, 0.72), -1)
    iso_in = np.clip(iso_clean + rng.normal(0.0, 12.0 / 255.0, iso_clean.shape).astype(np.float32), 0.0, 1.0)

    micro_gt = _make_micro_texture()
    micro_in = cv2.GaussianBlur(micro_gt, (0, 0), sigmaX=1.15)

    chroma_gt = _make_chroma_edges()
    chroma_in = cv2.GaussianBlur(chroma_gt, (0, 0), sigmaX=1.1)

    typo_gt = _make_typography()
    typo_in = cv2.GaussianBlur(typo_gt, (0, 0), sigmaX=1.2)

    blind_gt = _make_architecture(320, 320)
    blind_in = np.clip(
        cv2.GaussianBlur(blind_gt, (0, 0), sigmaX=1.65)
        + rng.normal(0.0, 0.004, blind_gt.shape).astype(np.float32),
        0.0,
        1.0,
    )

    prod_1024 = cv2.resize(_make_portrait_like(512, 512), (1024, 768), interpolation=cv2.INTER_CUBIC)
    prod_1024 = cv2.GaussianBlur(prod_1024, (0, 0), sigmaX=1.35)

    return {
        "defocus_portrait": {"input": portrait_in, "gt": portrait_gt, "blur_radius": 1.55},
        "motion_shake": {"input": arch_in, "gt": arch_gt, "angle": 25.0, "length": 7.0},
        "backlit_edge": {"input": edge_in},
        "high_iso_noisy": {"input": iso_in, "clean": iso_clean},
        "micro_detail": {"input": micro_in, "gt": micro_gt},
        "chroma_edges": {"input": chroma_in, "gt": chroma_gt},
        "typography_doc": {"input": typo_in, "gt": typo_gt},
        "blind_blur": {"input": blind_in, "gt": blind_gt},
        "prod_1024x768": {"input": prod_1024},
    }

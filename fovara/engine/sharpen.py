from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np


@dataclass
class SharpenOptions:
    deblur_mode: str = "off"  # "off" | "auto" | "defocus" | "motion"
    deblur_radius: float = 1.4
    deblur_angle: float = 0.0
    deblur_iterations: int = 8
    sharpen_amount: float = 0.0
    sharpen_radius: float = 1.1
    micro_detail: float = 0.0
    clarity: float = 0.0
    edge_masking: float = 0.0
    halo_guard: float = 0.0
    luminance_only: bool = True


def _estimate_noise_sigma(l01: np.ndarray) -> float:
    """Fast Immerkaer noise sigma estimate on luminance in [0, 1]."""
    h, w = l01.shape
    if h < 16 or w < 16:
        return 0.0
    kernel = np.array([[1, -2, 1], [-2, 4, -2], [1, -2, 1]], dtype=np.float32)
    conv = cv2.filter2D(l01, cv2.CV_32F, kernel, borderType=cv2.BORDER_REFLECT_101)
    return float(np.median(np.abs(conv)) * 1.4826 / 6.0)


def estimate_optical_blur(l01: np.ndarray, noise_sigma: float) -> tuple[float, int]:
    """Estimate effective Gaussian defocus radius (px) and safe RL iteration count.

    Uses multi-scale Laplacian / Sobel edge-spread ratio on a fast proxy slice.
    """
    h, w = l01.shape
    # Sample center/max 512px proxy for fast O(1)-capped estimation
    if max(h, w) > 512:
        sc = 512.0 / max(h, w)
        proxy = cv2.resize(l01, (max(32, int(w * sc)), max(32, int(h * sc))), interpolation=cv2.INTER_AREA)
    else:
        proxy = l01

    lap_raw = float(np.mean(np.abs(cv2.Laplacian(proxy, cv2.CV_32F))))
    blur_s = cv2.GaussianBlur(proxy, (0, 0), sigmaX=1.4)
    gx = cv2.Sobel(proxy, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(proxy, cv2.CV_32F, 0, 1, ksize=3)
    grad_raw = float(np.mean(np.hypot(gx, gy))) + 1e-5

    blur_diff = float(np.mean(np.abs(proxy - blur_s))) + 1e-5
    # Crisp images have high lap_raw / grad_raw (>0.55); blurred images drop sharply (<0.38)
    ratio = lap_raw / grad_raw
    detail_ratio = blur_diff / grad_raw

    # Subtract modest noise contribution so noisy shots aren't misread as ultra-sharp
    clean_ratio = max(0.0, ratio - noise_sigma * 14.0)
    # Map clean_ratio (0.15=soft .. 0.65=crisp) -> defocus sigma (1.65 .. 0.55)
    est_sigma = float(np.clip(1.75 - clean_ratio * 2.0 - detail_ratio * 0.45, 0.55, 1.65))
    if noise_sigma > 0.025:
        iters = 3
        est_sigma = min(est_sigma, 1.0)
    elif noise_sigma > 0.012:
        iters = 5
    else:
        iters = 7 if est_sigma >= 1.15 else 5
    return round(est_sigma, 2), iters


def build_gaussian_psf(sigma: float) -> np.ndarray:
    s = max(0.35, float(sigma))
    k = max(3, int(math.ceil(s * 5.0)) | 1)
    ax = np.arange(-(k // 2), k // 2 + 1, dtype=np.float32)
    g = np.exp(-(ax * ax) / (2.0 * s * s))
    g /= float(g.sum())
    psf = np.outer(g, g).astype(np.float32)
    psf /= float(psf.sum())
    return psf


def build_motion_psf(length: float, angle_deg: float) -> np.ndarray:
    k = max(3, int(round(length)) | 1)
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
    total = float(canvas.sum())
    if total < 1e-6:
        canvas[c, c] = 1.0
        total = 1.0
    return canvas / total


def _richardson_lucy_fast(
    l_gamma: np.ndarray,
    psf: np.ndarray | None,
    *,
    gaussian_sigma: float | None = None,
    iterations: int = 8,
    noise_sigma: float = 0.0,
) -> np.ndarray:
    """Biggs-Andrews accelerated, gently damped Richardson-Lucy on perceptual L*."""
    obs = np.clip(l_gamma, 1e-4, 1.0).astype(np.float32)
    est = obs.copy()
    prev_est = est.copy()
    eps = 1e-5
    damp_k = max(0.0, min(0.03, noise_sigma * 1.4))
    n_iter = max(1, min(20, int(iterations)))

    if gaussian_sigma is not None:
        sig = max(0.35, float(gaussian_sigma))

        def _conv(x: np.ndarray) -> np.ndarray:
            return cv2.GaussianBlur(x, (0, 0), sigmaX=sig, borderType=cv2.BORDER_REFLECT_101)

        _conv_adj = _conv
    else:
        assert psf is not None
        psf_f = psf.astype(np.float32)
        psf_flip = np.ascontiguousarray(psf_f[::-1, ::-1])

        def _conv(x: np.ndarray) -> np.ndarray:
            return cv2.filter2D(x, cv2.CV_32F, psf_f, borderType=cv2.BORDER_REFLECT_101)

        def _conv_adj(x: np.ndarray) -> np.ndarray:
            return cv2.filter2D(x, cv2.CV_32F, psf_flip, borderType=cv2.BORDER_REFLECT_101)

    for it in range(n_iter):
        if it > 0:
            beta = min(0.72, it / (it + 1.8))
            pred = np.clip(est + beta * (est - prev_est), 1e-4, 1.0)
        else:
            pred = est

        conv = _conv(pred)
        rel = obs / (conv + eps)
        if damp_k > 0.0:
            diff = rel - 1.0
            rel = 1.0 + diff * (np.abs(diff) / (np.abs(diff) + damp_k))
        update = _conv_adj(rel)
        prev_est = est
        est = np.clip(pred * update, 0.0, 1.0)

    return est


def _wiener_deconv_gauss_l(
    l01: np.ndarray,
    sigma: float,
    noise_sigma: float,
) -> np.ndarray:
    """Noise-adaptive frequency-domain Wiener deconvolution for Gaussian defocus on L*.

    Computes NSR from the measured signal variance and Immerkaer noise estimate
    (`NSR ~ k * sigma_n^2 / sigma_s^2`) with reflective padding to avoid wrap ringing.
    """
    sig = max(0.35, float(sigma))
    sig_std = max(0.05, float(np.std(l01)))
    nsr = float(np.clip(((noise_sigma / sig_std) ** 2) * 6.0, 0.0025, 0.06))
    pad = max(12, int(round(sig * 4.0)))
    padded = np.pad(np.clip(l01, 0.0, 1.0).astype(np.float32), ((pad, pad), (pad, pad)), mode="reflect")
    ph, pw = padded.shape
    fy = np.fft.fftfreq(ph)[:, None].astype(np.float32)
    fx = np.fft.rfftfreq(pw)[None, :].astype(np.float32)
    h_fft = np.exp(-2.0 * (math.pi * sig) ** 2 * (fy * fy + fx * fx)).astype(np.float32)
    g_fft = h_fft / (h_fft * h_fft + nsr)
    out = np.fft.irfft2(np.fft.rfft2(padded) * g_fft, s=(ph, pw))
    return np.clip(out[pad:-pad, pad:-pad], 0.0, 1.0).astype(np.float32)


def _compute_grad_mag(l01: np.ndarray) -> np.ndarray:
    gx = cv2.Sobel(l01, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(l01, cv2.CV_32F, 0, 1, ksize=3)
    return np.hypot(gx, gy)


def _edge_mask_from_grad(grad: np.ndarray, threshold: float, span: float) -> np.ndarray:
    mask = np.clip((grad - threshold) / max(1e-4, span), 0.0, 1.0)
    mask = cv2.GaussianBlur(mask, (0, 0), sigmaX=0.75)
    return np.clip(mask, 0.0, 1.0)


def _apply_halo_guard(
    sharpened: np.ndarray,
    reference: np.ndarray,
    strength: float,
) -> np.ndarray:
    """Overshoot-aware 3x3 local-range clamping keeping edges natural and halo-free."""
    s = float(np.clip(strength, 0.0, 1.0))
    if s <= 0.01:
        return np.clip(sharpened, 0.0, 1.0)
    k = np.ones((3, 3), dtype=np.uint8)
    loc_min = cv2.erode(reference, k, borderType=cv2.BORDER_REFLECT_101)
    loc_max = cv2.dilate(reference, k, borderType=cv2.BORDER_REFLECT_101)
    # Keep tiny perceptual cushion so edge shoulders never flatten into stairsteps while staying halo-free
    margin = (1.0 - s) * 0.14 + 0.017
    lo = loc_min - margin
    hi = loc_max + margin
    clamped = np.clip(sharpened, lo, hi)
    return np.clip(sharpened * (1.0 - s) + clamped * s, 0.0, 1.0)


def apply_optical_sharpen(
    rgb: np.ndarray,
    opts: SharpenOptions,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Round 2: CIE Lab L* 3-band multi-scale sharpening + linear-light accelerated RL
    deconvolution + automatic blur estimation + noise-adaptive edge masking + halo guard.
    """
    t0 = time.perf_counter()
    src = np.ascontiguousarray(np.clip(rgb, 0.0, 1.0), dtype=np.float32)

    if opts.luminance_only:
        lab = cv2.cvtColor(src, cv2.COLOR_RGB2Lab)
        l_ref = lab[:, :, 0] / 100.0
    else:
        lab = None
        l_ref = cv2.cvtColor(src, cv2.COLOR_RGB2GRAY)

    noise_sigma = _estimate_noise_sigma(l_ref)
    l_work = l_ref.copy()
    deblur_applied = "off"
    est_blur_radius = 0.0

    # Compute gradient magnitude once for both deconvolution gating and USM masking
    grad = _compute_grad_mag(l_ref) if (
        opts.deblur_mode != "off"
        or opts.sharpen_amount > 0.005
        or opts.micro_detail > 0.005
        or opts.clarity > 0.005
    ) else None

    # 1. Optical deconvolution pass on perceptual L* with decoupled noise-floor-only gating
    if opts.deblur_mode == "auto":
        est_blur_radius, auto_iters = estimate_optical_blur(l_ref, noise_sigma)
        l_rl = _richardson_lucy_fast(
            l_work, None, gaussian_sigma=est_blur_radius, iterations=auto_iters, noise_sigma=noise_sigma
        )
        assert grad is not None
        d_thresh = max(0.006, noise_sigma * 5.2)
        d_mask = _edge_mask_from_grad(grad, d_thresh, max(0.03, d_thresh * 1.2))
        l_work = np.clip(l_ref + (l_rl - l_ref) * d_mask, 0.0, 1.0)
        deblur_applied = "auto"
    elif opts.deblur_mode == "defocus":
        est_blur_radius = float(opts.deblur_radius)
        l_w = _wiener_deconv_gauss_l(l_work, est_blur_radius, noise_sigma)
        assert grad is not None
        d_thresh = max(0.020, noise_sigma * 5.2)
        d_mask = _edge_mask_from_grad(grad, d_thresh, max(0.022, d_thresh))
        l_work = np.clip(l_ref + (l_w - l_ref) * d_mask, 0.0, 1.0)
        deblur_applied = "defocus"
    elif opts.deblur_mode == "motion":
        psf = build_motion_psf(opts.deblur_radius, opts.deblur_angle)
        l_work = _richardson_lucy_fast(
            l_work, psf, iterations=opts.deblur_iterations, noise_sigma=noise_sigma
        )
        deblur_applied = "motion"

    # 2. 3-band multi-scale L* separation (fine micro-detail, medium edge crispness, broad clarity)
    multiscale_applied = False
    do_sharp = opts.sharpen_amount > 0.005
    do_micro = opts.micro_detail > 0.005
    do_clarity = opts.clarity > 0.005
    if do_sharp or do_micro or do_clarity:
        assert grad is not None
        noise_floor = noise_sigma * 8.5
        thresh = max(float(opts.edge_masking) * 2.2, noise_floor)
        mask = _edge_mask_from_grad(grad, thresh, max(0.045, thresh * 1.1))
        delta = np.zeros_like(l_work)
        if do_micro:
            g_fine = cv2.GaussianBlur(l_work, (0, 0), sigmaX=0.72)
            delta += (l_work - g_fine) * (float(np.clip(opts.micro_detail, 0.0, 2.0)) * 1.15)
            multiscale_applied = True
        if do_sharp:
            sig = float(np.clip(opts.sharpen_radius, 0.4, 3.0))
            g_med = cv2.GaussianBlur(l_work, (0, 0), sigmaX=sig)
            delta += (l_work - g_med) * float(np.clip(opts.sharpen_amount, 0.0, 2.0))
        if do_clarity:
            # Soft midtone-weighted broad local contrast (avoids clipping dark/white halos)
            g_broad = cv2.GaussianBlur(l_work, (0, 0), sigmaX=5.2)
            mid_w = 1.0 - np.abs(l_work - 0.5) * 1.65
            mid_w = np.clip(mid_w, 0.15, 1.0)
            delta += (l_work - g_broad) * (float(np.clip(opts.clarity, 0.0, 1.5)) * 0.42 * mid_w)
            multiscale_applied = True
        l_work = np.clip(l_work + delta * mask, 0.0, 1.0)

    # 3. Overshoot-aware local-range halo guard
    if opts.halo_guard > 0.01:
        guard_ref = l_ref if deblur_applied == "off" else l_work
        guard_strength = opts.halo_guard if deblur_applied == "off" else opts.halo_guard * 0.35
        l_work = _apply_halo_guard(l_work, guard_ref, guard_strength)

    if opts.luminance_only and lab is not None:
        lab[:, :, 0] = np.clip(l_work * 100.0, 0.0, 100.0)
        out = cv2.cvtColor(lab, cv2.COLOR_Lab2RGB)
    else:
        ratio = l_work / np.maximum(l_ref, 1e-4)
        out = src * ratio[:, :, None]

    out = np.ascontiguousarray(np.clip(out, 0.0, 1.0), dtype=np.float32)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return out, {
        "mode": "lab_optical_r7",
        "deblur_applied": deblur_applied,
        "estimated_blur_radius": est_blur_radius,
        "multiscale_applied": multiscale_applied,
        "noise_sigma": round(noise_sigma, 5),
        "elapsed_ms": round(elapsed_ms, 2),
    }

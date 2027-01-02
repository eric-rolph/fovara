from __future__ import annotations

import math
from typing import Any

import cv2
import numpy as np

from .sharpen import SharpenOptions, apply_optical_sharpen


def apply_lens_geometry(
    rgb: np.ndarray,
    alpha: np.ndarray | None = None,
    *,
    lens_distortion: float = 0.0,
    perspective_v: float = 0.0,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Correct radial barrel/pincushion lens distortion and vertical architectural keystone without black corners."""
    k = float(np.clip(lens_distortion, -1.0, 1.0)) * 0.28
    pv = float(np.clip(perspective_v, -1.0, 1.0))
    if abs(k) < 1e-3 and abs(pv) < 1e-3:
        return rgb, alpha
    h, w = rgb.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    nx = (xx / max(1.0, w - 1.0)) * 2.0 - 1.0
    ny = (yy / max(1.0, h - 1.0)) * 2.0 - 1.0

    # Gentle edge-inscribe zoom prevents corner clipping
    zoom = 1.0 / ((1.0 + max(0.0, k) * 1.4) * (1.0 + abs(pv) * 0.22))
    zx = nx * zoom
    zy = ny * zoom

    # Vertical keystone inverse warp
    denom = np.maximum(0.45, 1.0 + pv * 0.14 * zy)
    kx = zx * (1.0 + pv * 0.22 * zy)
    ky = zy / denom

    # Radial barrel/pincushion warp
    r2 = kx * kx + ky * ky
    radial = 1.0 + k * r2
    sx = ((kx * radial + 1.0) * 0.5) * max(1.0, w - 1.0)
    sy = ((ky * radial + 1.0) * 0.5) * max(1.0, h - 1.0)

    out = cv2.remap(rgb.astype(np.float32), sx, sy, interpolation=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT_101)
    out = np.ascontiguousarray(np.clip(out, 0.0, 1.0), dtype=np.float32)
    a_out = None
    if alpha is not None:
        a_out = cv2.remap(alpha.astype(np.float32), sx, sy, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0.0)
        a_out = np.ascontiguousarray(np.clip(a_out, 0.0, 1.0), dtype=np.float32)
    return out, a_out


def apply_pre_edits(
    rgb: np.ndarray,
    alpha: np.ndarray | None,
    *,
    crop: dict[str, float] | None = None,
    rotate_deg: int = 0,
    straighten_deg: float = 0.0,
    flip_h: bool = False,
    flip_v: bool = False,
    lens_distortion: float = 0.0,
    perspective_v: float = 0.0,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Apply normalized crop, 90-deg rotation, straighten angle, and flips."""
    out = rgb
    a = alpha

    if crop:
        h, w = out.shape[:2]
        x0 = int(round(max(0.0, min(0.99, float(crop.get("x", 0.0)))) * w))
        y0 = int(round(max(0.0, min(0.99, float(crop.get("y", 0.0)))) * h))
        cw = int(round(max(0.01, min(1.0, float(crop.get("w", 1.0)))) * w))
        ch = int(round(max(0.01, min(1.0, float(crop.get("h", 1.0)))) * h))
        x1 = max(x0 + 1, min(w, x0 + cw))
        y1 = max(y0 + 1, min(h, y0 + ch))
        out = np.ascontiguousarray(out[y0:y1, x0:x1, :])
        if a is not None:
            a = np.ascontiguousarray(a[y0:y1, x0:x1])

    rot = int(rotate_deg) % 360
    if rot == 90:
        out = np.ascontiguousarray(np.rot90(out, k=3))
        if a is not None:
            a = np.ascontiguousarray(np.rot90(a, k=3))
    elif rot == 180:
        out = np.ascontiguousarray(np.rot90(out, k=2))
        if a is not None:
            a = np.ascontiguousarray(np.rot90(a, k=2))
    elif rot == 270:
        out = np.ascontiguousarray(np.rot90(out, k=1))
        if a is not None:
            a = np.ascontiguousarray(np.rot90(a, k=1))

    if abs(straighten_deg) > 0.05:
        angle = max(-45.0, min(45.0, float(straighten_deg)))
        h, w = out.shape[:2]
        center = (w * 0.5, h * 0.5)
        mat = cv2.getRotationMatrix2D(center, angle, 1.0)
        out = cv2.warpAffine(out, mat, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT_101)
        if a is not None:
            a = cv2.warpAffine(a, mat, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0.0)
        # Auto-inscribed crop to remove rotated corners cleanly
        rad = math.radians(abs(angle))
        sin_a, cos_a = math.sin(rad), math.cos(rad)
        if w > h:
            w_new = int(w * cos_a - h * sin_a)
            h_new = int(h * cos_a - w * sin_a)
        else:
            w_new = int(w * cos_a - h * sin_a)
            h_new = int(h * cos_a - w * sin_a)
        if w_new > w * 0.4 and h_new > h * 0.4:
            cx, cy = w // 2, h // 2
            x0, x1 = max(0, cx - w_new // 2), min(w, cx + w_new // 2)
            y0, y1 = max(0, cy - h_new // 2), min(h, cy + h_new // 2)
            out = np.ascontiguousarray(out[y0:y1, x0:x1, :])
            if a is not None:
                a = np.ascontiguousarray(a[y0:y1, x0:x1])

    if flip_h:
        out = np.ascontiguousarray(out[:, ::-1, :])
        if a is not None:
            a = np.ascontiguousarray(a[:, ::-1])
    if flip_v:
        out = np.ascontiguousarray(out[::-1, :, :])
        if a is not None:
            a = np.ascontiguousarray(a[::-1, :])

    if abs(lens_distortion) > 0.005 or abs(perspective_v) > 0.005:
        out, a = apply_lens_geometry(out, a, lens_distortion=lens_distortion, perspective_v=perspective_v)

    return out, a


def resize_to_target(
    rgb: np.ndarray,
    alpha: np.ndarray | None,
    *,
    target_w: int,
    target_h: int,
) -> tuple[np.ndarray, np.ndarray | None]:
    h, w = rgb.shape[:2]
    tw = max(1, int(target_w))
    th = max(1, int(target_h))
    if tw == w and th == h:
        return rgb, alpha
    interp = cv2.INTER_AREA if (tw < w or th < h) else cv2.INTER_LANCZOS4
    out = cv2.resize(rgb, (tw, th), interpolation=interp)
    out = np.ascontiguousarray(np.clip(out, 0.0, 1.0), dtype=np.float32)
    a_out = None
    if alpha is not None:
        a_out = cv2.resize(alpha, (tw, th), interpolation=interp)
        a_out = np.ascontiguousarray(np.clip(a_out, 0.0, 1.0), dtype=np.float32)
    return out, a_out


def apply_color_lock(enhanced: np.ndarray, reference: np.ndarray, strength: float = 0.0) -> np.ndarray:
    """Lock per-pixel CIE Lab chroma to the Lanczos reference so small colored buttons/accents never wash out."""
    s = float(np.clip(strength, 0.0, 1.0))
    if s <= 0.01:
        return enhanced
    if reference.shape[:2] != enhanced.shape[:2]:
        ref = cv2.resize(reference, (enhanced.shape[1], enhanced.shape[0]), interpolation=cv2.INTER_LANCZOS4)
    else:
        ref = reference

    lab_e = cv2.cvtColor(enhanced.astype(np.float32), cv2.COLOR_RGB2Lab)
    lab_r = cv2.cvtColor(ref.astype(np.float32), cv2.COLOR_RGB2Lab)

    lab_m = lab_e.copy()
    # Blend per-pixel a/b chroma directly from reference while keeping crisp AI/optical L* detail
    lab_m[:, :, 1] = lab_e[:, :, 1] * (1.0 - s) + lab_r[:, :, 1] * s
    lab_m[:, :, 2] = lab_e[:, :, 2] * (1.0 - s) + lab_r[:, :, 2] * s

    # Subtle L mean match only (no variance crushing)
    l_shift = float(lab_r[:, :, 0].mean() - lab_e[:, :, 0].mean())
    lab_m[:, :, 0] = np.clip(lab_e[:, :, 0] + l_shift * s * 0.5, 0.0, 100.0)

    rgb_out = cv2.cvtColor(lab_m, cv2.COLOR_Lab2RGB)
    return np.ascontiguousarray(np.clip(rgb_out, 0.0, 1.0), dtype=np.float32)


def apply_detail_protect_mask(
    enhanced: np.ndarray,
    reference: np.ndarray,
    protect_mask_u8: np.ndarray,
) -> np.ndarray:
    """Blend crisp Lanczos reference back inside user-painted protected regions (text/logos)."""
    h, w = enhanced.shape[:2]
    m = cv2.resize(protect_mask_u8, (w, h), interpolation=cv2.INTER_LINEAR).astype(np.float32) / 255.0
    m = cv2.GaussianBlur(m, (0, 0), sigmaX=1.5)
    m = np.clip(m, 0.0, 1.0)
    if float(m.max()) <= 0.01:
        return enhanced
    ref = cv2.resize(reference, (w, h), interpolation=cv2.INTER_LANCZOS4) if reference.shape[:2] != (h, w) else reference
    a3 = m[:, :, None]
    return np.ascontiguousarray(np.clip(enhanced * (1.0 - a3) + ref * a3, 0.0, 1.0), dtype=np.float32)


def apply_white_balance(rgb: np.ndarray, temperature: float = 0.0, tint: float = 0.0) -> np.ndarray:
    """Luminance-preserving White Balance adjustment via Temperature (cool/warm) and Tint (green/magenta)."""
    t = float(np.clip(temperature, -1.0, 1.0)) * 0.25
    ti = float(np.clip(tint, -1.0, 1.0)) * 0.20
    if abs(t) < 1e-4 and abs(ti) < 1e-4:
        return rgb
    gr = 1.0 + t + 0.5 * ti
    gg = 1.0 - ti
    gb = 1.0 - t + 0.5 * ti
    norm = max(1e-4, 0.2126 * gr + 0.7152 * gg + 0.0722 * gb)
    gains = np.array([gr / norm, gg / norm, gb / norm], dtype=np.float32).reshape(1, 1, 3)
    return np.ascontiguousarray(np.clip(rgb * gains, 0.0, 1.0), dtype=np.float32)


def apply_defringe(rgb: np.ndarray, strength: float = 0.0) -> np.ndarray:
    """Edge-guided chromatic aberration suppression targeting purple/magenta and green fringes."""
    s = float(np.clip(strength, 0.0, 1.0))
    if s <= 0.005:
        return rgb
    out = rgb.astype(np.float32).copy()
    r, g, b = out[..., 0], out[..., 1], out[..., 2]
    lum = 0.2126 * r + 0.7152 * g + 0.0722 * b
    gx = cv2.Sobel(lum, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(lum, cv2.CV_32F, 0, 1, ksize=3)
    grad = np.hypot(gx, gy)
    # Dilate edge corridor by ~2px so lateral fringe pixels adjacent to dark/bright edges are caught
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    edge_d = cv2.dilate(grad, kernel)
    edge_mask = np.clip((edge_d - 0.14) / 0.36, 0.0, 1.0)
    # Suppress purple/magenta (R & B both > G) and green (G > R & B) excess on edge pixels
    purple_ex = np.maximum(0.0, np.minimum(r - g, b - g))
    green_ex = np.maximum(0.0, np.minimum(g - r, g - b))
    p_w = np.clip(purple_ex * 4.5, 0.0, 1.0) * edge_mask * s
    g_w = np.clip(green_ex * 4.5, 0.0, 1.0) * edge_mask * s
    # Desaturate only the fringe excess smoothly toward local neutral luminance
    out[..., 0] = r * (1.0 - p_w) + (lum + 0.15 * (r - lum)) * p_w
    out[..., 2] = b * (1.0 - p_w) + (lum + 0.15 * (b - lum)) * p_w
    out[..., 1] = g * (1.0 - g_w) + (lum + 0.15 * (g - lum)) * g_w
    return np.ascontiguousarray(np.clip(out, 0.0, 1.0), dtype=np.float32)


def apply_dehaze(rgb: np.ndarray, strength: float = 0.0) -> np.ndarray:
    """Fast Dark-Channel Prior atmospheric veil removal with proxy smoothing for high-res speed."""
    s = float(np.clip(strength, 0.0, 1.0))
    if s <= 0.005:
        return rgb
    h, w = rgb.shape[:2]
    scale = min(1.0, 512.0 / max(h, w))
    pw = max(16, int(round(w * scale)))
    ph = max(16, int(round(h * scale)))
    proxy = cv2.resize(rgb, (pw, ph), interpolation=cv2.INTER_AREA) if scale < 1.0 else rgb

    dark_p = np.min(proxy, axis=2)
    rad = max(3, int(round(min(pw, ph) * 0.025)))
    k = cv2.getStructuringElement(cv2.MORPH_RECT, (rad * 2 + 1, rad * 2 + 1))
    dark_eroded = cv2.erode(dark_p, k)

    # Estimate atmospheric light A from top 0.1% brightest pixels in the dark channel
    flat_dark = dark_eroded.reshape(-1)
    top_n = max(1, int(flat_dark.size * 0.001))
    top_idx = np.argpartition(flat_dark, -top_n)[-top_n:]
    flat_rgb = proxy.reshape(-1, 3)
    atm = np.clip(flat_rgb[top_idx].mean(axis=0), 0.65, 0.99).astype(np.float32)

    norm_dark_p = np.min(proxy / atm.reshape(1, 1, 3), axis=2)
    norm_dark_eroded = cv2.erode(norm_dark_p, k)
    trans_p = np.clip(1.0 - (0.85 * s) * norm_dark_eroded, 0.28, 1.0).astype(np.float32)
    trans_p = cv2.GaussianBlur(trans_p, (0, 0), sigmaX=max(1.5, rad * 0.5))

    trans = cv2.resize(trans_p, (w, h), interpolation=cv2.INTER_LINEAR) if scale < 1.0 else trans_p
    t3 = trans[:, :, None]
    a3 = atm.reshape(1, 1, 3)
    out = (rgb - a3) / t3 + a3
    return np.ascontiguousarray(np.clip(out, 0.0, 1.0), dtype=np.float32)


def estimate_auto_tone(rgb: np.ndarray) -> dict[str, float]:
    """Robust one-click darkroom estimator: white balance, exposure, shadows, highlights, contrast, dehaze, vibrance."""
    h, w = rgb.shape[:2]
    scale = min(1.0, 512.0 / max(h, w))
    proxy = (
        cv2.resize(rgb, (max(16, int(w * scale)), max(16, int(h * scale))), interpolation=cv2.INTER_AREA)
        if scale < 1.0
        else rgb
    ).astype(np.float32)

    lum = 0.2126 * proxy[..., 0] + 0.7152 * proxy[..., 1] + 0.0722 * proxy[..., 2]
    p02, p50, p98 = [float(x) for x in np.percentile(lum, [2.0, 50.0, 98.0])]

    # Neutral midtone subset for color cast estimation (avoid clipped blacks/whites)
    mid_mask = (lum > 0.12) & (lum < 0.88)
    if int(mid_mask.sum()) > 100:
        mr = float(proxy[..., 0][mid_mask].mean())
        mg = float(proxy[..., 1][mid_mask].mean())
        mb = float(proxy[..., 2][mid_mask].mean())
    else:
        mr, mg, mb = float(proxy[..., 0].mean()), float(proxy[..., 1].mean()), float(proxy[..., 2].mean())
    m_avg = max(1e-4, (mr + mg + mb) / 3.0)
    # Dampened Gray-World correction (45% strength so intentional golden hour stays warm)
    temp_est = float(np.clip(((mb - mr) / m_avg) * 0.55, -0.45, 0.45))
    tint_est = float(np.clip(((mg - 0.5 * (mr + mb)) / m_avg) * 0.55, -0.45, 0.45))

    # Exposure & tonal recovery bounded safely
    exp_est = float(np.clip(np.log2(0.46 / max(0.08, p50)) * 0.45, -0.65, 0.75)) if abs(p50 - 0.46) > 0.06 else 0.0
    if p98 > 0.94 and exp_est > 0.0:
        exp_est *= max(0.25, 1.0 - (p98 - 0.92) * 8.0)
    shadows_est = float(np.clip((0.10 - p02) * 3.2, -0.35, 0.55)) if p02 < 0.10 else 0.0
    highlights_est = float(np.clip((0.92 - p98) * 3.5, -0.55, 0.25)) if p98 > 0.90 else 0.0

    # Haze index from dark channel median
    dark = np.min(proxy, axis=2)
    haze_raw = float(np.percentile(dark, 50))
    dehaze_est = float(np.clip((haze_raw - 0.16) * 1.15, 0.0, 0.45)) if haze_raw > 0.18 else 0.0

    dyn_range = max(0.0, p98 - p02)
    contrast_est = float(np.clip((0.76 - dyn_range) * 0.45, -0.10, 0.25)) if dyn_range < 0.74 else 0.0

    sat = (proxy.max(axis=2) - proxy.min(axis=2))
    mean_sat = float(sat.mean())
    vibrance_est = float(np.clip((0.28 - mean_sat) * 0.85, 0.0, 0.25)) if mean_sat < 0.26 else 0.0

    return {
        "temperature": round(temp_est, 2),
        "tint": round(tint_est, 2),
        "exposure": round(exp_est, 2),
        "shadows": round(shadows_est, 2),
        "highlights": round(highlights_est, 2),
        "contrast": round(contrast_est, 2),
        "dehaze": round(dehaze_est, 2),
        "vibrance": round(vibrance_est, 2),
    }


def eval_tone_curve_lut(points: list[list[float]] | list[tuple[float, float]] | None) -> np.ndarray | None:
    """Evaluate a smooth monotone-cubic (Fritsch-Carlson) 256-entry LUT in [0, 1]."""
    if not points or len(points) < 2:
        return None
    pts = sorted(
        [(float(np.clip(p[0], 0.0, 1.0)), float(np.clip(p[1], 0.0, 1.0))) for p in points if len(p) >= 2],
        key=lambda p: p[0],
    )
    # Deduplicate close x coordinates
    dedup: list[tuple[float, float]] = []
    for x, y in pts:
        if dedup and abs(x - dedup[-1][0]) < 1e-4:
            dedup[-1] = (x, y)
        else:
            dedup.append((x, y))
    if len(dedup) < 2:
        return None
    if dedup[0][0] > 0.0:
        dedup.insert(0, (0.0, dedup[0][1]))
    if dedup[-1][0] < 1.0:
        dedup.append((1.0, dedup[-1][1]))

    xs = np.array([p[0] for p in dedup], dtype=np.float64)
    ys = np.array([p[1] for p in dedup], dtype=np.float64)
    n = len(xs)
    dx = np.diff(xs)
    dy = np.diff(ys)
    m = dy / np.maximum(dx, 1e-6)

    tangents = np.zeros(n, dtype=np.float64)
    tangents[0] = m[0]
    tangents[-1] = m[-1]
    for i in range(1, n - 1):
        if m[i - 1] * m[i] <= 0.0:
            tangents[i] = 0.0
        else:
            tangents[i] = 0.5 * (m[i - 1] + m[i])

    for i in range(n - 1):
        if abs(m[i]) < 1e-9:
            tangents[i] = 0.0
            tangents[i + 1] = 0.0
        else:
            a = tangents[i] / m[i]
            b = tangents[i + 1] / m[i]
            s = a * a + b * b
            if s > 9.0:
                t = 3.0 / math.sqrt(s)
                tangents[i] = t * a * m[i]
                tangents[i + 1] = t * b * m[i]

    grid = np.linspace(0.0, 1.0, 256, dtype=np.float64)
    lut = np.empty(256, dtype=np.float32)
    seg = 0
    for idx, x in enumerate(grid):
        while seg < n - 2 and x > xs[seg + 1]:
            seg += 1
        h = max(dx[seg], 1e-6)
        u = (x - xs[seg]) / h
        u2 = u * u
        u3 = u2 * u
        h00 = 2.0 * u3 - 3.0 * u2 + 1.0
        h10 = u3 - 2.0 * u2 + u
        h01 = -2.0 * u3 + 3.0 * u2
        h11 = u3 - u2
        y = h00 * ys[seg] + h10 * h * tangents[seg] + h01 * ys[seg + 1] + h11 * h * tangents[seg + 1]
        lut[idx] = float(np.clip(y, 0.0, 1.0))

    if float(np.max(np.abs(lut - grid.astype(np.float32)))) < 1e-3:
        return None
    return lut


def apply_tone_curve(
    rgb: np.ndarray,
    points: list[list[float]] | list[tuple[float, float]] | None,
    r_points: list[list[float]] | list[tuple[float, float]] | None = None,
    g_points: list[list[float]] | list[tuple[float, float]] | None = None,
    b_points: list[list[float]] | list[tuple[float, float]] | None = None,
) -> np.ndarray:
    """Apply monotone-cubic Master + optional per-channel R/G/B tone curves via 256-entry LUTs."""
    out = np.clip(rgb.astype(np.float32), 0.0, 1.0)
    touched = False
    lut_m = eval_tone_curve_lut(points)
    if lut_m is not None:
        s = out * 255.0
        i0 = np.floor(s).astype(np.int32)
        i1 = np.minimum(i0 + 1, 255)
        f = s - i0
        out = lut_m[i0] * (1.0 - f) + lut_m[i1] * f
        touched = True
    for ch, ch_pts in enumerate((r_points, g_points, b_points)):
        lut_c = eval_tone_curve_lut(ch_pts)
        if lut_c is not None:
            sc = np.clip(out[..., ch], 0.0, 1.0) * 255.0
            i0 = np.floor(sc).astype(np.int32)
            i1 = np.minimum(i0 + 1, 255)
            f = sc - i0
            out[..., ch] = lut_c[i0] * (1.0 - f) + lut_c[i1] * f
            touched = True
    if not touched:
        return rgb
    return np.ascontiguousarray(np.clip(out, 0.0, 1.0), dtype=np.float32)


def apply_halation_bloom(rgb: np.ndarray, halation: float = 0.0, bloom: float = 0.0) -> np.ndarray:
    """35mm crimson-orange film base halation and soft optical highlight bloom (screen-blended)."""
    ha = float(np.clip(halation, 0.0, 1.0))
    bl = float(np.clip(bloom, 0.0, 1.0))
    if ha <= 0.005 and bl <= 0.005:
        return rgb
    out = np.clip(rgb.astype(np.float32), 0.0, 1.0)
    h, w = out.shape[:2]
    lum = 0.2126 * out[..., 0] + 0.7152 * out[..., 1] + 0.0722 * out[..., 2]
    ex = np.power(np.clip((lum - 0.68) / 0.30, 0.0, 1.0), 1.5)[:, :, None]
    src_hi = out * ex
    glow = np.zeros_like(out)
    if ha > 0.005:
        sig_h = max(2.0, min(w, h) * 0.008)
        h_blur = cv2.GaussianBlur(src_hi, (0, 0), sigmaX=sig_h, borderType=cv2.BORDER_REFLECT_101)
        tint_h = np.array([1.0, 0.24, 0.06], dtype=np.float32).reshape(1, 1, 3)
        glow += h_blur * tint_h * (ha * 0.85)
    if bl > 0.005:
        sig_b = max(4.0, min(w, h) * 0.016)
        b_blur = cv2.GaussianBlur(src_hi, (0, 0), sigmaX=sig_b, borderType=cv2.BORDER_REFLECT_101)
        tint_b = np.array([1.0, 0.98, 0.95], dtype=np.float32).reshape(1, 1, 3)
        glow += b_blur * tint_b * (bl * 0.62)
    glow = np.clip(glow, 0.0, 1.0)
    screened = 1.0 - (1.0 - out) * (1.0 - glow)
    return np.ascontiguousarray(np.clip(screened, 0.0, 1.0), dtype=np.float32)


def parse_cube_lut(text: str, name: str = "Custom LUT") -> dict[str, Any]:
    """Parse an Adobe/DaVinci `.cube` 3D LUT file into a serializable dict."""
    size = 0
    vals: list[float] = []
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        up = line.upper()
        if up.startswith("TITLE"):
            name = line.split(None, 1)[1].strip().strip('"') if len(line.split(None, 1)) > 1 else name
            continue
        if up.startswith("LUT_3D_SIZE"):
            size = int(line.split()[1])
            continue
        if up.startswith(("DOMAIN_", "LUT_1D_", "LUT_3D_INPUT_RANGE")):
            continue
        parts = line.split()
        if len(parts) >= 3:
            vals.extend([float(parts[0]), float(parts[1]), float(parts[2])])
    if size < 2 or len(vals) != size * size * size * 3:
        raise ValueError(f"Invalid .cube LUT: size={size}, triplets={len(vals)//3}")
    return {"name": name, "size": size, "data": [float(np.clip(v, 0.0, 1.0)) for v in vals]}


def apply_lut3d(rgb: np.ndarray, lut3d: dict[str, Any] | None, strength: float = 0.0) -> np.ndarray:
    """Vectorized trilinear 3D LUT lookup in standard R-fastest `.cube` order."""
    s = float(np.clip(strength, 0.0, 1.0))
    if not lut3d or s <= 0.005:
        return rgb
    size = int(lut3d.get("size") or 0)
    raw = lut3d.get("data")
    if size < 2 or not raw or len(raw) != size * size * size * 3:
        return rgb
    table = np.asarray(raw, dtype=np.float32).reshape(size, size, size, 3)  # [b, g, r, c]
    out = np.clip(rgb.astype(np.float32), 0.0, 1.0)
    max_i = size - 1
    rf = out[..., 0] * max_i
    gf = out[..., 1] * max_i
    bf = out[..., 2] * max_i
    r0 = np.floor(rf).astype(np.int32)
    g0 = np.floor(gf).astype(np.int32)
    b0 = np.floor(bf).astype(np.int32)
    r1 = np.minimum(r0 + 1, max_i)
    g1 = np.minimum(g0 + 1, max_i)
    b1 = np.minimum(b0 + 1, max_i)
    tr = (rf - r0)[..., None]
    tg = (gf - g0)[..., None]
    tb = (bf - b0)[..., None]

    c000 = table[b0, g0, r0]
    c100 = table[b0, g0, r1]
    c010 = table[b0, g1, r0]
    c110 = table[b0, g1, r1]
    c001 = table[b1, g0, r0]
    c101 = table[b1, g0, r1]
    c011 = table[b1, g1, r0]
    c111 = table[b1, g1, r1]

    c00 = c000 * (1.0 - tr) + c100 * tr
    c10 = c010 * (1.0 - tr) + c110 * tr
    c01 = c001 * (1.0 - tr) + c101 * tr
    c11 = c011 * (1.0 - tr) + c111 * tr
    c0 = c00 * (1.0 - tg) + c10 * tg
    c1 = c01 * (1.0 - tg) + c11 * tg
    mapped = np.clip(c0 * (1.0 - tb) + c1 * tb, 0.0, 1.0)
    return np.ascontiguousarray(np.clip(out * (1.0 - s) + mapped * s, 0.0, 1.0), dtype=np.float32)


def _hue_to_rgb(hue_deg: float) -> np.ndarray:
    h = (float(hue_deg) % 360.0) / 60.0
    c = 1.0
    x = c * (1.0 - abs((h % 2.0) - 1.0))
    if h < 1.0:
        return np.array([c, x, 0.0], dtype=np.float32)
    if h < 2.0:
        return np.array([x, c, 0.0], dtype=np.float32)
    if h < 3.0:
        return np.array([0.0, c, x], dtype=np.float32)
    if h < 4.0:
        return np.array([0.0, x, c], dtype=np.float32)
    if h < 5.0:
        return np.array([x, 0.0, c], dtype=np.float32)
    return np.array([c, 0.0, x], dtype=np.float32)


def apply_optical_denoise(
    rgb: np.ndarray,
    denoise_luma: float = 0.0,
    denoise_chroma: float = 0.0,
) -> np.ndarray:
    """Edge-preserving bilateral YCrCb denoising that removes color speckle and flat grain before sharpening."""
    sl = float(np.clip(denoise_luma, 0.0, 1.0))
    sc = float(np.clip(denoise_chroma, 0.0, 1.0))
    if sl <= 0.005 and sc <= 0.005:
        return rgb
    ycc = cv2.cvtColor(np.clip(rgb, 0.0, 1.0).astype(np.float32), cv2.COLOR_RGB2YCrCb)
    if sc > 0.005:
        sig_c = 0.04 + 0.22 * sc
        cr_f = cv2.bilateralFilter(ycc[..., 1], d=5, sigmaColor=sig_c, sigmaSpace=2.5)
        cb_f = cv2.bilateralFilter(ycc[..., 2], d=5, sigmaColor=sig_c, sigmaSpace=2.5)
        ycc[..., 1] = ycc[..., 1] * (1.0 - sc) + cr_f * sc
        ycc[..., 2] = ycc[..., 2] * (1.0 - sc) + cb_f * sc
    if sl > 0.005:
        sig_l = 0.02 + 0.10 * sl
        y_f = cv2.bilateralFilter(ycc[..., 0], d=5, sigmaColor=sig_l, sigmaSpace=1.8)
        w_l = sl * 0.85
        ycc[..., 0] = ycc[..., 0] * (1.0 - w_l) + y_f * w_l
    out = cv2.cvtColor(ycc, cv2.COLOR_YCrCb2RGB)
    return np.ascontiguousarray(np.clip(out, 0.0, 1.0), dtype=np.float32)


def apply_split_toning(
    rgb: np.ndarray,
    shadow_hue: float = 215.0,
    shadow_sat: float = 0.0,
    highlight_hue: float = 38.0,
    highlight_sat: float = 0.0,
) -> np.ndarray:
    """3-way luminance-masked split toning that protects pure blacks and pure whites from clipping."""
    ss = float(np.clip(shadow_sat, 0.0, 1.0))
    hs = float(np.clip(highlight_sat, 0.0, 1.0))
    if ss <= 0.005 and hs <= 0.005:
        return rgb
    out = np.clip(rgb.astype(np.float32), 0.0, 1.0)
    lum = 0.2126 * out[..., 0:1] + 0.7152 * out[..., 1:2] + 0.0722 * out[..., 2:3]
    delta = np.zeros_like(out)
    if ss > 0.005:
        sh_tint = (_hue_to_rgb(shadow_hue) - 0.5).reshape(1, 1, 3)
        w_sh = np.power(np.clip(1.0 - lum, 0.0, 1.0), 1.8) * (1.0 - np.power(np.clip(1.0 - lum, 0.0, 1.0), 4.0))
        delta += sh_tint * (0.26 * ss) * w_sh
    if hs > 0.005:
        hi_tint = (_hue_to_rgb(highlight_hue) - 0.5).reshape(1, 1, 3)
        w_hi = np.power(np.clip(lum, 0.0, 1.0), 1.8) * (1.0 - np.power(np.clip(lum, 0.0, 1.0), 4.0))
        delta += hi_tint * (0.26 * hs) * w_hi
    return np.ascontiguousarray(np.clip(out + delta, 0.0, 1.0), dtype=np.float32)


def _sym_mat_power(mat: np.ndarray, power: float, eig_floor: float = 1.0) -> np.ndarray:
    """Compute symmetric matrix power M^power via stable eigendecomposition."""
    sym = 0.5 * (mat + mat.T)
    vals, vecs = np.linalg.eigh(sym)
    vals = np.maximum(vals, eig_floor)
    return (vecs * np.power(vals, power)) @ vecs.T


def _compute_mkl_matrix_3x3(cov_src: np.ndarray, cov_ref: np.ndarray) -> np.ndarray:
    """Compute Monge-Kantorovich Linear (MKL) optimal transport 3x3 matrix in CIE Lab."""
    eps = 1.0
    cs = 0.5 * (cov_src + cov_src.T) + np.eye(3, dtype=np.float64) * eps
    cr = 0.5 * (cov_ref + cov_ref.T) + np.eye(3, dtype=np.float64) * eps
    cs_sqrt = _sym_mat_power(cs, 0.5, eig_floor=0.25)
    cs_inv_sqrt = _sym_mat_power(cs, -0.5, eig_floor=0.25)
    mid = cs_sqrt @ cr @ cs_sqrt
    mid_sqrt = _sym_mat_power(mid, 0.5, eig_floor=0.25)
    t_mat = cs_inv_sqrt @ mid_sqrt @ cs_inv_sqrt
    # Guard against extreme amplification on near-monochrome sources
    t_mat = np.clip(t_mat, -2.2, 2.2)
    return t_mat.astype(np.float32)


def compute_lab_color_profile(rgb: np.ndarray, name: str = "Reference") -> dict[str, Any]:
    """Compute a compact, serializable CIE Lab mean/std + 3x3 covariance signature for MKL color matching."""
    h, w = rgb.shape[:2]
    sc = min(1.0, 512.0 / max(1, max(h, w)))
    proxy = cv2.resize(rgb, (max(8, int(w * sc)), max(8, int(h * sc))), interpolation=cv2.INTER_AREA) if sc < 1.0 else rgb
    lab = cv2.cvtColor(np.clip(proxy, 0.0, 1.0).astype(np.float32), cv2.COLOR_RGB2Lab)
    flat = lab.reshape(-1, 3).astype(np.float64)
    mean_v = flat.mean(axis=0)
    std_v = np.maximum(1.0, flat.std(axis=0))
    cov = np.cov(flat, rowvar=False) if flat.shape[0] > 1 else np.diag(std_v ** 2)
    cov = 0.5 * (cov + cov.T) + np.eye(3, dtype=np.float64) * 1e-2
    return {
        "name": name,
        "mean": [round(float(x), 3) for x in mean_v],
        "std": [round(float(x), 3) for x in std_v],
        "cov": [round(float(x), 4) for x in cov.reshape(-1)],
    }


def apply_color_match(rgb: np.ndarray, profile: dict[str, Any] | None, strength: float = 0.0) -> np.ndarray:
    """Full 3x3 MKL covariance CIE Lab color transfer (with diagonal Reinhard fallback for legacy profiles)."""
    s = float(np.clip(strength, 0.0, 1.0))
    if not profile or s <= 0.005:
        return rgb
    ref_mean = profile.get("mean")
    ref_std = profile.get("std")
    if not ref_mean or not ref_std or len(ref_mean) != 3 or len(ref_std) != 3:
        return rgb
    lab = cv2.cvtColor(np.clip(rgb, 0.0, 1.0).astype(np.float32), cv2.COLOR_RGB2Lab)
    flat = lab.reshape(-1, 3).astype(np.float64)
    mu_src = flat.mean(axis=0)
    mu_ref = np.asarray(ref_mean, dtype=np.float64)

    ref_cov_raw = profile.get("cov")
    if ref_cov_raw and len(ref_cov_raw) == 9 and flat.shape[0] > 4:
        cov_src = np.cov(flat, rowvar=False)
        cov_ref = np.asarray(ref_cov_raw, dtype=np.float64).reshape(3, 3)
        t_mat = _compute_mkl_matrix_3x3(cov_src, cov_ref).astype(np.float64)
        matched = (flat - mu_src) @ t_mat.T + mu_ref
        matched = matched.reshape(lab.shape).astype(np.float32)
        out_lab = lab.copy()
        out_lab[:, :, 0] = lab[:, :, 0] * (1.0 - s * 0.78) + matched[:, :, 0] * (s * 0.78)
        out_lab[:, :, 1] = lab[:, :, 1] * (1.0 - s) + matched[:, :, 1] * s
        out_lab[:, :, 2] = lab[:, :, 2] * (1.0 - s) + matched[:, :, 2] * s
    else:
        out_lab = lab.copy()
        for c in range(3):
            sd_src = max(1.0, float(lab[:, :, c].std()))
            sd_ref = max(1.0, float(ref_std[c]))
            ratio = float(np.clip(sd_ref / sd_src, 0.45, 2.2))
            w_c = s * (0.78 if c == 0 else 1.0)
            matched_c = (lab[:, :, c] - float(mu_src[c])) * ratio + float(mu_ref[c])
            out_lab[:, :, c] = lab[:, :, c] * (1.0 - w_c) + matched_c * w_c
    out_lab[:, :, 0] = np.clip(out_lab[:, :, 0], 0.0, 100.0)
    out_lab[:, :, 1] = np.clip(out_lab[:, :, 1], -127.0, 127.0)
    out_lab[:, :, 2] = np.clip(out_lab[:, :, 2], -127.0, 127.0)
    out_rgb = cv2.cvtColor(out_lab, cv2.COLOR_Lab2RGB)
    return np.ascontiguousarray(np.clip(out_rgb, 0.0, 1.0), dtype=np.float32)


_HSL_BAND_CENTERS = np.array([0.0, 30.0, 60.0, 120.0, 180.0, 225.0, 275.0, 320.0], dtype=np.float32)
_HSL_BAND_WIDTHS = np.array([32.0, 28.0, 36.0, 48.0, 44.0, 44.0, 44.0, 38.0], dtype=np.float32)


def apply_hsl_mixer(rgb: np.ndarray, hsl_adjust: list[float] | None) -> np.ndarray:
    """8-band selective Hue/Saturation/Luminance mixer with smooth raised-cosine hue blending."""
    if not hsl_adjust or len(hsl_adjust) < 24:
        return rgb
    adj = np.asarray(hsl_adjust[:24], dtype=np.float32).reshape(8, 3)
    if float(np.max(np.abs(adj))) <= 0.005:
        return rgb
    hsv = cv2.cvtColor(np.clip(rgb, 0.0, 1.0).astype(np.float32), cv2.COLOR_RGB2HSV)
    h_deg = hsv[:, :, 0]  # 0..360 in float32 OpenCV
    sat = hsv[:, :, 1]
    val = hsv[:, :, 2]

    dh = np.zeros_like(h_deg)
    ds = np.zeros_like(sat)
    dl = np.zeros_like(val)
    sat_gate = np.clip((sat - 0.04) / 0.14, 0.0, 1.0)
    for b in range(8):
        bh, bs, bl = float(adj[b, 0]), float(adj[b, 1]), float(adj[b, 2])
        if abs(bh) <= 0.005 and abs(bs) <= 0.005 and abs(bl) <= 0.005:
            continue
        dist = np.abs(h_deg - _HSL_BAND_CENTERS[b])
        dist = np.minimum(dist, 360.0 - dist)
        t = np.clip(dist / _HSL_BAND_WIDTHS[b], 0.0, 1.0)
        w = 0.5 * (1.0 + np.cos(t * math.pi)) * sat_gate
        dh += w * (bh * 30.0)
        ds += w * bs
        dl += w * (bl * 0.40)

    hsv[:, :, 0] = (h_deg + dh) % 360.0
    hsv[:, :, 1] = np.clip(sat * (1.0 + ds), 0.0, 1.0)
    hsv[:, :, 2] = np.clip(val * (1.0 + dl), 0.0, 1.0)
    out = cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)
    return np.ascontiguousarray(np.clip(out, 0.0, 1.0), dtype=np.float32)


def apply_frequency_separation(
    rgb: np.ndarray,
    reference: np.ndarray | None = None,
    skin_smooth: float = 0.0,
    texture_guard: float = 0.0,
) -> np.ndarray:
    """Split low-frequency tone/lighting from high-frequency texture for pore-safe smoothing & detail recovery."""
    ss = float(np.clip(skin_smooth, 0.0, 1.0))
    tg = float(np.clip(texture_guard, 0.0, 1.0))
    if ss <= 0.005 and tg <= 0.005:
        return rgb
    out = np.clip(rgb.astype(np.float32), 0.0, 1.0)
    if ss > 0.005:
        low = cv2.GaussianBlur(out, (0, 0), sigmaX=3.2)
        high = out - low
        low_smooth = cv2.bilateralFilter(low, d=7, sigmaColor=0.14, sigmaSpace=5.0)
        out = np.clip((low * (1.0 - ss) + low_smooth * ss) + high, 0.0, 1.0)
    if tg > 0.005 and reference is not None:
        h, w = out.shape[:2]
        ref = cv2.resize(reference, (w, h), interpolation=cv2.INTER_LANCZOS4) if reference.shape[:2] != (h, w) else reference
        ref_blur = cv2.GaussianBlur(ref.astype(np.float32), (0, 0), sigmaX=1.4)
        ref_high = ref.astype(np.float32) - ref_blur
        ref_lum_h = 0.2126 * ref_high[..., 0:1] + 0.7152 * ref_high[..., 1:2] + 0.0722 * ref_high[..., 2:3]
        out = np.clip(out + ref_lum_h * (tg * 0.45), 0.0, 1.0)
    return np.ascontiguousarray(out, dtype=np.float32)


def apply_studio_relight(
    rgb: np.ndarray,
    depth_map: np.ndarray | None = None,
    strength: float = 0.0,
    lx: float = 0.45,
    ly: float = -0.45,
    warmth: float = 0.25,
) -> np.ndarray:
    """Directional studio key + grazing rim relighting driven by depth normals (or luminance relief fallback)."""
    s = float(np.clip(strength, 0.0, 1.0))
    if s <= 0.005:
        return rgb
    out = np.clip(rgb.astype(np.float32), 0.0, 1.0)
    h, w = out.shape[:2]
    if depth_map is not None and depth_map.size > 0:
        d_src = cv2.resize(depth_map.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)
    else:
        d_src = 0.2126 * out[..., 0] + 0.7152 * out[..., 1] + 0.0722 * out[..., 2]
    field = cv2.GaussianBlur(d_src, (0, 0), sigmaX=max(2.0, min(w, h) * 0.012))
    gx = cv2.Sobel(field, cv2.CV_32F, 1, 0, ksize=3) * 4.5
    gy = cv2.Sobel(field, cv2.CV_32F, 0, 1, ksize=3) * 4.5
    nz = np.ones_like(gx)
    norm = np.sqrt(gx * gx + gy * gy + nz * nz) + 1e-6
    nx, ny, nz = -gx / norm, -gy / norm, nz / norm

    l_vec = np.array([float(lx), float(ly), 0.72], dtype=np.float32)
    l_vec = l_vec / (np.linalg.norm(l_vec) + 1e-6)
    ndotl = np.clip(nx * l_vec[0] + ny * l_vec[1] + nz * l_vec[2], 0.0, 1.0)
    rim = np.power(np.clip(1.0 - nz, 0.0, 1.0), 2.0) * 0.35

    # Directional gradient falloff across frame from light origin
    yy = np.linspace(-1.0, 1.0, h, dtype=np.float32)[:, None]
    xx = np.linspace(-1.0, 1.0, w, dtype=np.float32)[None, :]
    d2 = (xx - float(lx)) ** 2 + (yy - float(ly)) ** 2
    falloff = np.exp(-d2 * 0.45)

    wm = float(np.clip(warmth, -1.0, 1.0))
    t_warm = np.array([1.14, 1.01, 0.84], dtype=np.float32)
    t_cool = np.array([0.84, 0.96, 1.15], dtype=np.float32)
    alpha_w = 0.5 * (wm + 1.0)
    tint = (t_cool * (1.0 - alpha_w) + t_warm * alpha_w).reshape(1, 1, 3)

    shade = (0.58 + 0.58 * ndotl * falloff + rim)[:, :, None]
    relit = out * (1.0 - s + s * shade * tint)
    return np.ascontiguousarray(np.clip(relit, 0.0, 1.0), dtype=np.float32)


def apply_depth_bokeh(
    rgb: np.ndarray,
    depth_map: np.ndarray,
    focus_depth: float = 0.75,
    aperture: float = 0.55,
) -> np.ndarray:
    """Progressive depth-of-field bokeh using multi-radius circular disc kernels with foreground edge guard."""
    ap = float(np.clip(aperture, 0.0, 1.0))
    if ap <= 0.005:
        return rgb
    out = np.clip(rgb.astype(np.float32), 0.0, 1.0)
    h, w = out.shape[:2]
    d = cv2.resize(depth_map.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)
    coc = np.clip(np.abs(d - float(focus_depth)) * 2.4, 0.0, 1.0) * ap
    max_r = max(3, int(round(min(w, h) * 0.022 * ap)))
    def _disc_blur(src: np.ndarray, rad: int) -> np.ndarray:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (rad * 2 + 1, rad * 2 + 1)).astype(np.float32)
        k /= k.sum()
        return cv2.filter2D(src, cv2.CV_32F, k, borderType=cv2.BORDER_REFLECT_101)
    b1 = _disc_blur(out, max(2, max_r // 2))
    b2 = _disc_blur(out, max_r)
    w1 = np.clip(coc * 2.0, 0.0, 1.0)[:, :, None]
    w2 = np.clip((coc - 0.45) * 1.85, 0.0, 1.0)[:, :, None]
    res = out * (1.0 - w1) + b1 * w1
    res = res * (1.0 - w2) + b2 * w2
    return np.ascontiguousarray(np.clip(res, 0.0, 1.0), dtype=np.float32)


def apply_vignette(rgb: np.ndarray, strength: float = 0.0) -> np.ndarray:
    """Smooth radial studio vignette (negative darkens corners, positive lifts optical falloff)."""
    s = float(np.clip(strength, -1.0, 1.0))
    if abs(s) <= 0.005:
        return rgb
    h, w = rgb.shape[:2]
    yy = np.linspace(-1.0, 1.0, h, dtype=np.float32)[:, None]
    xx = np.linspace(-1.0, 1.0, w, dtype=np.float32)[None, :]
    r2 = 0.5 * (xx * xx + yy * yy)  # 0 at center, 1.0 at corners
    falloff = np.clip((r2 - 0.12) / 0.88, 0.0, 1.0)
    gain = np.clip(1.0 + s * 0.65 * falloff, 0.15, 1.85)[:, :, None]
    return np.ascontiguousarray(np.clip(rgb.astype(np.float32) * gain, 0.0, 1.0), dtype=np.float32)


def _wheel_to_rgb_delta(
    wheel: list[float] | tuple[float, float, float] | None,
    chroma_scale: float = 0.28,
    luma_scale: float = 0.28,
) -> np.ndarray:
    """Convert `[hue_deg, sat, luma]` into zero-luma chromaticity shift + master luma offset."""
    if not wheel or len(wheel) < 3:
        return np.zeros(3, dtype=np.float32)
    hue_rad = math.radians(float(wheel[0]))
    sat = float(np.clip(wheel[1], 0.0, 1.0))
    luma = float(np.clip(wheel[2], -1.0, 1.0))
    chroma = np.array(
        [
            math.cos(hue_rad),
            math.cos(hue_rad - 2.0 * math.pi / 3.0),
            math.cos(hue_rad - 4.0 * math.pi / 3.0),
        ],
        dtype=np.float32,
    )
    mean_l = float(0.2126 * chroma[0] + 0.7152 * chroma[1] + 0.0722 * chroma[2])
    chroma = chroma - mean_l
    return luma * luma_scale + chroma * (sat * chroma_scale)


def apply_color_wheels(
    rgb: np.ndarray,
    wheel_lift: list[float] | tuple[float, float, float] | None = None,
    wheel_gamma: list[float] | tuple[float, float, float] | None = None,
    wheel_gain: list[float] | tuple[float, float, float] | None = None,
) -> np.ndarray:
    """3-Way Lift/Gamma/Gain color wheels matching the WebGPU WGSL `colorWheelsGrade` shader."""
    def _active(w: list[float] | tuple[float, float, float] | None) -> bool:
        return bool(w and len(w) >= 3 and (abs(float(w[1])) > 0.004 or abs(float(w[2])) > 0.004))

    if not (_active(wheel_lift) or _active(wheel_gamma) or _active(wheel_gain)):
        return rgb
    d_lift = _wheel_to_rgb_delta(wheel_lift, 0.24, 0.24)[None, None, :]
    d_gamma = _wheel_to_rgb_delta(wheel_gamma, 0.55, 0.65)[None, None, :]
    d_gain = _wheel_to_rgb_delta(wheel_gain, 0.35, 0.42)[None, None, :]

    out = np.clip(rgb.astype(np.float32), 0.0, 1.0)
    out = out + d_lift * (1.0 - out)
    out = out * (1.0 + d_gain)
    out = np.clip(out, 0.0, 1.0)
    p = np.exp(-d_gamma * 1.15).astype(np.float32)
    out = np.where(out > 0.0, np.power(np.maximum(out, 1e-8), p), 0.0)
    return np.ascontiguousarray(np.clip(out, 0.0, 1.0), dtype=np.float32)


def apply_local_masks(
    rgb: np.ndarray,
    local_masks: list[dict[str, Any]] | None,
) -> np.ndarray:
    """Vectorized Radial Spotlight & Linear Grad ND local adjustments (up to 4 active masks)."""
    if not local_masks:
        return rgb
    active = []
    for m in local_masks:
        if not m or not m.get("enabled", True):
            continue
        if any(
            abs(float(m.get(k, 0.0) or 0.0)) > 0.004
            for k in ("exposure", "contrast", "highlights", "shadows", "temperature", "saturation")
        ):
            active.append(m)
    if not active:
        return rgb
    active = active[:4]
    out = np.clip(rgb.astype(np.float32), 0.0, 1.0)
    h, w = out.shape[:2]
    ny = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None]
    nx = np.linspace(0.0, 1.0, w, dtype=np.float32)[None, :]

    for m in active:
        kind = str(m.get("kind", "radial"))
        invert = bool(m.get("invert", False))
        mx = float(m.get("x", 0.5))
        my = float(m.get("y", 0.5))
        mrx = float(m.get("rx", 0.35))
        mry = float(m.get("ry", 0.35))
        ang = math.radians(float(m.get("angle", 0.0)))
        feather = float(np.clip(m.get("feather", 0.55), 0.05, 1.0))

        if kind == "linear":
            vx = mrx - mx
            vy = mry - my
            denom = max(1e-4, vx * vx + vy * vy)
            t = np.clip(((nx - mx) * vx + (ny - my) * vy) / denom, 0.0, 1.0)
            w_mask = 1.0 - t * t * (3.0 - 2.0 * t)
        else:
            dx = nx - mx
            dy = ny - my
            cos_a, sin_a = math.cos(ang), math.sin(ang)
            rx_rot = dx * cos_a + dy * sin_a
            ry_rot = -dx * sin_a + dy * cos_a
            d = np.sqrt((rx_rot / max(0.01, mrx)) ** 2 + (ry_rot / max(0.01, mry)) ** 2)
            inner = max(0.0, 1.0 - feather)
            t = np.clip((d - inner) / max(1e-3, 1.0 - inner), 0.0, 1.0)
            w_mask = np.where(d <= inner, 1.0, np.where(d < 1.0, 0.5 * (1.0 + np.cos(t * math.pi)), 0.0))

        if invert:
            w_mask = 1.0 - w_mask
        w3 = w_mask.astype(np.float32)[:, :, None]

        m_exp = float(m.get("exposure", 0.0) or 0.0)
        m_temp = float(m.get("temperature", 0.0) or 0.0)
        m_sh = float(m.get("shadows", 0.0) or 0.0)
        m_hi = float(m.get("highlights", 0.0) or 0.0)
        m_con = float(m.get("contrast", 0.0) or 0.0)
        m_sat = float(m.get("saturation", 0.0) or 0.0)

        if abs(m_exp) > 0.004:
            out = np.clip(out * np.power(2.0, m_exp * w3), 0.0, 1.0)
        if abs(m_temp) > 0.004:
            out = out.copy()
            out[:, :, 0] = np.clip(out[:, :, 0] * (1.0 + m_temp * 0.22 * w_mask), 0.0, 1.0)
            out[:, :, 2] = np.clip(out[:, :, 2] * (1.0 - m_temp * 0.22 * w_mask), 0.0, 1.0)
        if abs(m_sh) > 0.004 or abs(m_hi) > 0.004:
            lum = 0.2126 * out[..., 0:1] + 0.7152 * out[..., 1:2] + 0.0722 * out[..., 2:3]
            dt = (m_sh * 0.28 * np.power(np.clip(1.0 - lum, 0.0, 1.0), 2.2) + m_hi * 0.28 * np.power(np.clip(lum, 0.0, 1.0), 2.2)) * w3
            out = np.clip(out + dt, 0.0, 1.0)
        if abs(m_con) > 0.004:
            cf = 1.0 + m_con * 0.72 * w3
            out = np.clip((out - 0.5) * cf + 0.5, 0.0, 1.0)
        if abs(m_sat) > 0.004:
            lum = 0.2126 * out[..., 0:1] + 0.7152 * out[..., 1:2] + 0.0722 * out[..., 2:3]
            out = np.clip(lum + (out - lum) * np.maximum(0.0, 1.0 + m_sat * w3), 0.0, 1.0)

    return np.ascontiguousarray(np.clip(out, 0.0, 1.0), dtype=np.float32)


def apply_polish(
    rgb: np.ndarray,
    *,
    reference_rgb: np.ndarray | None = None,
    depth_map: np.ndarray | None = None,
    sharpen_amount: float = 0.0,
    sharpen_radius: float = 1.1,
    deblur_mode: str = "off",
    deblur_radius: float = 1.4,
    deblur_angle: float = 0.0,
    deblur_iterations: int = 8,
    micro_detail: float = 0.0,
    clarity: float = 0.0,
    edge_masking: float = 0.0,
    halo_guard: float = 0.0,
    luminance_only: bool = True,
    film_grain: float = 0.0,
    temperature: float = 0.0,
    tint: float = 0.0,
    dehaze: float = 0.0,
    defringe: float = 0.0,
    denoise_luma: float = 0.0,
    denoise_chroma: float = 0.0,
    exposure: float = 0.0,  # -1..1 stops
    contrast: float = 0.0,  # -1..1
    shadows: float = 0.0,  # -1..1 smooth shadow recovery
    highlights: float = 0.0,  # -1..1 smooth highlight recovery
    vibrance: float = 0.0,  # -1..1
    split_shadow_hue: float = 215.0,
    split_shadow_sat: float = 0.0,
    split_highlight_hue: float = 38.0,
    split_highlight_sat: float = 0.0,
    vignette: float = 0.0,  # -1..1 radial studio vignette
    tone_curve: list[list[float]] | list[tuple[float, float]] | None = None,
    tone_curve_r: list[list[float]] | list[tuple[float, float]] | None = None,
    tone_curve_g: list[list[float]] | list[tuple[float, float]] | None = None,
    tone_curve_b: list[list[float]] | list[tuple[float, float]] | None = None,
    wheel_lift: list[float] | tuple[float, float, float] | None = None,
    wheel_gamma: list[float] | tuple[float, float, float] | None = None,
    wheel_gain: list[float] | tuple[float, float, float] | None = None,
    local_masks: list[dict[str, Any]] | None = None,
    halation: float = 0.0,
    bloom: float = 0.0,
    lut3d: dict[str, Any] | None = None,
    lut_strength: float = 0.0,
    hsl_adjust: list[float] | None = None,
    color_match_profile: dict[str, Any] | None = None,
    color_match_strength: float = 0.0,
    freq_skin_smooth: float = 0.0,
    freq_texture_guard: float = 0.0,
    relight_strength: float = 0.0,
    relight_x: float = 0.45,
    relight_y: float = -0.45,
    relight_warmth: float = 0.25,
    portrait_teeth_whiten: float = 0.0,
    portrait_eye_pop: float = 0.0,
    portrait_undereye_lift: float = 0.0,
    portrait_shine_matte: float = 0.0,
    seed: int = 42,
) -> np.ndarray:
    out = rgb.astype(np.float32)

    # 0. Edge-preserving YCrCb optical denoise (before sharpening so sensor noise is never amplified)
    if denoise_luma > 0.005 or denoise_chroma > 0.005:
        out = apply_optical_denoise(out, denoise_luma=denoise_luma, denoise_chroma=denoise_chroma)

    # 1. Optical chromatic aberration defringe (before sharpening so fringes don't get boosted)
    if defringe > 0.005:
        out = apply_defringe(out, strength=defringe)

    # 2. Luminance-preserving White Balance (Temperature / Tint)
    if abs(temperature) > 0.005 or abs(tint) > 0.005:
        out = apply_white_balance(out, temperature=temperature, tint=tint)

    # 3. Fast Dark-Channel Prior Dehaze
    if dehaze > 0.005:
        out = apply_dehaze(out, strength=dehaze)

    # 4. Exposure
    if abs(exposure) > 0.005:
        gain = float(2.0 ** np.clip(exposure, -2.0, 2.0))
        out = out * gain

    # Smooth luminance-weighted Shadows & Highlights recovery (zero midtone crush)
    if abs(shadows) > 0.005 or abs(highlights) > 0.005:
        out = np.clip(out, 0.0, 1.0)
        lum = 0.2126 * out[..., 0:1] + 0.7152 * out[..., 1:2] + 0.0722 * out[..., 2:3]
        delta_t = np.zeros_like(lum)
        if abs(shadows) > 0.005:
            sh = float(np.clip(shadows, -1.0, 1.0))
            w_sh = np.power(np.clip(1.0 - lum, 0.0, 1.0), 2.2)
            delta_t += sh * 0.28 * w_sh
        if abs(highlights) > 0.005:
            hi = float(np.clip(highlights, -1.0, 1.0))
            w_hi = np.power(np.clip(lum, 0.0, 1.0), 2.2)
            delta_t += hi * 0.28 * w_hi
        out = out + delta_t

    # Contrast around mid-grey
    if abs(contrast) > 0.005:
        factor = 1.0 + float(np.clip(contrast, -0.8, 0.8)) * 0.75
        out = (out - 0.5) * factor + 0.5

    # Local Masks (Radial Spotlight & Linear Grad ND)
    if local_masks:
        out = apply_local_masks(np.clip(out, 0.0, 1.0), local_masks)

    # Optical Sharpen & Deconvolution
    if (
        sharpen_amount > 0.005
        or micro_detail > 0.005
        or clarity > 0.005
        or deblur_mode != "off"
    ):
        s_opts = SharpenOptions(
            deblur_mode=deblur_mode,
            deblur_radius=deblur_radius,
            deblur_angle=deblur_angle,
            deblur_iterations=deblur_iterations,
            sharpen_amount=sharpen_amount,
            sharpen_radius=sharpen_radius,
            micro_detail=micro_detail,
            clarity=clarity,
            edge_masking=edge_masking,
            halo_guard=halo_guard,
            luminance_only=luminance_only,
        )
        out, _ = apply_optical_sharpen(np.clip(out, 0.0, 1.0), s_opts)

    # Frequency Separation (tone/skin smooth + original texture guard)
    if freq_skin_smooth > 0.005 or freq_texture_guard > 0.005:
        out = apply_frequency_separation(
            np.clip(out, 0.0, 1.0),
            reference=reference_rgb,
            skin_smooth=freq_skin_smooth,
            texture_guard=freq_texture_guard,
        )

    # Studio Directional Relighting
    if relight_strength > 0.005:
        out = apply_studio_relight(
            np.clip(out, 0.0, 1.0),
            depth_map=depth_map,
            strength=relight_strength,
            lx=relight_x,
            ly=relight_y,
            warmth=relight_warmth,
        )

    # Reference Color Match (CIE Lab Reinhard transfer)
    if color_match_profile and color_match_strength > 0.005:
        out = apply_color_match(np.clip(out, 0.0, 1.0), color_match_profile, strength=color_match_strength)

    # 8-Band Selective HSL Mixer
    if hsl_adjust and len(hsl_adjust) >= 24:
        out = apply_hsl_mixer(np.clip(out, 0.0, 1.0), hsl_adjust)

    # Vibrance (boosts less-saturated colors more gently than saturation)
    if abs(vibrance) > 0.005:
        v = float(np.clip(vibrance, -1.0, 1.0))
        mx = out.max(axis=2, keepdims=True)
        mn = out.min(axis=2, keepdims=True)
        sat = mx - mn
        lum = (0.299 * out[..., 0:1] + 0.587 * out[..., 1:2] + 0.114 * out[..., 2:3])
        boost = 1.0 + v * (1.0 - sat) * 0.8
        out = lum + (out - lum) * boost

    # 4-Channel Spline Tone Curves (Master + R/G/B)
    if tone_curve or tone_curve_r or tone_curve_g or tone_curve_b:
        out = apply_tone_curve(
            np.clip(out, 0.0, 1.0),
            tone_curve,
            r_points=tone_curve_r,
            g_points=tone_curve_g,
            b_points=tone_curve_b,
        )

    # 3-Way Color Wheels (Lift / Gamma / Gain)
    if wheel_lift or wheel_gamma or wheel_gain:
        out = apply_color_wheels(np.clip(out, 0.0, 1.0), wheel_lift, wheel_gamma, wheel_gain)

    # 3D .cube LUT
    if lut3d and lut_strength > 0.005:
        out = apply_lut3d(np.clip(out, 0.0, 1.0), lut3d, strength=lut_strength)

    # 35mm Film Halation & Soft Optical Bloom
    if halation > 0.005 or bloom > 0.005:
        out = apply_halation_bloom(np.clip(out, 0.0, 1.0), halation=halation, bloom=bloom)

    # 3-Way Luminance-Masked Split Toning
    if split_shadow_sat > 0.005 or split_highlight_sat > 0.005:
        out = apply_split_toning(
            np.clip(out, 0.0, 1.0),
            shadow_hue=split_shadow_hue,
            shadow_sat=split_shadow_sat,
            highlight_hue=split_highlight_hue,
            highlight_sat=split_highlight_sat,
        )

    # Smooth Radial Studio Vignette
    if abs(vignette) > 0.005:
        out = apply_vignette(np.clip(out, 0.0, 1.0), strength=vignette)

    # Evoto-style Portrait Polish (teeth whiten, eye pop, under-eye lift, shine matte)
    if (
        portrait_teeth_whiten > 0.005
        or portrait_eye_pop > 0.005
        or portrait_undereye_lift > 0.005
        or portrait_shine_matte > 0.005
    ):
        out = apply_portrait_polish(
            np.clip(out, 0.0, 1.0),
            teeth_whiten=portrait_teeth_whiten,
            eye_pop=portrait_eye_pop,
            undereye_lift=portrait_undereye_lift,
            shine_matte=portrait_shine_matte,
        )

    # Subtle organic luminance film grain
    if film_grain > 0.005:
        rng = np.random.default_rng(seed)
        g_amp = float(np.clip(film_grain, 0.0, 1.0)) * 0.035
        noise = rng.normal(0.0, g_amp, size=(out.shape[0], out.shape[1], 1)).astype(np.float32)
        # Stronger in midtones than pure black/white
        lum = 0.299 * out[..., 0:1] + 0.587 * out[..., 1:2] + 0.114 * out[..., 2:3]
        weight = 1.0 - np.abs(lum - 0.5) * 1.4
        out = out + noise * np.clip(weight, 0.25, 1.0)

    return np.ascontiguousarray(np.clip(out, 0.0, 1.0), dtype=np.float32)


def apply_portrait_polish(
    rgb: np.ndarray,
    *,
    teeth_whiten: float = 0.0,
    eye_pop: float = 0.0,
    undereye_lift: float = 0.0,
    shine_matte: float = 0.0,
) -> np.ndarray:
    """Evoto-style subtle portrait polish (teeth whitening, eye pop, under-eye lift, shine matte)."""
    tw = float(np.clip(teeth_whiten, 0.0, 1.0))
    ep = float(np.clip(eye_pop, 0.0, 1.0))
    ue = float(np.clip(undereye_lift, 0.0, 1.0))
    sm = float(np.clip(shine_matte, 0.0, 1.0))
    if tw <= 0.005 and ep <= 0.005 and ue <= 0.005 and sm <= 0.005:
        return rgb
    out = np.clip(rgb.astype(np.float32), 0.0, 1.0)
    h, w = out.shape[:2]
    ny = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None]
    nx = np.linspace(0.0, 1.0, w, dtype=np.float32)[None, :]
    roi = np.clip(1.0 - (((nx - 0.5) / 0.36) ** 2 + ((ny - 0.42) / 0.38) ** 2), 0.0, 1.0)
    lum = 0.2126 * out[:, :, 0] + 0.7152 * out[:, :, 1] + 0.0722 * out[:, :, 2]

    if tw > 0.005:
        t_mask = ((lum > 0.5) & (out[:, :, 0] > out[:, :, 2] + 0.03) & (out[:, :, 1] > out[:, :, 2] + 0.02)).astype(np.float32) * (tw * roi * 0.42)
        target = np.clip(lum * (1.0 + 0.14 * t_mask), 0.0, 1.0)[:, :, None]
        m3 = t_mask[:, :, None]
        out = out * (1.0 - m3) + target * m3
    if ep > 0.005:
        band = ((ny > 0.2) & (ny < 0.56)).astype(np.float32)
        ew = (ep * roi * band * 0.32)[:, :, None]
        catch = np.where(lum[:, :, None] > 0.65, ew * 0.18, 0.0)
        out = np.clip((out - 0.45) * (1.0 + ew) + 0.45 + catch, 0.0, 1.0)
    if ue > 0.005:
        band = ((ny > 0.28) & (ny < 0.62) & (lum > 0.16) & (lum < 0.58) & (out[:, :, 0] > out[:, :, 2])).astype(np.float32)
        lift = ue * roi * band * 0.14 * (1.0 - lum)
        out[:, :, 0] = np.clip(out[:, :, 0] + lift * 0.85, 0.0, 1.0)
        out[:, :, 1] = np.clip(out[:, :, 1] + lift, 0.0, 1.0)
        out[:, :, 2] = np.clip(out[:, :, 2] + lift * 1.15, 0.0, 1.0)
    if sm > 0.005:
        hi = np.where((lum > 0.78) & (out[:, :, 0] >= out[:, :, 2]), sm * roi * np.clip((lum - 0.78) / 0.22, 0.0, 1.0) * 0.22, 0.0)
        out[:, :, 0] = np.clip(out[:, :, 0] - hi, 0.0, 1.0)
        out[:, :, 1] = np.clip(out[:, :, 1] - hi * 0.95, 0.0, 1.0)
        out[:, :, 2] = np.clip(out[:, :, 2] - hi * 0.85, 0.0, 1.0)
    return np.ascontiguousarray(np.clip(out, 0.0, 1.0), dtype=np.float32)


def compute_sharpness(rgb: np.ndarray) -> float:
    gray = cv2.cvtColor(np.clip(rgb * 255.0, 0, 255).astype(np.uint8), cv2.COLOR_RGB2GRAY)
    lap = cv2.Laplacian(gray, cv2.CV_32F)
    return float(np.var(lap))


def make_difference_heatmap(enhanced: np.ndarray, baseline: np.ndarray) -> np.ndarray:
    """Compute color-mapped absolute difference |enhanced - bicubic_baseline| (inferno colormap, RGB float32)."""
    h, w = enhanced.shape[:2]
    if baseline.shape[:2] != (h, w):
        base = cv2.resize(baseline, (w, h), interpolation=cv2.INTER_CUBIC)
    else:
        base = baseline
    diff = np.mean(np.abs(enhanced - base), axis=2)
    # Amplify modestly so micro-detail gains pop clearly in darkroom view
    norm = np.clip(diff * 5.5, 0.0, 1.0)
    u8 = (norm * 255.0).astype(np.uint8)
    bgr = cv2.applyColorMap(u8, cv2.COLORMAP_INFERNO)
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    return np.ascontiguousarray(rgb, dtype=np.float32)


def compute_target_dimensions(
    src_w: int,
    src_h: int,
    *,
    scale_factor: float | None = 4.0,
    target_width: int | None = None,
    target_height: int | None = None,
) -> tuple[int, int]:
    if target_width and target_height:
        return max(1, int(target_width)), max(1, int(target_height))
    if target_width:
        ratio = float(target_width) / max(1, src_w)
        return max(1, int(target_width)), max(1, int(round(src_h * ratio)))
    if target_height:
        ratio = float(target_height) / max(1, src_h)
        return max(1, int(round(src_w * ratio))), max(1, int(target_height))
    sf = float(scale_factor) if scale_factor is not None else 4.0
    sf = max(0.25, min(8.0, sf))
    return max(1, int(round(src_w * sf))), max(1, int(round(src_h * sf)))

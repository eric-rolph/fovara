"""Wave A + Wave B Studio Tools backend parity (pure OpenCV + NumPy + Pillow, zero extra deps)."""

from __future__ import annotations

import io
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

PRODUCT_PRESETS: dict[str, tuple[int, int, float, tuple[int, int, int]]] = {
    "amazon": (2000, 2000, 0.85, (255, 255, 255)),
    "shopify": (1600, 2000, 0.82, (247, 248, 250)),
    "square": (1500, 1500, 0.82, (255, 255, 255)),
    "etsy": (2000, 1500, 0.80, (248, 246, 242)),
}

PASSPORT_TEMPLATES: dict[str, tuple[int, int, int, int]] = {
    "us_2x2": (600, 600, 3, 2),
    "uk_eu_35x45": (413, 531, 4, 2),
    "india_2x2": (600, 600, 3, 2),
    "china_33x48": (390, 567, 4, 2),
    "japan_35x45": (413, 531, 4, 2),
}


def _hex_to_rgb01(hx: str, fallback: tuple[int, int, int] = (255, 255, 255)) -> np.ndarray:
    s = (hx or "").lstrip("#")
    if len(s) == 6:
        try:
            return np.array([int(s[0:2], 16), int(s[2:4], 16), int(s[4:6], 16)], dtype=np.float32) / 255.0
        except ValueError:
            pass
    return np.array(fallback, dtype=np.float32) / 255.0


def compose_product_studio(
    rgb: np.ndarray,
    mask: np.ndarray | None = None,
    *,
    preset: str = "amazon",
    contact_shadow: float = 0.5,
    drop_shadow: float = 0.35,
    reflection: float = 0.2,
    bg_color: str | None = None,
) -> np.ndarray:
    """Center a product cutout onto a marketplace canvas with contact shadow, drop shadow, and reflection."""
    out_w, out_h, fill_ratio, default_bg = PRODUCT_PRESETS.get(preset, PRODUCT_PRESETS["amazon"])
    src = np.clip(rgb.astype(np.float32), 0.0, 1.0)
    h, w = src.shape[:2]
    alpha = np.ones((h, w), dtype=np.float32) if mask is None else np.clip(mask.astype(np.float32), 0.0, 1.0)
    if alpha.shape != (h, w):
        alpha = cv2.resize(alpha, (w, h), interpolation=cv2.INTER_LINEAR)

    ys, xs = np.where(alpha > 0.15)
    if xs.size > 0 and ys.size > 0:
        x0, x1 = int(xs.min()), int(xs.max()) + 1
        y0, y1 = int(ys.min()), int(ys.max()) + 1
    else:
        x0, y0, x1, y1 = 0, 0, w, h

    crop_rgb = src[y0:y1, x0:x1]
    crop_a = alpha[y0:y1, x0:x1]
    ch, cw = crop_rgb.shape[:2]

    refl = float(np.clip(reflection, 0.0, 1.0))
    scale = min((out_w * fill_ratio) / max(1, cw), (out_h * fill_ratio * (0.88 if refl > 0.02 else 1.0)) / max(1, ch))
    dw = max(1, int(round(cw * scale)))
    dh = max(1, int(round(ch * scale)))
    dx = (out_w - dw) // 2
    dy = max(0, (out_h - dh) // 2 - (int(out_h * 0.04) if refl > 0.02 else 0))

    r_rgb = cv2.resize(crop_rgb, (dw, dh), interpolation=cv2.INTER_AREA if scale < 1.0 else cv2.INTER_CUBIC)
    r_a = cv2.resize(crop_a, (dw, dh), interpolation=cv2.INTER_LINEAR)

    bg_rgb = _hex_to_rgb01(bg_color or "", default_bg)
    canvas = np.broadcast_to(bg_rgb[None, None, :], (out_h, out_w, 3)).copy()

    # 1. Floor reflection
    if refl > 0.01:
        rh = min(out_h - (dy + dh), max(1, int(round(dh * 0.45))))
        if rh > 2:
            flip_rgb = r_rgb[::-1][:rh]
            fade = np.linspace(refl * 0.42, 0.0, rh, dtype=np.float32)[:, None]
            flip_a = (r_a[::-1][:rh] * fade)[:, :, None]
            y_end = dy + dh + rh
            region = canvas[dy + dh : y_end, dx : dx + dw]
            canvas[dy + dh : y_end, dx : dx + dw] = region * (1.0 - flip_a) + flip_rgb * flip_a

    # 2. Contact shadow ellipse
    contact = float(np.clip(contact_shadow, 0.0, 1.0))
    if contact > 0.01:
        sh_layer = np.zeros((out_h, out_w), dtype=np.float32)
        cy = min(out_h - 1, dy + dh - max(2, int(dh * 0.02)))
        cx = dx + dw // 2
        cv2.ellipse(sh_layer, (cx, cy), (max(4, int(dw * 0.45)), max(3, int(dh * 0.045))), 0, 0, 360, 1.0, -1)
        sh_blur = cv2.GaussianBlur(sh_layer, (0, 0), sigmaX=max(4.0, out_w * 0.014))
        sh_a = (sh_blur * contact * 0.46)[:, :, None]
        canvas = canvas * (1.0 - sh_a) + 0.05 * sh_a

    # 3. Directional drop shadow
    drop = float(np.clip(drop_shadow, 0.0, 1.0))
    if drop > 0.01:
        ds_mask = np.zeros((out_h, out_w), dtype=np.float32)
        ox = int(out_w * 0.02)
        oy = int(out_h * 0.025)
        sx0, sy0 = min(out_w, max(0, dx + ox)), min(out_h, max(0, dy + oy))
        sx1, sy1 = min(out_w, sx0 + dw), min(out_h, sy0 + dh)
        ds_mask[sy0:sy1, sx0:sx1] = r_a[: sy1 - sy0, : sx1 - sx0]
        ds_blur = cv2.GaussianBlur(ds_mask, (0, 0), sigmaX=max(5.0, out_w * 0.02))
        ds_a = (ds_blur * drop * 0.34)[:, :, None]
        canvas = canvas * (1.0 - ds_a) + 0.06 * ds_a

    # 4. Crisp subject composite
    a3 = r_a[:, :, None]
    roi = canvas[dy : dy + dh, dx : dx + dw]
    canvas[dy : dy + dh, dx : dx + dw] = roi * (1.0 - a3) + r_rgb * a3
    return np.ascontiguousarray(np.clip(canvas, 0.0, 1.0), dtype=np.float32)


def build_passport_sheet(
    rgb: np.ndarray,
    mask: np.ndarray | None = None,
    *,
    template_id: str = "us_2x2",
    bg_color: str = "#ffffff",
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Build a biometric passport single crop and an exact 1800x1200 (6x4 in @ 300 DPI) print sheet."""
    tw, th, cols, rows = PASSPORT_TEMPLATES.get(template_id, PASSPORT_TEMPLATES["us_2x2"])
    src = np.clip(rgb.astype(np.float32), 0.0, 1.0)
    h, w = src.shape[:2]
    if mask is not None:
        m = np.clip(mask.astype(np.float32), 0.0, 1.0)
        if m.shape != (h, w):
            m = cv2.resize(m, (w, h), interpolation=cv2.INTER_LINEAR)
        bg = _hex_to_rgb01(bg_color)
        src = src * m[:, :, None] + bg[None, None, :] * (1.0 - m[:, :, None])

    target_ratio = float(tw) / float(th)
    cw, ch = float(w), float(w) / target_ratio
    if ch > h:
        ch = float(h)
        cw = ch * target_ratio
    x0 = int(round((w - cw) * 0.5))
    y0 = int(round(max(0.0, min(h - ch, (h - ch) * 0.22))))
    x1 = min(w, max(x0 + 1, x0 + int(round(cw))))
    y1 = min(h, max(y0 + 1, y0 + int(round(ch))))
    single = cv2.resize(src[y0:y1, x0:x1], (tw, th), interpolation=cv2.INTER_AREA)

    # 6x4" @ 300 DPI sheet (scale cells uniformly if needed so all cols x rows fit cleanly with print margins)
    sheet = np.ones((1200, 1800, 3), dtype=np.float32)
    gap = 14
    pad_x = 24
    pad_top = 18
    pad_bot = 42
    fit_s = min(
        1.0,
        (1800 - 2 * pad_x - (cols - 1) * gap) / max(1, cols * tw),
        (1200 - pad_top - pad_bot - (rows - 1) * gap) / max(1, rows * th),
    )
    cw_t = max(1, int(round(tw * fit_s)))
    ch_t = max(1, int(round(th * fit_s)))
    tile = single if (cw_t == tw and ch_t == th) else cv2.resize(single, (cw_t, ch_t), interpolation=cv2.INTER_AREA)
    total_w = cols * cw_t + (cols - 1) * gap
    total_h = rows * ch_t + (rows - 1) * gap
    sx = (1800 - total_w) // 2
    sy = pad_top + (1200 - pad_top - pad_bot - total_h) // 2
    for r in range(rows):
        for c in range(cols):
            px = sx + c * (cw_t + gap)
            py = sy + r * (ch_t + gap)
            sheet[py : py + ch_t, px : px + cw_t] = tile
            cv2.rectangle(sheet, (px, py), (px + cw_t - 1, py + ch_t - 1), (0.8, 0.84, 0.88), 1)

    lum = 0.2126 * single[:, :, 0] + 0.7152 * single[:, :, 1] + 0.0722 * single[:, :, 2]
    border = np.concatenate([lum[: max(1, th // 12), :].ravel(), lum[:, : max(1, tw // 16)].ravel(), lum[:, -max(1, tw // 16) :].ravel()])
    bg_uniformity = float(np.mean(border >= 0.85) * 100.0)
    compliance = {
        "bg_uniformity_pct": round(bg_uniformity, 1),
        "brightness_ok": bool(0.42 <= float(lum.mean()) <= 0.96),
        "overall_pass": bool(bg_uniformity >= 70.0 and 0.42 <= float(lum.mean()) <= 0.96),
    }
    return np.ascontiguousarray(single, dtype=np.float32), np.ascontiguousarray(sheet, dtype=np.float32), compliance


def unwarp_document_quad(
    rgb: np.ndarray,
    corners: list[tuple[float, float]] | list[list[float]],
    *,
    clean_shadows: bool = True,
    whiteboard: bool = False,
    deglare: bool = False,
) -> np.ndarray:
    """4-corner perspective homography unwarp with illumination shadow normalization & whiteboard boost."""
    src = np.clip(rgb.astype(np.float32), 0.0, 1.0)
    h, w = src.shape[:2]
    s_pts = np.array([[p[0] * (w - 1), p[1] * (h - 1)] for p in corners[:4]], dtype=np.float32)
    est_w = max(np.linalg.norm(s_pts[1] - s_pts[0]), np.linalg.norm(s_pts[2] - s_pts[3]))
    est_h = max(np.linalg.norm(s_pts[3] - s_pts[0]), np.linalg.norm(s_pts[2] - s_pts[1]))
    sc = min(1.0, 1800.0 / max(1.0, max(float(est_w), float(est_h))))
    out_w = max(64, int(round(est_w * sc)))
    out_h = max(64, int(round(est_h * sc)))
    d_pts = np.array([[0, 0], [out_w - 1, 0], [out_w - 1, out_h - 1], [0, out_h - 1]], dtype=np.float32)
    mat = cv2.getPerspectiveTransform(s_pts, d_pts)
    warped = cv2.warpPerspective(src, mat, (out_w, out_h), flags=cv2.INTER_LINEAR, borderValue=(1.0, 1.0, 1.0))

    if deglare:
        mx = warped.max(axis=2, keepdims=True)
        mn = warped.min(axis=2, keepdims=True)
        glare = (mx > 0.92) & ((mx - mn) < 0.09)
        warped = np.where(glare, np.minimum(warped * 0.94, 0.95), warped)
    if clean_shadows:
        bg = cv2.GaussianBlur(warped, (0, 0), sigmaX=max(12.0, min(out_w, out_h) * 0.08))
        warped = np.clip((warped / np.maximum(bg, 0.14)) * 0.96, 0.0, 1.0)
    if whiteboard:
        x = np.clip((warped - 0.12) / 0.76, 0.0, 1.0)
        warped = x * x * (3.0 - 2.0 * x)
    return np.ascontiguousarray(np.clip(warped, 0.0, 1.0), dtype=np.float32)


def apply_text_watermark(
    rgb: np.ndarray,
    text: str,
    *,
    position: str = "bottom-right",
    opacity: float = 0.45,
) -> np.ndarray:
    """Render an alpha-composited text watermark using Pillow."""
    clean = (text or "").strip()
    op = float(np.clip(opacity, 0.0, 1.0))
    if not clean or op <= 0.01:
        return rgb
    h, w = rgb.shape[:2]
    base = Image.fromarray(np.clip(rgb * 255.0, 0, 255).astype(np.uint8), mode="RGB").convert("RGBA")
    overlay = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    f_size = max(14, int(min(w, h) * 0.04))
    try:
        font = ImageFont.truetype("arial.ttf", f_size)
    except OSError:
        font = ImageFont.load_default()
    bbox = draw.textbbox((0, 0), clean, font=font)
    tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
    fill = (255, 255, 255, int(round(op * 255)))
    if position == "center":
        draw.text(((w - tw) / 2, (h - th) / 2), clean, font=font, fill=fill)
    elif position == "bottom-left":
        draw.text((int(f_size * 0.8), h - th - int(f_size * 0.8)), clean, font=font, fill=fill)
    elif position == "tiled":
        sx = max(tw + f_size * 2, f_size * 5)
        sy = max(th + f_size * 3, f_size * 4)
        for yy in range(0, h, sy):
            for xx in range(0, w, sx):
                draw.text((xx, yy), clean, font=font, fill=fill)
    else:
        draw.text((w - tw - int(f_size * 0.8), h - th - int(f_size * 0.8)), clean, font=font, fill=fill)
    merged = Image.alpha_composite(base, overlay).convert("RGB")
    return np.ascontiguousarray(np.asarray(merged, dtype=np.float32) / 255.0, dtype=np.float32)


def encode_target_kb_jpeg(rgb: np.ndarray, target_kb: int = 200) -> tuple[bytes, int]:
    """Binary-search JPEG quality to fit strictly under `target_kb` KB when achievable."""
    target_bytes = max(8, int(target_kb)) * 1024
    pil = Image.fromarray(np.clip(rgb * 255.0, 0, 255).astype(np.uint8), mode="RGB")

    def _enc(q: int) -> bytes:
        buf = io.BytesIO()
        pil.save(buf, format="JPEG", quality=q, optimize=True)
        return buf.getvalue()

    lo, hi = 12, 96
    best = _enc(lo)
    best_q = lo
    for _ in range(7):
        mid = (lo + hi) // 2
        data = _enc(mid)
        if len(data) <= target_bytes:
            best = data
            best_q = mid
            lo = mid + 1
        else:
            hi = mid - 1
    return best, best_q


# --- Wave B Python Backend Parity ---

def _dhash_64(gray: np.ndarray) -> int:
    small = cv2.resize(gray, (9, 8), interpolation=cv2.INTER_AREA)
    diff = small[:, 1:] > small[:, :-1]
    bits = 0
    for b in diff.ravel():
        bits = (bits << 1) | int(bool(b))
    return bits


def score_cull_batch(images: list[np.ndarray]) -> list[dict[str, Any]]:
    """Score images on sharpness, exposure clipping, and 64-bit dHash burst duplicate clustering."""
    results: list[dict[str, Any]] = []
    hashes: list[int] = []
    for rgb in images:
        src = np.clip(rgb.astype(np.float32), 0.0, 1.0)
        gray = cv2.cvtColor((src * 255.0).astype(np.uint8), cv2.COLOR_RGB2GRAY)
        lap_var = float(cv2.Laplacian(gray, cv2.CV_32F).var())
        sharp_score = float(np.clip(np.log1p(lap_var) / np.log1p(1200.0) * 100.0, 0.0, 100.0))
        hi_clip = float(np.mean(gray >= 252))
        lo_clip = float(np.mean(gray <= 3))
        exp_score = float(np.clip(100.0 - (hi_clip + lo_clip) * 140.0, 0.0, 100.0))
        combined = sharp_score * 0.72 + exp_score * 0.28
        h_val = _dhash_64(gray)
        hashes.append(h_val)
        results.append({
            "sharpness_score": round(sharp_score, 1),
            "exposure_score": round(exp_score, 1),
            "combined_score": round(combined, 1),
            "dhash": f"{h_val:016x}",
            "verdict": "soft" if (sharp_score < 22.0 or exp_score < 35.0) else "pick",
        })

    # Cluster near-duplicates (Hamming <= 8) and keep highest-scoring pick per cluster
    visited = [False] * len(images)
    for i in range(len(images)):
        if visited[i]:
            continue
        cluster = [i]
        visited[i] = True
        for j in range(i + 1, len(images)):
            if not visited[j] and (hashes[i] ^ hashes[j]).bit_count() <= 8:
                cluster.append(j)
                visited[j] = True
        if len(cluster) > 1:
            best = max(cluster, key=lambda idx: results[idx]["combined_score"])
            for idx in cluster:
                if idx != best:
                    results[idx]["verdict"] = "dup"
    return results


def merge_hdr_mertens(images: list[np.ndarray]) -> np.ndarray:
    """Multi-exposure Mertens exposure fusion producing a natural halo-free HDR RGB float32 frame."""
    if not images:
        raise ValueError("merge_hdr_mertens requires at least one image")
    if len(images) == 1:
        return np.ascontiguousarray(np.clip(images[0], 0.0, 1.0), dtype=np.float32)
    h, w = images[0].shape[:2]
    aligned = [
        cv2.resize(np.clip(im.astype(np.float32), 0.0, 1.0), (w, h), interpolation=cv2.INTER_LINEAR)
        for im in images[:5]
    ]
    u8_list = [(im * 255.0).astype(np.uint8) for im in aligned]
    merge = cv2.createMergeMertens()
    fused = merge.process(u8_list)
    return np.ascontiguousarray(np.clip(fused, 0.0, 1.0), dtype=np.float32)


def estimate_vertical_keystone(rgb: np.ndarray) -> float:
    """Estimate vertical perspective correction in [-0.6, 0.6] from dominant near-vertical edges."""
    src = np.clip(rgb.astype(np.float32), 0.0, 1.0)
    gray = cv2.cvtColor((src * 255.0).astype(np.uint8), cv2.COLOR_RGB2GRAY)
    sc = min(1.0, 512.0 / max(1, max(gray.shape)))
    if sc < 1.0:
        gray = cv2.resize(gray, (max(16, int(gray.shape[1] * sc)), max(16, int(gray.shape[0] * sc))), interpolation=cv2.INTER_AREA)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    mag = np.sqrt(gx * gx + gy * gy)
    w = gray.shape[1]
    left_tilts = []
    right_tilts = []
    thresh = max(35.0, float(np.percentile(mag, 88)))
    ys, xs = np.where((mag > thresh) & (np.abs(gx) > np.abs(gy) * 2.5))
    for y, x in zip(ys[::4], xs[::4]):
        # Edge direction perpendicular to gradient: (-gy, gx)
        tilt = float(np.clip(gy[y, x] / (gx[y, x] + (1e-5 if gx[y, x] >= 0 else -1e-5)), -0.35, 0.35))
        if x < w * 0.45:
            left_tilts.append(tilt)
        elif x > w * 0.55:
            right_tilts.append(tilt)
    if len(left_tilts) < 10 or len(right_tilts) < 10:
        return 0.0
    diff = float(np.median(right_tilts) - np.median(left_tilts))
    return float(np.clip(diff * 1.4, -0.6, 0.6))


_SKY_GRADIENTS: dict[str, tuple[tuple[float, float, float], tuple[float, float, float]]] = {
    "clear_azure": ((0.18, 0.48, 0.88), (0.76, 0.88, 0.98)),
    "golden_hour": ((0.32, 0.44, 0.72), (0.98, 0.76, 0.48)),
    "sunset_drama": ((0.22, 0.18, 0.42), (0.98, 0.48, 0.28)),
    "soft_overcast": ((0.64, 0.68, 0.74), (0.86, 0.88, 0.90)),
    "blue_twilight": ((0.06, 0.12, 0.28), (0.28, 0.44, 0.68)),
}


def replace_sky_with_relight(
    rgb: np.ndarray,
    *,
    preset: str = "golden_hour",
    strength: float = 0.85,
    relight: float = 0.25,
) -> np.ndarray:
    """Replace bright upper-frame sky pixels with a studio gradient sky + subtle ambient ground relight."""
    src = np.clip(rgb.astype(np.float32), 0.0, 1.0)
    h, w = src.shape[:2]
    top_col, hor_col = _SKY_GRADIENTS.get(preset, _SKY_GRADIENTS["golden_hour"])
    t_y = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None, None]
    sky_img = np.array(top_col, dtype=np.float32)[None, None, :] * (1.0 - t_y) + np.array(hor_col, dtype=np.float32)[None, None, :] * t_y

    lum = 0.2126 * src[:, :, 0] + 0.7152 * src[:, :, 1] + 0.0722 * src[:, :, 2]
    gray_u8 = (lum * 255.0).astype(np.uint8)
    edges = np.abs(cv2.Laplacian(gray_u8, cv2.CV_32F)) / 255.0
    yy = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None]
    # Bright, smooth, upper-frame mask with soft feather
    height_w = np.clip((0.68 - yy) / 0.28, 0.0, 1.0)
    bright_w = np.clip((lum - 0.38) / 0.28, 0.0, 1.0)
    smooth_w = np.clip(1.0 - edges * 5.0, 0.0, 1.0)
    sky_mask = cv2.GaussianBlur(height_w * bright_w * smooth_w, (0, 0), sigmaX=max(2.0, min(w, h) * 0.01))
    s = float(np.clip(strength, 0.0, 1.0))
    m3 = (sky_mask * s)[:, :, None]
    out = src * (1.0 - m3) + sky_img * m3

    rl = float(np.clip(relight, 0.0, 1.0))
    if rl > 0.01:
        tint = np.array(hor_col, dtype=np.float32)[None, None, :]
        fg_w = ((1.0 - sky_mask) * rl * 0.16)[:, :, None]
        out = out * (1.0 - fg_w) + (out * tint * 1.15) * fg_w
    return np.ascontiguousarray(np.clip(out, 0.0, 1.0), dtype=np.float32)

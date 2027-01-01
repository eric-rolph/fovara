from __future__ import annotations

import threading
from typing import Callable

import numpy as np
import torch


def _adaptive_tile_size(device: torch.device, requested: int | None = None) -> int:
    if requested is not None and requested >= 128:
        return int(requested)
    if device.type == "cuda" and torch.cuda.is_available():
        free_b, _ = torch.cuda.mem_get_info(device)
        free_gb = free_b / (1024 ** 3)
        if free_gb >= 12.0:
            return 768
        if free_gb >= 6.0:
            return 512
        return 384
    if device.type == "mps":
        return 512
    return 384


def _make_blend_window_1d(length: int, pad_start: int, pad_end: int) -> np.ndarray:
    """Raised-cosine (Hann) ramp on interior overlap regions; 1.0 on outer image borders."""
    w = np.ones(length, dtype=np.float32)
    if pad_start > 0:
        ramp = 0.5 * (1.0 - np.cos(np.pi * np.linspace(0.0, 1.0, pad_start, endpoint=False, dtype=np.float32)))
        w[:pad_start] = np.maximum(ramp, 1e-4)
    if pad_end > 0:
        ramp = 0.5 * (1.0 + np.cos(np.pi * np.linspace(0.0, 1.0, pad_end, endpoint=False, dtype=np.float32)))
        w[-pad_end:] = np.maximum(ramp, 1e-4)
    return w


def _compute_tile_starts(size: int, tile_size: int, overlap: int) -> list[int]:
    if size <= tile_size:
        return [0]
    step = max(64, tile_size - overlap)
    starts = list(range(0, size - tile_size, step))
    last = size - tile_size
    if not starts or starts[-1] != last:
        starts.append(last)
    return starts


def tiled_inference(
    rgb: np.ndarray,
    run_tile_fn: Callable[[torch.Tensor], torch.Tensor],
    *,
    scale: int,
    device: torch.device,
    tile_size: int | None = None,
    overlap: int = 48,
    progress_cb: Callable[[int, int, tuple[int, int, int, int]], None] | None = None,
    preview_cb: Callable[[np.ndarray], None] | None = None,
    cancel_event: threading.Event | None = None,
) -> np.ndarray:
    """Run a model over an RGB float32 [H, W, 3] image using seamless Hann-blended tiles with OOM recovery."""
    h, w, _ = rgb.shape
    cur_tile = _adaptive_tile_size(device, tile_size)
    cur_overlap = min(overlap, cur_tile // 4)

    while True:
        try:
            # Fast single-tile path when image already fits comfortably
            if h <= cur_tile and w <= cur_tile:
                if cancel_event and cancel_event.is_set():
                    raise InterruptedError("Cancelled")
                if progress_cb:
                    progress_cb(0, 1, (0, 0, w, h))
                t_in = torch.from_numpy(rgb.transpose(2, 0, 1)).unsqueeze(0).to(device=device, dtype=torch.float32)
                with torch.inference_mode():
                    t_out = run_tile_fn(t_in)
                out = t_out.squeeze(0).detach().to(dtype=torch.float32, device="cpu").numpy().transpose(1, 2, 0)
                if progress_cb:
                    progress_cb(1, 1, (0, 0, w, h))
                return np.ascontiguousarray(np.clip(out, 0.0, 1.0), dtype=np.float32)

            ys = _compute_tile_starts(h, cur_tile, cur_overlap)
            xs = _compute_tile_starts(w, cur_tile, cur_overlap)
            total = len(ys) * len(xs)

            out_h = h * scale
            out_w = w * scale
            accum = np.zeros((out_h, out_w, 3), dtype=np.float32)
            weight_sum = np.zeros((out_h, out_w, 1), dtype=np.float32)

            idx = 0
            for yi, y0 in enumerate(ys):
                y1 = min(h, y0 + cur_tile)
                for xi, x0 in enumerate(xs):
                    if cancel_event and cancel_event.is_set():
                        raise InterruptedError("Cancelled")
                    x1 = min(w, x0 + cur_tile)

                    patch = rgb[y0:y1, x0:x1, :]
                    t_in = torch.from_numpy(np.ascontiguousarray(patch.transpose(2, 0, 1))).unsqueeze(0).to(
                        device=device, dtype=torch.float32
                    )
                    with torch.inference_mode():
                        t_out = run_tile_fn(t_in)
                    tile_out = (
                        t_out.squeeze(0)
                        .detach()
                        .to(dtype=torch.float32, device="cpu")
                        .numpy()
                        .transpose(1, 2, 0)
                    )
                    tile_out = np.clip(tile_out, 0.0, 1.0)

                    oy0, oy1 = y0 * scale, y1 * scale
                    ox0, ox1 = x0 * scale, x1 * scale
                    th_out = oy1 - oy0
                    tw_out = ox1 - ox0
                    if tile_out.shape[0] != th_out or tile_out.shape[1] != tw_out:
                        tile_out = tile_out[:th_out, :tw_out, :]

                    pad_top = cur_overlap * scale if yi > 0 else 0
                    pad_bottom = cur_overlap * scale if yi < len(ys) - 1 else 0
                    pad_left = cur_overlap * scale if xi > 0 else 0
                    pad_right = cur_overlap * scale if xi < len(xs) - 1 else 0

                    wy = _make_blend_window_1d(th_out, min(pad_top, th_out // 2), min(pad_bottom, th_out // 2))
                    wx = _make_blend_window_1d(tw_out, min(pad_left, tw_out // 2), min(pad_right, tw_out // 2))
                    w2d = (wy[:, None] * wx[None, :])[:, :, None]

                    accum[oy0:oy1, ox0:ox1, :] += tile_out * w2d
                    weight_sum[oy0:oy1, ox0:ox1, :] += w2d

                    idx += 1
                    if progress_cb:
                        progress_cb(idx, total, (x0, y0, x1 - x0, y1 - y0))
                    if preview_cb and total > 1 and (idx == 1 or idx % 2 == 0 or idx == total):
                        partial = accum / np.maximum(weight_sum, 1e-6)
                        preview_cb(np.clip(partial, 0.0, 1.0))

            result = accum / np.maximum(weight_sum, 1e-6)
            return np.ascontiguousarray(np.clip(result, 0.0, 1.0), dtype=np.float32)

        except torch.cuda.OutOfMemoryError:
            if device.type == "cuda":
                torch.cuda.empty_cache()
            if cur_tile <= 128:
                raise
            cur_tile = max(128, cur_tile // 2)
            cur_overlap = min(32, cur_tile // 4)

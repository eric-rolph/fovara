from __future__ import annotations

import os
import threading
from collections import OrderedDict
from typing import Any, Callable

import numpy as np
import torch
from spandrel import ImageModelDescriptor, ModelLoader

from ..config import configure_torch_fast_paths, get_device
from ..models_registry import MODEL_SPECS, get_model_file_paths, is_model_installed
from .tiling import tiled_inference

configure_torch_fast_paths()
# Tune CPU thread pool for responsive local production workstations
if not torch.cuda.is_available():
    torch.set_num_threads(max(1, min(8, os.cpu_count() or 4)))


class SpandrelRunner:
    """LRU-cached Spandrel GPU model runner with bf16/fp16 selection and WDN denoise interpolation."""

    def __init__(self, max_cached: int = 3) -> None:
        self._lock = threading.Lock()
        self._cache: OrderedDict[str, tuple[ImageModelDescriptor[Any], torch.dtype]] = OrderedDict()
        self._max_cached = max_cached
        self._loader = ModelLoader()

    def _select_dtype(self, desc: ImageModelDescriptor[Any], device: torch.device) -> torch.dtype:
        if device.type == "cuda":
            if desc.supports_bfloat16 and torch.cuda.is_bf16_supported():
                return torch.bfloat16
            if desc.supports_half:
                return torch.float16
        return torch.float32

    def _load_interpolated_general(
        self, denoise_strength: float, device: torch.device
    ) -> tuple[ImageModelDescriptor[Any], torch.dtype]:
        d = float(np.clip(denoise_strength, 0.0, 1.0))
        base_path = get_model_file_paths("general")[0]
        wdn_path = get_model_file_paths("general_wdn")[0]
        sd_base = torch.load(str(base_path), map_location="cpu", weights_only=True)
        sd_wdn = torch.load(str(wdn_path), map_location="cpu", weights_only=True)
        key_base = "params" if isinstance(sd_base, dict) and "params" in sd_base else None
        key_wdn = "params" if isinstance(sd_wdn, dict) and "params" in sd_wdn else None
        tb = sd_base[key_base] if key_base else sd_base
        tw = sd_wdn[key_wdn] if key_wdn else sd_wdn
        blended = {
            k: ((1.0 - d) * v.float() + d * tw[k].float()).to(v.dtype) if k in tw and isinstance(v, torch.Tensor) else v
            for k, v in tb.items()
        }
        desc = self._loader.load_from_state_dict(blended)
        if not isinstance(desc, ImageModelDescriptor):
            raise RuntimeError("Loaded general model is not an ImageModelDescriptor")
        dtype = self._select_dtype(desc, device)
        desc.to(device=device, dtype=dtype)
        desc.eval()
        return desc, dtype

    def get_model(
        self,
        model_id: str,
        *,
        denoise_strength: float = 0.0,
        device: torch.device | None = None,
    ) -> tuple[ImageModelDescriptor[Any], torch.dtype]:
        dev = device or get_device()
        use_interp = (
            model_id == "general"
            and denoise_strength > 0.01
            and is_model_installed("general_wdn")
        )
        # Quantize denoise bucket to 0.05 increments to maximize cache hits
        d_bucket = round(float(np.clip(denoise_strength, 0.0, 1.0)) * 20) / 20.0 if use_interp else 0.0
        cache_key = f"{model_id}|d={d_bucket:.2f}|dev={dev}"

        with self._lock:
            if cache_key in self._cache:
                self._cache.move_to_end(cache_key)
                return self._cache[cache_key]

            if not is_model_installed(model_id):
                spec = MODEL_SPECS.get(model_id)
                name = spec.name if spec else model_id
                raise FileNotFoundError(f"Model '{name}' ({model_id}) is not installed. Download it in Model Manager.")

            if use_interp:
                entry = self._load_interpolated_general(d_bucket, dev)
            else:
                path = get_model_file_paths(model_id)[0]
                desc = self._loader.load_from_file(str(path))
                if not isinstance(desc, ImageModelDescriptor):
                    raise RuntimeError(f"Unsupported model type for {model_id}: {type(desc).__name__}")
                dtype = self._select_dtype(desc, dev)
                desc.to(device=dev, dtype=dtype)
                desc.eval()
                entry = (desc, dtype)

            self._cache[cache_key] = entry
            self._cache.move_to_end(cache_key)
            while len(self._cache) > self._max_cached:
                _, (old_desc, _) = self._cache.popitem(last=False)
                del old_desc
                if dev.type == "cuda":
                    torch.cuda.empty_cache()
            return entry

    def run(
        self,
        rgb: np.ndarray,
        model_id: str,
        *,
        denoise_strength: float = 0.0,
        fbcnn_quality: float | None = None,
        tile_size: int | None = None,
        overlap: int = 48,
        device: torch.device | None = None,
        progress_cb: Callable[[int, int, tuple[int, int, int, int]], None] | None = None,
        preview_cb: Callable[[np.ndarray], None] | None = None,
        cancel_event: threading.Event | None = None,
    ) -> tuple[np.ndarray, int]:
        dev = device or get_device()
        desc, dtype = self.get_model(model_id, denoise_strength=denoise_strength, device=dev)
        scale = int(desc.scale)
        arch_id = desc.architecture.id

        def _tile_fn(t_in: torch.Tensor) -> torch.Tensor:
            x = t_in.to(device=dev, dtype=dtype)
            if arch_id == "FBCNN" and fbcnn_quality is not None:
                qf = torch.tensor([[float(np.clip(fbcnn_quality, 0.0, 1.0))]], device=dev, dtype=dtype)
                h, w = x.shape[-2:]
                pad_h = (8 - h % 8) % 8
                pad_w = (8 - w % 8) % 8
                if pad_h or pad_w:
                    x = torch.nn.functional.pad(x, (0, pad_w, 0, pad_h), mode="reflect")
                out = desc.model(x, qf)
                if isinstance(out, (tuple, list)):
                    out = out[0]
                return out[..., :h, :w].clamp(0.0, 1.0)
            return desc(x)

        result = tiled_inference(
            rgb,
            _tile_fn,
            scale=scale,
            device=dev,
            tile_size=tile_size,
            overlap=overlap,
            progress_cb=progress_cb,
            preview_cb=preview_cb,
            cancel_event=cancel_event,
        )
        return result, scale

    def unload_all(self) -> None:
        with self._lock:
            self._cache.clear()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


_GLOBAL_RUNNER: SpandrelRunner | None = None


def get_spandrel_runner() -> SpandrelRunner:
    global _GLOBAL_RUNNER
    if _GLOBAL_RUNNER is None:
        _GLOBAL_RUNNER = SpandrelRunner(max_cached=3)
    return _GLOBAL_RUNNER

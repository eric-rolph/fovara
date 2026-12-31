from __future__ import annotations

import json
import os
import platform
import tempfile
import threading
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch

PACKAGE_ROOT = Path(__file__).resolve().parent.parent


def get_data_dir() -> Path:
    env = os.environ.get("FOVARA_DATA_DIR")
    base = Path(env).expanduser().resolve() if env else (PACKAGE_ROOT / ".data")
    base.mkdir(parents=True, exist_ok=True)
    return base


def get_models_dir() -> Path:
    d = get_data_dir() / "models"
    d.mkdir(parents=True, exist_ok=True)
    return d


def get_custom_models_dir() -> Path:
    d = get_models_dir() / "custom"
    d.mkdir(parents=True, exist_ok=True)
    return d


def get_uploads_dir() -> Path:
    d = get_data_dir() / "uploads"
    d.mkdir(parents=True, exist_ok=True)
    return d


def get_outputs_dir() -> Path:
    d = get_data_dir() / "outputs"
    d.mkdir(parents=True, exist_ok=True)
    return d


def get_cache_dir() -> Path:
    d = get_data_dir() / "cache"
    d.mkdir(parents=True, exist_ok=True)
    return d


def get_samples_dir() -> Path:
    d = PACKAGE_ROOT / "samples"
    d.mkdir(parents=True, exist_ok=True)
    return d


def get_presets_path() -> Path:
    return get_data_dir() / "presets.json"


def get_frontend_dist_dir() -> Path:
    return PACKAGE_ROOT / "frontend" / "dist"


_ATOMIC_LOCK = threading.Lock()


def atomic_write_json(path: Path, data: Any) -> None:
    """SSD-safe atomic JSON write via temp file + os.replace."""
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(data, indent=2, ensure_ascii=False)
    with _ATOMIC_LOCK:
        fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                f.write(payload)
            os.replace(tmp_name, path)
        except Exception:
            try:
                os.unlink(tmp_name)
            except OSError:
                pass
            raise


def configure_torch_fast_paths() -> None:
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = False


def get_device() -> torch.device:
    forced = os.environ.get("FOVARA_DEVICE")
    if forced:
        return torch.device(forced)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


@dataclass
class HardwareInfo:
    device: str
    gpu_name: str
    cuda_version: str | None
    torch_version: str
    vram_total_mb: int
    vram_free_mb: int
    vram_used_mb: int
    supports_bf16: bool
    supports_fp16: bool
    platform_name: str
    python_version: str
    models_dir: str
    outputs_dir: str
    heif_available: bool
    kandinsky_available: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def get_hardware_info() -> HardwareInfo:
    dev = get_device()
    gpu_name = "CPU"
    cuda_ver = torch.version.cuda
    vram_total_mb = 0
    vram_free_mb = 0
    vram_used_mb = 0
    supports_bf16 = False
    supports_fp16 = False

    if dev.type == "cuda" and torch.cuda.is_available():
        idx = dev.index if dev.index is not None else 0
        props = torch.cuda.get_device_properties(idx)
        gpu_name = props.name
        free_b, total_b = torch.cuda.mem_get_info(idx)
        vram_total_mb = int(total_b // (1024 * 1024))
        vram_free_mb = int(free_b // (1024 * 1024))
        vram_used_mb = max(0, vram_total_mb - vram_free_mb)
        supports_bf16 = bool(torch.cuda.is_bf16_supported())
        supports_fp16 = True
    elif dev.type == "mps":
        gpu_name = "Apple Silicon (MPS)"
        supports_fp16 = True

    try:
        import pillow_heif  # noqa: F401
        heif_ok = True
    except Exception:
        heif_ok = False

    try:
        import kandinsky_image_sr  # noqa: F401
        kand_ok = True
    except Exception:
        kand_ok = False

    return HardwareInfo(
        device=str(dev),
        gpu_name=gpu_name,
        cuda_version=cuda_ver,
        torch_version=torch.__version__,
        vram_total_mb=vram_total_mb,
        vram_free_mb=vram_free_mb,
        vram_used_mb=vram_used_mb,
        supports_bf16=supports_bf16,
        supports_fp16=supports_fp16,
        platform_name=f"{platform.system()} {platform.release()}",
        python_version=platform.python_version(),
        models_dir=str(get_models_dir()),
        outputs_dir=str(get_outputs_dir()),
        heif_available=heif_ok,
        kandinsky_available=kand_ok,
    )

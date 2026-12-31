from __future__ import annotations

import os
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageOps

try:
    import pillow_heif

    pillow_heif.register_heif_opener()
except Exception:
    pass


SUPPORTED_IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".tif", ".tiff", ".bmp", ".heic", ".heif"}


@dataclass
class LoadedImage:
    rgb: np.ndarray  # float32 [H, W, 3] in [0, 1]
    alpha: np.ndarray | None  # float32 [H, W] in [0, 1] or None
    exif_bytes: bytes | None
    icc_profile: bytes | None
    original_format: str | None
    original_mtime: float | None
    width: int
    height: int
    bit_depth: int


def load_image(path: str | Path) -> LoadedImage:
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"Image not found: {p}")
    mtime = p.stat().st_mtime

    with Image.open(p) as raw:
        orig_fmt = raw.format
        icc = raw.info.get("icc_profile")
        exif_bytes = raw.info.get("exif")
        mode = raw.mode

        # Handle 16-bit grayscale / RGB PNG/TIFF cleanly
        if mode in ("I;16", "I;16L", "I;16B", "I"):
            arr = np.array(raw, dtype=np.float32)
            max_val = 65535.0 if arr.max() > 255.0 else 255.0
            gray = np.clip(arr / max_val, 0.0, 1.0)
            rgb = np.stack([gray, gray, gray], axis=-1)
            return LoadedImage(
                rgb=rgb,
                alpha=None,
                exif_bytes=exif_bytes,
                icc_profile=icc,
                original_format=orig_fmt,
                original_mtime=mtime,
                width=rgb.shape[1],
                height=rgb.shape[0],
                bit_depth=16,
            )

        upright = ImageOps.exif_transpose(raw)
        has_alpha = upright.mode in ("RGBA", "LA") or ("transparency" in upright.info)
        if has_alpha:
            rgba = np.array(upright.convert("RGBA"), dtype=np.float32) / 255.0
            rgb = rgba[..., :3]
            alpha = rgba[..., 3]
        else:
            rgb = np.array(upright.convert("RGB"), dtype=np.float32) / 255.0
            alpha = None

    return LoadedImage(
        rgb=np.ascontiguousarray(rgb, dtype=np.float32),
        alpha=np.ascontiguousarray(alpha, dtype=np.float32) if alpha is not None else None,
        exif_bytes=exif_bytes,
        icc_profile=icc,
        original_format=orig_fmt,
        original_mtime=mtime,
        width=int(rgb.shape[1]),
        height=int(rgb.shape[0]),
        bit_depth=8,
    )


def unique_non_overwrite_path(dest: Path) -> Path:
    if not dest.exists():
        return dest
    stem = dest.stem
    suffix = dest.suffix
    parent = dest.parent
    idx = 1
    while True:
        cand = parent / f"{stem}_{idx}{suffix}"
        if not cand.exists():
            return cand
        idx += 1


def _strip_exif_orientation(exif_bytes: bytes | None) -> bytes | None:
    if not exif_bytes:
        return None
    try:
        import piexif

        data = piexif.load(exif_bytes)
        if "0th" in data and piexif.ImageIFD.Orientation in data["0th"]:
            data["0th"][piexif.ImageIFD.Orientation] = 1
        return piexif.dump(data)
    except Exception:
        return exif_bytes


def array_to_pil(rgb: np.ndarray, alpha: np.ndarray | None = None) -> Image.Image:
    rgb_u8 = np.clip(np.rint(rgb * 255.0), 0, 255).astype(np.uint8)
    if alpha is not None:
        a_u8 = np.clip(np.rint(alpha * 255.0), 0, 255).astype(np.uint8)
        rgba = np.dstack([rgb_u8, a_u8])
        return Image.fromarray(rgba, mode="RGBA")
    return Image.fromarray(rgb_u8, mode="RGB")


def save_image(
    rgb: np.ndarray,
    dest_path: str | Path,
    *,
    alpha: np.ndarray | None = None,
    fmt: str = "png",
    quality: int = 92,
    exif_bytes: bytes | None = None,
    icc_profile: bytes | None = None,
    preserve_exif: bool = True,
    preserve_mtime: float | None = None,
    allow_overwrite: bool = False,
) -> Path:
    fmt_l = fmt.lower().lstrip(".")
    ext_map = {
        "png": ".png",
        "png16": ".png",
        "jpg": ".jpg",
        "jpeg": ".jpg",
        "webp": ".webp",
        "tif": ".tiff",
        "tiff": ".tiff",
    }
    if fmt_l not in ext_map:
        raise ValueError(f"Unsupported export format: {fmt}")

    dest = Path(dest_path)
    if dest.suffix.lower() not in set(ext_map.values()):
        dest = dest.with_suffix(ext_map[fmt_l])
    dest.parent.mkdir(parents=True, exist_ok=True)
    if not allow_overwrite:
        dest = unique_non_overwrite_path(dest)

    clean_exif = _strip_exif_orientation(exif_bytes) if preserve_exif else None
    save_kwargs: dict[str, Any] = {}
    if icc_profile:
        save_kwargs["icc_profile"] = icc_profile

    fd, tmp_name = tempfile.mkstemp(prefix=f".{dest.stem}.", suffix=dest.suffix, dir=str(dest.parent))
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        if fmt_l == "png16":
            import cv2

            rgb_u16 = np.clip(np.rint(rgb * 65535.0), 0, 65535).astype(np.uint16)
            bgr_u16 = cv2.cvtColor(rgb_u16, cv2.COLOR_RGB2BGR)
            if alpha is not None:
                a_u16 = np.clip(np.rint(alpha * 65535.0), 0, 65535).astype(np.uint16)
                bgra_u16 = np.dstack([bgr_u16, a_u16])
                ok = cv2.imwrite(str(tmp_path), bgra_u16)
            else:
                ok = cv2.imwrite(str(tmp_path), bgr_u16)
            if not ok:
                raise RuntimeError("Failed to encode 16-bit PNG")
        elif fmt_l in ("jpg", "jpeg"):
            img = array_to_pil(rgb, None)  # JPEG has no alpha
            save_kwargs["quality"] = int(max(1, min(100, quality)))
            save_kwargs["subsampling"] = 0 if quality >= 90 else 2
            save_kwargs["optimize"] = True
            if clean_exif:
                save_kwargs["exif"] = clean_exif
            img.save(tmp_path, format="JPEG", **save_kwargs)
        elif fmt_l == "webp":
            img = array_to_pil(rgb, alpha)
            save_kwargs["quality"] = int(max(1, min(100, quality)))
            save_kwargs["method"] = 4
            if clean_exif:
                save_kwargs["exif"] = clean_exif
            img.save(tmp_path, format="WEBP", **save_kwargs)
        elif fmt_l in ("tif", "tiff"):
            img = array_to_pil(rgb, alpha)
            save_kwargs["compression"] = "tiff_lzw"
            if clean_exif:
                save_kwargs["exif"] = clean_exif
            img.save(tmp_path, format="TIFF", **save_kwargs)
        else:
            img = array_to_pil(rgb, alpha)
            save_kwargs["compress_level"] = 4
            if clean_exif:
                save_kwargs["exif"] = clean_exif
            img.save(tmp_path, format="PNG", **save_kwargs)

        os.replace(tmp_path, dest)
        if preserve_mtime is not None:
            try:
                os.utime(dest, (preserve_mtime, preserve_mtime))
            except OSError:
                pass
        return dest
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise


def encode_preview_jpeg(rgb: np.ndarray, max_dim: int = 1600, quality: int = 88) -> bytes:
    import io

    img = array_to_pil(rgb, None)
    w, h = img.size
    if max(w, h) > max_dim:
        scale = max_dim / max(w, h)
        img = img.resize((max(1, int(w * scale)), max(1, int(h * scale))), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=quality)
    return buf.getvalue()

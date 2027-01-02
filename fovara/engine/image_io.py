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


RAW_IMAGE_EXTS = {".dng", ".cr2", ".cr3", ".nef", ".arw", ".raf", ".orf", ".rw2", ".pef", ".srw"}
SUPPORTED_IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".tif", ".tiff", ".bmp", ".heic", ".heif"} | RAW_IMAGE_EXTS


def is_raw_available() -> bool:
    try:
        import rawpy  # noqa: F401
        return True
    except Exception:
        return False


def _apply_exif_orientation_array(arr: np.ndarray, exif_bytes: bytes | None) -> np.ndarray:
    if not exif_bytes:
        return arr
    try:
        import piexif

        data = piexif.load(exif_bytes)
        ori = data.get("0th", {}).get(piexif.ImageIFD.Orientation, 1)
        if ori == 3:
            return np.ascontiguousarray(np.rot90(arr, 2))
        if ori == 6:
            return np.ascontiguousarray(np.rot90(arr, 3))
        if ori == 8:
            return np.ascontiguousarray(np.rot90(arr, 1))
        if ori == 2:
            return np.ascontiguousarray(arr[:, ::-1, ...])
        if ori == 4:
            return np.ascontiguousarray(arr[::-1, :, ...])
        if ori == 5:
            return np.ascontiguousarray(np.rot90(arr[:, ::-1, ...], 1))
        if ori == 7:
            return np.ascontiguousarray(np.rot90(arr[:, ::-1, ...], 3))
    except Exception:
        pass
    return arr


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
    ext = p.suffix.lower()

    # Camera RAW decoding via LibRaw (rawpy) at full 16-bit precision
    if ext in RAW_IMAGE_EXTS:
        if not is_raw_available():
            raise RuntimeError(f"Camera RAW format '{ext}' requires rawpy (`pip install rawpy`).")
        import rawpy

        with rawpy.imread(str(p)) as raw:
            rgb_u16 = raw.postprocess(output_bps=16, use_camera_wb=True, no_auto_bright=False)
        rgb = np.ascontiguousarray(rgb_u16.astype(np.float32) / 65535.0, dtype=np.float32)
        return LoadedImage(
            rgb=rgb,
            alpha=None,
            exif_bytes=None,
            icc_profile=None,
            original_format=ext.lstrip(".").upper(),
            original_mtime=mtime,
            width=int(rgb.shape[1]),
            height=int(rgb.shape[0]),
            bit_depth=16,
        )

    # Preserve true 16-bit RGB/RGBA TIFF & PNG instead of letting Pillow downsample to 8-bit
    if ext in (".tif", ".tiff"):
        try:
            import tifffile

            t_arr = tifffile.imread(str(p))
            if t_arr.dtype == np.uint16:
                with Image.open(p) as meta_img:
                    orig_fmt = meta_img.format or "TIFF"
                    icc = meta_img.info.get("icc_profile")
                    exif_bytes = meta_img.info.get("exif")
                arr = _apply_exif_orientation_array(t_arr, exif_bytes)
                if arr.ndim == 2:
                    g = np.clip(arr.astype(np.float32) / 65535.0, 0.0, 1.0)
                    rgb = np.stack([g, g, g], axis=-1)
                    alpha = None
                elif arr.ndim == 3 and arr.shape[2] >= 4:
                    f = np.clip(arr.astype(np.float32) / 65535.0, 0.0, 1.0)
                    rgb = f[..., :3]
                    alpha = f[..., 3]
                else:
                    rgb = np.clip(arr[..., :3].astype(np.float32) / 65535.0, 0.0, 1.0)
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
                    bit_depth=16,
                )
        except Exception:
            pass

    if ext == ".png":
        try:
            import cv2

            c_arr = cv2.imread(str(p), cv2.IMREAD_UNCHANGED)
            if c_arr is not None and c_arr.dtype == np.uint16:
                with Image.open(p) as meta_img:
                    orig_fmt = meta_img.format or "PNG"
                    icc = meta_img.info.get("icc_profile")
                    exif_bytes = meta_img.info.get("exif")
                arr = _apply_exif_orientation_array(c_arr, exif_bytes)
                if arr.ndim == 2:
                    g = np.clip(arr.astype(np.float32) / 65535.0, 0.0, 1.0)
                    rgb = np.stack([g, g, g], axis=-1)
                    alpha = None
                elif arr.ndim == 3 and arr.shape[2] == 4:
                    bgra = arr.astype(np.float32) / 65535.0
                    rgb = np.clip(bgra[..., [2, 1, 0]], 0.0, 1.0)
                    alpha = np.clip(bgra[..., 3], 0.0, 1.0)
                else:
                    rgb = np.clip(arr[..., [2, 1, 0]].astype(np.float32) / 65535.0, 0.0, 1.0)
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
                    bit_depth=16,
                )
        except Exception:
            pass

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


def read_png_recipe(path: str | Path) -> str | None:
    """Read embedded Fovara JSON recipe from a PNG tEXt metadata chunk, if present."""
    try:
        with Image.open(path) as im:
            raw = im.info.get("fovara_recipe")
            return raw if isinstance(raw, str) and raw.strip() else None
    except Exception:
        return None


def _pascal_name_padded4(name: str) -> bytes:
    raw = name.encode("latin-1", errors="replace")[:250]
    buf = bytes([len(raw)]) + raw
    pad = (4 - (len(buf) % 4)) % 4
    return buf + (b"\x00" * pad)


def save_layered_psd(
    layers: list[tuple[str, np.ndarray, np.ndarray | None]],
    dest_path: str | Path,
) -> Path:
    """Write a standards-compliant Adobe Photoshop PSD v1 (8-bit RGB/RGBA) with named uncompressed layers."""
    import struct

    if not layers:
        raise ValueError("save_layered_psd requires at least one layer")
    h, w = layers[0][1].shape[:2]
    dest = Path(dest_path)
    if dest.suffix.lower() != ".psd":
        dest = dest.with_suffix(".psd")
    dest.parent.mkdir(parents=True, exist_ok=True)

    # Prepare normalized RGBA uint8 arrays (bottom layer first per PSD spec)
    norm_layers: list[tuple[str, np.ndarray]] = []
    for name, rgb, alpha in layers:
        r_u8 = np.clip(np.rint(rgb * 255.0), 0, 255).astype(np.uint8)
        if r_u8.shape[:2] != (h, w):
            import cv2
            r_u8 = cv2.resize(r_u8, (w, h), interpolation=cv2.INTER_LANCZOS4)
        if alpha is not None:
            a_u8 = np.clip(np.rint(alpha * 255.0), 0, 255).astype(np.uint8)
            if a_u8.shape[:2] != (h, w):
                import cv2
                a_u8 = cv2.resize(a_u8, (w, h), interpolation=cv2.INTER_LINEAR)
        else:
            a_u8 = np.full((h, w), 255, dtype=np.uint8)
        rgba = np.dstack([r_u8, a_u8])
        norm_layers.append((name, rgba))

    plane_len = w * h
    rec_chunks: list[bytes] = []
    data_chunks: list[bytes] = []
    for name, rgba in norm_layers:
        ch_info = b"".join(struct.pack(">hI", cid, plane_len + 2) for cid in (-1, 0, 1, 2))
        extra_inner = struct.pack(">II", 0, 0) + _pascal_name_padded4(name)
        rec = (
            struct.pack(">iiiiH", 0, 0, h, w, 4)
            + ch_info
            + b"8BIM"
            + b"norm"
            + bytes([255, 0, 0, 0])
            + struct.pack(">I", len(extra_inner))
            + extra_inner
        )
        rec_chunks.append(rec)
        # Channel order matches ch_info: A(-1), R(0), G(1), B(2)
        for ch_idx in (3, 0, 1, 2):
            data_chunks.append(struct.pack(">H", 0) + rgba[:, :, ch_idx].tobytes())

    layer_info = struct.pack(">h", len(norm_layers)) + b"".join(rec_chunks) + b"".join(data_chunks)
    if len(layer_info) % 2 == 1:
        layer_info += b"\x00"
    layer_info_block = struct.pack(">I", len(layer_info)) + layer_info
    lm_body = layer_info_block + struct.pack(">I", 0)  # global layer mask info = 0
    lm_section = struct.pack(">I", len(lm_body)) + lm_body

    # Flattened composite image (top layer RGBA) for OS/Photoshop thumbnail preview
    top_rgba = norm_layers[-1][1]
    composite = (
        struct.pack(">H", 0)
        + top_rgba[:, :, 0].tobytes()
        + top_rgba[:, :, 1].tobytes()
        + top_rgba[:, :, 2].tobytes()
        + top_rgba[:, :, 3].tobytes()
    )

    header = struct.pack(">4sH6sHIIHH", b"8BPS", 1, b"\x00" * 6, 4, h, w, 8, 3)
    with open(dest, "wb") as f:
        f.write(header)
        f.write(struct.pack(">I", 0))  # color mode data
        f.write(struct.pack(">I", 0))  # image resources
        f.write(lm_section)
        f.write(composite)
    return dest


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
    recipe_json: str | None = None,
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
        "tiff16": ".tiff",
        "psd": ".psd",
    }
    if fmt_l not in ext_map:
        raise ValueError(f"Unsupported export format: {fmt}")

    dest = Path(dest_path)
    if dest.suffix.lower() not in set(ext_map.values()):
        dest = dest.with_suffix(ext_map[fmt_l])
    dest.parent.mkdir(parents=True, exist_ok=True)
    if not allow_overwrite:
        dest = unique_non_overwrite_path(dest)

    if fmt_l == "psd":
        return save_layered_psd([("Enhanced (Fovara)", rgb, alpha)], dest)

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
        elif fmt_l == "tiff16":
            import tifffile

            rgb_u16 = np.clip(np.rint(rgb * 65535.0), 0, 65535).astype(np.uint16)
            if alpha is not None:
                a_u16 = np.clip(np.rint(alpha * 65535.0), 0, 65535).astype(np.uint16)
                out_arr = np.dstack([rgb_u16, a_u16])
            else:
                out_arr = rgb_u16
            tifffile.imwrite(str(tmp_path), out_arr, compression="zlib", photometric="rgb")
        elif fmt_l in ("tif", "tiff"):
            img = array_to_pil(rgb, alpha)
            save_kwargs["compression"] = "tiff_lzw"
            if clean_exif:
                save_kwargs["exif"] = clean_exif
            img.save(tmp_path, format="TIFF", **save_kwargs)
        else:
            from PIL.PngImagePlugin import PngInfo

            img = array_to_pil(rgb, alpha)
            save_kwargs["compress_level"] = 4
            if clean_exif:
                save_kwargs["exif"] = clean_exif
            if recipe_json:
                info = PngInfo()
                info.add_text("fovara_recipe", recipe_json)
                save_kwargs["pnginfo"] = info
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

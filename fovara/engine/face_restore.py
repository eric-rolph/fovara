from __future__ import annotations

import threading
from typing import Any

import cv2
import numpy as np
import torch
from spandrel import ImageModelDescriptor, ModelLoader

from ..config import get_device
from ..models_registry import get_model_file_paths, is_model_installed

# Standard FFHQ 5-point canonical landmark template for 512x512 aligned face crop
_FFHQ_TEMPLATE_512 = np.array(
    [
        [192.98138, 239.94708],
        [318.90277, 240.1936],
        [256.63416, 314.01935],
        [201.26117, 371.41043],
        [313.08905, 371.15118],
    ],
    dtype=np.float32,
)

_LOCK = threading.Lock()
_GFPGAN_CACHE: tuple[ImageModelDescriptor[Any], torch.dtype, torch.device] | None = None
_YUNET_PATH_WARNED = False


def _get_yunet_path() -> str | None:
    paths = get_model_file_paths("face_restore")
    for p in paths:
        if p.name.endswith(".onnx") and p.is_file() and p.stat().st_size > 1024:
            return str(p)
    return None


def detect_faces(rgb: np.ndarray, score_threshold: float = 0.6) -> list[dict[str, Any]]:
    """Detect faces with 5 landmarks via YuNet ONNX (fallback to OpenCV Haar cascade)."""
    h, w = rgb.shape[:2]
    bgr_u8 = cv2.cvtColor(np.clip(np.rint(rgb * 255.0), 0, 255).astype(np.uint8), cv2.COLOR_RGB2BGR)

    yunet_path = _get_yunet_path()
    if yunet_path is not None and hasattr(cv2, "FaceDetectorYN"):
        try:
            # Cap detector input to 1280 for speed while returning coords in native image space
            det_scale = min(1.0, 1280.0 / max(h, w))
            dw, dh = max(32, int(w * det_scale)), max(32, int(h * det_scale))
            det_img = cv2.resize(bgr_u8, (dw, dh), interpolation=cv2.INTER_AREA) if det_scale < 1.0 else bgr_u8
            detector = cv2.FaceDetectorYN.create(
                yunet_path,
                "",
                (dw, dh),
                score_threshold=score_threshold,
                nms_threshold=0.3,
                top_k=5000,
            )
            _, raw = detector.detect(det_img)
            if raw is None or len(raw) == 0:
                return []
            inv = 1.0 / det_scale
            faces: list[dict[str, Any]] = []
            for row in raw:
                x, y, fw, fh = [float(v) * inv for v in row[:4]]
                landmarks = np.array(
                    [
                        [row[4] * inv, row[5] * inv],  # right eye
                        [row[6] * inv, row[7] * inv],  # left eye
                        [row[8] * inv, row[9] * inv],  # nose
                        [row[10] * inv, row[11] * inv],  # right mouth
                        [row[12] * inv, row[13] * inv],  # left mouth
                    ],
                    dtype=np.float32,
                )
                score = float(row[14])
                faces.append(
                    {
                        "bbox": [x, y, fw, fh],
                        "landmarks": landmarks,
                        "score": score,
                        "detector": "yunet",
                    }
                )
            faces.sort(key=lambda f: f["bbox"][2] * f["bbox"][3], reverse=True)
            return faces
        except Exception:
            pass

    # Fallback: Haar frontal face cascade (no landmarks — synthesized template box)
    gray = cv2.cvtColor(bgr_u8, cv2.COLOR_BGR2GRAY)
    cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    cascade = cv2.CascadeClassifier(cascade_path)
    rects = cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(32, 32))
    faces = []
    for (x, y, fw, fh) in rects:
        lm = np.array(
            [
                [x + fw * 0.34, y + fh * 0.40],
                [x + fw * 0.66, y + fh * 0.40],
                [x + fw * 0.50, y + fh * 0.56],
                [x + fw * 0.36, y + fh * 0.74],
                [x + fw * 0.64, y + fh * 0.74],
            ],
            dtype=np.float32,
        )
        faces.append(
            {
                "bbox": [float(x), float(y), float(fw), float(fh)],
                "landmarks": lm,
                "score": 0.75,
                "detector": "haar",
            }
        )
    faces.sort(key=lambda f: f["bbox"][2] * f["bbox"][3], reverse=True)
    return faces


def _get_gfpgan(device: torch.device) -> tuple[ImageModelDescriptor[Any], torch.dtype]:
    global _GFPGAN_CACHE
    with _LOCK:
        if _GFPGAN_CACHE is not None and _GFPGAN_CACHE[2] == device:
            return _GFPGAN_CACHE[0], _GFPGAN_CACHE[1]
        if not is_model_installed("face_restore"):
            raise FileNotFoundError("Face restoration model (GFPGAN v1.4 + YuNet) is not installed.")
        pth = [p for p in get_model_file_paths("face_restore") if p.name.endswith(".pth")][0]
        desc = ModelLoader().load_from_file(str(pth))
        if not isinstance(desc, ImageModelDescriptor):
            raise RuntimeError("GFPGAN weights did not load as an ImageModelDescriptor")
        # GFPGAN supports bfloat16, NOT fp16
        dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float32
        desc.to(device=device, dtype=dtype)
        desc.eval()
        _GFPGAN_CACHE = (desc, dtype, device)
        return desc, dtype


def _make_face_blend_mask_512() -> np.ndarray:
    mask = np.zeros((512, 512), dtype=np.float32)
    cv2.ellipse(mask, (256, 268), (185, 220), 0, 0, 360, 1.0, -1)
    mask = cv2.GaussianBlur(mask, (0, 0), sigmaX=24, sigmaY=24)
    # Taper border slightly so affine warp edges never show
    border = 16
    mask[:border, :] *= np.linspace(0.0, 1.0, border, dtype=np.float32)[:, None]
    mask[-border:, :] *= np.linspace(1.0, 0.0, border, dtype=np.float32)[:, None]
    mask[:, :border] *= np.linspace(0.0, 1.0, border, dtype=np.float32)[None, :]
    mask[:, -border:] *= np.linspace(1.0, 0.0, border, dtype=np.float32)[None, :]
    return np.clip(mask, 0.0, 1.0)


def restore_faces(
    rgb: np.ndarray,
    *,
    strength: float = 0.72,
    enabled_indices: list[int] | None = None,
    device: torch.device | None = None,
) -> tuple[np.ndarray, int]:
    """Detect, align to FFHQ 512x512, restore via GFPGAN v1.4, and blend softly back."""
    s = float(np.clip(strength, 0.0, 1.0))
    if s <= 0.01:
        return rgb, 0

    dev = device or get_device()
    faces = detect_faces(rgb)
    if not faces:
        return rgb, 0

    desc, dtype = _get_gfpgan(dev)
    h, w = rgb.shape[:2]
    out = rgb.copy()
    mask_512 = _make_face_blend_mask_512()
    restored_count = 0

    for idx, face in enumerate(faces):
        if enabled_indices is not None and idx not in enabled_indices:
            continue
        lm = face["landmarks"]
        mat, _ = cv2.estimateAffinePartial2D(lm, _FFHQ_TEMPLATE_512, method=cv2.LMEDS)
        if mat is None:
            continue

        crop_512 = cv2.warpAffine(
            out,
            mat,
            (512, 512),
            flags=cv2.INTER_CUBIC,
            borderMode=cv2.BORDER_REFLECT_101,
        )
        # CRITICAL: GFPGAN expects [-1, 1] input and outputs [-1, 1]
        t_in = torch.from_numpy(crop_512.transpose(2, 0, 1)).unsqueeze(0).to(device=dev, dtype=dtype)
        t_norm = t_in * 2.0 - 1.0
        with torch.inference_mode():
            pred = desc.model(t_norm)[0]
        pred_01 = ((pred.float() + 1.0) * 0.5).clamp(0.0, 1.0)
        restored_512 = pred_01.squeeze(0).cpu().numpy().transpose(1, 2, 0)

        inv_mask = cv2.warpAffine(
            mask_512,
            mat,
            (w, h),
            flags=cv2.WARP_INVERSE_MAP | cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0.0,
        )
        warped_face = cv2.warpAffine(
            restored_512,
            mat,
            (w, h),
            flags=cv2.WARP_INVERSE_MAP | cv2.INTER_CUBIC,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0.0,
        )
        alpha = np.clip(inv_mask * s, 0.0, 1.0)[:, :, None]
        out = out * (1.0 - alpha) + warped_face * alpha
        restored_count += 1

    return np.ascontiguousarray(np.clip(out, 0.0, 1.0), dtype=np.float32), restored_count


def unload_face_model() -> None:
    global _GFPGAN_CACHE
    with _LOCK:
        _GFPGAN_CACHE = None
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

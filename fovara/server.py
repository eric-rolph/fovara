from __future__ import annotations

import asyncio
import base64
import io
import json
import logging
import shutil
import tempfile
import uuid
from contextlib import asynccontextmanager
from dataclasses import asdict
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from PIL import Image
from pydantic import BaseModel, Field

from .config import (
    get_cache_dir,
    get_frontend_dist_dir,
    get_hardware_info,
    get_outputs_dir,
    get_samples_dir,
    get_uploads_dir,
    set_active_device,
)
from .engine.spandrel_runner import get_spandrel_runner
from .engine.diagnostics import analyze_image
from .engine.image_io import (
    SUPPORTED_IMAGE_EXTS,
    array_to_pil,
    encode_preview_jpeg,
    load_image,
    save_image,
    save_layered_psd,
)
from .engine.inpaint import detect_dust_and_scratches
from .engine.pipeline import PipelineOptions, run_pipeline
from .engine.postprocess import apply_pre_edits
from .jobs import JobManager, JobRecord
from .models_registry import (
    MODEL_SPECS,
    download_model,
    import_custom_model,
    is_model_installed,
    list_models,
    remove_model,
)
from .presets import delete_user_preset, list_presets, save_user_preset


class _QuietSystemFilter(logging.Filter):
    """Suppress noisy uvicorn access logs for polling routes (SSD hygiene)."""

    def filter(self, record: logging.LogRecord) -> bool:
        msg = record.getMessage()
        return '"/api/system' not in msg and '"/ws' not in msg


logging.getLogger("uvicorn.access").addFilter(_QuietSystemFilter())

JOBS = JobManager()

# Lightweight in-memory index of uploaded images, job artifacts, and live tile previews
IMAGES: dict[str, dict[str, Any]] = {}
ARTIFACTS: dict[str, dict[str, Any]] = {}
LIVE_PREVIEWS: dict[str, bytes] = {}


def _decode_mask_data_url(data_url: str | None) -> np.ndarray | None:
    if not data_url:
        return None
    if "," in data_url:
        _, b64 = data_url.split(",", 1)
    else:
        b64 = data_url
    raw = base64.b64decode(b64)
    img = Image.open(io.BytesIO(raw)).convert("L")
    return np.array(img, dtype=np.uint8)


def _register_image_file(path: Path, display_name: str, *, is_sample: bool = False) -> dict[str, Any]:
    loaded = load_image(path)
    img_id = f"sample_{path.stem}" if is_sample else uuid.uuid4().hex[:12]
    info = {
        "id": img_id,
        "name": display_name,
        "path": str(path),
        "width": loaded.width,
        "height": loaded.height,
        "has_alpha": loaded.alpha is not None,
        "bit_depth": loaded.bit_depth,
        "original_format": loaded.original_format or path.suffix.lstrip(".").upper(),
        "original_mtime": loaded.original_mtime,
        "is_sample": is_sample,
        "size_bytes": path.stat().st_size,
    }
    IMAGES[img_id] = info
    return info


@asynccontextmanager
async def lifespan(_app: FastAPI):
    JOBS.set_loop(asyncio.get_running_loop())
    # Index built-in sample images on boot
    sdir = get_samples_dir()
    for p in sorted(sdir.iterdir()):
        if p.is_file() and p.suffix.lower() in SUPPORTED_IMAGE_EXTS:
            try:
                _register_image_file(p, p.name, is_sample=True)
            except Exception:
                pass
    yield
    JOBS.shutdown()


app = FastAPI(title="Fovara", version="1.1.0", lifespan=lifespan)


class PrivateNetworkAccessMiddleware:
    """ASGI middleware enabling Chrome/Edge PNA bridge from Cloudflare Workers HTTPS -> 127.0.0.1."""

    def __init__(self, asgi_app):
        self.asgi_app = asgi_app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            await self.asgi_app(scope, receive, send)
            return

        headers = {k.decode("latin1").lower(): v.decode("latin1") for k, v in scope.get("headers", [])}
        origin = headers.get("origin")
        is_pna_req = headers.get("access-control-request-private-network", "").lower() == "true"

        if scope["method"] == "OPTIONS" and origin:
            resp_headers = [
                (b"access-control-allow-origin", origin.encode("latin1")),
                (b"access-control-allow-methods", b"GET, POST, PUT, DELETE, OPTIONS"),
                (b"access-control-allow-headers", headers.get("access-control-request-headers", "Content-Type").encode("latin1")),
                (b"access-control-allow-private-network", b"true"),
                (b"access-control-max-age", b"86400"),
                (b"vary", b"Origin"),
            ]
            await send({"type": "http.response.start", "status": 204, "headers": resp_headers})
            await send({"type": "http.response.body", "body": b""})
            return

        async def _send_wrapper(message):
            if message["type"] == "http.response.start" and origin:
                hdrs = list(message.get("headers", []))
                existing = {k.lower() for k, _ in hdrs}
                if b"access-control-allow-origin" not in existing:
                    hdrs.append((b"access-control-allow-origin", origin.encode("latin1")))
                if is_pna_req or b"access-control-allow-private-network" not in existing:
                    hdrs.append((b"access-control-allow-private-network", b"true"))
                message["headers"] = hdrs
            await send(message)

        await self.asgi_app(scope, receive, _send_wrapper)


app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)
# Register AFTER CORSMiddleware so it executes FIRST (LIFO) and handles Chrome PNA OPTIONS
app.add_middleware(PrivateNetworkAccessMiddleware)


class EnhanceRequest(BaseModel):
    image_id: str
    options: dict[str, Any] = Field(default_factory=dict)
    inpaint_mask_data_url: str | None = None
    protect_mask_data_url: str | None = None


class ArenaRequest(BaseModel):
    image_id: str
    model_ids: list[str]
    scale_factor: float = 4.0
    crop: dict[str, float] | None = None
    dejpeg: bool = False
    color_lock: float = 0.0


class BatchRequest(BaseModel):
    image_ids: list[str]
    options: dict[str, Any] = Field(default_factory=dict)
    export_dir: str | None = None
    fmt: str = "png"
    quality: int = 92
    preserve_exif: bool = True
    preserve_mtime: bool = False
    filename_template: str = "{name}_{model}_{scale}x"


class ExportRequest(BaseModel):
    fmt: str = "png"
    quality: int = 92
    preserve_exif: bool = True
    preserve_mtime: bool = False
    output_dir: str | None = None
    filename: str | None = None


class PresetSaveRequest(BaseModel):
    name: str
    description: str = ""
    options: dict[str, Any] = Field(default_factory=dict)


class AutoScratchRequest(BaseModel):
    sensitivity: float = 0.55
    crop: dict[str, float] | None = None
    rotate_deg: int = 0
    straighten_deg: float = 0.0
    flip_h: bool = False
    flip_v: bool = False


class PointSelectRequest(BaseModel):
    rx: float = Field(..., ge=0.0, le=1.0)
    ry: float = Field(..., ge=0.0, le=1.0)
    points: list[dict[str, Any]] | None = None


class DeviceSwitchRequest(BaseModel):
    device: str


@app.get("/api/system")
def api_system() -> dict[str, Any]:
    return get_hardware_info().to_dict()


@app.get("/api/bridge/ping")
def api_bridge_ping() -> dict[str, Any]:
    hw = get_hardware_info()
    installed_count = sum(1 for m in list_models(include_hidden=False) if m.get("installed"))
    return {
        "ok": True,
        "app": "fovara",
        "version": "1.1.0",
        "mode": "local",
        "device": hw.device,
        "gpu_name": hw.gpu_name,
        "vram_total_mb": hw.vram_total_mb,
        "vram_used_mb": hw.vram_used_mb,
        "models_installed": installed_count,
        "capabilities": [
            "optical_sharpen",
            "deconvolution",
            "spandrel_40",
            "face_restore",
            "lama_inpaint",
            "colorize",
            "heic",
        ],
    }


@app.post("/api/system/device")
def api_set_device(req: DeviceSwitchRequest) -> dict[str, Any]:
    try:
        set_active_device(req.device)
        get_spandrel_runner().unload_all()
        hw = get_hardware_info().to_dict()
        JOBS.broadcast({"type": "hello", "system": hw})
        return hw
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/api/models")
def api_models() -> dict[str, Any]:
    return {"models": list_models(include_hidden=True)}


@app.post("/api/models/{model_id}/download")
def api_download_model(model_id: str) -> dict[str, Any]:
    if model_id not in MODEL_SPECS:
        raise HTTPException(status_code=404, detail=f"Unknown model id: {model_id}")

    def _run(job: JobRecord, progress_cb):
        def _cb(frac: float, done: int, total: int, msg: str) -> None:
            mb_d = done / (1024 * 1024)
            mb_t = max(1, total) / (1024 * 1024)
            progress_cb(frac, f"{msg} ({mb_d:.1f} / {mb_t:.1f} MB)")

        saved = download_model(model_id, progress_cb=_cb, cancel_event=job.cancel_event)
        JOBS.broadcast({"type": "models_changed"})
        return {"model_id": model_id, "files": [str(p) for p in saved]}

    job = JOBS.submit("download", _run, meta={"model_id": model_id}, lane="download")
    return {"job": job.to_dict()}


@app.delete("/api/models/{model_id}")
def api_delete_model(model_id: str) -> dict[str, Any]:
    ok = remove_model(model_id)
    if not ok:
        raise HTTPException(status_code=404, detail="Model weights not found on disk")
    JOBS.broadcast({"type": "models_changed"})
    return {"removed": True, "model_id": model_id}


@app.post("/api/models/import")
async def api_import_model(file: UploadFile = File(...)) -> dict[str, Any]:
    if not file.filename:
        raise HTTPException(status_code=400, detail="Missing filename")
    with tempfile.NamedTemporaryFile(suffix=Path(file.filename).suffix, delete=False) as tmp:
        tmp_path = Path(tmp.name)
        shutil.copyfileobj(file.file, tmp)
    try:
        meta = import_custom_model(file.filename, tmp_path)
        JOBS.broadcast({"type": "models_changed"})
        return {"model": meta}
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    finally:
        tmp_path.unlink(missing_ok=True)


@app.get("/api/samples")
def api_samples() -> dict[str, Any]:
    manifest_path = get_samples_dir() / "showcase" / "manifest.json"
    manifest: dict[str, Any] = {}
    if manifest_path.is_file():
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except Exception:
            manifest = {}
    items = []
    for v in IMAGES.values():
        if not v.get("is_sample"):
            continue
        rec = dict(v)
        sc = manifest.get(rec["id"])
        if sc:
            rec["showcase"] = {
                "after_url": sc["after_url"],
                "heatmap_url": sc["heatmap_url"],
                "output_size": sc["output_size"],
                "total_ms": sc["total_ms"],
                "sharpness_gain_pct": sc["sharpness_gain_pct"],
                "model_id": sc["model_id"],
                "method_en": sc["method_en"],
                "method_zh": sc["method_zh"],
            }
        items.append(rec)
    items.sort(key=lambda x: x["name"])
    return {"samples": items}


@app.get("/samples/showcase/{filename}")
def api_sample_showcase_file(filename: str):
    showcase_dir = (get_samples_dir() / "showcase").resolve()
    target = (showcase_dir / Path(filename).name).resolve()
    if not str(target).startswith(str(showcase_dir)) or not target.is_file():
        raise HTTPException(status_code=404, detail="Showcase asset not found")
    return FileResponse(target)


@app.post("/api/images/upload")
async def api_upload_image(file: UploadFile = File(...)) -> dict[str, Any]:
    orig_name = Path(file.filename or "upload.png").name
    ext = Path(orig_name).suffix.lower()
    if ext not in SUPPORTED_IMAGE_EXTS:
        raise HTTPException(status_code=400, detail=f"Unsupported image type: {ext}")
    dest = get_uploads_dir() / f"{uuid.uuid4().hex[:12]}{ext}"
    with open(dest, "wb") as out:
        shutil.copyfileobj(file.file, out)
    try:
        info = _register_image_file(dest, orig_name, is_sample=False)
        return {"image": info}
    except Exception as exc:
        dest.unlink(missing_ok=True)
        raise HTTPException(status_code=400, detail=f"Failed to decode image: {exc}") from exc


@app.get("/api/images/{image_id}")
def api_get_image(image_id: str, thumb: bool = False):
    info = IMAGES.get(image_id)
    if not info:
        raise HTTPException(status_code=404, detail="Image not found")
    path = Path(info["path"])
    if not path.is_file():
        raise HTTPException(status_code=404, detail="Image file missing")
    if thumb:
        loaded = load_image(path)
        data = encode_preview_jpeg(loaded.rgb, max_dim=320, quality=82)
        return Response(content=data, media_type="image/jpeg")
    return FileResponse(path)


@app.get("/api/images/{image_id}/analyze")
def api_analyze_image(image_id: str) -> dict[str, Any]:
    info = IMAGES.get(image_id)
    if not info:
        raise HTTPException(status_code=404, detail="Image not found")
    loaded = load_image(info["path"])
    diag = analyze_image(loaded.rgb, has_alpha=loaded.alpha is not None)
    return {"image_id": image_id, "diagnostics": diag.to_dict()}


@app.post("/api/images/{image_id}/auto-tone")
def api_auto_tone(image_id: str) -> dict[str, Any]:
    from .engine.postprocess import estimate_auto_tone

    info = IMAGES.get(image_id)
    if not info:
        raise HTTPException(status_code=404, detail="Image not found")
    loaded = load_image(info["path"])
    recipe = estimate_auto_tone(loaded.rgb)
    return {"image_id": image_id, "recipe": recipe}


@app.post("/api/images/{image_id}/auto-scratch-mask")
def api_auto_scratch_mask(image_id: str, req: AutoScratchRequest) -> dict[str, Any]:
    info = IMAGES.get(image_id)
    if not info:
        raise HTTPException(status_code=404, detail="Image not found")
    loaded = load_image(info["path"])
    work, _ = apply_pre_edits(
        loaded.rgb,
        None,
        crop=req.crop,
        rotate_deg=req.rotate_deg,
        straighten_deg=req.straighten_deg,
        flip_h=req.flip_h,
        flip_v=req.flip_v,
    )
    mask = detect_dust_and_scratches(work, sensitivity=req.sensitivity)
    coverage = float(np.mean(mask > 127) * 100.0)
    # Encode as transparent-white RGBA PNG so frontend draws cleanly onto mask canvas
    buf = io.BytesIO()
    Image.fromarray(mask, mode="L").save(buf, format="PNG")
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return {
        "mask_data_url": f"data:image/png;base64,{b64}",
        "coverage_pct": round(coverage, 2),
        "width": int(mask.shape[1]),
        "height": int(mask.shape[0]),
    }


@app.post("/api/images/{image_id}/subject-mask")
def api_subject_mask(image_id: str, feather_px: float = 8.0, cutout_model: str = "fast") -> dict[str, Any]:
    from .engine.subject_mask import compute_subject_mask

    info = IMAGES.get(image_id)
    if not info:
        raise HTTPException(status_code=404, detail="Image not found")
    if not is_model_installed("subject_mask") and not is_model_installed("birefnet"):
        raise HTTPException(status_code=409, detail="No cutout model (u2netp or birefnet) is installed")
    loaded = load_image(info["path"])
    mask = compute_subject_mask(loaded.rgb, feather_px=feather_px, cutout_model=cutout_model)
    coverage = float(np.mean(mask > 0.5) * 100.0)
    buf = io.BytesIO()
    Image.fromarray(np.clip(mask * 255.0, 0, 255).astype(np.uint8), mode="L").save(buf, format="PNG")
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return {
        "mask_data_url": f"data:image/png;base64,{b64}",
        "coverage_pct": round(coverage, 1),
        "width": int(mask.shape[1]),
        "height": int(mask.shape[0]),
    }


@app.post("/api/images/{image_id}/depth-sample")
def api_depth_sample(image_id: str, req: PointSelectRequest) -> dict[str, Any]:
    from .engine.depth_map import compute_depth_map

    info = IMAGES.get(image_id)
    if not info:
        raise HTTPException(status_code=404, detail="Image not found")
    if not is_model_installed("depth_anything"):
        raise HTTPException(status_code=409, detail="depth_anything ONNX model is not installed")
    loaded = load_image(info["path"])
    depth_map = compute_depth_map(loaded.rgb)
    if depth_map is None:
        raise HTTPException(status_code=409, detail="depth_anything ONNX model is not installed")
    h, w = depth_map.shape[:2]
    sx = max(0, min(w - 1, int(req.rx * w)))
    sy = max(0, min(h - 1, int(req.ry * h)))
    return {"depth": round(float(depth_map[sy, sx]), 4), "width": int(w), "height": int(h)}


@app.post("/api/images/{image_id}/sam-select")
def api_sam_select(image_id: str, req: PointSelectRequest) -> dict[str, Any]:
    from .engine.sam_select import compute_sam_point_mask

    info = IMAGES.get(image_id)
    if not info:
        raise HTTPException(status_code=404, detail="Image not found")
    if not is_model_installed("sam_slimsam"):
        raise HTTPException(status_code=409, detail="sam_slimsam (SlimSAM-77) is not installed")
    loaded = load_image(info["path"])
    mask_u8, iou = compute_sam_point_mask(loaded.rgb, req.rx, req.ry, image_key=image_id, points=req.points)
    coverage = float(np.mean(mask_u8 > 127) * 100.0)
    buf = io.BytesIO()
    Image.fromarray(mask_u8, mode="L").save(buf, format="PNG")
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return {
        "mask_data_url": f"data:image/png;base64,{b64}",
        "iou": round(float(iou), 4),
        "coverage_pct": round(coverage, 1),
        "width": int(mask_u8.shape[1]),
        "height": int(mask_u8.shape[0]),
    }


@app.post("/api/enhance")
def api_enhance(req: EnhanceRequest) -> dict[str, Any]:
    info = IMAGES.get(req.image_id)
    if not info:
        raise HTTPException(status_code=404, detail="Image not found")
    inpaint_mask = _decode_mask_data_url(req.inpaint_mask_data_url)
    protect_mask = _decode_mask_data_url(req.protect_mask_data_url)
    opts = PipelineOptions.from_dict(req.options)

    def _run(job: JobRecord, progress_cb):
        loaded = load_image(info["path"])
        seq = [0]

        def _live_preview(partial_rgb: np.ndarray) -> None:
            seq[0] += 1
            LIVE_PREVIEWS[job.id] = encode_preview_jpeg(partial_rgb, max_dim=960, quality=72)
            JOBS.broadcast(
                {
                    "type": "live_preview",
                    "job_id": job.id,
                    "image_id": req.image_id,
                    "seq": seq[0],
                    "url": f"/api/jobs/{job.id}/live-preview?seq={seq[0]}",
                }
            )

        res = run_pipeline(
            loaded.rgb,
            opts,
            alpha=loaded.alpha,
            inpaint_mask_u8=inpaint_mask,
            protect_mask_u8=protect_mask,
            progress_cb=progress_cb,
            live_preview_cb=_live_preview,
            cancel_event=job.cancel_event,
        )
        LIVE_PREVIEWS.pop(job.id, None)
        cdir = get_cache_dir()
        res_path = cdir / f"{job.id}_result.png"
        base_path = cdir / f"{job.id}_baseline.png"
        heat_path = cdir / f"{job.id}_heatmap.png"

        save_image(res.rgb, res_path, alpha=res.alpha, fmt="png", allow_overwrite=True)
        save_image(res.baseline_rgb, base_path, alpha=res.alpha, fmt="png", allow_overwrite=True)
        heat_pil = array_to_pil(res.heatmap_rgb, res.alpha)
        heat_pil.save(heat_path, format="PNG")

        ARTIFACTS[job.id] = {
            "image_id": req.image_id,
            "result_path": str(res_path),
            "baseline_path": str(base_path),
            "heatmap_path": str(heat_path),
            "rgb_exif": loaded.exif_bytes,
            "icc_profile": loaded.icc_profile,
            "orig_mtime": loaded.original_mtime,
            "orig_name": info["name"],
            "model_id": opts.model_id,
            "scale_factor": opts.scale_factor,
            "output_size": list(res.output_size),
            "options": asdict(opts),
        }
        return {
            "image_id": req.image_id,
            "input_size": list(res.input_size),
            "output_size": list(res.output_size),
            "total_ms": res.total_ms,
            "stage_timings_ms": res.stage_timings_ms,
            "metrics": res.metrics,
            "notes": res.notes,
            "result_url": f"/api/jobs/{job.id}/result",
            "baseline_url": f"/api/jobs/{job.id}/baseline",
            "heatmap_url": f"/api/jobs/{job.id}/heatmap",
        }

    job = JOBS.submit("enhance", _run, meta={"image_id": req.image_id, "model_id": opts.model_id})
    return {"job": job.to_dict()}


@app.post("/api/arena")
def api_arena(req: ArenaRequest) -> dict[str, Any]:
    info = IMAGES.get(req.image_id)
    if not info:
        raise HTTPException(status_code=404, detail="Image not found")
    model_ids = [m for m in req.model_ids if m == "none" or m in MODEL_SPECS or m.startswith("custom:")][:4]
    if not model_ids:
        raise HTTPException(status_code=400, detail="Select at least one valid model for Arena comparison")

    def _run(job: JobRecord, progress_cb):
        loaded = load_image(info["path"])
        work, _ = apply_pre_edits(loaded.rgb, None, crop=req.crop)
        # Keep Arena snappy on huge images by capping ROI input side to 768px
        h, w = work.shape[:2]
        if max(h, w) > 768:
            sc = 768.0 / max(h, w)
            work = cv2.resize(work, (max(1, int(w * sc)), max(1, int(h * sc))), interpolation=cv2.INTER_AREA)

        cdir = get_cache_dir()
        entries: list[dict[str, Any]] = []
        for idx, mid in enumerate(model_ids):
            if job.cancel_event.is_set():
                raise InterruptedError("Arena cancelled")
            spec = MODEL_SPECS.get(mid)
            if mid == "none":
                name = "Optical 1x (Zero Halo)"
            else:
                name = spec.name if spec else mid
                if not is_model_installed(mid):
                    entries.append({"model_id": mid, "name": name, "error": "Model not installed"})
                    continue
            progress_cb(idx / len(model_ids), f"Arena running {name} ({idx + 1}/{len(model_ids)})...")
            if mid == "none":
                opts = PipelineOptions(
                    model_id="none",
                    scale_factor=1.0,
                    deblur_mode="auto",
                    sharpen_amount=0.45,
                    micro_detail=0.30,
                    clarity=0.15,
                    edge_masking=0.015,
                    halo_guard=0.92,
                    luminance_only=True,
                )
            else:
                opts = PipelineOptions(
                    model_id=mid,
                    scale_factor=req.scale_factor,
                    dejpeg=req.dejpeg,
                    color_lock=req.color_lock,
                )
            res = run_pipeline(work, opts, cancel_event=job.cancel_event)
            out_path = cdir / f"{job.id}_arena_{idx}.jpg"
            array_to_pil(res.rgb, None).save(out_path, format="JPEG", quality=92)
            entries.append(
                {
                    "model_id": mid,
                    "name": name,
                    "total_ms": res.total_ms,
                    "output_size": list(res.output_size),
                    "metrics": res.metrics,
                    "image_url": f"/api/jobs/{job.id}/arena/{idx}",
                }
            )
        # Also store bicubic reference
        base_path = cdir / f"{job.id}_arena_base.jpg"
        tw = max((e["output_size"][0] for e in entries if "output_size" in e), default=work.shape[1] * 2)
        th = max((e["output_size"][1] for e in entries if "output_size" in e), default=work.shape[0] * 2)
        base = cv2.resize(work, (tw, th), interpolation=cv2.INTER_CUBIC)
        array_to_pil(np.clip(base, 0.0, 1.0), None).save(base_path, format="JPEG", quality=92)

        progress_cb(1.0, "Arena comparison complete")
        return {
            "entries": entries,
            "baseline_url": f"/api/jobs/{job.id}/arena/base",
            "input_size": [int(work.shape[1]), int(work.shape[0])],
        }

    job = JOBS.submit("arena", _run, meta={"image_id": req.image_id, "models": model_ids})
    return {"job": job.to_dict()}


@app.post("/api/batch")
def api_batch(req: BatchRequest) -> dict[str, Any]:
    if not req.image_ids:
        raise HTTPException(status_code=400, detail="No images provided for batch")
    opts = PipelineOptions.from_dict(req.options)
    out_dir = Path(req.export_dir).expanduser().resolve() if req.export_dir else get_outputs_dir()
    out_dir.mkdir(parents=True, exist_ok=True)

    def _run(job: JobRecord, progress_cb):
        outputs: list[dict[str, Any]] = []
        total = len(req.image_ids)
        for i, iid in enumerate(req.image_ids):
            if job.cancel_event.is_set():
                raise InterruptedError("Batch cancelled")
            info = IMAGES.get(iid)
            if not info:
                outputs.append({"image_id": iid, "error": "Image not found"})
                continue
            progress_cb(i / total, f"Batch {i + 1}/{total}: {info['name']}")
            loaded = load_image(info["path"])
            res = run_pipeline(loaded.rgb, opts, alpha=loaded.alpha, cancel_event=job.cancel_event)
            stem = Path(info["name"]).stem
            safe_model = opts.model_id.replace(":", "_").replace("/", "_")
            fname = req.filename_template.format(
                name=stem,
                model=safe_model,
                scale=str(opts.scale_factor).rstrip("0").rstrip("."),
            )
            saved = save_image(
                res.rgb,
                out_dir / fname,
                alpha=res.alpha,
                fmt=req.fmt,
                quality=req.quality,
                exif_bytes=loaded.exif_bytes,
                icc_profile=loaded.icc_profile,
                preserve_exif=req.preserve_exif,
                preserve_mtime=loaded.original_mtime if req.preserve_mtime else None,
                recipe_json=json.dumps(asdict(opts)),
            )
            outputs.append(
                {
                    "image_id": iid,
                    "name": info["name"],
                    "saved_path": str(saved),
                    "total_ms": res.total_ms,
                    "output_size": list(res.output_size),
                    "metrics": res.metrics,
                }
            )
        progress_cb(1.0, f"Batch complete ({len(outputs)} images saved to {out_dir})")
        return {"output_dir": str(out_dir), "items": outputs}

    job = JOBS.submit("batch", _run, meta={"count": len(req.image_ids), "model_id": opts.model_id})
    return {"job": job.to_dict()}


@app.get("/api/jobs")
def api_list_jobs() -> dict[str, Any]:
    return {"jobs": JOBS.list_jobs()}


@app.get("/api/jobs/{job_id}")
def api_get_job(job_id: str) -> dict[str, Any]:
    job = JOBS.get_job(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
    return {"job": job.to_dict()}


@app.post("/api/jobs/{job_id}/cancel")
def api_cancel_job(job_id: str) -> dict[str, Any]:
    ok = JOBS.cancel_job(job_id)
    if not ok:
        raise HTTPException(status_code=404, detail="Job not found")
    return {"cancelled": True, "job_id": job_id}


@app.get("/api/jobs/{job_id}/result")
def api_job_result(job_id: str):
    art = ARTIFACTS.get(job_id)
    if not art or not Path(art["result_path"]).is_file():
        raise HTTPException(status_code=404, detail="Result not found")
    return FileResponse(art["result_path"], media_type="image/png")


@app.get("/api/jobs/{job_id}/baseline")
def api_job_baseline(job_id: str):
    art = ARTIFACTS.get(job_id)
    if not art or not Path(art["baseline_path"]).is_file():
        raise HTTPException(status_code=404, detail="Baseline not found")
    return FileResponse(art["baseline_path"], media_type="image/png")


@app.get("/api/jobs/{job_id}/live-preview")
def api_job_live_preview(job_id: str):
    data = LIVE_PREVIEWS.get(job_id)
    if not data:
        raise HTTPException(status_code=404, detail="No live preview available")
    return Response(content=data, media_type="image/jpeg", headers={"Cache-Control": "no-store"})


@app.get("/api/jobs/{job_id}/heatmap")
def api_job_heatmap(job_id: str):
    art = ARTIFACTS.get(job_id)
    if not art or not Path(art["heatmap_path"]).is_file():
        raise HTTPException(status_code=404, detail="Heatmap not found")
    return FileResponse(art["heatmap_path"], media_type="image/png")


@app.get("/api/jobs/{job_id}/arena/{slot}")
def api_job_arena_image(job_id: str, slot: str):
    fname = f"{job_id}_arena_base.jpg" if slot == "base" else f"{job_id}_arena_{slot}.jpg"
    p = get_cache_dir() / fname
    if not p.is_file():
        raise HTTPException(status_code=404, detail="Arena image not found")
    return FileResponse(p, media_type="image/jpeg")


@app.post("/api/jobs/{job_id}/export")
def api_job_export(job_id: str, req: ExportRequest):
    art = ARTIFACTS.get(job_id)
    if not art or not Path(art["result_path"]).is_file():
        raise HTTPException(status_code=404, detail="Result not found")
    loaded = load_image(art["result_path"])
    out_dir = Path(req.output_dir).expanduser().resolve() if req.output_dir else get_outputs_dir()
    stem = Path(req.filename).stem if req.filename else f"{Path(art['orig_name']).stem}_{art['model_id'].replace(':', '_')}"
    recipe_str = json.dumps(art["options"]) if art.get("options") else None
    if req.fmt.lower().lstrip(".") == "psd" and art.get("baseline_path") and Path(art["baseline_path"]).is_file():
        base_loaded = load_image(art["baseline_path"])
        saved = save_layered_psd(
            [
                ("Original / Background", base_loaded.rgb, base_loaded.alpha),
                ("Enhanced (Fovara)", loaded.rgb, loaded.alpha),
            ],
            out_dir / stem,
        )
    else:
        saved = save_image(
            loaded.rgb,
            out_dir / stem,
            alpha=loaded.alpha,
            fmt=req.fmt,
            quality=req.quality,
            exif_bytes=art["rgb_exif"],
            icc_profile=art["icc_profile"],
            preserve_exif=req.preserve_exif,
            preserve_mtime=art["orig_mtime"] if req.preserve_mtime else None,
            recipe_json=recipe_str,
        )
    if req.output_dir:
        return {"saved_path": str(saved), "filename": saved.name}
    return FileResponse(saved, filename=saved.name, headers={"X-Saved-Path": str(saved)})


@app.get("/api/presets")
def api_get_presets() -> dict[str, Any]:
    return {"presets": list_presets()}


@app.post("/api/presets")
def api_save_preset(req: PresetSaveRequest) -> dict[str, Any]:
    try:
        entry = save_user_preset(req.name, req.options, req.description)
        return {"preset": entry}
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.delete("/api/presets/{name}")
def api_delete_preset(name: str) -> dict[str, Any]:
    ok = delete_user_preset(name)
    if not ok:
        raise HTTPException(status_code=404, detail="User preset not found")
    return {"deleted": True, "name": name}


@app.websocket("/ws")
async def websocket_endpoint(ws: WebSocket):
    await ws.accept()
    q = JOBS.register_ws()
    try:
        await ws.send_json({"type": "hello", "system": get_hardware_info().to_dict()})
        while True:
            try:
                msg = await asyncio.wait_for(q.get(), timeout=20.0)
                await ws.send_json(msg)
            except asyncio.TimeoutError:
                await ws.send_json({"type": "ping"})
    except WebSocketDisconnect:
        pass
    finally:
        JOBS.unregister_ws(q)


# Serve built React frontend at /
_DIST = get_frontend_dist_dir()
if (_DIST / "assets").is_dir():
    app.mount("/assets", StaticFiles(directory=str(_DIST / "assets")), name="assets")


@app.get("/{full_path:path}")
def serve_spa(full_path: str):
    if full_path.startswith("api/"):
        raise HTTPException(status_code=404, detail="API route not found")
    if _DIST.is_dir():
        candidate = (_DIST / full_path).resolve()
        if full_path and candidate.is_file() and str(candidate).startswith(str(_DIST.resolve())):
            return FileResponse(candidate)
        index_html = _DIST / "index.html"
        if index_html.is_file():
            return FileResponse(index_html)
    return {"status": "Fovara API running", "docs": "/docs", "frontend_built": False}

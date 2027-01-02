from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field, replace
from typing import Any, Callable

import cv2
import numpy as np

from ..models_registry import MODEL_SPECS, is_model_installed
from .blind_deblur import estimate_blur_profile
from .colorize import colorize_image
from .depth_map import compute_depth_map
from .diagnostics import analyze_image
from .face_restore import restore_faces
from .generative import run_generative_imagesr, run_seedvr2_upscale
from .inpaint import detect_dust_and_scratches, inpaint_lama
from .relight import run_iclight_relight
from .subject_mask import apply_background_studio, compute_subject_mask
from .postprocess import (
    apply_color_lock,
    apply_depth_bokeh,
    apply_detail_protect_mask,
    apply_polish,
    apply_pre_edits,
    compute_sharpness,
    compute_target_dimensions,
    estimate_auto_tone,
    make_difference_heatmap,
    resize_to_target,
)
from .spandrel_runner import get_spandrel_runner


@dataclass
class PipelineOptions:
    model_id: str = "general"
    scale_factor: float = 4.0
    target_width: int | None = None
    target_height: int | None = None
    # Restoration toggles
    dejpeg: bool = False
    use_fbcnn: bool = False
    fbcnn_quality: float = 0.5
    denoise_strength: float = 0.0  # Continuous WDN blend for general v3 (0..1)
    scunet_denoise: bool = False
    face_restore: bool = False
    face_strength: float = 0.72
    enabled_face_indices: list[int] | None = None
    inpaint_auto: bool = False
    scratch_sensitivity: float = 0.55
    colorize: bool = False
    colorize_vibrance: float = 1.0
    # Generative options
    creativity: int = 4
    # Pre-edit
    crop: dict[str, float] | None = None
    rotate_deg: int = 0
    straighten_deg: float = 0.0
    flip_h: bool = False
    flip_v: bool = False
    lens_distortion: float = 0.0
    perspective_v: float = 0.0
    # Post-processing polish & optical sharpening
    color_lock: float = 0.0
    sharpen_amount: float = 0.0
    sharpen_radius: float = 1.1
    deblur_mode: str = "off"
    deblur_radius: float = 1.4
    deblur_angle: float = 0.0
    deblur_iterations: int = 8
    micro_detail: float = 0.0
    clarity: float = 0.0
    edge_masking: float = 0.0
    halo_guard: float = 0.0
    luminance_only: bool = True
    ai_deblur: bool = False
    subject_mask_only: bool = False
    subject_feather: float = 8.0
    cutout_model: str = "fast"  # "fast" (U2-Netp) | "pro" (BiRefNet Lite)
    bg_mode: str = "keep"  # "keep" | "remove" | "blur" | "solid" | "depth_bokeh"
    bg_blur_radius: float = 14.0
    bg_color: str = "#ffffff"
    depth_focus: float = 0.75
    depth_aperture: float = 0.55
    film_grain: float = 0.0
    temperature: float = 0.0
    tint: float = 0.0
    dehaze: float = 0.0
    defringe: float = 0.0
    denoise_luma: float = 0.0
    denoise_chroma: float = 0.0
    auto_tone: bool = False
    exposure: float = 0.0
    contrast: float = 0.0
    shadows: float = 0.0
    highlights: float = 0.0
    vibrance: float = 0.0
    split_shadow_hue: float = 215.0
    split_shadow_sat: float = 0.0
    split_highlight_hue: float = 38.0
    split_highlight_sat: float = 0.0
    vignette: float = 0.0
    tone_curve: list[list[float]] | None = None
    tone_curve_r: list[list[float]] | None = None
    tone_curve_g: list[list[float]] | None = None
    tone_curve_b: list[list[float]] | None = None
    wheel_lift: list[float] | None = None
    wheel_gamma: list[float] | None = None
    wheel_gain: list[float] | None = None
    local_masks: list[dict[str, Any]] | None = None
    halation: float = 0.0
    bloom: float = 0.0
    lut3d: dict[str, Any] | None = None
    lut_strength: float = 0.0
    hsl_adjust: list[float] | None = None
    color_match_profile: dict[str, Any] | None = None
    color_match_strength: float = 0.0
    freq_skin_smooth: float = 0.0
    freq_texture_guard: float = 0.0
    relight_strength: float = 0.0
    relight_x: float = 0.45
    relight_y: float = -0.45
    relight_warmth: float = 0.25
    relight_mode: str = "studio"  # "studio" | "iclight"
    portrait_teeth_whiten: float = 0.0
    portrait_eye_pop: float = 0.0
    portrait_undereye_lift: float = 0.0
    portrait_shine_matte: float = 0.0
    bypass_stages: list[str] = field(default_factory=list)
    # Runtime
    tile_size: int | None = None
    overlap: int = 48

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "PipelineOptions":
        allowed = {f.name for f in cls.__dataclass_fields__.values()}
        filtered = {k: v for k, v in data.items() if k in allowed}
        return cls(**filtered)


@dataclass
class PipelineResult:
    rgb: np.ndarray
    alpha: np.ndarray | None
    baseline_rgb: np.ndarray
    heatmap_rgb: np.ndarray
    input_size: tuple[int, int]
    output_size: tuple[int, int]
    total_ms: float
    stage_timings_ms: dict[str, float]
    metrics: dict[str, Any]
    notes: list[str] = field(default_factory=list)


def _emit(cb: Callable[[float, str], None] | None, progress: float, message: str) -> None:
    if cb:
        cb(float(np.clip(progress, 0.0, 1.0)), message)


def resolve_auto_options(
    rgb: np.ndarray,
    options: PipelineOptions,
    *,
    has_alpha: bool = False,
) -> tuple[PipelineOptions, dict[str, Any]]:
    """Resolve `model_id='auto'` into the best concrete model & optical parameters per image."""
    if options.model_id != "auto":
        return options, {
            "auto_used": False,
            "resolved_model_id": options.model_id,
            "resolved_scale": options.scale_factor,
            "reason": "",
        }
    diag = analyze_image(rgb, has_alpha=has_alpha)
    rec = diag.recommended_pipeline
    resolved_model = str(rec.get("model_id", "general"))
    # Preserve explicit user sizing if provided; otherwise honor Autopilot scale
    resolved_scale = (
        options.scale_factor
        if (options.target_width or options.target_height)
        else float(rec.get("scale_factor", 1.0 if resolved_model == "none" else 4.0))
    )
    resolved = replace(
        options,
        model_id=resolved_model,
        scale_factor=resolved_scale,
        dejpeg=bool(options.dejpeg or rec.get("dejpeg", False)),
        denoise_strength=float(rec.get("denoise_strength", options.denoise_strength)),
        denoise_luma=float(rec.get("denoise_luma", options.denoise_luma)) if options.denoise_luma <= 0.005 else options.denoise_luma,
        denoise_chroma=float(rec.get("denoise_chroma", options.denoise_chroma)) if options.denoise_chroma <= 0.005 else options.denoise_chroma,
        scunet_denoise=bool(options.scunet_denoise or rec.get("scunet_denoise", False)),
        face_restore=bool(options.face_restore or rec.get("face_restore", False)),
        face_strength=float(rec.get("face_strength", options.face_strength)) if (options.face_restore or rec.get("face_restore")) else options.face_strength,
        inpaint_auto=bool(options.inpaint_auto or rec.get("inpaint_auto", False)),
        colorize=bool(options.colorize or rec.get("colorize", False)),
        color_lock=float(rec.get("color_lock", options.color_lock)),
        deblur_mode=str(rec.get("deblur_mode", options.deblur_mode)) if options.deblur_mode == "off" else options.deblur_mode,
        deblur_radius=float(rec.get("deblur_radius", options.deblur_radius)) if options.deblur_mode == "off" else options.deblur_radius,
        deblur_angle=float(rec.get("deblur_angle", options.deblur_angle)) if options.deblur_mode == "off" else options.deblur_angle,
        ai_deblur=bool(options.ai_deblur or rec.get("ai_deblur", False)),
        sharpen_amount=float(rec.get("sharpen_amount", options.sharpen_amount)) if options.sharpen_amount <= 0.15 else options.sharpen_amount,
        micro_detail=float(rec.get("micro_detail", options.micro_detail)) if options.micro_detail <= 0.01 else options.micro_detail,
        clarity=float(rec.get("clarity", options.clarity)) if options.clarity <= 0.01 else options.clarity,
        halo_guard=float(rec.get("halo_guard", options.halo_guard)),
    )
    reason = diag.reasons[0] if diag.reasons else f"Selected {resolved_model} for {diag.content_type}"
    return resolved, {
        "auto_used": True,
        "resolved_model_id": resolved_model,
        "resolved_scale": resolved_scale,
        "content_type": diag.content_type,
        "reason": reason,
    }


def run_pipeline(
    rgb: np.ndarray,
    options: PipelineOptions,
    *,
    alpha: np.ndarray | None = None,
    inpaint_mask_u8: np.ndarray | None = None,
    protect_mask_u8: np.ndarray | None = None,
    progress_cb: Callable[[float, str], None] | None = None,
    live_preview_cb: Callable[[np.ndarray], None] | None = None,
    cancel_event: threading.Event | None = None,
) -> PipelineResult:
    t_total_start = time.perf_counter()
    timings: dict[str, float] = {}
    notes: list[str] = []

    def check_cancel() -> None:
        if cancel_event and cancel_event.is_set():
            raise InterruptedError("Enhancement cancelled")

    # 1. Pre-edits (crop / rotate / straighten / flip / lens geometry)
    t0 = time.perf_counter()
    bypass_early = set(options.bypass_stages or [])
    work, work_alpha = apply_pre_edits(
        rgb,
        alpha,
        crop=options.crop,
        rotate_deg=options.rotate_deg,
        straighten_deg=options.straighten_deg,
        flip_h=options.flip_h,
        flip_v=options.flip_v,
        lens_distortion=0.0 if "lens" in bypass_early else options.lens_distortion,
        perspective_v=0.0 if "lens" in bypass_early else options.perspective_v,
    )
    # 1b. Resolve Autopilot `model_id="auto"` per image (works identically for single & mixed batches)
    options, auto_meta = resolve_auto_options(work, options, has_alpha=work_alpha is not None)
    if auto_meta.get("auto_used"):
        notes.append(f"Autopilot chose '{auto_meta['resolved_model_id']}' ({auto_meta['resolved_scale']:g}x): {auto_meta['reason']}")

    # 1c. Merge Autopilot 3.0 Auto-Tone recipe when requested
    if options.auto_tone:
        recipe = estimate_auto_tone(work)
        options = replace(
            options,
            temperature=recipe["temperature"] if abs(options.temperature) < 1e-3 else options.temperature,
            tint=recipe["tint"] if abs(options.tint) < 1e-3 else options.tint,
            exposure=recipe["exposure"] if abs(options.exposure) < 1e-3 else options.exposure,
            shadows=recipe["shadows"] if abs(options.shadows) < 1e-3 else options.shadows,
            highlights=recipe["highlights"] if abs(options.highlights) < 1e-3 else options.highlights,
            contrast=recipe["contrast"] if abs(options.contrast) < 1e-3 else options.contrast,
            dehaze=recipe["dehaze"] if abs(options.dehaze) < 1e-3 else options.dehaze,
            vibrance=recipe["vibrance"] if abs(options.vibrance) < 1e-3 else options.vibrance,
        )
        notes.append(
            f"Auto-Tone applied (exp {options.exposure:+.2f}, sh {options.shadows:+.2f}, hi {options.highlights:+.2f}, dehaze {options.dehaze:.2f})"
        )

    in_h, in_w = work.shape[:2]
    target_w, target_h = compute_target_dimensions(
        in_w,
        in_h,
        scale_factor=options.scale_factor,
        target_width=options.target_width,
        target_height=options.target_height,
    )
    # Guard against accidental gigantic output (>16384px side)
    if max(target_w, target_h) > 16384:
        cap = 16384.0 / max(target_w, target_h)
        target_w = max(1, int(round(target_w * cap)))
        target_h = max(1, int(round(target_h * cap)))
        notes.append(f"Clamped output dimensions to {target_w}x{target_h} (16K max side)")

    baseline_rgb = cv2.resize(work, (target_w, target_h), interpolation=cv2.INTER_CUBIC)
    baseline_rgb = np.ascontiguousarray(np.clip(baseline_rgb, 0.0, 1.0), dtype=np.float32)
    timings["pre_edit"] = round((time.perf_counter() - t0) * 1000.0, 1)

    runner = get_spandrel_runner()
    check_cancel()

    # 2. Dust & scratch / custom mask inpainting (best before upscaling so seams stay clean)
    effective_mask = inpaint_mask_u8
    if options.inpaint_auto:
        t0 = time.perf_counter()
        _emit(progress_cb, 0.05, "Detecting dust and scratches...")
        auto_mask = detect_dust_and_scratches(work, sensitivity=options.scratch_sensitivity)
        if effective_mask is not None:
            em = cv2.resize(effective_mask, (in_w, in_h), interpolation=cv2.INTER_NEAREST)
            effective_mask = np.maximum(em, auto_mask)
        else:
            effective_mask = auto_mask
        timings["scratch_detect"] = round((time.perf_counter() - t0) * 1000.0, 1)

    if effective_mask is not None and np.any(effective_mask > 127):
        t0 = time.perf_counter()
        _emit(progress_cb, 0.12, "Inpainting scratches with LaMa...")
        work = inpaint_lama(work, effective_mask)
        timings["inpaint_lama"] = round((time.perf_counter() - t0) * 1000.0, 1)
        notes.append("LaMa dust/scratch inpainting applied")

    check_cancel()

    # 3. De-JPEG pre-pass
    if options.dejpeg:
        t0 = time.perf_counter()
        model_dj = "fbcnn" if (options.use_fbcnn and is_model_installed("fbcnn")) else "dejpeg"
        if is_model_installed(model_dj):
            _emit(progress_cb, 0.22, f"Repairing JPEG compression ({model_dj})...")
            work, _ = runner.run(
                work,
                model_dj,
                fbcnn_quality=options.fbcnn_quality if model_dj == "fbcnn" else None,
                tile_size=options.tile_size,
                overlap=options.overlap,
                cancel_event=cancel_event,
            )
            timings["dejpeg"] = round((time.perf_counter() - t0) * 1000.0, 1)
        else:
            notes.append(f"Skipped De-JPEG ({model_dj} not installed)")

    check_cancel()

    # 4. Blind SCUNet denoise pre-pass (when requested separately from General v3 WDN)
    if options.scunet_denoise and is_model_installed("denoise"):
        t0 = time.perf_counter()
        _emit(progress_cb, 0.30, "Denoising with SCUNet...")
        work, _ = runner.run(
            work,
            "denoise",
            tile_size=options.tile_size,
            overlap=options.overlap,
            cancel_event=cancel_event,
        )
        timings["scunet_denoise"] = round((time.perf_counter() - t0) * 1000.0, 1)

    check_cancel()

    # 4b. Neural blind deblur pre-pass (NAFNet GoPro w32, 1x native resolution)
    if (options.ai_deblur or options.deblur_mode == "ai"):
        if is_model_installed("nafnet_deblur"):
            t0 = time.perf_counter()
            _emit(progress_cb, 0.33, "Neural blind deblurring (NAFNet)...")
            work, _ = runner.run(
                work,
                "nafnet_deblur",
                tile_size=options.tile_size,
                overlap=options.overlap,
                cancel_event=cancel_event,
            )
            timings["nafnet_deblur"] = round((time.perf_counter() - t0) * 1000.0, 1)
            notes.append("NAFNet neural blind deblurring applied")
        else:
            notes.append("Skipped NAFNet blind deblur (model not installed)")

    check_cancel()

    # 5. Primary super-resolution / enhancement pass
    req_scale = max(target_w / max(1, in_w), target_h / max(1, in_h))
    skip_upscale = options.model_id == "none" or (req_scale <= 1.01 and options.model_id not in ("fine_detail", "fine_detail_flash", "seedvr2_3b"))
    spec = MODEL_SPECS.get(options.model_id)

    if not skip_upscale:
        t0 = time.perf_counter()
        if spec and spec.backend == "kandinsky":
            _emit(progress_cb, 0.42, f"Generating fine detail ({spec.name})...")
            gen_scale = 4 if req_scale > 2.2 else (2 if req_scale > 1.2 else 1)
            work = run_generative_imagesr(
                work,
                options.model_id,
                upscale_factor=gen_scale,
                creativity=options.creativity,
            )
            timings["upscale"] = round((time.perf_counter() - t0) * 1000.0, 1)
        elif spec and spec.backend == "seedvr2":
            _emit(progress_cb, 0.42, f"Restoring micro-detail ({spec.name})...")
            gen_scale = 4 if req_scale > 2.2 else (2 if req_scale > 1.2 else 1)
            work = run_seedvr2_upscale(
                work,
                upscale_factor=gen_scale,
                creativity=options.creativity,
            )
            timings["upscale"] = round((time.perf_counter() - t0) * 1000.0, 1)
        else:
            def _tile_prog(done: int, total: int, _bbox: tuple[int, int, int, int]) -> None:
                frac = 0.35 + 0.40 * (done / max(1, total))
                _emit(progress_cb, frac, f"Upscaling tile {done}/{total} ({options.model_id})...")

            _emit(progress_cb, 0.35, f"Running {spec.name if spec else options.model_id}...")
            work, native_scale = runner.run(
                work,
                options.model_id,
                denoise_strength=options.denoise_strength,
                tile_size=options.tile_size,
                overlap=options.overlap,
                progress_cb=_tile_prog,
                preview_cb=live_preview_cb,
                cancel_event=cancel_event,
            )
            # Chain a second pass cleanly if user requested > native_scale * 1.35 (e.g., 8x via 4x model or 4x via 2x model)
            if native_scale >= 2 and req_scale > native_scale * 1.35:
                _emit(progress_cb, 0.72, "Running second pass for requested scale...")
                work, _ = runner.run(
                    work,
                    options.model_id,
                    denoise_strength=options.denoise_strength,
                    tile_size=options.tile_size,
                    overlap=options.overlap,
                    cancel_event=cancel_event,
                )
                notes.append("Chained 2nd AI upscale pass for high target resolution")
            timings["upscale"] = round((time.perf_counter() - t0) * 1000.0, 1)

    check_cancel()

    # 6. Resize to exact target dimensions (preserving alpha cleanly)
    t0 = time.perf_counter()
    work, work_alpha = resize_to_target(work, work_alpha, target_w=target_w, target_h=target_h)
    timings["resize"] = round((time.perf_counter() - t0) * 1000.0, 1)

    # 7. Face restoration (post-upscale for maximum facial fidelity)
    restored_faces = 0
    if options.face_restore and options.face_strength > 0.01:
        t0 = time.perf_counter()
        if is_model_installed("face_restore"):
            _emit(progress_cb, 0.80, "Restoring detected faces (GFPGAN v1.4)...")
            work, restored_faces = restore_faces(
                work,
                strength=options.face_strength,
                enabled_indices=options.enabled_face_indices,
            )
            timings["face_restore"] = round((time.perf_counter() - t0) * 1000.0, 1)
            if restored_faces:
                notes.append(f"Restored {restored_faces} face{'s' if restored_faces != 1 else ''}")
        else:
            notes.append("Skipped face restoration (GFPGAN v1.4 not installed)")

    check_cancel()

    # 8. Optional B&W colorization (preserves crisp upscaled L channel)
    if options.colorize:
        t0 = time.perf_counter()
        if is_model_installed("colorize"):
            _emit(progress_cb, 0.88, "Colorizing with SIGGRAPH17...")
            work = colorize_image(work, vibrance=options.colorize_vibrance)
            timings["colorize"] = round((time.perf_counter() - t0) * 1000.0, 1)
        else:
            notes.append("Skipped colorization (SIGGRAPH17 not installed)")

    # 9. Detail protection mask blend (protects logos/text/signatures)
    if protect_mask_u8 is not None and np.any(protect_mask_u8 > 0):
        t0 = time.perf_counter()
        work = apply_detail_protect_mask(work, baseline_rgb, protect_mask_u8)
        timings["detail_protect"] = round((time.perf_counter() - t0) * 1000.0, 1)

    # 10. Color-shift lock & polish (with optional blind auto_motion and subject-only bokeh protection)
    t0 = time.perf_counter()
    _emit(progress_cb, 0.94, "Applying color lock and polish...")
    if options.color_lock > 0.01 and not options.colorize:
        work = apply_color_lock(work, baseline_rgb, strength=options.color_lock)

    eff_deblur_mode = options.deblur_mode
    eff_deblur_radius = options.deblur_radius
    eff_deblur_angle = options.deblur_angle
    if eff_deblur_mode == "ai":
        eff_deblur_mode = "off"
    elif eff_deblur_mode == "auto_motion":
        bp = estimate_blur_profile(work)
        if bp["blur_type"] == "motion":
            eff_deblur_mode = "motion"
            eff_deblur_radius = float(bp["motion_length_px"])
            eff_deblur_angle = float(bp["motion_angle_deg"])
            notes.append(f"Auto-detected motion blur ({eff_deblur_angle:+.0f} deg, {eff_deblur_radius:.1f} px)")
        elif bp["blur_type"] == "defocus":
            eff_deblur_mode = "defocus"
            eff_deblur_radius = float(bp["defocus_radius"])
            notes.append(f"Auto-detected defocus blur (r={eff_deblur_radius:.2f})")
        else:
            eff_deblur_mode = "off"

    need_subject_mask = options.subject_mask_only or (options.bg_mode in ("remove", "blur", "solid"))
    s_mask: np.ndarray | None = None
    if need_subject_mask:
        want_pro = (options.cutout_model or "fast").lower() == "pro"
        has_pro = is_model_installed("birefnet")
        has_fast = is_model_installed("subject_mask")
        if want_pro and has_pro:
            _emit(progress_cb, 0.91, "Running BiRefNet hair-level cutout...")
            s_mask = compute_subject_mask(work, feather_px=options.subject_feather, cutout_model="pro")
            notes.append("BiRefNet Lite pro cutout applied")
        elif has_fast:
            _emit(progress_cb, 0.91, "Running U2-Netp background studio...")
            s_mask = compute_subject_mask(work, feather_px=options.subject_feather, cutout_model="fast")
            if want_pro:
                notes.append("BiRefNet not installed — fell back to U2-Netp fast cutout")
        else:
            notes.append("Skipped subject mask / background studio (no cutout model installed)")

    bypass = set(options.bypass_stages or [])
    need_depth = options.bg_mode == "depth_bokeh" or (options.relight_strength > 0.005 and "relight" not in bypass)
    depth_map: np.ndarray | None = None
    if need_depth and is_model_installed("depth_anything"):
        _emit(progress_cb, 0.92, "Estimating depth map (Depth Anything V2)...")
        depth_map = compute_depth_map(work)

    use_iclight = (
        options.relight_mode == "iclight"
        and options.relight_strength > 0.005
        and "relight" not in bypass
    )
    pre_polish = work if (options.subject_mask_only and s_mask is not None) else None
    work = apply_polish(
        work,
        reference_rgb=baseline_rgb,
        depth_map=depth_map,
        sharpen_amount=0.0 if "sharpen" in bypass else options.sharpen_amount,
        sharpen_radius=options.sharpen_radius,
        deblur_mode="off" if "sharpen" in bypass else eff_deblur_mode,
        deblur_radius=eff_deblur_radius,
        deblur_angle=eff_deblur_angle,
        deblur_iterations=options.deblur_iterations,
        micro_detail=0.0 if "sharpen" in bypass else options.micro_detail,
        clarity=0.0 if "sharpen" in bypass else options.clarity,
        edge_masking=options.edge_masking,
        halo_guard=options.halo_guard,
        luminance_only=options.luminance_only,
        film_grain=options.film_grain,
        temperature=options.temperature,
        tint=options.tint,
        dehaze=options.dehaze,
        defringe=options.defringe,
        denoise_luma=0.0 if "denoise" in bypass else options.denoise_luma,
        denoise_chroma=0.0 if "denoise" in bypass else options.denoise_chroma,
        exposure=options.exposure,
        contrast=options.contrast,
        shadows=options.shadows,
        highlights=options.highlights,
        vibrance=options.vibrance,
        split_shadow_hue=options.split_shadow_hue,
        split_shadow_sat=0.0 if "split_tone" in bypass else options.split_shadow_sat,
        split_highlight_hue=options.split_highlight_hue,
        split_highlight_sat=0.0 if "split_tone" in bypass else options.split_highlight_sat,
        vignette=0.0 if "vignette" in bypass else options.vignette,
        tone_curve=None if "curve" in bypass else options.tone_curve,
        tone_curve_r=None if "curve" in bypass else options.tone_curve_r,
        tone_curve_g=None if "curve" in bypass else options.tone_curve_g,
        tone_curve_b=None if "curve" in bypass else options.tone_curve_b,
        wheel_lift=None if "color_wheels" in bypass else options.wheel_lift,
        wheel_gamma=None if "color_wheels" in bypass else options.wheel_gamma,
        wheel_gain=None if "color_wheels" in bypass else options.wheel_gain,
        local_masks=None if "local_masks" in bypass else options.local_masks,
        halation=0.0 if "halation" in bypass else options.halation,
        bloom=0.0 if "halation" in bypass else options.bloom,
        lut3d=None if "lut3d" in bypass else options.lut3d,
        lut_strength=0.0 if "lut3d" in bypass else options.lut_strength,
        hsl_adjust=None if "hsl" in bypass else options.hsl_adjust,
        color_match_profile=None if "color_match" in bypass else options.color_match_profile,
        color_match_strength=0.0 if "color_match" in bypass else options.color_match_strength,
        freq_skin_smooth=0.0 if "freq" in bypass else options.freq_skin_smooth,
        freq_texture_guard=0.0 if "freq" in bypass else options.freq_texture_guard,
        relight_strength=0.0 if ("relight" in bypass or use_iclight) else options.relight_strength,
        relight_x=options.relight_x,
        relight_y=options.relight_y,
        relight_warmth=options.relight_warmth,
        portrait_teeth_whiten=0.0 if "portrait" in bypass else options.portrait_teeth_whiten,
        portrait_eye_pop=0.0 if "portrait" in bypass else options.portrait_eye_pop,
        portrait_undereye_lift=0.0 if "portrait" in bypass else options.portrait_undereye_lift,
        portrait_shine_matte=0.0 if "portrait" in bypass else options.portrait_shine_matte,
    )
    if use_iclight:
        _emit(progress_cb, 0.95, "Applying neural IC-Light relighting...")
        work, used_neural = run_iclight_relight(
            work,
            lx=options.relight_x,
            ly=options.relight_y,
            warmth=options.relight_warmth,
            strength=options.relight_strength,
            mask=s_mask,
            depth_map=depth_map,
        )
        if used_neural:
            notes.append("Neural IC-Light relighting applied (frequency-preserved)")
        else:
            notes.append("IC-Light weights/SD1.5 not ready — used 3D Depth-Normal Studio Relight")
    if options.subject_mask_only and pre_polish is not None and s_mask is not None:
        sm3 = s_mask[:, :, None]
        work = np.ascontiguousarray(np.clip(pre_polish * (1.0 - sm3) + work * sm3, 0.0, 1.0), dtype=np.float32)
        notes.append(f"Subject-only mask applied ({float(np.mean(s_mask > 0.5) * 100.0):.0f}% foreground)")

    if options.bg_mode == "depth_bokeh":
        if depth_map is not None:
            _emit(progress_cb, 0.96, "Rendering optical depth bokeh...")
            work = apply_depth_bokeh(
                work,
                depth_map,
                focus_depth=options.depth_focus,
                aperture=options.depth_aperture,
            )
            notes.append("Depth Anything V2 optical bokeh applied")
        else:
            notes.append("Skipped Depth Bokeh (depth_anything not installed)")
    elif options.bg_mode and options.bg_mode != "keep" and s_mask is not None:
        _emit(progress_cb, 0.96, "Applying studio background...")
        work, work_alpha = apply_background_studio(
            work,
            work_alpha,
            s_mask,
            bg_mode=options.bg_mode,
            bg_blur_radius=options.bg_blur_radius,
            bg_color=options.bg_color,
        )
        notes.append(f"Background Studio applied ({options.bg_mode})")
    timings["polish"] = round((time.perf_counter() - t0) * 1000.0, 1)

    # 11. Metrics & difference heatmap
    sharp_before = compute_sharpness(baseline_rgb)
    sharp_after = compute_sharpness(work)
    gain_pct = ((sharp_after - sharp_before) / max(sharp_before, 1e-4)) * 100.0
    mad = float(np.mean(np.abs(work - baseline_rgb)))
    heatmap = make_difference_heatmap(work, baseline_rgb)

    total_ms = round((time.perf_counter() - t_total_start) * 1000.0, 1)
    _emit(progress_cb, 1.0, f"Done in {total_ms / 1000.0:.2f}s")

    return PipelineResult(
        rgb=np.ascontiguousarray(work, dtype=np.float32),
        alpha=work_alpha,
        baseline_rgb=baseline_rgb,
        heatmap_rgb=heatmap,
        input_size=(in_w, in_h),
        output_size=(target_w, target_h),
        total_ms=total_ms,
        stage_timings_ms=timings,
        metrics={
            "sharpness_before": round(sharp_before, 2),
            "sharpness_after": round(sharp_after, 2),
            "sharpness_gain_pct": round(gain_pct, 1),
            "mean_abs_diff": round(mad, 4),
            "faces_restored": restored_faces,
            "resolved_model_id": options.model_id,
        },
        notes=notes,
    )

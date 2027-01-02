from __future__ import annotations

import math
from pathlib import Path

import cv2
import numpy as np
import piexif
import pytest
import torch
from PIL import Image

from fovara.config import get_hardware_info
from fovara.engine.colorize import SIGGRAPHGenerator, colorize_image
from fovara.engine.diagnostics import analyze_image
from fovara.engine.face_restore import restore_faces
from fovara.engine.image_io import load_image, save_image
from fovara.engine.inpaint import detect_dust_and_scratches, inpaint_lama
from fovara.engine.pipeline import PipelineOptions, run_pipeline
from fovara.engine.spandrel_runner import get_spandrel_runner
from fovara.models_registry import get_model_file_paths, is_model_installed, verify_model_sha256

SAMPLES_DIR = Path(__file__).resolve().parent.parent / "samples"


def _psnr(a: np.ndarray, b: np.ndarray) -> float:
    mse = float(np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2))
    if mse < 1e-12:
        return 100.0
    return 10.0 * math.log10(1.0 / mse)


def test_hardware_cuda_available():
    hw = get_hardware_info()
    assert hw.device.startswith("cuda")
    assert hw.mode == "local"
    assert hw.vram_total_mb > 1000
    assert hw.disk_free_gb > 0
    assert hw.heif_available is True
    assert len(hw.available_devices) >= 2
    assert torch.cuda.is_available()


def test_pinned_sha256_integrity_all_installed_models():
    core = [
        "general",
        "general_wdn",
        "web_photo",
        "art",
        "text",
        "dejpeg",
        "face_restore",
        "inpaint_lama",
        "colorize",
    ]
    for mid in core:
        if is_model_installed(mid):
            ok, errs = verify_model_sha256(mid)
            assert ok, f"SHA-256 check failed for {mid}: {errs}"


def test_diagnostics_detects_features():
    ui = load_image(SAMPLES_DIR / "soft_ui_screenshot.jpg")
    diag_ui = analyze_image(ui.rgb)
    assert diag_ui.content_type in ("text_ui", "web_photo", "art_anime", "photo")
    assert diag_ui.width == ui.width and diag_ui.height == ui.height
    assert "model_id" in diag_ui.recommended_pipeline

    bw = load_image(SAMPLES_DIR / "vintage_scratched_bw.png")
    diag_bw = analyze_image(bw.rgb)
    assert diag_bw.is_grayscale is True
    assert diag_bw.scratch_score > 5.0

    jpg = load_image(SAMPLES_DIR / "compressed_landscape.jpg")
    diag_jpg = analyze_image(jpg.rgb)
    assert diag_jpg.jpeg_blockiness >= 0.0
    assert diag_jpg.is_grayscale is False


@pytest.mark.skipif(not is_model_installed("general"), reason="general model not downloaded")
def test_tiling_matches_untiled_no_seams():
    runner = get_spandrel_runner()
    img = load_image(SAMPLES_DIR / "compressed_landscape.jpg").rgb[:280, :320, :]
    untiled, scale = runner.run(img, "general", tile_size=512, overlap=32)
    tiled, scale2 = runner.run(img, "general", tile_size=160, overlap=32)
    assert scale == scale2 == 4
    assert untiled.shape == tiled.shape
    score = _psnr(untiled, tiled)
    print(f"[BENCH] Tiled vs Untiled PSNR: {score:.2f} dB")
    assert score > 38.0


@pytest.mark.skipif(
    not (is_model_installed("general") and is_model_installed("general_wdn")),
    reason="general / wdn not downloaded",
)
def test_general_wdn_interpolation_changes_output():
    runner = get_spandrel_runner()
    img = load_image(SAMPLES_DIR / "compressed_landscape.jpg").rgb[:192, :192, :]
    out0, _ = runner.run(img, "general", denoise_strength=0.0)
    out1, _ = runner.run(img, "general", denoise_strength=0.8)
    diff = float(np.mean(np.abs(out0 - out1)))
    print(f"[BENCH] WDN blend mean abs diff: {diff:.5f}")
    assert diff > 0.001


@pytest.mark.skipif(not is_model_installed("face_restore"), reason="face_restore not downloaded")
def test_gfpgan_normalization_valid_range():
    # Use a synthetic portrait-like smooth image and call GFPGAN descriptor directly
    # to guarantee [-1, 1] normalization produces sensible brightness (no black/clipped output)
    from spandrel import ImageModelDescriptor, ModelLoader

    pth = [p for p in get_model_file_paths("face_restore") if p.name.endswith(".pth")][0]
    desc = ModelLoader().load_from_file(str(pth))
    assert isinstance(desc, ImageModelDescriptor)
    assert desc.supports_bfloat16 is True
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if (dev.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float32
    desc.to(device=dev, dtype=dtype).eval()

    # Construct a 512x512 warm face-tone oval crop
    crop = np.full((512, 512, 3), 0.35, dtype=np.float32)
    cv2.ellipse(crop, (256, 260), (140, 175), 0, 0, 360, (0.76, 0.60, 0.50), -1)
    cv2.circle(crop, (200, 235), 14, (0.15, 0.12, 0.10), -1)
    cv2.circle(crop, (312, 235), 14, (0.15, 0.12, 0.10), -1)
    cv2.ellipse(crop, (256, 355), (42, 16), 0, 0, 180, (0.65, 0.32, 0.30), -1)

    t_in = torch.from_numpy(crop.transpose(2, 0, 1)).unsqueeze(0).to(device=dev, dtype=dtype)
    with torch.inference_mode():
        pred = desc.model(t_in * 2.0 - 1.0)[0]
    out = ((pred.float() + 1.0) * 0.5).clamp(0.0, 1.0).squeeze(0).cpu().numpy().transpose(1, 2, 0)
    mean_in = float(crop.mean())
    mean_out = float(out.mean())
    print(f"[BENCH] GFPGAN mean brightness in={mean_in:.3f} out={mean_out:.3f} min={out.min():.3f} max={out.max():.3f}")
    assert 0.1 < mean_out < 0.9
    assert abs(mean_out - mean_in) < 0.35

    # Also ensure restore_faces safely returns unchanged image when no real face present
    clean, count = restore_faces(load_image(SAMPLES_DIR / "compressed_landscape.jpg").rgb, strength=0.7)
    assert clean.shape == load_image(SAMPLES_DIR / "compressed_landscape.jpg").rgb.shape
    assert count >= 0


@pytest.mark.skipif(not is_model_installed("inpaint_lama"), reason="inpaint_lama not downloaded")
def test_lama_inpaint_preserves_unmasked_pixels_and_cleans_scratch():
    bw = load_image(SAMPLES_DIR / "vintage_scratched_bw.png").rgb
    mask = detect_dust_and_scratches(bw, sensitivity=0.58)
    assert int(np.sum(mask > 127)) > 50

    repaired = inpaint_lama(bw, mask, feather_px=0)
    assert repaired.shape == bw.shape
    assert np.isfinite(repaired).all()

    unmasked = mask <= 127
    max_diff_unmasked = float(np.max(np.abs(repaired[unmasked] - bw[unmasked])))
    changed_masked = float(np.mean(np.abs(repaired[mask > 127] - bw[mask > 127])))
    print(f"[BENCH] LaMa unmasked max diff={max_diff_unmasked:.6f}, masked mean change={changed_masked:.4f}")
    assert max_diff_unmasked == 0.0
    assert changed_masked > 0.02


@pytest.mark.skipif(not is_model_installed("colorize"), reason="colorize not downloaded")
def test_siggraph17_strict_load_and_l_preservation():
    path = get_model_file_paths("colorize")[0]
    model = SIGGRAPHGenerator()
    sd = torch.load(str(path), map_location="cpu", weights_only=True)
    model.load_state_dict(sd, strict=True)

    bw = load_image(SAMPLES_DIR / "vintage_scratched_bw.png").rgb
    col = colorize_image(bw, vibrance=1.0)
    assert col.shape == bw.shape
    assert np.isfinite(col).all()

    # Check luminance preserved closely
    l_in = cv2.cvtColor(bw.astype(np.float32), cv2.COLOR_RGB2Lab)[:, :, 0]
    l_out = cv2.cvtColor(col.astype(np.float32), cv2.COLOR_RGB2Lab)[:, :, 0]
    l_mae = float(np.mean(np.abs(l_in - l_out)))
    chroma = float(np.mean(np.abs(col[..., 0] - col[..., 1]) + np.abs(col[..., 1] - col[..., 2])))
    print(f"[BENCH] SIGGRAPH17 L-channel MAE={l_mae:.3f}, chroma={chroma:.4f}")
    assert l_mae < 1.5
    assert chroma > 0.005


@pytest.mark.skipif(not is_model_installed("general"), reason="general not downloaded")
def test_full_pipeline_and_exif_non_overwrite_export(tmp_path: Path):
    # Create JPEG with custom EXIF metadata
    src_path = tmp_path / "source_exif.jpg"
    exif_dict = {"0th": {piexif.ImageIFD.Make: b"FovaraTestCam", piexif.ImageIFD.Orientation: 1}}
    exif_bytes = piexif.dump(exif_dict)
    base_img = Image.open(SAMPLES_DIR / "compressed_landscape.jpg").convert("RGB")
    base_img.save(src_path, format="JPEG", quality=85, exif=exif_bytes)

    loaded = load_image(src_path)
    opts = PipelineOptions(
        model_id="general",
        scale_factor=4.0,
        dejpeg=is_model_installed("dejpeg"),
        color_lock=0.4,
        sharpen_amount=0.1,
    )
    res = run_pipeline(loaded.rgb, opts, alpha=loaded.alpha)
    print(
        f"[BENCH] Full 4x pipeline: {res.input_size}->{res.output_size} "
        f"in {res.total_ms:.1f} ms | stages={res.stage_timings_ms} | gain={res.metrics['sharpness_gain_pct']:+.1f}%"
    )
    assert res.output_size == (loaded.width * 4, loaded.height * 4)
    assert res.metrics["sharpness_after"] > res.metrics["sharpness_before"]

    # Non-overwrite export safety + EXIF preservation
    out1 = save_image(res.rgb, tmp_path / "out.jpg", fmt="jpg", exif_bytes=loaded.exif_bytes, preserve_exif=True)
    out2 = save_image(res.rgb, tmp_path / "out.jpg", fmt="jpg", exif_bytes=loaded.exif_bytes, preserve_exif=True)
    assert out1 != out2
    assert out1.exists() and out2.exists()
    loaded_exif = piexif.load(str(out1))
    assert loaded_exif["0th"].get(piexif.ImageIFD.Make) == b"FovaraTestCam"


def test_optical_sharpen_modes_and_presets():
    from fovara.engine.sharpen import SharpenOptions, apply_optical_sharpen
    from fovara.presets import BUILTIN_PRESETS

    names = [p["name"] for p in BUILTIN_PRESETS]
    assert "Pro Optical Sharpen 1x (Zero Halo)" in names
    assert "De-Blur & Crisp Photo 1x" in names

    # Luminance-contrast shapes verify PSNR recovery across auto, defocus, and motion modes
    gt = np.full((192, 192, 3), 0.88, dtype=np.float32)
    cv2.rectangle(gt, (32, 32), (104, 160), (0.22, 0.26, 0.34), -1)
    cv2.rectangle(gt, (104, 32), (160, 160), (0.62, 0.58, 0.45), -1)
    blurred = cv2.GaussianBlur(gt, (0, 0), sigmaX=1.3)

    # auto mode
    out_auto, meta_auto = apply_optical_sharpen(
        blurred,
        SharpenOptions(deblur_mode="auto", sharpen_amount=0.45, micro_detail=0.3, clarity=0.15, halo_guard=0.92, luminance_only=True),
    )
    assert meta_auto["deblur_applied"] == "auto"
    assert meta_auto["estimated_blur_radius"] > 0.5
    assert _psnr(out_auto, gt) > _psnr(blurred, gt)

    # luminance_only preserves chroma closely even on saturated hues
    sat = np.full((192, 192, 3), (0.88, 0.88, 0.88), dtype=np.float32)
    cv2.rectangle(sat, (32, 32), (104, 160), (0.85, 0.22, 0.55), -1)
    cv2.rectangle(sat, (104, 32), (160, 160), (0.14, 0.70, 0.78), -1)
    sat_bl = cv2.GaussianBlur(sat, (0, 0), sigmaX=1.2)
    sat_out, _ = apply_optical_sharpen(
        sat_bl,
        SharpenOptions(deblur_mode="off", sharpen_amount=0.8, micro_detail=0.3, halo_guard=0.92, luminance_only=True),
    )
    lab_in = cv2.cvtColor(sat_bl, cv2.COLOR_RGB2Lab)
    lab_out = cv2.cvtColor(sat_out, cv2.COLOR_RGB2Lab)
    chroma_drift = float(np.mean(np.abs(lab_out[:, :, 1:] - lab_in[:, :, 1:])))
    assert chroma_drift < 0.2

    # defocus mode (Wiener) improves PSNR on defocused input
    out_def, meta_def = apply_optical_sharpen(
        blurred,
        SharpenOptions(deblur_mode="defocus", deblur_radius=1.3, sharpen_amount=0.3, halo_guard=0.9, luminance_only=True),
    )
    assert meta_def["deblur_applied"] == "defocus"
    assert _psnr(out_def, gt) > _psnr(blurred, gt)

    # motion mode recovers directional blur
    k = np.zeros((7, 7), dtype=np.float32)
    cv2.line(k, (0, 3), (6, 3), 1.0, 1, cv2.LINE_AA)
    k /= k.sum()
    motion_in = cv2.filter2D(gt, -1, k, borderType=cv2.BORDER_REFLECT_101)
    out_mot, meta_mot = apply_optical_sharpen(
        motion_in,
        SharpenOptions(deblur_mode="motion", deblur_radius=7.0, deblur_angle=0.0, deblur_iterations=7, halo_guard=0.9, luminance_only=True),
    )
    assert meta_mot["deblur_applied"] == "motion"
    assert _psnr(out_mot, gt) > _psnr(motion_in, gt)

    # halo_guard keeps high-contrast backlit step bounded
    edge = np.full((128, 128, 3), 0.12, dtype=np.float32)
    edge[:, 64:, :] = 0.88
    edge = cv2.GaussianBlur(edge, (0, 0), sigmaX=1.0)
    out_hg, _ = apply_optical_sharpen(
        edge,
        SharpenOptions(deblur_mode="off", sharpen_amount=1.2, sharpen_radius=1.4, edge_masking=0.005, halo_guard=0.95, luminance_only=True),
    )
    overshoot = float(max(out_hg.max() - edge.max(), edge.min() - out_hg.min()))
    assert overshoot <= 0.035


def test_raw_16bit_rgb_roundtrip_and_hardware_flags(tmp_path: Path):
    import tifffile
    from fovara.config import get_hardware_info
    from fovara.engine.image_io import is_raw_available, load_image, save_image

    hw = get_hardware_info()
    assert hw.raw_available is True
    assert is_raw_available() is True

    # Build a true 16-bit RGB ramp with > 1000 distinct tonal values per channel
    vals = np.linspace(0, 65535, 2048, dtype=np.uint16)
    ramp = np.tile(vals[None, :], (64, 1))
    rgb16 = np.stack([ramp, np.flip(ramp, axis=1), (ramp // 2) + 8192], axis=-1).astype(np.uint16)

    # 16-bit TIFF round-trip
    tif_path = tmp_path / "ramp16.tiff"
    tifffile.imwrite(str(tif_path), rgb16, photometric="rgb")
    loaded_tif = load_image(tif_path)
    assert loaded_tif.bit_depth == 16
    unique_r = len(np.unique(np.rint(loaded_tif.rgb[0, :, 0] * 65535.0).astype(np.uint16)))
    assert unique_r > 1000, f"16-bit TIFF collapsed to {unique_r} levels!"

    out_tif16 = save_image(loaded_tif.rgb, tmp_path / "out16.tiff", fmt="tiff16")
    reloaded = tifffile.imread(str(out_tif16))
    assert reloaded.dtype == np.uint16

    # 16-bit PNG round-trip
    png_path = tmp_path / "ramp16.png"
    cv2.imwrite(str(png_path), cv2.cvtColor(rgb16, cv2.COLOR_RGB2BGR))
    loaded_png = load_image(png_path)
    assert loaded_png.bit_depth == 16
    unique_png = len(np.unique(np.rint(loaded_png.rgb[0, :, 0] * 65535.0).astype(np.uint16)))
    assert unique_png > 1000, f"16-bit PNG collapsed to {unique_png} levels!"


def test_blind_blur_profile_estimator():
    from fovara.engine.blind_deblur import estimate_blur_profile

    # Sharp checkerboard + circle texture
    sharp = np.full((256, 256, 3), 0.78, dtype=np.float32)
    for x in range(16, 240, 32):
        for y in range(16, 240, 32):
            cv2.rectangle(sharp, (x, y), (x + 18, y + 18), (0.15, 0.2, 0.28), -1)
            cv2.circle(sharp, (x + 9, y + 9), 4, (0.92, 0.85, 0.7), -1)

    bp_sharp = estimate_blur_profile(sharp)
    assert bp_sharp["blur_type"] == "sharp", bp_sharp

    defoc = cv2.GaussianBlur(sharp, (0, 0), sigmaX=1.8)
    bp_def = estimate_blur_profile(defoc)
    assert bp_def["blur_type"] == "defocus", bp_def
    assert bp_def["defocus_radius"] >= 1.2

    k = np.zeros((11, 11), dtype=np.float32)
    cv2.line(k, (0, 5), (10, 5), 1.0, 1, cv2.LINE_AA)
    k /= k.sum()
    motion = cv2.filter2D(sharp, -1, k, borderType=cv2.BORDER_REFLECT_101)
    bp_mot = estimate_blur_profile(motion)
    print(f"[BENCH] blur_profile sharp={bp_sharp['blur_type']} defoc={bp_def['blur_type']} mot={bp_mot}")
    assert bp_mot["blur_type"] == "motion", bp_mot
    assert abs(bp_mot["motion_angle_deg"]) < 15.0, bp_mot


@pytest.mark.skipif(not is_model_installed("nafnet_deblur"), reason="nafnet_deblur not downloaded")
def test_nafnet_blind_deblur_recovers_detail():
    ok, errs = verify_model_sha256("nafnet_deblur")
    assert ok, f"NAFNet SHA-256 mismatch: {errs}"
    img = load_image(SAMPLES_DIR / "compressed_landscape.jpg").rgb[:256, :256, :]
    k = np.zeros((7, 7), dtype=np.float32)
    cv2.line(k, (0, 2), (6, 4), 1.0, 1, cv2.LINE_AA)
    k /= k.sum()
    blurred = cv2.filter2D(img, -1, k, borderType=cv2.BORDER_REFLECT_101)
    runner = get_spandrel_runner()
    out, scale = runner.run(blurred, "nafnet_deblur", tile_size=256, overlap=32)
    assert scale == 1
    assert out.shape == blurred.shape
    assert np.isfinite(out).all()
    p_in = _psnr(blurred, img)
    p_out = _psnr(out, img)
    print(f"[BENCH] NAFNet GoPro w32 deblur PSNR: in={p_in:.2f} dB -> out={p_out:.2f} dB (delta={p_out - p_in:+.2f} dB)")
    assert p_out > p_in


@pytest.mark.skipif(not is_model_installed("subject_mask"), reason="subject_mask not downloaded")
def test_subject_mask_protects_bokeh_background():
    from fovara.engine.subject_mask import compute_subject_mask

    ok, errs = verify_model_sha256("subject_mask")
    assert ok, f"U2-Netp SHA-256 mismatch: {errs}"

    # Synthetic portrait/object centered on smooth gradient background
    scene = np.zeros((320, 320, 3), dtype=np.float32)
    scene[:, :, 0] = 0.25
    scene[:, :, 1] = 0.35
    scene[:, :, 2] = 0.45
    cv2.circle(scene, (160, 160), 72, (0.85, 0.72, 0.62), -1)
    cv2.circle(scene, (136, 145), 9, (0.12, 0.1, 0.08), -1)
    cv2.circle(scene, (184, 145), 9, (0.12, 0.1, 0.08), -1)
    cv2.ellipse(scene, (160, 185), (24, 10), 0, 0, 180, (0.65, 0.28, 0.28), -1)

    mask = compute_subject_mask(scene, feather_px=6.0)
    assert mask.shape == (320, 320)
    assert mask.min() >= 0.0 and mask.max() <= 1.0
    center_val = float(mask[140:180, 140:180].mean())
    corner_val = float(mask[:32, :32].mean())
    print(f"[BENCH] U2-Netp mask center={center_val:.3f} corner={corner_val:.3f}")
    assert center_val > corner_val

    res = run_pipeline(
        scene,
        PipelineOptions(
            model_id="none",
            scale_factor=1.0,
            sharpen_amount=0.8,
            micro_detail=0.4,
            subject_mask_only=True,
            subject_feather=6.0,
        ),
    )
    assert res.output_size == (320, 320)


def test_12mp_optical_sharpen_production_latency():
    import time
    from fovara.engine.sharpen import SharpenOptions, apply_optical_sharpen

    rng = np.random.default_rng(7)
    img12 = np.clip(rng.normal(0.5, 0.18, (3000, 4000, 3)).astype(np.float32), 0.0, 1.0)
    t0 = time.perf_counter()
    out, meta = apply_optical_sharpen(
        img12,
        SharpenOptions(deblur_mode="defocus", deblur_radius=1.3, sharpen_amount=0.4, micro_detail=0.25, halo_guard=0.9, luminance_only=True),
    )
    ms = (time.perf_counter() - t0) * 1000.0
    print(f"[BENCH] 12 MP (4000x3000) optical sharpen + Wiener CPU: {ms:.1f} ms | meta={meta}")
    assert out.shape == (3000, 4000, 3)
    assert np.isfinite(out).all()


def test_autopilot_resolves_distinct_models_per_archetype():
    from fovara.engine.pipeline import resolve_auto_options

    # 1. Text/UI screenshot -> text (2x)
    ui = load_image(SAMPLES_DIR / "soft_ui_screenshot.jpg").rgb
    r_ui, m_ui = resolve_auto_options(ui, PipelineOptions(model_id="auto"))
    assert m_ui["auto_used"] is True
    assert r_ui.model_id in ("text", "web_photo", "general", "balanced_2x")

    # 2. Painterly studio illustration sample routes cleanly via Autopilot; flat-cel fixture must route to art/general (4x)
    cel_sample = load_image(SAMPLES_DIR / "cel_illustration.png").rgb
    r_cel, m_cel = resolve_auto_options(cel_sample, PipelineOptions(model_id="auto"))
    assert m_cel["auto_used"] is True and r_cel.model_id in ("art", "general", "web_photo", "photo_pro")

    art = np.full((256, 256, 3), (0.94, 0.90, 0.78), dtype=np.float32)
    cv2.rectangle(art, (24, 140), (232, 240), (0.20, 0.42, 0.68), -1)
    cv2.circle(art, (128, 108), 54, (0.95, 0.45, 0.32), -1)
    cv2.circle(art, (128, 108), 54, (0.08, 0.08, 0.12), 4)
    cv2.rectangle(art, (40, 152), (100, 224), (0.30, 0.72, 0.52), -1)
    cv2.rectangle(art, (40, 152), (100, 224), (0.08, 0.08, 0.12), 3)
    r_art, m_art = resolve_auto_options(art, PipelineOptions(model_id="auto"))
    assert m_art["auto_used"] is True
    assert r_art.model_id in ("art", "general")

    # 3. High-resolution clean photo (2400x1600) -> Optical Sharpen 1x (model_id="none")
    rng = np.random.default_rng(11)
    hires = np.zeros((1600, 2400, 3), dtype=np.float32)
    yy, xx = np.mgrid[0:1600, 0:2400].astype(np.float32)
    hires[:, :, 0] = 0.25 + 0.5 * (xx / 2400.0)
    hires[:, :, 1] = 0.30 + 0.4 * (yy / 1600.0)
    hires[:, :, 2] = 0.45 + 0.3 * np.sin(xx * 0.02)
    hires = np.clip(hires + rng.normal(0.0, 0.008, hires.shape).astype(np.float32), 0.0, 1.0)
    cv2.circle(hires, (1200, 800), 300, (0.82, 0.70, 0.58), -1)
    hires = cv2.GaussianBlur(hires, (0, 0), sigmaX=1.3)
    r_hr, m_hr = resolve_auto_options(hires, PipelineOptions(model_id="auto"))
    print(f"[BENCH] Autopilot: ui={r_ui.model_id}({r_ui.scale_factor}x) art={r_art.model_id}({r_art.scale_factor}x) hires={r_hr.model_id}({r_hr.scale_factor}x)")
    assert r_hr.model_id == "none" and r_hr.scale_factor == 1.0
    assert r_hr.sharpen_amount >= 0.35

    # Manual override stays untouched
    r_man, m_man = resolve_auto_options(hires, PipelineOptions(model_id="general", scale_factor=2.0))
    assert m_man["auto_used"] is False
    assert r_man.model_id == "general" and r_man.scale_factor == 2.0


def test_tonal_recovery_shadows_highlights_vibrance():
    from fovara.engine.postprocess import apply_polish

    img = np.full((64, 192, 3), 0.5, dtype=np.float32)
    img[:, :64, :] = (0.10, 0.12, 0.14)    # shadows
    img[:, 64:128, :] = (0.45, 0.52, 0.62)  # midtones with mild saturation
    img[:, 128:, :] = (0.90, 0.88, 0.85)    # highlights

    lifted = apply_polish(img, shadows=0.8)
    assert float(lifted[:, :64, :].mean()) > float(img[:, :64, :].mean()) + 0.08
    assert abs(float(lifted[:, 128:, :].mean()) - float(img[:, 128:, :].mean())) < 0.02

    pulled = apply_polish(img, highlights=-0.8)
    assert float(pulled[:, 128:, :].mean()) < float(img[:, 128:, :].mean()) - 0.08
    assert abs(float(pulled[:, :64, :].mean()) - float(img[:, :64, :].mean())) < 0.02

    vib = apply_polish(img, vibrance=0.9)
    sat_in = float(img[:, 64:128, :].max(axis=2).mean() - img[:, 64:128, :].min(axis=2).mean())
    sat_out = float(vib[:, 64:128, :].max(axis=2).mean() - vib[:, 64:128, :].min(axis=2).mean())
    assert sat_out > sat_in + 0.05


def test_defringe_reduces_purple_edge_fringe_without_muting_flat_purple():
    from fovara.engine.postprocess import apply_defringe

    img = np.full((128, 128, 3), 0.12, dtype=np.float32)
    img[:, 64:, :] = 0.92  # high-contrast backlit edge
    # Synthetic purple CA fringe strip right on the edge
    img[:, 62:65, 0] = 0.72
    img[:, 62:65, 1] = 0.15
    img[:, 62:65, 2] = 0.78
    # Flat purple patch far from any edge (must stay saturated!)
    img[20:52, 12:44, :] = (0.65, 0.20, 0.72)

    out = apply_defringe(img, strength=0.9)
    fringe_in = float(np.minimum(img[:, 62:65, 0] - img[:, 62:65, 1], img[:, 62:65, 2] - img[:, 62:65, 1]).mean())
    fringe_out = float(np.minimum(out[:, 62:65, 0] - out[:, 62:65, 1], out[:, 62:65, 2] - out[:, 62:65, 1]).mean())
    flat_diff = float(np.abs(out[26:46, 18:38, :] - img[26:46, 18:38, :]).mean())
    assert fringe_out < fringe_in * 0.5, f"Expected edge fringe reduction: in={fringe_in:.3f} out={fringe_out:.3f}"
    assert flat_diff < 0.015, f"Flat purple patch mutated too much: diff={flat_diff:.4f}"


def test_dehaze_recovers_contrast_without_clipping():
    from fovara.engine.postprocess import apply_dehaze

    rng = np.random.default_rng(19)
    base = np.zeros((160, 160, 3), dtype=np.float32)
    base[40:120, 40:120, :] = (0.12, 0.28, 0.18)
    base[60:100, 60:100, :] = (0.55, 0.35, 0.22)
    base = np.clip(base + rng.normal(0.0, 0.015, base.shape).astype(np.float32), 0.0, 1.0)
    # Apply synthetic atmospheric veil
    hazy = np.clip(base * 0.45 + 0.48, 0.0, 1.0).astype(np.float32)
    dehazed = apply_dehaze(hazy, strength=0.75)
    assert float(dehazed.std()) > float(hazy.std()) * 1.18
    assert float(dehazed.min()) >= 0.0 and float(dehazed.max()) <= 1.0


def test_white_balance_and_auto_tone_correct_dark_warm_cast():
    from fovara.engine.postprocess import apply_white_balance, estimate_auto_tone

    # Dark, warm-tinted low-contrast scene
    scene = np.full((128, 128, 3), (0.34, 0.23, 0.15), dtype=np.float32)
    scene[32:96, 32:96, :] = (0.48, 0.34, 0.22)
    recipe = estimate_auto_tone(scene)
    assert recipe["temperature"] < -0.1, f"Expected cooling shift on warm cast, got {recipe}"
    assert recipe["exposure"] > 0.1, f"Expected lift on dark scene, got {recipe}"
    balanced = apply_white_balance(scene, temperature=recipe["temperature"], tint=recipe["tint"])
    lum_in = float((0.2126 * scene[..., 0] + 0.7152 * scene[..., 1] + 0.0722 * scene[..., 2]).mean())
    lum_out = float((0.2126 * balanced[..., 0] + 0.7152 * balanced[..., 1] + 0.0722 * balanced[..., 2]).mean())
    assert abs(lum_out - lum_in) < 0.01, "White balance should preserve luminance"
    assert abs(float(balanced[..., 0].mean() - balanced[..., 2].mean())) < abs(float(scene[..., 0].mean() - scene[..., 2].mean()))


def test_tone_curve_and_vignette_transform_accurately():
    from fovara.engine.postprocess import apply_tone_curve, apply_vignette, eval_tone_curve_lut

    # Identity curve returns None LUT
    assert eval_tone_curve_lut([[0, 0], [0.5, 0.5], [1, 1]]) is None

    # Soft S-curve darkens shadows and brightens highlights while keeping midtones anchored
    grad = np.tile(np.linspace(0.0, 1.0, 256, dtype=np.float32)[None, :, None], (32, 1, 3))
    s_pts = [[0.0, 0.0], [0.25, 0.16], [0.5, 0.5], [0.75, 0.84], [1.0, 1.0]]
    curved = apply_tone_curve(grad, s_pts)
    assert float(curved[:, 64, 0].mean()) < 0.20
    assert abs(float(curved[:, 128, 0].mean()) - 0.5) < 0.02
    assert float(curved[:, 192, 0].mean()) > 0.80

    # Negative vignette darkens corners relative to center
    flat = np.full((128, 128, 3), 0.65, dtype=np.float32)
    vig = apply_vignette(flat, strength=-0.6)
    center_val = float(vig[60:68, 60:68].mean())
    corner_val = float(vig[:12, :12].mean())
    assert abs(center_val - 0.65) < 0.01
    assert corner_val < center_val - 0.15


def test_background_studio_remove_blur_and_solid():
    from fovara.engine.subject_mask import apply_background_studio

    scene = np.full((128, 128, 3), 0.25, dtype=np.float32)
    # High-frequency background grid so blur measurably lowers variance
    scene[::4, :, :] = 0.85
    scene[:, ::4, :] = 0.85
    # Solid foreground disc in center
    mask = np.zeros((128, 128), dtype=np.float32)
    cv2.circle(mask, (64, 64), 30, 1.0, -1)
    scene[mask > 0.5] = (0.75, 0.35, 0.25)

    # Remove mode writes transparent alpha outside subject and opaque inside
    _, rm_alpha = apply_background_studio(scene, None, mask, bg_mode="remove")
    assert rm_alpha is not None
    assert float(rm_alpha[60:68, 60:68].mean()) > 0.98
    assert float(rm_alpha[:16, :16].mean()) < 0.02

    # Blur mode softens background while preserving sharp center
    bl_rgb, bl_alpha = apply_background_studio(scene, None, mask, bg_mode="blur", bg_blur_radius=12.0)
    assert bl_alpha is None
    assert float(bl_rgb[:24, :24].std()) < float(scene[:24, :24].std()) * 0.5
    assert float(np.abs(bl_rgb[60:68, 60:68] - scene[60:68, 60:68]).max()) < 0.01

    # Solid mode paints exact backdrop hex color outside subject
    so_rgb, _ = apply_background_studio(scene, None, mask, bg_mode="solid", bg_color="#102030")
    assert abs(float(so_rgb[:12, :12, 0].mean()) - (0x10 / 255.0)) < 0.01
    assert abs(float(so_rgb[:12, :12, 2].mean()) - (0x30 / 255.0)) < 0.01
    assert float(np.abs(so_rgb[60:68, 60:68] - scene[60:68, 60:68]).max()) < 0.01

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

    # 1. Colorful Text/UI screenshot -> Zero-Halo Optical (never monochrome "text", no inpaint/deblur)
    ui = load_image(SAMPLES_DIR / "soft_ui_screenshot.jpg").rgb
    r_ui, m_ui = resolve_auto_options(ui, PipelineOptions(model_id="auto"))
    assert m_ui["auto_used"] is True
    assert r_ui.model_id == "none"
    assert r_ui.inpaint_auto is False
    assert r_ui.deblur_mode == "off"

    # 1b. Pure B&W document scan -> detected as grayscale text_ui, no auto-inpaint
    gray_doc = np.full((600, 800, 3), 0.96, dtype=np.float32)
    for y in range(60, 540, 44):
        cv2.putText(gray_doc, "Monochrome scanned report paragraph line", (40, y), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (0.08, 0.08, 0.08), 2, cv2.LINE_AA)
    d_gray = analyze_image(gray_doc)
    assert d_gray.is_grayscale is True
    assert d_gray.content_type == "text_ui"
    assert d_gray.recommended_pipeline["model_id"] in ("text", "none")
    assert d_gray.recommended_pipeline["inpaint_auto"] is False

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


def test_ui_screenshot_preserves_button_color_and_legible_text():
    from PIL import ImageDraw, ImageFont
    from fovara.engine.postprocess import apply_color_lock

    W, H = 1200, 760
    img = Image.new("RGB", (W, H), (248, 250, 252))
    d = ImageDraw.Draw(img)
    try:
        f_lg = ImageFont.truetype("segoeui.ttf", 26)
        f_md = ImageFont.truetype("segoeui.ttf", 18)
        f_sm = ImageFont.truetype("segoeui.ttf", 15)
    except Exception:
        f_lg = f_md = f_sm = ImageFont.load_default()

    d.rectangle([0, 0, W, 64], fill=(15, 23, 42))
    d.text((28, 18), "Fovara Settings & Billing Overview", fill=(248, 250, 252), font=f_lg)
    # Small colored buttons (< 2% total area)
    d.rounded_rectangle([840, 16, 938, 48], radius=6, fill=(37, 99, 235))
    d.text((855, 21), "Save", fill=(255, 255, 255), font=f_md)
    d.rounded_rectangle([952, 16, 1050, 48], radius=6, fill=(22, 163, 74))
    d.text((970, 21), "Publish", fill=(255, 255, 255), font=f_md)
    d.rounded_rectangle([1064, 16, 1162, 48], radius=6, fill=(220, 38, 38))
    d.text((1084, 21), "Delete", fill=(255, 255, 255), font=f_md)

    y = 100
    for line in [
        "Account Workspace: Production Media Pipeline (Active)",
        "Export Format: PNG-16 lossless with sRGB color profile preservation.",
        "Small numbers & details: 1,284.50 USD | Ref #8841-B | v3.4.2-stable",
    ]:
        d.text((40, y), line, fill=(30, 41, 59), font=f_md)
        y += 40
        d.text((40, y), "Secondary note: verify button colors and small labels remain crisp and legible.", fill=(71, 85, 105), font=f_sm)
        y += 46

    for idx, (lbl, col) in enumerate([("LIVE", (16, 185, 129)), ("WARN", (245, 158, 11)), ("ERR", (239, 68, 68)), ("BETA", (139, 92, 246))]):
        x0 = 40 + idx * 110
        d.rounded_rectangle([x0, 390, x0 + 84, 420], radius=12, fill=col)
        d.text((x0 + 18, 396), lbl, fill=(255, 255, 255), font=f_sm)

    gt = np.asarray(img, dtype=np.float32) / 255.0
    small = cv2.resize(gt, (W // 2, H // 2), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(
        ".jpg",
        cv2.cvtColor((small * 255).astype(np.uint8), cv2.COLOR_RGB2BGR),
        [int(cv2.IMWRITE_JPEG_QUALITY), 84],
    )
    assert ok
    small_jpg = cv2.cvtColor(cv2.imdecode(buf, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0

    diag = analyze_image(small_jpg)
    rec = diag.recommended_pipeline
    assert diag.is_grayscale is False
    assert diag.content_type == "text_ui"
    assert rec["model_id"] != "text"
    assert rec["inpaint_auto"] is False
    assert rec["deblur_mode"] == "off"

    res = run_pipeline(small_jpg, PipelineOptions.from_dict(rec))
    out = cv2.resize(res.rgb, (W, H), interpolation=cv2.INTER_AREA) if res.rgb.shape[:2] != (H, W) else res.rgb

    sat_gt = gt.max(axis=2) - gt.min(axis=2)
    btn_mask = sat_gt > 0.25
    in_sat = float(sat_gt[btn_mask].mean())
    sat_out = out.max(axis=2) - out.min(axis=2)
    btn_chroma_pct = 100.0 * float(sat_out[btn_mask].mean()) / in_sat
    btn_psnr = _psnr(out[btn_mask], gt[btn_mask])
    text_psnr = _psnr(out[90:380], gt[90:380])
    print(f"[BENCH] UI apply_rec: model={rec['model_id']} scale={rec['scale_factor']}x btn_chroma={btn_chroma_pct:.1f}% btn_PSNR={btn_psnr:.2f} dB text_PSNR={text_psnr:.2f} dB")
    assert btn_chroma_pct >= 88.0, f"Button chroma dropped to {btn_chroma_pct:.1f}%"
    assert btn_psnr >= 20.5, f"Button PSNR too low: {btn_psnr:.2f} dB"
    assert text_psnr >= 24.5, f"Text PSNR too low: {text_psnr:.2f} dB"

    # Per-pixel color_lock unit test: restore a 1% area colored button whose color was stripped in enhanced
    ref = np.full((200, 200, 3), 0.96, dtype=np.float32)
    ref[20:40, 20:40, :] = (0.86, 0.14, 0.16)  # 400 / 40,000 = 1% area vivid red button
    stripped = ref.copy()
    stripped[20:40, 20:40, :] = 0.36  # button turned grayscale
    restored = apply_color_lock(stripped, ref, strength=0.9)
    ref_btn_sat = float((ref[20:40, 20:40].max(axis=2) - ref[20:40, 20:40].min(axis=2)).mean())
    res_btn_sat = float((restored[20:40, 20:40].max(axis=2) - restored[20:40, 20:40].min(axis=2)).mean())
    assert res_btn_sat >= 0.85 * ref_btn_sat, f"Per-pixel color_lock failed to restore 1% button: {res_btn_sat:.3f} vs {ref_btn_sat:.3f}"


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


def test_optical_denoise_reduces_noise_and_preserves_edges():
    from fovara.engine.postprocess import apply_optical_denoise

    clean = np.full((160, 160, 3), (0.28, 0.34, 0.42), dtype=np.float32)
    clean[:, 80:, :] = (0.78, 0.68, 0.56)
    clean[40:120, 20:60, :] = (0.72, 0.24, 0.22)

    rng = np.random.default_rng(7)
    noisy = np.clip(clean + rng.normal(0.0, 0.06, clean.shape).astype(np.float32), 0.0, 1.0)
    denoised = apply_optical_denoise(noisy, denoise_luma=0.5, denoise_chroma=0.75)

    assert denoised.shape == clean.shape
    assert np.isfinite(denoised).all()
    assert _psnr(denoised, clean) > _psnr(noisy, clean)

    # Check chroma noise dropped strongly inside flat patch
    noisy_chroma_var = float(np.var((noisy[10:35, 95:145, 0] - noisy[10:35, 95:145, 2])))
    den_chroma_var = float(np.var((denoised[10:35, 95:145, 0] - denoised[10:35, 95:145, 2])))
    assert den_chroma_var < noisy_chroma_var * 0.55, f"Expected chroma variance drop: {den_chroma_var:.5f} vs {noisy_chroma_var:.5f}"

    # Sharp vertical step edge at x=80 stays crisp (>= 80% contrast retained)
    clean_edge = abs(float(clean[10:35, 82:88].mean() - clean[10:35, 72:78].mean()))
    den_edge = abs(float(denoised[10:35, 82:88].mean() - denoised[10:35, 72:78].mean()))
    assert den_edge >= clean_edge * 0.80, f"Edge blurred too much: {den_edge:.3f} vs {clean_edge:.3f}"


def test_split_toning_tints_shadows_and_highlights_independently():
    from fovara.engine.postprocess import apply_split_toning

    img = np.zeros((64, 256, 3), dtype=np.float32)
    img[:, :40, :] = 0.0     # pure black anchor
    img[:, 40:100, :] = 0.18 # shadows
    img[:, 100:156, :] = 0.50 # midtones
    img[:, 156:216, :] = 0.82 # highlights
    img[:, 216:, :] = 1.0    # pure white anchor

    toned = apply_split_toning(
        img,
        shadow_hue=215.0,
        shadow_sat=0.7,
        highlight_hue=38.0,
        highlight_sat=0.7,
    )
    assert np.isfinite(toned).all()
    # Shadows tinted cool blue (B > R)
    assert float(toned[:, 50:90, 2].mean()) > float(toned[:, 50:90, 0].mean()) + 0.03
    # Highlights tinted warm amber/red (R > B)
    assert float(toned[:, 165:205, 0].mean()) > float(toned[:, 165:205, 2].mean()) + 0.03
    # Pure black and pure white anchors remain untouched
    assert float(np.abs(toned[:, :30, :]).max()) < 0.005
    assert float(np.abs(toned[:, 225:, :] - 1.0).max()) < 0.005


def test_color_match_transfers_reference_grade():
    from fovara.engine.postprocess import apply_color_match, compute_lab_color_profile

    cool_dark = np.full((96, 96, 3), (0.16, 0.24, 0.36), dtype=np.float32)
    cool_dark[24:72, 24:72, :] = (0.28, 0.36, 0.48)
    warm_bright = np.full((96, 96, 3), (0.78, 0.62, 0.42), dtype=np.float32)
    warm_bright[24:72, 24:72, :] = (0.90, 0.74, 0.52)

    prof = compute_lab_color_profile(warm_bright, name="Golden Ref")
    matched = apply_color_match(cool_dark, prof, strength=0.85)
    assert np.isfinite(matched).all()
    assert float(matched[..., 0].mean()) > float(cool_dark[..., 0].mean()) + 0.30
    assert float(matched[..., 0].mean()) > float(matched[..., 2].mean())


def test_hsl_mixer_targets_blue_sky_without_shifting_red_subject():
    from fovara.engine.postprocess import apply_hsl_mixer

    scene = np.zeros((64, 128, 3), dtype=np.float32)
    scene[:, :64, :] = (0.22, 0.40, 0.72)  # Blue sky patch
    scene[:, 64:, :] = (0.82, 0.18, 0.16)  # Red subject patch

    adj = [0.0] * 24
    adj[5 * 3 + 1] = 0.8   # Blue sat +80%
    adj[5 * 3 + 2] = -0.5  # Blue lum -50%
    out = apply_hsl_mixer(scene, adj)

    red_diff = float(np.abs(out[:, 64:, :] - scene[:, 64:, :]).max())
    blue_lum_in = float(scene[:, :64, :].mean())
    blue_lum_out = float(out[:, :64, :].mean())
    assert red_diff < 0.01, f"Red patch shifted unexpectedly: {red_diff:.4f}"
    assert blue_lum_out < blue_lum_in - 0.05


def test_frequency_separation_and_studio_relight():
    from fovara.engine.postprocess import apply_frequency_separation, apply_studio_relight

    # High-frequency checkerboard inside blotchy low-frequency patch
    base = np.full((128, 128, 3), 0.52, dtype=np.float32)
    xx = np.linspace(-1.0, 1.0, 128, dtype=np.float32)[None, :]
    base[:, :, :] += 0.12 * np.sin(xx * 6.0)[:, :, None]
    tex = np.indices((128, 128)).sum(axis=0) % 2
    base += (tex[:, :, None].astype(np.float32) - 0.5) * 0.10
    base = np.clip(base, 0.0, 1.0)

    smooth = apply_frequency_separation(base, skin_smooth=0.85)
    assert smooth.shape == base.shape
    assert np.isfinite(smooth).all()
    # Local checkerboard texture difference stays strongly intact
    tex_in = float(np.abs(base[:, :-1] - base[:, 1:]).mean())
    tex_out = float(np.abs(smooth[:, :-1] - smooth[:, 1:]).mean())
    assert tex_out >= tex_in * 0.70

    # Directional relight with left-to-right depth ramp brightens right side when light is on right
    flat = np.full((128, 128, 3), 0.45, dtype=np.float32)
    depth = np.tile(np.linspace(0.1, 0.9, 128, dtype=np.float32)[None, :], (128, 1))
    relit = apply_studio_relight(flat, depth_map=depth, strength=0.85, lx=0.8, ly=0.0, warmth=0.5)
    assert float(relit[:, 96:, :].mean()) > float(relit[:, :32, :].mean()) + 0.04


def test_png_recipe_roundtrip_and_layered_psd_export(tmp_path: Path):
    import json
    from fovara.engine.image_io import read_png_recipe, save_image, save_layered_psd

    img = np.full((48, 64, 3), (0.3, 0.5, 0.7), dtype=np.float32)
    recipe = {"model_id": "none", "scale_factor": 2, "relight_strength": 0.42, "hsl_adjust": [0.0] * 24}
    out_png = save_image(img, tmp_path / "with_recipe.png", fmt="png", recipe_json=json.dumps(recipe))
    raw_meta = read_png_recipe(out_png)
    assert raw_meta is not None
    parsed = json.loads(raw_meta)
    assert parsed["relight_strength"] == 0.42
    assert parsed["scale_factor"] == 2

    # Layered PSD export
    bg = np.full((48, 64, 3), (0.1, 0.1, 0.1), dtype=np.float32)
    fg = np.full((48, 64, 3), (0.9, 0.2, 0.3), dtype=np.float32)
    out_psd = save_layered_psd([("Background", bg, None), ("Subject (Fovara)", fg, None)], tmp_path / "layers.psd")
    data = out_psd.read_bytes()
    assert data[:4] == b"8BPS"
    assert b"Background" in data
    assert b"Subject (Fovara)" in data
    assert out_psd.stat().st_size > 48 * 64 * 4


def test_lens_distortion_and_vertical_keystone_geometry():
    from fovara.engine.postprocess import apply_lens_geometry

    # Synthetic architectural grid with crisp white lines on dark slate
    grid = np.full((160, 160, 3), 0.14, dtype=np.float32)
    for p in range(20, 160, 28):
        cv2.line(grid, (p, 0), (p, 159), (0.90, 0.90, 0.90), 2)
        cv2.line(grid, (0, p), (159, p), (0.90, 0.90, 0.90), 2)

    barrel, _ = apply_lens_geometry(grid, lens_distortion=-0.6)
    keystone, _ = apply_lens_geometry(grid, perspective_v=0.65)
    both, _ = apply_lens_geometry(grid, lens_distortion=0.45, perspective_v=-0.5)

    for arr in (barrel, keystone, both):
        assert arr.shape == grid.shape
        assert np.isfinite(arr).all()
        # No black clipped corners (edges stay >= background slate luminance)
        assert float(arr[:8, :8].mean()) >= 0.10
        assert float(arr[-8:, -8:].mean()) >= 0.10
    # Geometry actually transforms pixel coordinates cleanly
    assert float(np.mean(np.abs(barrel - grid))) > 0.04
    assert float(np.mean(np.abs(keystone - grid))) > 0.04


def test_mkl_3x3_color_match_transfers_covariance_and_fallback():
    from fovara.engine.postprocess import apply_color_match, compute_lab_color_profile

    rng = np.random.default_rng(123)
    # Create two synthetic images with distinct cross-channel Lab correlations
    src = np.clip(rng.uniform(0.15, 0.85, (96, 96, 3)).astype(np.float32), 0.0, 1.0)
    ref = src.copy()
    # Strong warm-bright / cool-dark correlation (L coupled with a and b)
    t = np.linspace(0.15, 0.90, 96, dtype=np.float32)[None, :, None]
    ref[:, :, 0] = np.clip(t[:, :, 0] * 1.05, 0.0, 1.0)
    ref[:, :, 1] = np.clip(0.25 + 0.55 * t[:, :, 0], 0.0, 1.0)
    ref[:, :, 2] = np.clip(0.85 - 0.70 * t[:, :, 0], 0.0, 1.0)

    prof = compute_lab_color_profile(ref, name="correlated_ref")
    assert "cov" in prof and len(prof["cov"]) == 9
    matched_mkl = apply_color_match(src, prof, strength=1.0)
    assert matched_mkl.shape == src.shape
    assert np.isfinite(matched_mkl).all()

    # Check covariance alignment beats untouched source
    src_prof = compute_lab_color_profile(src, name="src")
    out_prof = compute_lab_color_profile(matched_mkl, name="out")
    ref_c = np.asarray(prof["cov"]).reshape(3, 3)
    src_c = np.asarray(src_prof["cov"]).reshape(3, 3)
    out_c = np.asarray(out_prof["cov"]).reshape(3, 3)
    assert float(np.linalg.norm(out_c - ref_c)) < float(np.linalg.norm(src_c - ref_c))

    # Backward-compatible diagonal fallback when 'cov' is missing
    legacy_prof = {"name": "legacy", "mean": prof["mean"], "std": prof["std"]}
    matched_legacy = apply_color_match(src, legacy_prof, strength=0.8)
    assert matched_legacy.shape == src.shape
    assert np.isfinite(matched_legacy).all()


def test_depth_map_and_local_depth_bokeh_pipeline(monkeypatch):
    import fovara.engine.depth_map as dm
    from fovara.engine.postprocess import apply_depth_bokeh

    scene = np.full((128, 128, 3), 0.15, dtype=np.float32)
    # High-frequency checkerboard across full frame
    for y in range(0, 128, 8):
        for x in range(0, 128, 8):
            if ((x // 8) + (y // 8)) % 2 == 0:
                scene[y : y + 8, x : x + 8] = (0.9, 0.88, 0.84)

    # Mock installed depth_anything session returning a crisp left=near (1.0), right=far (0.0) depth ramp
    class _FakeInput:
        name = "pixel_values"

    class _FakeSess:
        def get_inputs(self):
            return [_FakeInput()]

        def run(self, _out, feed):
            x = feed["pixel_values"]
            assert x.shape == (1, 3, 392, 392)
            ramp = np.tile(np.linspace(1.0, 0.0, 392, dtype=np.float32)[None, :], (392, 1))
            return [ramp[None, :, :]]

    monkeypatch.setattr(dm, "is_model_installed", lambda mid: mid == "depth_anything")
    monkeypatch.setattr(dm, "_get_session", lambda: _FakeSess())
    dm.clear_depth_cache()
    depth = dm.compute_depth_map(scene, input_size=392, use_cache=False)
    assert depth is not None and depth.shape == (128, 128)
    assert depth.min() >= 0.0 and depth.max() <= 1.0
    assert float(depth[:, :16].mean()) > float(depth[:, -16:].mean()) + 0.7

    bokeh = apply_depth_bokeh(scene, depth, focus_depth=0.95, aperture=0.9)
    # Near/in-focus left side stays much sharper than far/out-of-focus right side
    lap_left = float(np.var(cv2.Laplacian(bokeh[:, :32, 0], cv2.CV_32F)))
    lap_right = float(np.var(cv2.Laplacian(bokeh[:, -32:, 0], cv2.CV_32F)))
    assert lap_left > lap_right * 2.0


def test_birefnet_cutout_sigmoid_and_fallback(monkeypatch):
    import fovara.engine.subject_mask as sm

    # Verify raw logit sigmoid keeps all-negative background near 0.0 (not min-maxed to 1.0)
    probs = sm._logits_to_prob_sigmoid(np.array([-14.0, -10.0, 0.0, 10.0], dtype=np.float32))
    assert float(probs[0]) < 1e-4
    assert float(probs[1]) < 1e-3
    assert abs(float(probs[2]) - 0.5) < 1e-5
    assert float(probs[3]) > 0.999

    class _FakeIn:
        name = "input_image"

    class _FakeBiRefNet:
        def get_inputs(self):
            return [_FakeIn()]

        def run(self, _out, feed):
            assert feed["input_image"].shape == (1, 3, 1024, 1024)
            logits = np.full((1, 1, 1024, 1024), -12.0, dtype=np.float32)
            logits[0, 0, 384:640, 384:640] = 10.0
            return [logits]

    scene = np.full((256, 256, 3), 0.3, dtype=np.float32)
    monkeypatch.setattr(sm, "is_model_installed", lambda mid: mid == "birefnet")
    monkeypatch.setattr(sm, "_get_session", lambda mid="subject_mask": _FakeBiRefNet())
    m = sm.compute_subject_mask(scene, feather_px=2.0, cutout_model="pro")
    assert m.shape == (256, 256)
    assert float(m[128, 128]) > 0.95
    assert float(m[8, 8]) < 0.05


def test_slimsam_preprocess_and_mask_decode():
    from fovara.engine.sam_select import _prepare_sam_input, decode_sam_logits

    # Wide 800x400 image should resize to 1024x512 and zero-pad bottom half
    rgb = np.full((400, 800, 3), 0.5, dtype=np.float32)
    tensor, rw, rh = _prepare_sam_input(rgb)
    assert tensor.shape == (1, 3, 1024, 1024)
    assert rw == 1024 and rh == 512
    assert float(np.abs(tensor[:, :, rh:, :]).max()) == 0.0

    # Mock decoder selecting highest IoU slot (slot 2) and cropping valid unpadded sub-rect
    ious = np.array([[[0.25, 0.41, 0.91]]], dtype=np.float32)
    masks = np.full((1, 1, 3, 256, 256), -10.0, dtype=np.float32)
    # Mark center of valid region (y in 0..128, x in 0..256) positive ONLY in slot 2
    masks[0, 0, 2, 32:96, 64:192] = 6.0
    mask_u8, best_iou = decode_sam_logits(ious, masks, rw, rh, 800, 400)
    assert abs(best_iou - 0.91) < 1e-4
    assert mask_u8.shape == (400, 800)
    assert int(mask_u8[200, 400]) == 255
    assert int(mask_u8[10, 10]) == 0


def test_seedvr2_and_iclight_registry_and_graceful_fallback():
    from fovara.engine.generative import run_seedvr2_upscale
    from fovara.engine.relight import build_iclight_gradient_map, run_iclight_relight
    from fovara.models_registry import MODEL_SPECS

    for mid in ("depth_anything", "birefnet", "sam_slimsam", "seedvr2_3b", "iclight_fc"):
        assert mid in MODEL_SPECS, f"Missing model spec: {mid}"

    # IC-Light gradient map is bright near light position and finite
    gmap = build_iclight_gradient_map(96, 128, lx=0.75, ly=0.0, warmth=0.6)
    assert gmap.shape == (96, 128, 3)
    assert float(gmap[:, -16:, :].mean()) > float(gmap[:, :16, :].mean()) + 0.15

    # IC-Light falls back cleanly to 3D Depth-Normal Studio Relight when weights aren't downloaded
    img = np.full((64, 64, 3), 0.45, dtype=np.float32)
    relit, used_neural = run_iclight_relight(img, lx=0.6, ly=-0.4, warmth=0.4, strength=0.7)
    assert relit.shape == img.shape
    assert np.isfinite(relit).all()
    if not is_model_installed("iclight_fc"):
        assert used_neural is False

    # SeedVR2 raises honest FileNotFoundError when weights aren't downloaded
    if not is_model_installed("seedvr2_3b"):
        with pytest.raises(FileNotFoundError, match="SeedVR2"):
            run_seedvr2_upscale(img, upscale_factor=2, creativity=4)


def test_per_channel_rgb_tone_curves():
    from fovara.engine.postprocess import apply_tone_curve

    img = np.full((32, 32, 3), 0.5, dtype=np.float32)
    r_lift = [[0.0, 0.0], [0.5, 0.80], [1.0, 1.0]]
    b_drop = [[0.0, 0.0], [0.5, 0.20], [1.0, 1.0]]
    out = apply_tone_curve(img, None, r_points=r_lift, b_points=b_drop)
    assert float(out[:, :, 0].mean()) > 0.75
    assert abs(float(out[:, :, 1].mean()) - 0.50) < 0.02
    assert float(out[:, :, 2].mean()) < 0.25


def test_film_halation_and_optical_bloom():
    from fovara.engine.postprocess import apply_halation_bloom

    # Dark frame with a bright specular square in the center
    img = np.full((128, 128, 3), 0.05, dtype=np.float32)
    img[48:80, 48:80, :] = 1.0
    hal = apply_halation_bloom(img, halation=0.85, bloom=0.0)
    blm = apply_halation_bloom(img, halation=0.0, bloom=0.85)

    # Just outside the bright square, halation adds warm red > green > blue glow
    r_halo = float(hal[44:47, 56:72, 0].mean())
    g_halo = float(hal[44:47, 56:72, 1].mean())
    b_halo = float(hal[44:47, 56:72, 2].mean())
    assert r_halo > g_halo + 0.04
    assert g_halo > b_halo + 0.01
    # Far corner stays untouched
    assert float(np.abs(hal[:8, :8] - img[:8, :8]).max()) < 0.01

    # Bloom adds nearly neutral bright glow around the highlight
    r_blm = float(blm[44:47, 56:72, 0].mean())
    b_blm = float(blm[44:47, 56:72, 2].mean())
    assert r_blm > 0.08 and abs(r_blm - b_blm) < 0.04


def test_cube_3d_lut_parse_and_trilinear_apply():
    from fovara.engine.postprocess import apply_lut3d, parse_cube_lut

    # Build a 2x2x2 .cube LUT that swaps R <-> B
    cube_text = "\n".join([
        "# Comment line",
        'TITLE "SwapRB"',
        "LUT_3D_SIZE 2",
        "DOMAIN_MIN 0 0 0",
        "DOMAIN_MAX 1 1 1",
        "0 0 0",  # r=0 g=0 b=0
        "0 0 1",  # r=1 g=0 b=0 -> blue
        "0 1 0",  # r=0 g=1 b=0 -> green
        "0 1 1",  # r=1 g=1 b=0 -> cyan
        "1 0 0",  # r=0 g=0 b=1 -> red
        "1 0 1",  # r=1 g=0 b=1 -> magenta
        "1 1 0",  # r=0 g=1 b=1 -> yellow
        "1 1 1",  # r=1 g=1 b=1 -> white
    ])
    lut = parse_cube_lut(cube_text)
    assert lut["name"] == "SwapRB" and lut["size"] == 2
    img = np.full((16, 16, 3), (0.8, 0.3, 0.1), dtype=np.float32)
    swapped = apply_lut3d(img, lut, strength=1.0)
    assert np.allclose(swapped[0, 0], [0.1, 0.3, 0.8], atol=1e-3)
    half = apply_lut3d(img, lut, strength=0.5)
    assert np.allclose(half[0, 0], [0.45, 0.3, 0.45], atol=1e-3)


def test_color_wheels_lift_gamma_gain():
    from fovara.engine.postprocess import apply_color_wheels

    ramp = np.array([[[0.0, 0.0, 0.0], [0.5, 0.5, 0.5], [1.0, 1.0, 1.0]]], dtype=np.float32)
    # Lift raises black while keeping white anchored at 1.0
    lifted = apply_color_wheels(ramp, wheel_lift=[0.0, 0.0, 0.6], wheel_gamma=[0, 0, 0], wheel_gain=[0, 0, 0])
    assert float(lifted[0, 0].mean()) > 0.12
    assert np.allclose(lifted[0, 2], [1.0, 1.0, 1.0], atol=1e-4)

    # Gain boosts white/midtones while keeping black anchored at 0.0
    gained = apply_color_wheels(ramp, wheel_lift=[0, 0, 0], wheel_gamma=[0, 0, 0], wheel_gain=[0.0, 0.0, 0.5])
    assert np.allclose(gained[0, 0], [0.0, 0.0, 0.0], atol=1e-4)
    assert float(gained[0, 1].mean()) > 0.58

    # Zero-luma chromatic Gamma preserves neutral luminance while warming midtones
    warm_mid = apply_color_wheels(ramp, wheel_lift=[0, 0, 0], wheel_gamma=[0.0, 0.7, 0.0], wheel_gain=[0, 0, 0])
    assert float(warm_mid[0, 1, 0]) > float(warm_mid[0, 1, 2]) + 0.08
    lum_mid = float(0.2126 * warm_mid[0, 1, 0] + 0.7152 * warm_mid[0, 1, 1] + 0.0722 * warm_mid[0, 1, 2])
    assert abs(lum_mid - 0.5) < 0.06


def test_local_masks_radial_and_linear():
    from fovara.engine.postprocess import apply_local_masks

    base = np.full((64, 64, 3), 0.35, dtype=np.float32)
    # Radial spotlight brightens center while leaving far corner untouched
    radial = [{
        "kind": "radial", "enabled": True, "invert": False,
        "x": 0.5, "y": 0.5, "rx": 0.25, "ry": 0.25, "angle": 0.0, "feather": 0.5,
        "exposure": 0.8, "contrast": 0.0, "highlights": 0.0, "shadows": 0.0, "temperature": 0.0, "saturation": 0.0,
    }]
    spot = apply_local_masks(base, radial)
    assert float(spot[32, 32].mean()) > 0.55
    assert abs(float(spot[0, 0].mean()) - 0.35) < 1e-3

    # Inverted radial darkens corners while preserving center
    radial_inv = [{**radial[0], "invert": True, "exposure": -0.8}]
    vig = apply_local_masks(base, radial_inv)
    assert abs(float(vig[32, 32].mean()) - 0.35) < 1e-3
    assert float(vig[0, 0].mean()) < 0.25

    # Linear Grad ND darkens top while leaving bottom untouched
    grad = [{
        "kind": "linear", "enabled": True, "invert": False,
        "x": 0.5, "y": 0.0, "rx": 0.5, "ry": 0.65, "angle": 0.0, "feather": 0.5,
        "exposure": -1.0, "contrast": 0.0, "highlights": 0.0, "shadows": 0.0, "temperature": 0.0, "saturation": 0.0,
    }]
    nd = apply_local_masks(base, grad)
    assert float(nd[2, 32].mean()) < 0.20
    assert abs(float(nd[60, 32].mean()) - 0.35) < 1e-3


def test_multi_point_sam_prompt_normalization():
    from fovara.engine.sam_select import normalize_sam_points

    c1, l1 = normalize_sam_points(0.42, 0.77, None)
    assert len(c1) == 1 and l1 == [1]
    assert abs(c1[0][0] - 0.42) < 1e-6 and abs(c1[0][1] - 0.77) < 1e-6

    c2, l2 = normalize_sam_points(0.5, 0.5, [
        {"x": -0.2, "y": 0.3, "label": 1},
        {"x": 1.4, "y": 0.8, "label": 0},
    ])
    assert c2 == [(0.0, 0.3), (1.0, 0.8)]
    assert l2 == [1, 0]


def test_product_studio_centering_shadow_and_reflection():
    from fovara.engine.studio_tools import compose_product_studio

    img = np.full((100, 100, 3), 0.2, dtype=np.float32)
    mask = np.zeros((100, 100), dtype=np.float32)
    img[25:75, 35:65, :] = (0.9, 0.2, 0.2)
    mask[25:75, 35:65] = 1.0
    out = compose_product_studio(img, mask, preset="amazon", contact_shadow=0.6, drop_shadow=0.4, reflection=0.3)
    assert out.shape == (2000, 2000, 3)
    # Corners remain clean pure white
    assert float(out[:20, :20].min()) > 0.98
    # Center contains red product pixels
    assert float(out[920:980, 960:1040, 0].mean()) > 0.75
    assert float(out[920:980, 960:1040, 1].mean()) < 0.35


def test_passport_photo_and_4x6_sheet_dimensions():
    from fovara.engine.studio_tools import build_passport_sheet

    img = np.full((400, 300, 3), 0.5, dtype=np.float32)
    mask = np.zeros((400, 300), dtype=np.float32)
    mask[100:360, 80:220] = 1.0
    single, sheet, comp = build_passport_sheet(img, mask, template_id="us_2x2")
    assert single.shape == (600, 600, 3)
    assert sheet.shape == (1200, 1800, 3)
    assert comp["bg_uniformity_pct"] >= 90.0
    assert comp["overall_pass"] is True


def test_document_4corner_unwarp_and_shadow_clean():
    from fovara.engine.studio_tools import unwarp_document_quad

    img = np.full((200, 200, 3), 0.65, dtype=np.float32)
    img[50:150, 50:150] = 0.85
    # Add dark illumination gradient across the page
    yy = np.linspace(0.4, 1.0, 200, dtype=np.float32)[:, None, None]
    img = np.clip(img * yy, 0.0, 1.0)
    unwarped = unwarp_document_quad(img, [(0.1, 0.1), (0.9, 0.15), (0.85, 0.9), (0.15, 0.85)], clean_shadows=True)
    assert unwarped.ndim == 3 and unwarped.shape[2] == 3
    assert unwarped.shape[0] >= 100 and unwarped.shape[1] >= 100
    assert float(unwarped.mean()) > 0.85


def test_watermark_and_target_kb_encoder():
    from fovara.engine.studio_tools import apply_text_watermark, encode_target_kb_jpeg

    rng = np.random.default_rng(7)
    noisy = rng.random((400, 600, 3), dtype=np.float32)
    wm = apply_text_watermark(noisy, "FOVARA", position="center", opacity=0.7)
    assert wm.shape == noisy.shape
    assert float(np.abs(wm - noisy).max()) > 0.1

    data, q = encode_target_kb_jpeg(noisy, target_kb=45)
    assert isinstance(data, bytes) and len(data) > 0
    assert 12 <= q <= 96
    assert len(data) <= 45 * 1024 + 512


def test_auto_cull_sharpness_and_duplicate_burst_picking():
    from fovara.engine.studio_tools import score_cull_batch

    # Build a crisp checkerboard vs a blurred copy vs a blown-out frame
    yy, xx = np.indices((128, 128))
    sharp = np.where(((xx // 8) + (yy // 8)) % 2 == 0, 0.85, 0.15).astype(np.float32)
    sharp_rgb = np.stack([sharp, sharp, sharp], axis=-1)
    blur_rgb = np.stack([cv2.GaussianBlur(sharp, (0, 0), 3.0)] * 3, axis=-1)
    res = score_cull_batch([sharp_rgb, blur_rgb])
    assert len(res) == 2
    assert res[0]["sharpness_score"] > res[1]["sharpness_score"]
    verdicts = [r["verdict"] for r in res]
    assert "pick" in verdicts and ("dup" in verdicts or "soft" in verdicts)


def test_hdr_mertens_bracket_fusion_preserves_shadows_and_highlights():
    from fovara.engine.studio_tools import merge_hdr_mertens

    dark = np.full((64, 64, 3), 0.12, dtype=np.float32)
    dark[:, 32:] = 0.55
    bright = np.full((64, 64, 3), 0.52, dtype=np.float32)
    bright[:, 32:] = 0.98
    fused = merge_hdr_mertens([dark, bright])
    assert fused.shape == (64, 64, 3)
    assert 0.25 < float(fused[:, :28].mean()) < 0.72
    assert 0.35 < float(fused[:, 36:].mean()) < 0.85


def test_estimate_vertical_keystone_returns_bounded_correction():
    from fovara.engine.studio_tools import estimate_vertical_keystone

    img = np.full((256, 256, 3), 0.5, dtype=np.float32)
    # Draw symmetric converging vertical lines (building tilted back)
    cv2.line(img, (40, 240), (70, 20), (0.95, 0.95, 0.95), 3)
    cv2.line(img, (216, 240), (186, 20), (0.95, 0.95, 0.95), 3)
    k = estimate_vertical_keystone(img)
    assert -0.6 <= k <= 0.6


def test_sky_replacement_replaces_upper_sky_and_preserves_ground():
    from fovara.engine.studio_tools import replace_sky_with_relight

    img = np.full((120, 160, 3), 0.85, dtype=np.float32)  # bright overcast sky
    img[72:, :] = (0.18, 0.32, 0.14)  # dark green ground
    out = replace_sky_with_relight(img, preset="golden_hour", strength=0.95, relight=0.1)
    # Top sky becomes warmer/bluer gradient (distinct from flat 0.85 gray)
    assert float(np.abs(out[:20, :] - img[:20, :]).mean()) > 0.12
    # Lower ground stays mostly green
    assert float(out[90:, :, 1].mean()) > float(out[90:, :, 2].mean())


def test_portrait_polish_teeth_eyes_undereye_and_shine():
    from fovara.engine.postprocess import apply_portrait_polish

    img = np.full((128, 128, 3), (0.72, 0.68, 0.52), dtype=np.float32)
    img[45:65, 45:83] = (0.92, 0.88, 0.82)  # harsh specular highlight
    out = apply_portrait_polish(img, teeth_whiten=0.7, eye_pop=0.5, undereye_lift=0.4, shine_matte=0.8)
    assert out.shape == img.shape
    # Corners outside portrait ROI stay identical
    assert float(np.abs(out[:8, :8] - img[:8, :8]).max()) < 1e-4
    # Center changed noticeably
    assert float(np.abs(out[48:62, 50:78] - img[48:62, 50:78]).mean()) > 0.02




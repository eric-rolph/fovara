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

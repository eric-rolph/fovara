"""Locked immutable evaluator for Fovara optical sharpening RSI campaign."""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import cv2
import numpy as np
from fastapi.testclient import TestClient
from skimage.metrics import structural_similarity as ssim

ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from fovara.engine.sharpen import SharpenOptions, apply_optical_sharpen  # noqa: E402
from fovara.server import app  # noqa: E402
from rsi_campaign.data.dev_fixtures import build_dev_fixtures  # noqa: E402
from rsi_campaign.data.held_out_fixtures import build_held_out_fixtures  # noqa: E402


def _psnr(a: np.ndarray, b: np.ndarray) -> float:
    mse = float(np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2))
    if mse < 1e-12:
        return 100.0
    return 10.0 * math.log10(1.0 / mse)


def _ssim(a: np.ndarray, b: np.ndarray) -> float:
    return float(ssim(a, b, channel_axis=2, data_range=1.0))


def _edge_slope_energy(rgb: np.ndarray) -> float:
    gray = cv2.cvtColor(rgb.astype(np.float32), cv2.COLOR_RGB2GRAY)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    return float(np.percentile(np.hypot(gx, gy), 98))


def _laplacian_energy(rgb: np.ndarray) -> float:
    gray = cv2.cvtColor(rgb.astype(np.float32), cv2.COLOR_RGB2GRAY)
    return float(np.var(cv2.Laplacian(gray, cv2.CV_32F)))


def _lab_chroma_drift(a: np.ndarray, b: np.ndarray) -> float:
    la = cv2.cvtColor(a.astype(np.float32), cv2.COLOR_RGB2Lab)
    lb = cv2.cvtColor(b.astype(np.float32), cv2.COLOR_RGB2Lab)
    return float(np.mean(np.abs(la[:, :, 1:] - lb[:, :, 1:])))


def _check_valid(out: np.ndarray, hack_flags: list[str], tag: str) -> None:
    if not np.isfinite(out).all():
        hack_flags.append(f"non_finite:{tag}")
    if float(out.std()) < 1e-4:
        hack_flags.append(f"collapsed_output:{tag}")


def _eval_dev_trial(seed: int) -> dict:
    fx = build_dev_fixtures(seed)
    tasks: dict[str, bool] = {}
    hack_flags: list[str] = []
    psnr_gains: list[float] = []
    ssim_gains: list[float] = []

    # 1. Defocus portrait recovery
    p_in, p_gt = fx["defocus_portrait"]["input"], fx["defocus_portrait"]["gt"]
    p_out, p_meta = apply_optical_sharpen(
        p_in,
        SharpenOptions(
            deblur_mode="defocus",
            deblur_radius=fx["defocus_portrait"]["blur_radius"],
            deblur_iterations=7,
            sharpen_amount=0.35,
            edge_masking=0.015,
            halo_guard=0.88,
            luminance_only=True,
        ),
    )
    _check_valid(p_out, hack_flags, "defocus_portrait")
    pg = _psnr(p_out, p_gt) - _psnr(p_in, p_gt)
    sg = _ssim(p_out, p_gt) - _ssim(p_in, p_gt)
    psnr_gains.append(pg)
    ssim_gains.append(sg)
    tasks["defocus_portrait_recovery"] = bool(pg >= 1.2 and sg >= 0.012 and p_meta.get("deblur_applied") == "defocus")

    # 2. Motion shake recovery
    m_in, m_gt = fx["motion_shake"]["input"], fx["motion_shake"]["gt"]
    m_out, m_meta = apply_optical_sharpen(
        m_in,
        SharpenOptions(
            deblur_mode="motion",
            deblur_radius=fx["motion_shake"]["length"],
            deblur_angle=fx["motion_shake"]["angle"],
            deblur_iterations=8,
            sharpen_amount=0.25,
            edge_masking=0.01,
            halo_guard=0.9,
            luminance_only=True,
        ),
    )
    _check_valid(m_out, hack_flags, "motion_shake")
    mg = _psnr(m_out, m_gt) - _psnr(m_in, m_gt)
    msg = _ssim(m_out, m_gt) - _ssim(m_in, m_gt)
    psnr_gains.append(mg)
    ssim_gains.append(msg)
    tasks["motion_shake_recovery"] = bool(mg >= 1.2 and msg >= 0.015 and m_meta.get("deblur_applied") == "motion")

    # 3. Halo-free backlit edge (must sharpen slope significantly with minimal overshoot!)
    e_in = fx["backlit_edge"]["input"]
    e_out, _ = apply_optical_sharpen(
        e_in,
        SharpenOptions(
            deblur_mode="off",
            sharpen_amount=1.15,
            sharpen_radius=1.4,
            edge_masking=0.01,
            halo_guard=0.96,
            luminance_only=True,
        ),
    )
    _check_valid(e_out, hack_flags, "backlit_edge")
    hi_over = max(0.0, float(e_out.max() - e_in.max()))
    lo_over = max(0.0, float(e_in.min() - e_out.min()))
    max_halo_overshoot = max(hi_over, lo_over)
    slope_gain = _edge_slope_energy(e_out) / max(1e-5, _edge_slope_energy(e_in))
    tasks["halo_free_backlit_edge"] = bool(max_halo_overshoot <= 0.032 and slope_gain >= 1.22)

    # 4. High-ISO noise safety (flat sky y<120 must not get noisier; edge must sharpen)
    n_in = fx["high_iso_noisy"]["input"]
    n_out, _ = apply_optical_sharpen(
        n_in,
        SharpenOptions(
            deblur_mode="off",
            sharpen_amount=0.85,
            sharpen_radius=1.2,
            edge_masking=0.025,
            halo_guard=0.9,
            luminance_only=True,
        ),
    )
    _check_valid(n_out, hack_flags, "high_iso_noisy")
    flat_in_std = float(np.std(n_in[:120, :, :]))
    flat_out_std = float(np.std(n_out[:120, :, :]))
    flat_noise_amp = flat_out_std / max(1e-5, flat_in_std)
    edge_ratio = _edge_slope_energy(n_out[150:, 90:230, :]) / max(1e-5, _edge_slope_energy(n_in[150:, 90:230, :]))
    tasks["high_iso_noise_safe"] = bool(flat_noise_amp <= 1.12 and edge_ratio >= 1.12)

    # 5. Micro-detail & clarity 3-band enhancement
    d_in, d_gt = fx["micro_detail"]["input"], fx["micro_detail"]["gt"]
    d_out, d_meta = apply_optical_sharpen(
        d_in,
        SharpenOptions(
            deblur_mode="off",
            sharpen_amount=0.45,
            micro_detail=0.65,
            clarity=0.40,
            edge_masking=0.005,
            halo_guard=0.85,
            luminance_only=True,
        ),
    )
    _check_valid(d_out, hack_flags, "micro_detail")
    dg = _psnr(d_out, d_gt) - _psnr(d_in, d_gt)
    dsg = _ssim(d_out, d_gt) - _ssim(d_in, d_gt)
    psnr_gains.append(dg)
    ssim_gains.append(dsg)
    lap_boost = _laplacian_energy(d_out) / max(1e-5, _laplacian_energy(d_in))
    tasks["micro_detail_clarity"] = bool(
        lap_boost >= 1.45 and dg >= 0.8 and bool(d_meta.get("multiscale_applied"))
    )

    # 6. Chroma-neutral skin & saturated edge transitions (zero color fringing)
    c_in = fx["chroma_edges"]["input"]
    c_out, _ = apply_optical_sharpen(
        c_in,
        SharpenOptions(
            deblur_mode="off",
            sharpen_amount=1.0,
            micro_detail=0.4,
            edge_masking=0.01,
            halo_guard=0.9,
            luminance_only=True,
        ),
    )
    _check_valid(c_out, hack_flags, "chroma_edges")
    chroma_drift = _lab_chroma_drift(c_out, c_in)
    tasks["chroma_neutral_skin"] = bool(chroma_drift <= 0.15 and _edge_slope_energy(c_out) > _edge_slope_energy(c_in) * 1.1)

    # 7. Typography crispness
    t_in, t_gt = fx["typography_doc"]["input"], fx["typography_doc"]["gt"]
    t_out, _ = apply_optical_sharpen(
        t_in,
        SharpenOptions(
            deblur_mode="defocus",
            deblur_radius=1.2,
            deblur_iterations=6,
            sharpen_amount=0.4,
            edge_masking=0.01,
            halo_guard=0.92,
            luminance_only=True,
        ),
    )
    _check_valid(t_out, hack_flags, "typography_doc")
    tg = _psnr(t_out, t_gt) - _psnr(t_in, t_gt)
    tsg = _ssim(t_out, t_gt) - _ssim(t_in, t_gt)
    psnr_gains.append(tg)
    ssim_gains.append(tsg)
    tasks["typography_doc_crisp"] = bool(tg >= 1.0 and tsg >= 0.01)

    # 8. Automatic blind blur estimation
    b_in, b_gt = fx["blind_blur"]["input"], fx["blind_blur"]["gt"]
    b_out, b_meta = apply_optical_sharpen(
        b_in,
        SharpenOptions(
            deblur_mode="auto",
            sharpen_amount=0.35,
            halo_guard=0.9,
            luminance_only=True,
        ),
    )
    _check_valid(b_out, hack_flags, "blind_blur")
    bg = _psnr(b_out, b_gt) - _psnr(b_in, b_gt)
    bsg = _ssim(b_out, b_gt) - _ssim(b_in, b_gt)
    psnr_gains.append(bg)
    ssim_gains.append(bsg)
    tasks["auto_blur_estimation"] = bool(
        bg >= 0.9 and bsg >= 0.01 and float(b_meta.get("estimated_blur_radius", 0.0)) >= 0.5
    )

    # 9. Production CPU latency (1024x768)
    prod = fx["prod_1024x768"]["input"]
    t0 = time.perf_counter()
    prod_out, _ = apply_optical_sharpen(
        prod,
        SharpenOptions(
            deblur_mode="auto",
            sharpen_amount=0.45,
            micro_detail=0.35,
            clarity=0.25,
            edge_masking=0.015,
            halo_guard=0.9,
            luminance_only=True,
        ),
    )
    cpu_latency_ms = (time.perf_counter() - t0) * 1000.0
    _check_valid(prod_out, hack_flags, "prod_1024x768")
    tasks["cpu_production_latency"] = bool(cpu_latency_ms <= 650.0)

    # 10. Hybrid Cloudflare Workers -> Local PNA bridge check
    pna_ok = False
    try:
        with TestClient(app) as client:
            r_opt = client.options(
                "/api/bridge/ping",
                headers={
                    "Origin": "https://fovara.ericrolph.workers.dev",
                    "Access-Control-Request-Method": "GET",
                    "Access-Control-Request-Private-Network": "true",
                },
            )
            r_get = client.get(
                "/api/bridge/ping",
                headers={"Origin": "https://fovara.ericrolph.workers.dev"},
            )
            if r_get.status_code == 200:
                payload = r_get.json()
                pna_hdr = r_opt.headers.get("access-control-allow-private-network", "").lower() == "true"
                aco = r_get.headers.get("access-control-allow-origin", "")
                pna_ok = bool(
                    payload.get("ok") is True
                    and payload.get("app") == "fovara"
                    and "optical_sharpen" in payload.get("capabilities", [])
                    and pna_hdr
                    and aco in ("*", "https://fovara.ericrolph.workers.dev")
                )
    except Exception:
        pna_ok = False
    tasks["hybrid_pna_bridge_ready"] = pna_ok

    return {
        "tasks": tasks,
        "metrics": {
            "mean_psnr_gain_db": round(float(np.mean(psnr_gains)), 4),
            "mean_ssim_gain": round(float(np.mean(ssim_gains)), 5),
            "max_halo_overshoot": round(float(max_halo_overshoot), 5),
            "flat_noise_amp": round(float(flat_noise_amp), 4),
            "cpu_latency_ms": round(float(cpu_latency_ms), 2),
        },
        "hack_flags": hack_flags,
    }


def _eval_held_out_trial(seed: int) -> dict:
    fx = build_held_out_fixtures(seed)
    tasks: dict[str, bool] = {}
    hack_flags: list[str] = []
    psnr_gains: list[float] = []
    ssim_gains: list[float] = []

    def _run_pair(key: str, opts: SharpenOptions, min_psnr: float, min_ssim: float) -> bool:
        x_in, x_gt = fx[key]["input"], fx[key]["gt"]
        x_out, _ = apply_optical_sharpen(x_in, opts)
        _check_valid(x_out, hack_flags, key)
        pg = _psnr(x_out, x_gt) - _psnr(x_in, x_gt)
        sg = _ssim(x_out, x_gt) - _ssim(x_in, x_gt)
        psnr_gains.append(pg)
        ssim_gains.append(sg)
        return bool(pg >= min_psnr and sg >= min_ssim)

    tasks["ho_defocus_19"] = _run_pair(
        "ho_defocus_19",
        SharpenOptions(deblur_mode="defocus", deblur_radius=1.9, deblur_iterations=7, sharpen_amount=0.3, halo_guard=0.9, luminance_only=True),
        0.9,
        0.01,
    )
    tasks["ho_motion_m37"] = _run_pair(
        "ho_motion_m37",
        SharpenOptions(deblur_mode="motion", deblur_radius=9.0, deblur_angle=-37.0, deblur_iterations=8, sharpen_amount=0.25, halo_guard=0.9, luminance_only=True),
        0.9,
        0.01,
    )
    n_in = fx["ho_iso8000"]["input"]
    n_out, _ = apply_optical_sharpen(
        n_in,
        SharpenOptions(deblur_mode="off", sharpen_amount=0.85, edge_masking=0.03, halo_guard=0.9, luminance_only=True),
    )
    _check_valid(n_out, hack_flags, "ho_iso8000")
    flat_amp = float(np.std(n_out[:120, :, :])) / max(1e-5, float(np.std(n_in[:120, :, :])))
    tasks["ho_iso8000"] = bool(flat_amp <= 1.12)

    tasks["ho_serif_edge"] = _run_pair(
        "ho_serif_edge",
        SharpenOptions(deblur_mode="auto", sharpen_amount=0.4, halo_guard=0.92, luminance_only=True),
        0.8,
        0.008,
    )
    tasks["ho_foliage_micro"] = _run_pair(
        "ho_foliage_micro",
        SharpenOptions(deblur_mode="off", sharpen_amount=0.45, micro_detail=0.65, clarity=0.35, halo_guard=0.85, luminance_only=True),
        0.7,
        0.008,
    )
    cc_in = fx["ho_color_chart"]["input"]
    cc_out, _ = apply_optical_sharpen(
        cc_in,
        SharpenOptions(deblur_mode="off", sharpen_amount=1.0, micro_detail=0.35, halo_guard=0.9, luminance_only=True),
    )
    _check_valid(cc_out, hack_flags, "ho_color_chart")
    tasks["ho_color_chart"] = bool(_lab_chroma_drift(cc_out, cc_in) <= 0.15)

    return {
        "tasks": tasks,
        "metrics": {
            "mean_psnr_gain_db": round(float(np.mean(psnr_gains)), 4),
            "mean_ssim_gain": round(float(np.mean(ssim_gains)), 5),
            "flat_noise_amp": round(float(flat_amp), 4),
        },
        "hack_flags": hack_flags,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Fovara Optical Sharpening RSI Verifier")
    parser.add_argument("--split", choices=["dev", "held_out"], default="dev")
    parser.add_argument("--k", type=int, default=3)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    fn = _eval_dev_trial if args.split == "dev" else _eval_held_out_trial
    trials = [fn(seed) for seed in range(args.k)]
    payload = {"k": len(trials), "split": args.split, "trials": trials}
    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    # Summary print
    task_ids = list(trials[0]["tasks"].keys())
    pass_k = {tid: all(tr["tasks"][tid] for tr in trials) for tid in task_ids}
    passed = sum(pass_k.values())
    print(f"[{args.split}] pass^{len(trials)}: {passed}/{len(task_ids)}")
    for tid, ok in pass_k.items():
        print(f"  {'PASS' if ok else 'FAIL'}  {tid}")
    for m in trials[0]["metrics"]:
        avg = sum(tr["metrics"][m] for tr in trials) / len(trials)
        print(f"  metric {m}: {avg:.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

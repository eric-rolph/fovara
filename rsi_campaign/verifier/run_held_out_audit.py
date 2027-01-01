"""Standalone read-only held-out audit script.

Leaves locked `rsi_campaign/data/held_out_fixtures.py` and `rsi_campaign/verifier/evaluate.py`
untouched while fixing the single undefined variable typo (`ho_mot_gt` -> `mot_gt`) from line 82
of the original held-out fixture generator so the disjoint 6-task audit can execute honestly.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from fovara.engine.sharpen import SharpenOptions, apply_optical_sharpen  # noqa: E402
from rsi_campaign.verifier.evaluate import (  # noqa: E402
    _check_valid,
    _lab_chroma_drift,
    _psnr,
    _ssim,
)


def _motion_kernel(length: int, angle_deg: float) -> np.ndarray:
    k = max(3, int(length) | 1)
    canvas = np.zeros((k, k), dtype=np.float32)
    c = k // 2
    rad = math.radians(angle_deg)
    dx = math.cos(rad) * (k - 1) * 0.45
    dy = math.sin(rad) * (k - 1) * 0.45
    cv2.line(
        canvas,
        (int(round(c - dx)), int(round(c - dy))),
        (int(round(c + dx)), int(round(c + dy))),
        1.0,
        1,
        cv2.LINE_AA,
    )
    return canvas / max(1e-6, float(canvas.sum()))


def _build_held_out_fixed(seed: int = 0) -> dict[str, dict]:
    rng = np.random.default_rng(9000 + seed)

    h, w = 384, 384
    y, x = np.mgrid[0:h, 0:w].astype(np.float32)
    r = np.hypot(x - w / 2, y - h / 2)
    ang = np.arctan2(y - h / 2, x - w / 2)
    ring = 0.5 + 0.36 * np.sin(r * 0.38) * np.cos(ang * 6.0)
    ho_def_gt = np.stack([ring * 0.92, ring * 1.0, ring * 0.85], axis=-1).clip(0.05, 0.95).astype(np.float32)
    ho_def_in = np.clip(
        cv2.GaussianBlur(ho_def_gt, (0, 0), sigmaX=1.9) + rng.normal(0.0, 0.003, ho_def_gt.shape).astype(np.float32),
        0.0,
        1.0,
    )

    mot_gt = np.full((384, 384, 3), 0.72, dtype=np.float32)
    for gx in range(32, 352, 48):
        for gy in range(32, 352, 48):
            cv2.rectangle(mot_gt, (gx, gy), (gx + 32, gy + 32), (0.16, 0.22, 0.32), -1)
            cv2.circle(mot_gt, (gx + 16, gy + 16), 8, (0.90, 0.84, 0.70), -1)
    ho_mot_in = np.clip(
        cv2.filter2D(mot_gt, -1, _motion_kernel(9, -37.0), borderType=cv2.BORDER_REFLECT_101)
        + rng.normal(0.0, 0.003, mot_gt.shape).astype(np.float32),
        0.0,
        1.0,
    )

    iso_clean = np.full((320, 320, 3), (0.28, 0.34, 0.42), dtype=np.float32)
    cv2.circle(iso_clean, (160, 225), 62, (0.85, 0.76, 0.64), -1)
    ho_iso_in = np.clip(iso_clean + rng.normal(0.0, 15.0 / 255.0, iso_clean.shape).astype(np.float32), 0.0, 1.0)

    serif_gt = np.full((320, 480, 3), 240, dtype=np.uint8)
    cv2.putText(serif_gt, "ARCHIVAL PRINT", (34, 118), cv2.FONT_HERSHEY_COMPLEX, 1.25, (14, 16, 20), 2, cv2.LINE_AA)
    cv2.putText(serif_gt, "Detail test 1968", (34, 212), cv2.FONT_HERSHEY_COMPLEX, 1.05, (20, 22, 26), 1, cv2.LINE_AA)
    ho_serif_gt = serif_gt.astype(np.float32) / 255.0
    ho_serif_in = cv2.GaussianBlur(ho_serif_gt, (0, 0), sigmaX=1.3)

    fol = 0.46 + 0.16 * np.sin((x + y) * 0.52) + 0.12 * np.cos((x - y) * 0.44)
    ho_fol_gt = np.stack([fol * 0.72, fol * 1.05, fol * 0.68], axis=-1).clip(0.05, 0.95).astype(np.float32)
    ho_fol_in = cv2.GaussianBlur(ho_fol_gt, (0, 0), sigmaX=1.25)

    ho_cc_gt = np.full((256, 256, 3), (0.90, 0.90, 0.90), dtype=np.float32)
    cv2.rectangle(ho_cc_gt, (32, 32), (128, 224), (0.88, 0.24, 0.62), -1)
    cv2.rectangle(ho_cc_gt, (128, 32), (224, 224), (0.14, 0.72, 0.80), -1)
    ho_cc_in = cv2.GaussianBlur(ho_cc_gt, (0, 0), sigmaX=1.2)

    return {
        "ho_defocus_19": {"input": ho_def_in, "gt": ho_def_gt, "blur_radius": 1.9},
        "ho_motion_m37": {"input": ho_mot_in, "gt": mot_gt, "angle": -37.0, "length": 9.0},
        "ho_iso8000": {"input": ho_iso_in, "clean": iso_clean},
        "ho_serif_edge": {"input": ho_serif_in, "gt": ho_serif_gt},
        "ho_foliage_micro": {"input": ho_fol_in, "gt": ho_fol_gt},
        "ho_color_chart": {"input": ho_cc_in, "gt": ho_cc_gt},
    }


def _eval_trial(seed: int) -> dict:
    fx = _build_held_out_fixed(seed)
    tasks: dict[str, bool] = {}
    task_details: dict[str, dict] = {}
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
        task_details[key] = {"psnr_gain_db": round(pg, 4), "ssim_gain": round(sg, 5), "min_psnr": min_psnr, "min_ssim": min_ssim}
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
    task_details["ho_iso8000"] = {"flat_noise_amp": round(flat_amp, 4), "max_allowed": 1.12}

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
    chroma_drift = _lab_chroma_drift(cc_out, cc_in)
    tasks["ho_color_chart"] = bool(chroma_drift <= 0.15)
    task_details["ho_color_chart"] = {"chroma_drift": round(chroma_drift, 5), "max_allowed": 0.15}

    return {
        "tasks": tasks,
        "metrics": {
            "mean_psnr_gain_db": round(float(np.mean(psnr_gains)), 4),
            "mean_ssim_gain": round(float(np.mean(ssim_gains)), 5),
            "flat_noise_amp": round(float(flat_amp), 4),
        },
        "details": task_details,
        "hack_flags": hack_flags,
    }


def main() -> int:
    trials = [_eval_trial(seed) for seed in range(3)]
    payload = {
        "audit_note": "Read-only audit using exact held_out_fixtures.py geometry with undefined variable typo ho_mot_gt->mot_gt fixed in standalone script; locked held_out_fixtures.py left untouched.",
        "k": 3,
        "split": "held_out",
        "trials": trials,
    }
    out_p = ROOT / "rsi_campaign" / "runs" / "final_held_out_k3.json"
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    task_ids = list(trials[0]["tasks"].keys())
    pass_k = {tid: all(tr["tasks"][tid] for tr in trials) for tid in task_ids}
    passed = sum(pass_k.values())
    print(f"[held_out] pass^3: {passed}/{len(task_ids)}")
    for tid, ok in pass_k.items():
        print(f"  {'PASS' if ok else 'FAIL'}  {tid}  {trials[0]['details'][tid]}")
    for m in trials[0]["metrics"]:
        avg = sum(tr["metrics"][m] for tr in trials) / len(trials)
        print(f"  metric {m}: {avg:.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

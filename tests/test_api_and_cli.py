from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path

from fastapi.testclient import TestClient

from fovara.server import app

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SAMPLES_DIR = PROJECT_ROOT / "samples"


def test_api_end_to_end():
    with TestClient(app) as client:
        r_sys = client.get("/api/system")
        assert r_sys.status_code == 200
        sys_json = r_sys.json()
        assert sys_json["device"].startswith("cuda")
        assert sys_json["mode"] == "local"
        assert sys_json["heif_available"] is True
        assert sys_json["disk_free_gb"] > 0
        assert len(sys_json["available_devices"]) >= 2

        # Device switch round-trip (cpu -> cuda:0)
        r_sw_cpu = client.post("/api/system/device", json={"device": "cpu"})
        assert r_sw_cpu.status_code == 200
        assert r_sw_cpu.json()["device"] == "cpu"
        r_sw_gpu = client.post("/api/system/device", json={"device": "cuda:0"})
        assert r_sw_gpu.status_code == 200
        assert r_sw_gpu.json()["device"] == "cuda:0"

        r_mod = client.get("/api/models")
        assert r_mod.status_code == 200
        assert len(r_mod.json()["models"]) >= 12

        r_pre = client.get("/api/presets")
        assert r_pre.status_code == 200
        pre_names = [p["name"] for p in r_pre.json()["presets"]]
        assert len(pre_names) >= 9
        assert "Pro Optical Sharpen 1x (Zero Halo)" in pre_names

        # Hybrid Cloudflare -> Local Workstation bridge ping + Chrome PNA preflight
        r_ping = client.get(
            "/api/bridge/ping",
            headers={"Origin": "https://fovara.ericrolph.workers.dev"},
        )
        assert r_ping.status_code == 200
        assert r_ping.json().get("ok") is True
        assert r_ping.headers.get("access-control-allow-private-network") == "true"

        r_opt = client.options(
            "/api/bridge/ping",
            headers={
                "Origin": "https://fovara.ericrolph.workers.dev",
                "Access-Control-Request-Method": "GET",
                "Access-Control-Request-Private-Network": "true",
            },
        )
        assert r_opt.status_code in (200, 204)
        assert r_opt.headers.get("access-control-allow-private-network") == "true"

        r_sam = client.get("/api/samples")
        assert r_sam.status_code == 200
        samples = r_sam.json()["samples"]
        assert len(samples) >= 4
        sid = samples[0]["id"]

        r_ana = client.get(f"/api/images/{sid}/analyze")
        assert r_ana.status_code == 200
        assert "recommended_pipeline" in r_ana.json()["diagnostics"]

        # Enhance via API job
        r_job = client.post(
            "/api/enhance",
            json={"image_id": sid, "options": {"model_id": "general", "scale_factor": 4}},
        )
        assert r_job.status_code == 200
        jid = r_job.json()["job"]["id"]
        for _ in range(120):
            jr = client.get(f"/api/jobs/{jid}").json()["job"]
            if jr["status"] in ("done", "error", "cancelled"):
                break
            time.sleep(0.2)
        assert jr["status"] == "done", jr
        assert client.get(f"/api/jobs/{jid}/result").status_code == 200
        assert client.get(f"/api/jobs/{jid}/heatmap").status_code == 200

        # Arena API comparison (including Optical 1x zero-halo head-to-head!)
        r_ar = client.post(
            "/api/arena",
            json={"image_id": sid, "model_ids": ["none", "general", "web_photo", "art"], "scale_factor": 2},
        )
        assert r_ar.status_code == 200
        ajid = r_ar.json()["job"]["id"]
        for _ in range(120):
            aj = client.get(f"/api/jobs/{ajid}").json()["job"]
            if aj["status"] in ("done", "error", "cancelled"):
                break
            time.sleep(0.2)
        assert aj["status"] == "done", aj
        assert len(aj["result"]["entries"]) == 4

        # Mixed-folder batch per-image Autopilot (`model_id="auto"`)
        batch_ids = [s["id"] for s in samples[:3]]
        r_bat = client.post(
            "/api/batch",
            json={"image_ids": batch_ids, "options": {"model_id": "auto"}},
        )
        assert r_bat.status_code == 200
        bjid = r_bat.json()["job"]["id"]
        for _ in range(180):
            bj = client.get(f"/api/jobs/{bjid}").json()["job"]
            if bj["status"] in ("done", "error", "cancelled"):
                break
            time.sleep(0.25)
        assert bj["status"] == "done", bj
        assert len(bj["result"]["items"]) == len(batch_ids)
        assert all("resolved_model_id" in item["metrics"] for item in bj["result"]["items"])

        # Auto-Tone endpoint + Fovara 2.0 darkroom physics parameters in /api/enhance
        r_at = client.post(f"/api/images/{samples[0]['id']}/auto-tone")
        assert r_at.status_code == 200
        recipe = r_at.json()["recipe"]
        assert set(("temperature", "tint", "exposure", "shadows", "highlights", "dehaze", "vibrance")).issubset(recipe.keys())

        r_phys = client.post(
            "/api/enhance",
            json={
                "image_id": samples[0]["id"],
                "options": {
                    "model_id": "none",
                    "scale_factor": 1.0,
                    "auto_tone": True,
                    "dehaze": 0.35,
                    "defringe": 0.5,
                    "temperature": 0.15,
                    "tint": -0.05,
                },
            },
        )
        assert r_phys.status_code == 200
        pjid = r_phys.json()["job"]["id"]
        for _ in range(120):
            pj = client.get(f"/api/jobs/{pjid}").json()["job"]
            if pj["status"] in ("done", "error", "cancelled"):
                break
            time.sleep(0.2)
        assert pj["status"] == "done", pj
        assert any("Auto-Tone" in n for n in pj["result"]["notes"])

        # Fovara 3.0 Background Studio + Vignette + Spline Tone Curve via /api/enhance
        r_v3 = client.post(
            "/api/enhance",
            json={
                "image_id": samples[0]["id"],
                "options": {
                    "model_id": "none",
                    "scale_factor": 1.0,
                    "bg_mode": "blur",
                    "bg_blur_radius": 10.0,
                    "vignette": -0.3,
                    "tone_curve": [[0.0, 0.0], [0.25, 0.18], [0.5, 0.52], [0.75, 0.82], [1.0, 1.0]],
                },
            },
        )
        assert r_v3.status_code == 200
        v3id = r_v3.json()["job"]["id"]
        for _ in range(120):
            v3j = client.get(f"/api/jobs/{v3id}").json()["job"]
            if v3j["status"] in ("done", "error", "cancelled"):
                break
            time.sleep(0.2)
        assert v3j["status"] == "done", v3j
        assert any("Background Studio" in n for n in v3j["result"]["notes"])

        # Fovara 7.0 Local PNG export embeds fovara_recipe JSON & PSD export creates 2 layers
        import io as _io
        import json as _json
        from PIL import Image as _Image

        exp_png = client.post(
            f"/api/jobs/{v3id}/export",
            json={"fmt": "png", "quality": 95, "preserve_exif": False, "preserve_mtime": False},
        )
        assert exp_png.status_code == 200
        with _Image.open(_io.BytesIO(exp_png.content)) as im:
            raw_recipe = im.info.get("fovara_recipe")
            assert raw_recipe is not None, "Local PNG export missing fovara_recipe tEXt chunk"
            recipe = _json.loads(raw_recipe)
            assert recipe["bg_mode"] == "blur"
            assert recipe["vignette"] == -0.3

        exp_psd = client.post(
            f"/api/jobs/{v3id}/export",
            json={"fmt": "psd", "quality": 95, "preserve_exif": False, "preserve_mtime": False},
        )
        assert exp_psd.status_code == 200
        psd_bytes = exp_psd.content
        assert psd_bytes[:4] == b"8BPS"
        assert b"Original / Background" in psd_bytes
        assert b"Enhanced (Fovara)" in psd_bytes

        # New endpoints respond cleanly (409 when optional ONNX weights aren't downloaded, 200 if installed)
        r_ds = client.post(f"/api/images/{samples[0]['id']}/depth-sample", json={"rx": 0.5, "ry": 0.5})
        assert r_ds.status_code in (200, 409)
        r_sam = client.post(f"/api/images/{samples[0]['id']}/sam-select", json={"rx": 0.5, "ry": 0.5})
        assert r_sam.status_code in (200, 409)


def test_cli_commands(tmp_path: Path):
    py = sys.executable
    sample = str(SAMPLES_DIR / "compressed_landscape.jpg")

    r_mod = subprocess.run([py, "-m", "fovara", "models", "list"], cwd=PROJECT_ROOT, capture_output=True, text=True, check=True)
    assert "general" in r_mod.stdout

    r_ana = subprocess.run([py, "-m", "fovara", "analyze", sample], cwd=PROJECT_ROOT, capture_output=True, text=True, check=True)
    assert "recommended_pipeline" in r_ana.stdout

    out_png = tmp_path / "cli_out.png"
    r_up = subprocess.run(
        [py, "-m", "fovara", "upscale", sample, "--model", "general", "--scale", "2", "-o", str(out_png)],
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    assert out_png.is_file() and out_png.stat().st_size > 10_000
    assert "Saved:" in r_up.stdout

    arena_dir = tmp_path / "cli_arena"
    r_ar = subprocess.run(
        [py, "-m", "fovara", "arena", sample, "--models", "general,art", "--scale", "2", "--output-dir", str(arena_dir)],
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    assert (arena_dir / "compressed_landscape_general.png").is_file()
    assert (arena_dir / "compressed_landscape_art.png").is_file()
    assert "general" in r_ar.stdout


def test_repo_scrubbed_of_legacy_brand():
    import os

    banned = [
        bytes.fromhex("7265706978656c"),       # legacy token A
        bytes.fromhex("72652d706978656c"),     # legacy token B
        bytes.fromhex("72655f706978656c"),     # legacy token C
    ]
    skip = {".git", ".venv", ".data", "node_modules", "dist", "__pycache__", ".pytest_cache"}
    hits = []
    for dirpath, dirnames, filenames in os.walk(PROJECT_ROOT):
        dirnames[:] = [d for d in dirnames if d not in skip]
        for fn in filenames:
            p = Path(dirpath) / fn
            low = p.read_bytes().lower()
            for token in banned:
                if token in low:
                    hits.append(str(p.relative_to(PROJECT_ROOT)))
    assert not hits, f"Legacy brand reference found in files: {hits}"

    log_proc = subprocess.run(
        ["git", "log", "--all", "-p"],
        cwd=PROJECT_ROOT,
        capture_output=True,
        check=True,
    )
    log_low = log_proc.stdout.lower()
    for token in banned:
        assert token not in log_low, "Legacy brand reference found in git history!"

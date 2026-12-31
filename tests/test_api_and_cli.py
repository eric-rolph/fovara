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
        assert r_sys.json()["device"] == "cuda"

        r_mod = client.get("/api/models")
        assert r_mod.status_code == 200
        assert len(r_mod.json()["models"]) >= 12

        r_pre = client.get("/api/presets")
        assert r_pre.status_code == 200
        assert len(r_pre.json()["presets"]) >= 7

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

        # Arena API comparison
        r_ar = client.post(
            "/api/arena",
            json={"image_id": sid, "model_ids": ["general", "web_photo", "art"], "scale_factor": 2},
        )
        assert r_ar.status_code == 200
        ajid = r_ar.json()["job"]["id"]
        for _ in range(120):
            aj = client.get(f"/api/jobs/{ajid}").json()["job"]
            if aj["status"] in ("done", "error", "cancelled"):
                break
            time.sleep(0.2)
        assert aj["status"] == "done", aj
        assert len(aj["result"]["entries"]) == 3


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

# RSI Campaign Report

- **Projects:** `rsi_campaign`
- **Window:** `2027-01-01T20:54:12Z` -> `2027-01-01T21:02:46Z` (24 events)
- **Gate Rounds:** 7 total | 5 approved (71.4%) | 2 rejected | 2 rollbacks | 693 net gated lines

## Convergence Trajectory

- **Baseline** (`baseline`): `2/10` (20.0%) | metrics: `mean_psnr_gain_db=0.3057, mean_ssim_gain=0.0058, max_halo_overshoot=0.0524, flat_noise_amp=1.0972, cpu_latency_ms=26.8400`
- **Best** (`r7_s1`): `10/10` (100.0%) | metrics: `mean_psnr_gain_db=3.8486, mean_ssim_gain=0.0515, max_halo_overshoot=0.0247, flat_noise_amp=0.9991, cpu_latency_ms=83.4433`
- **Latest** (`r7_s1`): `10/10` (100.0%) | metrics: `mean_psnr_gain_db=3.8486, mean_ssim_gain=0.0515, max_halo_overshoot=0.0247, flat_noise_amp=0.9991, cpu_latency_ms=83.4433`

## Event Breakdown

- `auto_edit`: 11
- `gate_round`: 7
- `hypothesis`: 5
- `baseline`: 1

## Most-Touched Files

- `fovara/engine/sharpen.py` (19)
- `fovara/server.py` (6)
- `fovara/engine/spandrel_runner.py` (3)
- `rsi_campaign/verifier/run_held_out_audit.py` (1)

## Top Root Causes

- Baseline naive RGB unsharp mask lacks CIE Lab luminance separation, optical PSF deconvolution, noise-adaptive edge masking, and local-range halo clamping (1)
- Round 1 ran RL in gamma L* space with overly aggressive residual damping (limiting defocus PSNR), lacked 3-band micro-detail/clarity decomposition, lacked automatic blind blur estimation, and server lacked Chrome PNA headers and /api/bridge/ping (1)
- LIFO middleware order let CORSMiddleware intercept OPTIONS before PNA middleware; power(2.2) RL degraded PSNR and quadrupled CPU latency; halo margin 0.024 nudged overshoot to 0.0322; auto-blur estimator overestimated sigma (1)
- Round 5 boosted SSIM (+0.0527) and PSNR (+3.48 dB) via edge-masked RL, but reusing the high edge_masking threshold masked out soft defocus portrait edges and added extra latency (1)
- Diagnostic proved oracle a*/b* only lifts defocus_portrait_recovery to +0.94 dB (<1.2), so remaining error is in L*; 11-iteration RL plateaus near +0.81 dB gated because Gaussian inverse needs frequency-domain Wiener regularization (1)

## Round Log

| Timestamp | Event | Variant | Status | Score | Lines | Summary |
| :--- | :--- | :--- | :--- | :--- | ---: | :--- |
| `2027-01-01T20:54:12Z` | `baseline` | `baseline` | `ok` | `2/10 (k=3)` | - | Baseline baseline: pass^3=2/10 (golden=2) |
| `2027-01-01T20:54:48Z` | `gate_round` | `r1_s1` | `approved` | `5/10 (k=3)` | 177 | r1_s1 approved: pass^3=5/10 (177 lines) |
| `2027-01-01T20:56:16Z` | `gate_round` | `r2_s1` | `approved` | `6/10 (k=3)` | 225 | r2_s1 approved: pass^3=6/10 (225 lines) |
| `2027-01-01T20:56:42Z` | `gate_round` | `r3_s1` | `approved` | `9/10 (k=3)` | 42 | r3_s1 approved: pass^3=9/10 (42 lines) |
| `2027-01-01T20:57:28Z` | `gate_round` | `r4_s1` | `rolled_back` | `9/10 (k=3)` | 62 | r4_s1 rolled_back: pass^3=9/10 (62 lines) \| [Gate 6: Progress] No net improvement over 'r3_s1': pass^k 9/10 -> 9/10 (pareto: mean_psnr_gain_db: 3.2257 -> 3.5487 (+improved), mean_ssim_gain: 0.0457 -> 0.0441 (=within tol), max_halo_overshoot: 0.0247 -> 0.0247 (=within tol), flat_noise_amp: 0.9991 -> 0.9991 (=within tol), cpu_latency_ms: 96.3700 -> 179.9767... |
| `2027-01-01T20:58:12Z` | `gate_round` | `r5_s1` | `rolled_back` | `9/10 (k=3)` | 65 | r5_s1 rolled_back: pass^3=9/10 (65 lines) \| [Gate 6: Progress] No net improvement over 'r3_s1': pass^k 9/10 -> 9/10 (pareto: mean_psnr_gain_db: 3.2257 -> 3.4838 (+improved), mean_ssim_gain: 0.0457 -> 0.0527 (=within tol), max_halo_overshoot: 0.0247 -> 0.0247 (=within tol), flat_noise_amp: 0.9991 -> 0.9991 (=within tol), cpu_latency_ms: 96.3700 -> 103.1367... |
| `2027-01-01T20:59:47Z` | `gate_round` | `r6_s1` | `approved` | `9/10 (k=3)` | 85 | r6_s1 approved: pass^3=9/10 (85 lines) |
| `2027-01-01T21:01:35Z` | `gate_round` | `r7_s1` | `approved` | `10/10 (k=3)` | 37 | r7_s1 approved: pass^3=10/10 (37 lines) |

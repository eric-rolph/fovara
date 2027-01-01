import type { PipelineOptions } from "../types";

export interface OpticalSharpenMeta {
  deblurApplied: "off" | "auto" | "defocus" | "motion";
  estimatedBlurRadius: number;
  noiseSigma: number;
  elapsedMs: number;
}

function clamp01(v: number): number {
  return v < 0 ? 0 : v > 1 ? 1 : v;
}

function reflectIdx(i: number, n: number): number {
  if (n <= 1) return 0;
  let k = i;
  while (k < 0 || k >= n) {
    if (k < 0) k = -k;
    if (k >= n) k = 2 * n - 2 - k;
  }
  return k;
}

function buildGaussianKernel1D(sigma: number): Float32Array {
  const s = Math.max(0.35, sigma);
  const rad = Math.max(1, Math.ceil(s * 2.8));
  const len = rad * 2 + 1;
  const k = new Float32Array(len);
  let sum = 0;
  const inv2s2 = 1 / (2 * s * s);
  for (let i = -rad; i <= rad; i++) {
    const v = Math.exp(-(i * i) * inv2s2);
    k[i + rad] = v;
    sum += v;
  }
  for (let i = 0; i < len; i++) k[i] /= sum;
  return k;
}

function gaussianBlurSeparable(
  src: Float32Array,
  w: number,
  h: number,
  sigma: number,
  tmp?: Float32Array,
  out?: Float32Array
): Float32Array {
  const k = buildGaussianKernel1D(sigma);
  const rad = (k.length - 1) >> 1;
  const t = tmp ?? new Float32Array(w * h);
  const dst = out ?? new Float32Array(w * h);

  // Horizontal pass
  for (let y = 0; y < h; y++) {
    const row = y * w;
    for (let x = 0; x < w; x++) {
      let acc = 0;
      for (let i = -rad; i <= rad; i++) {
        const xx = x + i;
        const rx = xx >= 0 && xx < w ? xx : reflectIdx(xx, w);
        acc += src[row + rx] * k[i + rad];
      }
      t[row + x] = acc;
    }
  }

  // Vertical pass
  for (let y = 0; y < h; y++) {
    const row = y * w;
    for (let x = 0; x < w; x++) {
      let acc = 0;
      for (let i = -rad; i <= rad; i++) {
        const yy = y + i;
        const ry = yy >= 0 && yy < h ? yy : reflectIdx(yy, h);
        acc += t[ry * w + x] * k[i + rad];
      }
      dst[row + x] = acc;
    }
  }
  return dst;
}

function buildMotionPsf(length: number, angleDeg: number): { k: number; data: Float32Array } {
  const k = Math.max(3, Math.round(length) | 1);
  const data = new Float32Array(k * k);
  const c = (k - 1) / 2;
  const rad = (angleDeg * Math.PI) / 180;
  const half = (k - 1) * 0.45;
  const steps = Math.max(16, k * 6);
  let sum = 0;
  for (let s = 0; s <= steps; s++) {
    const u = (s / steps) * 2 - 1;
    const fx = c + Math.cos(rad) * half * u;
    const fy = c + Math.sin(rad) * half * u;
    const x0 = Math.floor(fx);
    const y0 = Math.floor(fy);
    const dx = fx - x0;
    const dy = fy - y0;
    const pts: [number, number, number][] = [
      [x0, y0, (1 - dx) * (1 - dy)],
      [x0 + 1, y0, dx * (1 - dy)],
      [x0, y0 + 1, (1 - dx) * dy],
      [x0 + 1, y0 + 1, dx * dy],
    ];
    for (const [px, py, wt] of pts) {
      if (px >= 0 && px < k && py >= 0 && py < k && wt > 0) {
        data[py * k + px] += wt;
        sum += wt;
      }
    }
  }
  if (sum < 1e-6) {
    const ci = k >> 1;
    data[ci * k + ci] = 1;
  } else {
    for (let i = 0; i < data.length; i++) data[i] /= sum;
  }
  return { k, data };
}

function convolve2DReflect(
  src: Float32Array,
  w: number,
  h: number,
  psf: Float32Array,
  kSize: number,
  out: Float32Array
): void {
  const rad = kSize >> 1;
  for (let y = 0; y < h; y++) {
    const row = y * w;
    for (let x = 0; x < w; x++) {
      let acc = 0;
      for (let ky = -rad; ky <= rad; ky++) {
        const yy = y + ky;
        const ry = (yy >= 0 && yy < h ? yy : reflectIdx(yy, h)) * w;
        const kRow = (ky + rad) * kSize + rad;
        for (let kx = -rad; kx <= rad; kx++) {
          const kv = psf[kRow + kx];
          if (kv === 0) continue;
          const xx = x + kx;
          const rx = xx >= 0 && xx < w ? xx : reflectIdx(xx, w);
          acc += src[ry + rx] * kv;
        }
      }
      out[row + x] = acc;
    }
  }
}

function estimateNoiseSigma(luma: Float32Array, w: number, h: number): number {
  if (w < 16 || h < 16) return 0;
  const step = Math.max(1, Math.floor(Math.sqrt((w * h) / 16000)));
  const vals: number[] = [];
  for (let y = 1; y < h - 1; y += step) {
    const r = y * w;
    for (let x = 1; x < w - 1; x += step) {
      const i = r + x;
      const v =
        luma[i - w - 1] - 2 * luma[i - w] + luma[i - w + 1] -
        2 * luma[i - 1] + 4 * luma[i] - 2 * luma[i + 1] +
        luma[i + w - 1] - 2 * luma[i + w] + luma[i + w + 1];
      vals.push(Math.abs(v));
    }
  }
  if (!vals.length) return 0;
  vals.sort((a, b) => a - b);
  return (vals[vals.length >> 1] * 1.4826) / 6.0;
}

function computeGradMag(luma: Float32Array, w: number, h: number): Float32Array {
  const grad = new Float32Array(w * h);
  for (let y = 0; y < h; y++) {
    const y0 = y > 0 ? y - 1 : 0;
    const y2 = y < h - 1 ? y + 1 : h - 1;
    const r0 = y0 * w;
    const r1 = y * w;
    const r2 = y2 * w;
    for (let x = 0; x < w; x++) {
      const x0 = x > 0 ? x - 1 : 0;
      const x2 = x < w - 1 ? x + 1 : w - 1;
      const tl = luma[r0 + x0], tc = luma[r0 + x], tr = luma[r0 + x2];
      const ml = luma[r1 + x0], mr = luma[r1 + x2];
      const bl = luma[r2 + x0], bc = luma[r2 + x], br = luma[r2 + x2];
      const gx = -tl + tr - 2 * ml + 2 * mr - bl + br;
      const gy = -tl - 2 * tc - tr + bl + 2 * bc + br;
      grad[r1 + x] = Math.hypot(gx, gy);
    }
  }
  return grad;
}

function edgeMaskFromGrad(
  grad: Float32Array,
  w: number,
  h: number,
  threshold: number,
  span: number
): Float32Array {
  const invSpan = 1 / Math.max(1e-4, span);
  const raw = new Float32Array(w * h);
  for (let i = 0; i < raw.length; i++) {
    raw[i] = clamp01((grad[i] - threshold) * invSpan);
  }
  return gaussianBlurSeparable(raw, w, h, 0.75);
}

function estimateOpticalBlur(
  luma: Float32Array,
  w: number,
  h: number,
  noiseSigma: number
): { radius: number; iters: number } {
  // Fast proxy subsample <= 512px max side
  const sc = Math.max(w, h) > 512 ? 512 / Math.max(w, h) : 1;
  const pw = Math.max(16, Math.round(w * sc));
  const ph = Math.max(16, Math.round(h * sc));
  let proxy: Float32Array;
  if (sc < 1) {
    proxy = new Float32Array(pw * ph);
    for (let y = 0; y < ph; y++) {
      const sy = Math.min(h - 1, Math.floor((y / ph) * h));
      for (let x = 0; x < pw; x++) {
        const sx = Math.min(w - 1, Math.floor((x / pw) * w));
        proxy[y * pw + x] = luma[sy * w + sx];
      }
    }
  } else {
    proxy = luma;
  }

  const grad = computeGradMag(proxy, pw, ph);
  let gradSum = 0;
  let lapSum = 0;
  for (let y = 1; y < ph - 1; y++) {
    const r = y * pw;
    for (let x = 1; x < pw - 1; x++) {
      const i = r + x;
      lapSum += Math.abs(proxy[i - pw] + proxy[i + pw] + proxy[i - 1] + proxy[i + 1] - 4 * proxy[i]);
      gradSum += grad[i];
    }
  }
  const n = Math.max(1, (pw - 2) * (ph - 2));
  const lapMean = lapSum / n;
  const gradMean = gradSum / n + 1e-5;
  const blurS = gaussianBlurSeparable(proxy, pw, ph, 1.4);
  let diffSum = 0;
  for (let i = 0; i < proxy.length; i++) diffSum += Math.abs(proxy[i] - blurS[i]);
  const blurDiffMean = diffSum / proxy.length + 1e-5;

  const ratio = lapMean / gradMean;
  const detailRatio = blurDiffMean / gradMean;
  const cleanRatio = Math.max(0, ratio - noiseSigma * 14.0);
  let estSigma = Math.max(0.55, Math.min(1.65, 1.75 - cleanRatio * 2.0 - detailRatio * 0.45));
  let iters = estSigma >= 1.15 ? 7 : 5;
  if (noiseSigma > 0.025) {
    iters = 3;
    estSigma = Math.min(estSigma, 1.0);
  } else if (noiseSigma > 0.012) {
    iters = 5;
  }
  return { radius: Math.round(estSigma * 100) / 100, iters };
}

function richardsonLucyFast(
  luma: Float32Array,
  w: number,
  h: number,
  opts: { gaussianSigma?: number; psf?: { k: number; data: Float32Array }; iterations: number; noiseSigma: number }
): Float32Array {
  const n = w * h;
  const obs = new Float32Array(n);
  const est = new Float32Array(n);
  const prevEst = new Float32Array(n);
  const pred = new Float32Array(n);
  const conv = new Float32Array(n);
  const rel = new Float32Array(n);
  const update = new Float32Array(n);
  const tmp = new Float32Array(n);

  for (let i = 0; i < n; i++) {
    const v = luma[i] < 1e-4 ? 1e-4 : luma[i] > 1 ? 1 : luma[i];
    obs[i] = v;
    est[i] = v;
    prevEst[i] = v;
  }

  let psfFlip: Float32Array | null = null;
  if (opts.psf) {
    const len = opts.psf.data.length;
    psfFlip = new Float32Array(len);
    for (let i = 0; i < len; i++) psfFlip[i] = opts.psf.data[len - 1 - i];
  }

  const dampK = Math.max(0, Math.min(0.03, opts.noiseSigma * 1.4));
  const nIter = Math.max(1, Math.min(16, Math.round(opts.iterations)));

  for (let it = 0; it < nIter; it++) {
    if (it > 0) {
      const beta = Math.min(0.72, it / (it + 1.8));
      for (let i = 0; i < n; i++) {
        const p = est[i] + beta * (est[i] - prevEst[i]);
        pred[i] = p < 1e-4 ? 1e-4 : p > 1 ? 1 : p;
      }
    } else {
      pred.set(est);
    }

    if (opts.gaussianSigma !== undefined) {
      gaussianBlurSeparable(pred, w, h, opts.gaussianSigma, tmp, conv);
    } else if (opts.psf) {
      convolve2DReflect(pred, w, h, opts.psf.data, opts.psf.k, conv);
    }

    for (let i = 0; i < n; i++) {
      let r = obs[i] / (conv[i] + 1e-5);
      if (dampK > 0) {
        const diff = r - 1;
        const ad = Math.abs(diff);
        r = 1 + diff * (ad / (ad + dampK));
      }
      rel[i] = r;
    }

    if (opts.gaussianSigma !== undefined) {
      gaussianBlurSeparable(rel, w, h, opts.gaussianSigma, tmp, update);
    } else if (opts.psf && psfFlip) {
      convolve2DReflect(rel, w, h, psfFlip, opts.psf.k, update);
    }

    prevEst.set(est);
    for (let i = 0; i < n; i++) {
      est[i] = clamp01(pred[i] * update[i]);
    }
  }
  return est;
}

function applyHaloGuard(
  sharpened: Float32Array,
  reference: Float32Array,
  w: number,
  h: number,
  strength: number
): Float32Array {
  const s = clamp01(strength);
  if (s <= 0.01) return sharpened;
  const margin = (1 - s) * 0.14 + 0.017;
  const out = new Float32Array(w * h);
  for (let y = 0; y < h; y++) {
    const y0 = y > 0 ? y - 1 : 0;
    const y2 = y < h - 1 ? y + 1 : h - 1;
    const row = y * w;
    for (let x = 0; x < w; x++) {
      const x0 = x > 0 ? x - 1 : 0;
      const x2 = x < w - 1 ? x + 1 : w - 1;
      let mn = 1;
      let mx = 0;
      for (let yy = y0; yy <= y2; yy++) {
        const rr = yy * w;
        for (let xx = x0; xx <= x2; xx++) {
          const v = reference[rr + xx];
          if (v < mn) mn = v;
          if (v > mx) mx = v;
        }
      }
      const idx = row + x;
      const sv = sharpened[idx];
      const lo = mn - margin;
      const hi = mx + margin;
      const clamped = sv < lo ? lo : sv > hi ? hi : sv;
      out[idx] = clamp01(sv * (1 - s) + clamped * s);
    }
  }
  return out;
}

/**
 * Pure TypeScript Float32Array port of Fovara's RSI-verified optical sharpening engine.
 * Operates on perceptual luminance (Rec.709 Y) with ratio-preserving chroma lock,
 * Immerkaer noise estimation, accelerated damped RL deconvolution (auto/defocus/motion),
 * 3-band multi-scale crispness, noise-adaptive Sobel edge masking, and 3x3 halo clamping.
 */
export function applyOpticalSharpenImageData(
  data: Uint8ClampedArray,
  w: number,
  h: number,
  opts: PipelineOptions
): OpticalSharpenMeta {
  const t0 = performance.now();
  const deblurMode = opts.deblur_mode ?? "off";
  const sharpAmt = opts.sharpen_amount ?? 0;
  const microAmt = opts.micro_detail ?? 0;
  const clarityAmt = opts.clarity ?? 0;
  const edgeMask = opts.edge_masking ?? 0.015;
  const haloGuard = opts.halo_guard ?? 0.9;
  const lumaOnly = opts.luminance_only ?? true;

  const active =
    deblurMode !== "off" || sharpAmt > 0.005 || microAmt > 0.005 || clarityAmt > 0.005;
  if (!active) {
    return { deblurApplied: "off", estimatedBlurRadius: 0, noiseSigma: 0, elapsedMs: 0 };
  }

  const n = w * h;
  const lRef = new Float32Array(n);
  for (let i = 0, p = 0; i < data.length; i += 4, p++) {
    lRef[p] = (0.2126 * data[i] + 0.7152 * data[i + 1] + 0.0722 * data[i + 2]) / 255;
  }

  const noiseSigma = estimateNoiseSigma(lRef, w, h);
  const grad = computeGradMag(lRef, w, h);
  let lWork: Float32Array = new Float32Array(lRef);
  let deblurApplied: "off" | "auto" | "defocus" | "motion" = "off";
  let estBlurRadius = 0;

  // Cap RL iterations slightly on very large images in JS for snappy interactive speed
  const isLarge = n > 1_200_000;

  if (deblurMode === "auto") {
    const est = estimateOpticalBlur(lRef, w, h, noiseSigma);
    estBlurRadius = est.radius;
    const iters = isLarge ? Math.min(4, est.iters) : est.iters;
    const lRl = richardsonLucyFast(lWork, w, h, {
      gaussianSigma: est.radius,
      iterations: iters,
      noiseSigma,
    });
    const dThresh = Math.max(0.012, noiseSigma * 5.2);
    const dMask = edgeMaskFromGrad(grad, w, h, dThresh, Math.max(0.03, dThresh * 1.2));
    for (let i = 0; i < n; i++) lWork[i] = clamp01(lRef[i] + (lRl[i] - lRef[i]) * dMask[i]);
    deblurApplied = "auto";
  } else if (deblurMode === "defocus") {
    estBlurRadius = Math.max(0.4, Math.min(4.0, opts.deblur_radius ?? 1.4));
    const baseIters = Math.max(3, Math.min(12, opts.deblur_iterations ?? 7));
    const iters = isLarge ? Math.min(5, baseIters) : baseIters;
    const lRl = richardsonLucyFast(lWork, w, h, {
      gaussianSigma: estBlurRadius,
      iterations: iters,
      noiseSigma,
    });
    const dThresh = Math.max(0.012, noiseSigma * 5.0);
    const dMask = edgeMaskFromGrad(grad, w, h, dThresh, Math.max(0.025, dThresh * 1.1));
    for (let i = 0; i < n; i++) lWork[i] = clamp01(lRef[i] + (lRl[i] - lRef[i]) * dMask[i]);
    deblurApplied = "defocus";
  } else if (deblurMode === "motion") {
    const psf = buildMotionPsf(Math.max(3, opts.deblur_radius ?? 7), opts.deblur_angle ?? 0);
    const baseIters = Math.max(3, Math.min(10, opts.deblur_iterations ?? 7));
    const iters = isLarge ? Math.min(4, baseIters) : baseIters;
    lWork = richardsonLucyFast(lWork, w, h, { psf, iterations: iters, noiseSigma });
    deblurApplied = "motion";
  }

  // 3-band multi-scale luminance sharpening
  const doSharp = sharpAmt > 0.005;
  const doMicro = microAmt > 0.005;
  const doClarity = clarityAmt > 0.005;
  if (doSharp || doMicro || doClarity) {
    const thresh = Math.max(edgeMask * 2.2, noiseSigma * 8.5);
    const mask = edgeMaskFromGrad(grad, w, h, thresh, Math.max(0.045, thresh * 1.1));
    const delta = new Float32Array(n);
    const tmp = new Float32Array(n);
    const blur = new Float32Array(n);

    if (doMicro) {
      gaussianBlurSeparable(lWork, w, h, 0.72, tmp, blur);
      const gain = Math.max(0, Math.min(2, microAmt)) * 1.15;
      for (let i = 0; i < n; i++) delta[i] += (lWork[i] - blur[i]) * gain;
    }
    if (doSharp) {
      const sig = Math.max(0.4, Math.min(3.0, opts.sharpen_radius ?? 1.1));
      gaussianBlurSeparable(lWork, w, h, sig, tmp, blur);
      const gain = Math.max(0, Math.min(2, sharpAmt));
      for (let i = 0; i < n; i++) delta[i] += (lWork[i] - blur[i]) * gain;
    }
    if (doClarity) {
      gaussianBlurSeparable(lWork, w, h, 5.2, tmp, blur);
      const gain = Math.max(0, Math.min(1.5, clarityAmt)) * 0.42;
      for (let i = 0; i < n; i++) {
        const midW = Math.max(0.15, Math.min(1.0, 1 - Math.abs(lWork[i] - 0.5) * 1.65));
        delta[i] += (lWork[i] - blur[i]) * gain * midW;
      }
    }
    for (let i = 0; i < n; i++) lWork[i] = clamp01(lWork[i] + delta[i] * mask[i]);
  }

  // 3x3 local-range halo guard
  if (haloGuard > 0.01) {
    const guardRef = deblurApplied === "off" ? lRef : lWork;
    const guardStr = deblurApplied === "off" ? haloGuard : haloGuard * 0.35;
    lWork = applyHaloGuard(lWork, guardRef, w, h, guardStr);
  }

  // Reconstruct RGB cleanly
  for (let i = 0, p = 0; i < data.length; i += 4, p++) {
    const lr = lRef[p];
    const lw = lWork[p];
    if (lumaOnly) {
      // Additive luminance delta preserves exact chroma balance without saturation drift
      const dl = (lw - lr) * 255;
      data[i] = Math.round(Math.max(0, Math.min(255, data[i] + dl)));
      data[i + 1] = Math.round(Math.max(0, Math.min(255, data[i + 1] + dl)));
      data[i + 2] = Math.round(Math.max(0, Math.min(255, data[i + 2] + dl)));
    } else {
      const ratio = lw / Math.max(lr, 1e-4);
      data[i] = Math.round(Math.max(0, Math.min(255, data[i] * ratio)));
      data[i + 1] = Math.round(Math.max(0, Math.min(255, data[i + 1] * ratio)));
      data[i + 2] = Math.round(Math.max(0, Math.min(255, data[i + 2] * ratio)));
    }
  }

  return {
    deblurApplied,
    estimatedBlurRadius: estBlurRadius,
    noiseSigma: Math.round(noiseSigma * 100000) / 100000,
    elapsedMs: Math.round((performance.now() - t0) * 10) / 10,
  };
}

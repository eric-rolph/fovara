import type { ColorMatchProfile, PipelineOptions } from "../types";
import { wheelToRgbDelta } from "./lut3d";
import type { OpticalSharpenMeta } from "./opticalSharpen";

/**
 * Zero-dependency WebGPU WGSL Compute Shader Engine for real-time optical sharpening
 * and GPU-resident Richardson-Lucy deconvolution. Preserves alpha channel intact,
 * operates on exact CIE L* perceptual luminance, and applies optional subject masking.
 */

interface GpuLike {
  requestAdapter(): Promise<GpuAdapterLike | null>;
}
interface GpuAdapterLike {
  requestDevice(desc?: { requiredLimits?: Record<string, number> }): Promise<GpuDeviceLike>;
  limits: { maxStorageBufferBindingSize: number; maxBufferSize: number };
}
interface GpuDeviceLike {
  createShaderModule(desc: { code: string }): unknown;
  createComputePipeline(desc: unknown): GpuPipelineLike;
  createBuffer(desc: { size: number; usage: number; mappedAtCreation?: boolean }): GpuBufferLike;
  createBindGroup(desc: unknown): unknown;
  createCommandEncoder(): GpuEncoderLike;
  pushErrorScope(filter: "validation" | "out-of-memory" | "internal"): void;
  popErrorScope(): Promise<{ message: string } | null>;
  queue: {
    writeBuffer(buf: GpuBufferLike, offset: number, data: ArrayBufferView): void;
    submit(cmds: unknown[]): void;
  };
}
interface GpuPipelineLike {
  getBindGroupLayout(idx: number): unknown;
}
interface GpuBufferLike {
  getMappedRange(): ArrayBuffer;
  unmap(): void;
  mapAsync(mode: number): Promise<void>;
  destroy(): void;
}
interface GpuEncoderLike {
  beginComputePass(): {
    setPipeline(p: unknown): void;
    setBindGroup(idx: number, bg: unknown): void;
    dispatchWorkgroups(x: number, y: number): void;
    end(): void;
  };
  copyBufferToBuffer(src: GpuBufferLike, so: number, dst: GpuBufferLike, dOff: number, size: number): void;
  finish(): unknown;
}

const USAGE_STORAGE = 0x80;
const USAGE_COPY_SRC = 0x04;
const USAGE_COPY_DST = 0x08;
const USAGE_MAP_READ = 0x01;
const USAGE_UNIFORM = 0x40;
const MAP_MODE_READ = 0x01;

const WGSL_SRC = /* wgsl */ `
struct Params {
  w: u32,
  h: u32,
  rad: i32,
  pad0: u32,
  p0: f32,
  p1: f32,
  p2: f32,
  p3: f32,
}

fn reflectIdx(i: i32, n: i32) -> i32 {
  if (n <= 1) { return 0; }
  var k = i;
  if (k < 0) { k = -k; }
  if (k >= n) { k = 2 * n - 2 - k; }
  return clamp(k, 0, n - 1);
}

fn srgbToLin(c: f32) -> f32 {
  if (c <= 0.04045) { return c / 12.92; }
  return pow((c + 0.055) / 1.055, 2.4);
}

fn linYToLstar(y: f32) -> f32 {
  if (y > 0.008856) {
    return clamp((116.0 * pow(y, 1.0 / 3.0) - 16.0) / 100.0, 0.0, 1.0);
  }
  return clamp((903.3 * y) / 100.0, 0.0, 1.0);
}

fn lstarToLinY(l01: f32) -> f32 {
  let L = clamp(l01 * 100.0, 0.0, 100.0);
  if (L > 8.0) {
    let f = (L + 16.0) / 116.0;
    return f * f * f;
  }
  return L / 903.3;
}

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> rgbaIn: array<u32>;
@group(0) @binding(2) var<storage, read_write> lOut: array<f32>;

@compute @workgroup_size(16, 16)
fn rgbaToLstar(@builtin(global_invocation_id) gid: vec3<u32>) {
  if (gid.x >= params.w || gid.y >= params.h) { return; }
  let idx = gid.y * params.w + gid.x;
  let px = rgbaIn[idx];
  let r = f32(px & 0xffu) / 255.0;
  let g = f32((px >> 8u) & 0xffu) / 255.0;
  let b = f32((px >> 16u) & 0xffu) / 255.0;
  let y = 0.2126 * srgbToLin(r) + 0.7152 * srgbToLin(g) + 0.0722 * srgbToLin(b);
  lOut[idx] = linYToLstar(y);
}

@group(0) @binding(0) var<uniform> gParams: Params;
@group(0) @binding(1) var<storage, read> gIn: array<f32>;
@group(0) @binding(2) var<storage, read> kernel: array<f32>;
@group(0) @binding(3) var<storage, read_write> gOut: array<f32>;

@compute @workgroup_size(16, 16)
fn gaussH(@builtin(global_invocation_id) gid: vec3<u32>) {
  let w = i32(gParams.w);
  let h = i32(gParams.h);
  let x = i32(gid.x);
  let y = i32(gid.y);
  if (x >= w || y >= h) { return; }
  let row = y * w;
  let rad = gParams.rad;
  var acc = 0.0;
  for (var i = -rad; i <= rad; i++) {
    acc += gIn[row + reflectIdx(x + i, w)] * kernel[i + rad];
  }
  gOut[row + x] = acc;
}

@compute @workgroup_size(16, 16)
fn gaussV(@builtin(global_invocation_id) gid: vec3<u32>) {
  let w = i32(gParams.w);
  let h = i32(gParams.h);
  let x = i32(gid.x);
  let y = i32(gid.y);
  if (x >= w || y >= h) { return; }
  let rad = gParams.rad;
  var acc = 0.0;
  for (var i = -rad; i <= rad; i++) {
    acc += gIn[reflectIdx(y + i, h) * w + x] * kernel[i + rad];
  }
  gOut[y * w + x] = acc;
}

@group(0) @binding(0) var<uniform> sParams: Params;
@group(0) @binding(1) var<storage, read> sIn: array<f32>;
@group(0) @binding(2) var<storage, read_write> sOut: array<f32>;

@compute @workgroup_size(16, 16)
fn sobelMag(@builtin(global_invocation_id) gid: vec3<u32>) {
  let w = i32(sParams.w);
  let h = i32(sParams.h);
  let x = i32(gid.x);
  let y = i32(gid.y);
  if (x >= w || y >= h) { return; }
  let x0 = max(0, x - 1); let x2 = min(w - 1, x + 1);
  let y0 = max(0, y - 1); let y2 = min(h - 1, y + 1);
  let tl = sIn[y0 * w + x0]; let tc = sIn[y0 * w + x]; let tr = sIn[y0 * w + x2];
  let ml = sIn[y * w + x0];                           let mr = sIn[y * w + x2];
  let bl = sIn[y2 * w + x0]; let bc = sIn[y2 * w + x]; let br = sIn[y2 * w + x2];
  let gx = -tl + tr - 2.0 * ml + 2.0 * mr - bl + br;
  let gy = -tl - 2.0 * tc - tr + bl + 2.0 * bc + br;
  sOut[y * w + x] = length(vec2<f32>(gx, gy));
}

@group(0) @binding(0) var<uniform> rParams: Params;
@group(0) @binding(1) var<storage, read> rObs: array<f32>;
@group(0) @binding(2) var<storage, read> rConv: array<f32>;
@group(0) @binding(3) var<storage, read_write> rRel: array<f32>;

@compute @workgroup_size(16, 16)
fn rlRatio(@builtin(global_invocation_id) gid: vec3<u32>) {
  if (gid.x >= rParams.w || gid.y >= rParams.h) { return; }
  let i = gid.y * rParams.w + gid.x;
  var r = max(rObs[i], 1e-4) / (rConv[i] + 1e-5);
  let damp = rParams.p0;
  if (damp > 0.0) {
    let diff = r - 1.0;
    let ad = abs(diff);
    r = 1.0 + diff * (ad / (ad + damp));
  }
  rRel[i] = r;
}

@group(0) @binding(0) var<uniform> uParams: Params;
@group(0) @binding(1) var<storage, read> uPred: array<f32>;
@group(0) @binding(2) var<storage, read> uUpd: array<f32>;
@group(0) @binding(3) var<storage, read_write> uEst: array<f32>;

@compute @workgroup_size(16, 16)
fn rlUpdate(@builtin(global_invocation_id) gid: vec3<u32>) {
  if (gid.x >= uParams.w || gid.y >= uParams.h) { return; }
  let i = gid.y * uParams.w + gid.x;
  uEst[i] = clamp(uPred[i] * uUpd[i], 0.0, 1.0);
}

@group(0) @binding(0) var<uniform> pParams: Params;
@group(0) @binding(1) var<storage, read> pEst: array<f32>;
@group(0) @binding(2) var<storage, read> pPrev: array<f32>;
@group(0) @binding(3) var<storage, read_write> pPred: array<f32>;

@compute @workgroup_size(16, 16)
fn rlPredict(@builtin(global_invocation_id) gid: vec3<u32>) {
  if (gid.x >= pParams.w || gid.y >= pParams.h) { return; }
  let i = gid.y * pParams.w + gid.x;
  let beta = pParams.p0;
  pPred[i] = clamp(pEst[i] + beta * (pEst[i] - pPrev[i]), 1e-4, 1.0);
}

@group(0) @binding(0) var<uniform> dParams: Params;
@group(0) @binding(1) var<storage, read> dLWork: array<f32>;
@group(0) @binding(2) var<storage, read> dGFine: array<f32>;
@group(0) @binding(3) var<storage, read> dGMed: array<f32>;
@group(0) @binding(4) var<storage, read> dGBroad: array<f32>;
@group(0) @binding(5) var<storage, read> dGrad: array<f32>;
@group(0) @binding(6) var<storage, read_write> dDeltaOut: array<f32>;
@group(0) @binding(7) var<uniform> dExtra: vec4<f32>; // x=edgeThresh, y=edgeSpan, z=useSubj, w=deblurBlendStr

// Pass A: computes noise-adaptive Sobel-masked 3-band detail delta (6 storage buffers <= 8 limit)
@compute @workgroup_size(16, 16)
fn computeDetailDelta(@builtin(global_invocation_id) gid: vec3<u32>) {
  let w = i32(dParams.w);
  let h = i32(dParams.h);
  let x = i32(gid.x);
  let y = i32(gid.y);
  if (x >= w || y >= h) { return; }
  let i = y * w + x;

  let lRl = dLWork[i];
  let grad = dGrad[i];
  let mask = clamp((grad - dExtra.x) / max(1e-4, dExtra.y), 0.0, 1.0);
  let midW = clamp(1.0 - abs(lRl - 0.5) * 1.65, 0.15, 1.0);
  let rawDelta = (lRl - dGFine[i]) * dParams.p0 + (lRl - dGMed[i]) * dParams.p1 + (lRl - dGBroad[i]) * dParams.p2 * midW;
  dDeltaOut[i] = rawDelta * mask;
}

@group(0) @binding(0) var<uniform> cParams: Params;
@group(0) @binding(1) var<storage, read> cRgbaIn: array<u32>;
@group(0) @binding(2) var<storage, read> cLRef: array<f32>;
@group(0) @binding(3) var<storage, read> cLWork: array<f32>;
@group(0) @binding(4) var<storage, read> cGrad: array<f32>;
@group(0) @binding(5) var<storage, read> cDelta: array<f32>;
@group(0) @binding(6) var<storage, read> cSubj: array<f32>;
@group(0) @binding(7) var<storage, read_write> cRgbaOut: array<u32>;
// cParams: p0=micro*1.15, p1=sharp, p2=clarity*0.42, p3=haloStrength
@group(0) @binding(8) var<uniform> cExtra: vec4<f32>; // x=edgeThresh, y=edgeSpan, z=useSubj, w=deblurBlendStr

// Pass B: combines RL residual, detail delta, 3x3 halo guard, subject mask & CIE L* RGB (7 storage buffers <= 8 limit)
@compute @workgroup_size(16, 16)
fn combineAndReconstruct(@builtin(global_invocation_id) gid: vec3<u32>) {
  let w = i32(cParams.w);
  let h = i32(cParams.h);
  let x = i32(gid.x);
  let y = i32(gid.y);
  if (x >= w || y >= h) { return; }
  let i = y * w + x;

  // Skip alpha-transparent border pixels and their immediate 1px boundary so cutouts never get black fringing
  let px = cRgbaIn[i];
  let aByte = px & 0xff000000u;
  if (aByte == 0u) {
    cRgbaOut[i] = px;
    return;
  }
  let xL = max(0, x - 1); let xR = min(w - 1, x + 1);
  let yU = max(0, y - 1); let yD = min(h - 1, y + 1);
  if ((cRgbaIn[y * w + xL] & 0xff000000u) == 0u ||
      (cRgbaIn[y * w + xR] & 0xff000000u) == 0u ||
      (cRgbaIn[yU * w + x] & 0xff000000u) == 0u ||
      (cRgbaIn[yD * w + x] & 0xff000000u) == 0u) {
    cRgbaOut[i] = px;
    return;
  }

  let lRef = cLRef[i];
  let lRl = cLWork[i];
  let grad = cGrad[i];

  let dThresh = max(0.012, cExtra.x * 0.65);
  let dMask = clamp((grad - dThresh) / max(0.025, dThresh * 1.1), 0.0, 1.0);
  let lBase = clamp(lRef + (lRl - lRef) * dMask * cExtra.w, 0.0, 1.0);
  var lNew = clamp(lBase + cDelta[i], 0.0, 1.0);

  // 3x3 local-range halo guard
  let s = clamp(cParams.p3, 0.0, 1.0);
  if (s > 0.01) {
    let x0 = max(0, x - 1); let x2 = min(w - 1, x + 1);
    let y0 = max(0, y - 1); let y2 = min(h - 1, y + 1);
    var mn = 1.0;
    var mx = 0.0;
    for (var yy = y0; yy <= y2; yy++) {
      let rr = yy * w;
      for (var xx = x0; xx <= x2; xx++) {
        let v = cLWork[rr + xx];
        mn = min(mn, v);
        mx = max(mx, v);
      }
    }
    let margin = (1.0 - s) * 0.14 + 0.017;
    let clamped = clamp(lNew, mn - margin, mx + margin);
    lNew = clamp(lNew * (1.0 - s) + clamped * s, 0.0, 1.0);
  }

  if (cExtra.z > 0.5) {
    let sm = clamp(cSubj[i], 0.0, 1.0);
    lNew = lRef + (lNew - lRef) * sm;
  }

  // Reconstruct RGBA via perceptual L* delta while preserving alpha byte identically
  let r0 = f32(px & 0xffu) / 255.0;
  let g0 = f32((px >> 8u) & 0xffu) / 255.0;
  let b0 = f32((px >> 16u) & 0xffu) / 255.0;

  let yOld = max(lstarToLinY(lRef), 1e-4);
  let yNew = lstarToLinY(lNew);
  let ratio = clamp(yNew / yOld, 0.25, 4.0);
  let dl = (lNew - lRef);
  let r1 = clamp(mix(r0 + dl, r0 * pow(ratio, 0.45), 0.35), 0.0, 1.0);
  let g1 = clamp(mix(g0 + dl, g0 * pow(ratio, 0.45), 0.35), 0.0, 1.0);
  let b1 = clamp(mix(b0 + dl, b0 * pow(ratio, 0.45), 0.35), 0.0, 1.0);

  let rb = u32(round(r1 * 255.0));
  let gb = u32(round(g1 * 255.0));
  let bb = u32(round(b1 * 255.0));
  cRgbaOut[i] = aByte | (bb << 16u) | (gb << 8u) | rb;
}

// Fused GPU tonal pre-grade: Defringe + White Balance (Temp/Tint) + Exposure + Shadows/Highlights + Contrast
struct GradeUniform {
  w: u32,
  h: u32,
  flags: u32,
  seed: u32,
  wbR: f32,
  wbG: f32,
  wbB: f32,
  defringe: f32,
  exposureGain: f32,
  shadows: f32,
  highlights: f32,
  contrast: f32,
  dehaze: f32,
  atmR: f32,
  atmG: f32,
  atmB: f32,
  vibrance: f32,
  grainAmp: f32,
  vignette: f32,
  useCurve: f32,
  splitShHue: f32,
  splitShSat: f32,
  splitHiHue: f32,
  splitHiSat: f32,
}

fn hueToRgb(hDeg: f32) -> vec3<f32> {
  var h = hDeg % 360.0;
  if (h < 0.0) { h += 360.0; }
  let hp = h / 60.0;
  let x = 1.0 - abs((hp % 2.0) - 1.0);
  if (hp < 1.0) { return vec3<f32>(1.0, x, 0.0); }
  if (hp < 2.0) { return vec3<f32>(x, 1.0, 0.0); }
  if (hp < 3.0) { return vec3<f32>(0.0, 1.0, x); }
  if (hp < 4.0) { return vec3<f32>(0.0, x, 1.0); }
  if (hp < 5.0) { return vec3<f32>(x, 0.0, 1.0); }
  return vec3<f32>(1.0, 0.0, x);
}

// 5x5 Edge-preserving YCbCr joint-bilateral optical denoise
@group(0) @binding(0) var<uniform> bdP: Params;
@group(0) @binding(1) var<storage, read> bdIn: array<u32>;
@group(0) @binding(2) var<storage, read_write> bdOut: array<u32>;

fn rgbToYCbCr(c: vec3<f32>) -> vec3<f32> {
  let y = 0.2126 * c.x + 0.7152 * c.y + 0.0722 * c.z;
  return vec3<f32>(y, c.z - y, c.x - y);
}

fn yCbCrToRgb(ycc: vec3<f32>) -> vec3<f32> {
  let r = ycc.x + ycc.z;
  let b = ycc.x + ycc.y;
  let g = ycc.x - (0.2126 / 0.7152) * ycc.z - (0.0722 / 0.7152) * ycc.y;
  return clamp(vec3<f32>(r, g, b), vec3<f32>(0.0), vec3<f32>(1.0));
}

fn unpackRgb(px: u32) -> vec3<f32> {
  return vec3<f32>(f32(px & 0xffu), f32((px >> 8u) & 0xffu), f32((px >> 16u) & 0xffu)) / 255.0;
}

@compute @workgroup_size(16, 16)
fn bilateralDenoise(@builtin(global_invocation_id) gid: vec3<u32>) {
  let w = i32(bdP.w);
  let h = i32(bdP.h);
  let x = i32(gid.x);
  let y = i32(gid.y);
  if (x >= w || y >= h) { return; }
  let i = y * w + x;
  let px0 = bdIn[i];
  let aByte = px0 & 0xff000000u;
  if (aByte == 0u) {
    bdOut[i] = px0;
    return;
  }
  let sl = clamp(bdP.p0, 0.0, 1.0);
  let sc = clamp(bdP.p1, 0.0, 1.0);
  let c0 = rgbToYCbCr(unpackRgb(px0));
  let sigY = 0.02 + 0.10 * sl;
  let sigC = 0.04 + 0.22 * sc;
  let invY = 1.0 / (2.0 * sigY * sigY);
  let invC = 1.0 / (2.0 * sigC * sigC);
  let invS = 1.0 / (2.0 * 2.0 * 2.0);
  var sumY = 0.0; var wY = 0.0;
  var sumCb = 0.0; var sumCr = 0.0; var wC = 0.0;
  for (var dy = -2; dy <= 2; dy++) {
    let yy = reflectIdx(y + dy, h);
    let row = yy * w;
    for (var dx = -2; dx <= 2; dx++) {
      let xx = reflectIdx(x + dx, w);
      let npx = bdIn[row + xx];
      if ((npx & 0xff000000u) == 0u) { continue; }
      let nc = rgbToYCbCr(unpackRgb(npx));
      let d2 = f32(dx * dx + dy * dy);
      let ws = exp(-d2 * invS);
      let dyv = nc.x - c0.x;
      if (sl > 0.005) {
        let wy = ws * exp(-(dyv * dyv) * invY);
        sumY += nc.x * wy;
        wY += wy;
      }
      if (sc > 0.005) {
        let dcb = nc.y - c0.y;
        let dcr = nc.z - c0.z;
        let wc = ws * exp(-((dyv * dyv) * 0.6 + dcb * dcb + dcr * dcr) * invC);
        sumCb += nc.y * wc;
        sumCr += nc.z * wc;
        wC += wc;
      }
    }
  }
  var yOut = c0.x;
  var cbOut = c0.y;
  var crOut = c0.z;
  if (sl > 0.005 && wY > 1e-5) {
    yOut = mix(c0.x, sumY / wY, sl * 0.85);
  }
  if (sc > 0.005 && wC > 1e-5) {
    cbOut = mix(c0.y, sumCb / wC, sc);
    crOut = mix(c0.z, sumCr / wC, sc);
  }
  let rgb = yCbCrToRgb(vec3<f32>(yOut, cbOut, crOut));
  let rb = u32(round(rgb.x * 255.0));
  let gb = u32(round(rgb.y * 255.0));
  let bb = u32(round(rgb.z * 255.0));
  bdOut[i] = aByte | (bb << 16u) | (gb << 8u) | rb;
}

// Separable 6-tap Lanczos-3 resampler (crisp upscale & alias-free downscale)
struct ResizeParams {
  srcW: u32,
  srcH: u32,
  dstW: u32,
  dstH: u32,
}

@group(0) @binding(0) var<uniform> rzP: ResizeParams;
@group(0) @binding(1) var<storage, read> rzIn: array<u32>;
@group(0) @binding(2) var<storage, read_write> rzOut: array<u32>;

fn lanczos3(x: f32) -> f32 {
  let ax = abs(x);
  if (ax < 1e-5) { return 1.0; }
  if (ax >= 3.0) { return 0.0; }
  let pi = 3.14159265359;
  let px = pi * ax;
  let px3 = px / 3.0;
  return (sin(px) / px) * (sin(px3) / px3);
}

@compute @workgroup_size(16, 16)
fn lanczosH(@builtin(global_invocation_id) gid: vec3<u32>) {
  if (gid.x >= rzP.dstW || gid.y >= rzP.srcH) { return; }
  let srcW = i32(rzP.srcW);
  let scale = max(1.0, f32(rzP.srcW) / max(1.0, f32(rzP.dstW)));
  let support = 3.0 * scale;
  let center = (f32(gid.x) + 0.5) * (f32(rzP.srcW) / max(1.0, f32(rzP.dstW))) - 0.5;
  let startX = i32(floor(center - support));
  let endX = i32(ceil(center + support));
  let row = i32(gid.y) * srcW;
  var acc = vec4<f32>(0.0);
  var wSum = 0.0;
  for (var sx = startX; sx <= endX; sx++) {
    let w = lanczos3((f32(sx) - center) / scale);
    if (w == 0.0) { continue; }
    let px = rzIn[row + clamp(sx, 0, srcW - 1)];
    let a = f32((px >> 24u) & 0xffu) / 255.0;
    let rgb = unpackRgb(px);
    acc += vec4<f32>(rgb * a, a) * w;
    wSum += w;
  }
  if (abs(wSum) > 1e-6) { acc /= wSum; }
  let aOut = clamp(acc.w, 0.0, 1.0);
  var rgbOut = vec3<f32>(0.0);
  if (aOut > 1e-4) { rgbOut = clamp(acc.xyz / aOut, vec3<f32>(0.0), vec3<f32>(1.0)); }
  let rb = u32(round(rgbOut.x * 255.0));
  let gb = u32(round(rgbOut.y * 255.0));
  let bb = u32(round(rgbOut.z * 255.0));
  let ab = u32(round(aOut * 255.0));
  rzOut[gid.y * rzP.dstW + gid.x] = (ab << 24u) | (bb << 16u) | (gb << 8u) | rb;
}

@compute @workgroup_size(16, 16)
fn lanczosV(@builtin(global_invocation_id) gid: vec3<u32>) {
  if (gid.x >= rzP.dstW || gid.y >= rzP.dstH) { return; }
  let srcH = i32(rzP.srcH);
  let dstW = i32(rzP.dstW);
  let scale = max(1.0, f32(rzP.srcH) / max(1.0, f32(rzP.dstH)));
  let support = 3.0 * scale;
  let center = (f32(gid.y) + 0.5) * (f32(rzP.srcH) / max(1.0, f32(rzP.dstH))) - 0.5;
  let startY = i32(floor(center - support));
  let endY = i32(ceil(center + support));
  let col = i32(gid.x);
  var acc = vec4<f32>(0.0);
  var wSum = 0.0;
  for (var sy = startY; sy <= endY; sy++) {
    let w = lanczos3((f32(sy) - center) / scale);
    if (w == 0.0) { continue; }
    let px = rzIn[clamp(sy, 0, srcH - 1) * dstW + col];
    let a = f32((px >> 24u) & 0xffu) / 255.0;
    let rgb = unpackRgb(px);
    acc += vec4<f32>(rgb * a, a) * w;
    wSum += w;
  }
  if (abs(wSum) > 1e-6) { acc /= wSum; }
  let aOut = clamp(acc.w, 0.0, 1.0);
  var rgbOut = vec3<f32>(0.0);
  if (aOut > 1e-4) { rgbOut = clamp(acc.xyz / aOut, vec3<f32>(0.0), vec3<f32>(1.0)); }
  let rb = u32(round(rgbOut.x * 255.0));
  let gb = u32(round(rgbOut.y * 255.0));
  let bb = u32(round(rgbOut.z * 255.0));
  let ab = u32(round(aOut * 255.0));
  rzOut[gid.y * rzP.dstW + gid.x] = (ab << 24u) | (bb << 16u) | (gb << 8u) | rb;
}

// ---------- Fovara 5.0 ComfyUI-Grade WGSL Kernels ----------

fn srgbToXyzD65(c: vec3<f32>) -> vec3<f32> {
  let r = srgbToLin(clamp(c.x, 0.0, 1.0));
  let g = srgbToLin(clamp(c.y, 0.0, 1.0));
  let b = srgbToLin(clamp(c.z, 0.0, 1.0));
  return vec3<f32>(
    0.4124564 * r + 0.3575761 * g + 0.1804375 * b,
    0.2126729 * r + 0.7151522 * g + 0.0721750 * b,
    0.0193339 * r + 0.1191920 * g + 0.9503041 * b
  );
}

fn linToSrgb(c: f32) -> f32 {
  let v = max(0.0, c);
  if (v <= 0.0031308) { return v * 12.92; }
  return 1.055 * pow(v, 1.0 / 2.4) - 0.055;
}

fn labF(t: f32) -> f32 {
  if (t > 0.008856) { return pow(t, 1.0 / 3.0); }
  return 7.787 * t + 16.0 / 116.0;
}

fn labFInv(t: f32) -> f32 {
  let t3 = t * t * t;
  if (t3 > 0.008856) { return t3; }
  return (t - 16.0 / 116.0) / 7.787;
}

fn rgbToLab(c: vec3<f32>) -> vec3<f32> {
  let xyz = srgbToXyzD65(c);
  let fx = labF(xyz.x / 0.95047);
  let fy = labF(xyz.y);
  let fz = labF(xyz.z / 1.08883);
  return vec3<f32>(116.0 * fy - 16.0, 500.0 * (fx - fy), 200.0 * (fy - fz));
}

fn labToRgb(lab: vec3<f32>) -> vec3<f32> {
  let fy = (lab.x + 16.0) / 116.0;
  let fx = fy + lab.y / 500.0;
  let fz = fy - lab.z / 200.0;
  let x = 0.95047 * labFInv(fx);
  let y = labFInv(fy);
  let z = 1.08883 * labFInv(fz);
  let r = linToSrgb(3.2404542 * x - 1.5371385 * y - 0.4985314 * z);
  let g = linToSrgb(-0.9692660 * x + 1.8760108 * y + 0.0415560 * z);
  let b = linToSrgb(0.0556434 * x - 0.2040259 * y + 1.0572252 * z);
  return clamp(vec3<f32>(r, g, b), vec3<f32>(0.0), vec3<f32>(1.0));
}

fn packRgba(rgb: vec3<f32>, aByte: u32) -> u32 {
  let rb = u32(round(clamp(rgb.x, 0.0, 1.0) * 255.0));
  let gb = u32(round(clamp(rgb.y, 0.0, 1.0) * 255.0));
  let bb = u32(round(clamp(rgb.z, 0.0, 1.0) * 255.0));
  return aByte | (bb << 16u) | (gb << 8u) | rb;
}

// 1. 8-Band Selective HSL Mixer
@group(0) @binding(0) var<uniform> hmP: Params;
@group(0) @binding(1) var<storage, read> hmIn: array<u32>;
@group(0) @binding(2) var<storage, read_write> hmOut: array<u32>;
@group(0) @binding(3) var<storage, read> hmBands: array<f32>;

@compute @workgroup_size(16, 16)
fn hslMixer(@builtin(global_invocation_id) gid: vec3<u32>) {
  if (gid.x >= hmP.w || gid.y >= hmP.h) { return; }
  let i = gid.y * hmP.w + gid.x;
  let px = hmIn[i];
  let aByte = px & 0xff000000u;
  if (aByte == 0u) { hmOut[i] = px; return; }
  let c = unpackRgb(px);
  let mx = max(c.x, max(c.y, c.z));
  let mn = min(c.x, min(c.y, c.z));
  let d = mx - mn;
  var hDeg = 0.0;
  if (d > 1e-5) {
    if (mx == c.x) { hDeg = 60.0 * (((c.y - c.z) / d) % 6.0); }
    else if (mx == c.y) { hDeg = 60.0 * ((c.z - c.x) / d + 2.0); }
    else { hDeg = 60.0 * ((c.x - c.y) / d + 4.0); }
    if (hDeg < 0.0) { hDeg += 360.0; }
  }
  let sat = select(0.0, d / max(1e-5, mx), mx > 1e-5);
  let satGate = clamp((sat - 0.04) / 0.14, 0.0, 1.0);
  if (satGate <= 0.001) { hmOut[i] = px; return; }

  let centers = array<f32, 8>(0.0, 30.0, 60.0, 120.0, 180.0, 225.0, 275.0, 320.0);
  let widths = array<f32, 8>(32.0, 28.0, 36.0, 48.0, 44.0, 44.0, 44.0, 38.0);
  var dh = 0.0; var ds = 0.0; var dl = 0.0;
  for (var b = 0u; b < 8u; b++) {
    let bh = hmBands[b * 3u];
    let bs = hmBands[b * 3u + 1u];
    let bl = hmBands[b * 3u + 2u];
    if (abs(bh) <= 0.005 && abs(bs) <= 0.005 && abs(bl) <= 0.005) { continue; }
    var dist = abs(hDeg - centers[b]);
    dist = min(dist, 360.0 - dist);
    let t = clamp(dist / widths[b], 0.0, 1.0);
    let w = 0.5 * (1.0 + cos(t * 3.14159265)) * satGate;
    dh += w * bh * 30.0;
    ds += w * bs;
    dl += w * bl * 0.40;
  }
  var nh = (hDeg + dh) % 360.0;
  if (nh < 0.0) { nh += 360.0; }
  let ns = clamp(sat * (1.0 + ds), 0.0, 1.0);
  let nv = clamp(mx * (1.0 + dl), 0.0, 1.0);
  let chroma = nv * ns;
  let hp = nh / 60.0;
  let x = chroma * (1.0 - abs((hp % 2.0) - 1.0));
  var rgb1 = vec3<f32>(0.0);
  if (hp < 1.0) { rgb1 = vec3<f32>(chroma, x, 0.0); }
  else if (hp < 2.0) { rgb1 = vec3<f32>(x, chroma, 0.0); }
  else if (hp < 3.0) { rgb1 = vec3<f32>(0.0, chroma, x); }
  else if (hp < 4.0) { rgb1 = vec3<f32>(0.0, x, chroma); }
  else if (hp < 5.0) { rgb1 = vec3<f32>(x, 0.0, chroma); }
  else { rgb1 = vec3<f32>(chroma, 0.0, x); }
  let m = nv - chroma;
  hmOut[i] = packRgba(rgb1 + vec3<f32>(m), aByte);
}

// 2. CIE Lab 3x3 MKL Covariance Reference Color Match (96-byte uniform = 24 x 4B)
struct ColorMatchUniform {
  w: u32,
  h: u32,
  pad0: u32,
  pad1: u32,
  muSrcL: f32, muSrcA: f32, muSrcB: f32, strength: f32,
  muRefL: f32, muRefA: f32, muRefB: f32, pad2: f32,
  m00: f32, m01: f32, m02: f32, pad3: f32,
  m10: f32, m11: f32, m12: f32, pad4: f32,
  m20: f32, m21: f32, m22: f32, pad5: f32,
}

@group(0) @binding(0) var<uniform> cmU: ColorMatchUniform;
@group(0) @binding(1) var<storage, read> cmIn: array<u32>;
@group(0) @binding(2) var<storage, read_write> cmOut: array<u32>;

@compute @workgroup_size(16, 16)
fn colorMatchLab(@builtin(global_invocation_id) gid: vec3<u32>) {
  if (gid.x >= cmU.w || gid.y >= cmU.h) { return; }
  let i = gid.y * cmU.w + gid.x;
  let px = cmIn[i];
  let aByte = px & 0xff000000u;
  if (aByte == 0u) { cmOut[i] = px; return; }
  let lab = rgbToLab(unpackRgb(px));
  let s = clamp(cmU.strength, 0.0, 1.0);
  let d = lab - vec3<f32>(cmU.muSrcL, cmU.muSrcA, cmU.muSrcB);
  let mL = dot(vec3<f32>(cmU.m00, cmU.m01, cmU.m02), d) + cmU.muRefL;
  let mA = dot(vec3<f32>(cmU.m10, cmU.m11, cmU.m12), d) + cmU.muRefA;
  let mB = dot(vec3<f32>(cmU.m20, cmU.m21, cmU.m22), d) + cmU.muRefB;
  let outLab = vec3<f32>(
    clamp(mix(lab.x, mL, s * 0.78), 0.0, 100.0),
    clamp(mix(lab.y, mA, s), -127.0, 127.0),
    clamp(mix(lab.z, mB, s), -127.0, 127.0)
  );
  cmOut[i] = packRgba(labToRgb(outLab), aByte);
}

// 3. Frequency Separation (low-frequency skin/tone smooth + high-frequency texture guard)
@group(0) @binding(0) var<uniform> fsP: Params;
@group(0) @binding(1) var<storage, read> fsIn: array<u32>;
@group(0) @binding(2) var<storage, read_write> fsOut: array<u32>;

@compute @workgroup_size(16, 16)
fn freqSeparation(@builtin(global_invocation_id) gid: vec3<u32>) {
  let w = i32(fsP.w);
  let h = i32(fsP.h);
  let x = i32(gid.x);
  let y = i32(gid.y);
  if (x >= w || y >= h) { return; }
  let i = y * w + x;
  let px0 = fsIn[i];
  let aByte = px0 & 0xff000000u;
  if (aByte == 0u) { fsOut[i] = px0; return; }
  let c0 = unpackRgb(px0);
  let ss = clamp(fsP.p0, 0.0, 1.0);
  let tg = clamp(fsP.p1, 0.0, 1.0);

  // 5x5 low-pass mean vs edge-preserving bilateral low-frequency tone
  var avgLow = vec3<f32>(0.0); var wAvg = 0.0;
  var bilLow = vec3<f32>(0.0); var wBil = 0.0;
  for (var dy = -2; dy <= 2; dy++) {
    let yy = reflectIdx(y + dy * 2, h);
    let row = yy * w;
    for (var dx = -2; dx <= 2; dx++) {
      let xx = reflectIdx(x + dx * 2, w);
      let npx = fsIn[row + xx];
      if ((npx & 0xff000000u) == 0u) { continue; }
      let nc = unpackRgb(npx);
      let d2 = f32(dx * dx + dy * dy);
      let ws = exp(-d2 * 0.14);
      avgLow += nc * ws;
      wAvg += ws;
      let dc = dot(nc - c0, nc - c0);
      let wb = ws * exp(-dc / 0.045);
      bilLow += nc * wb;
      wBil += wb;
    }
  }
  let low = avgLow / max(1e-5, wAvg);
  let high = c0 - low;
  let smoothLow = bilLow / max(1e-5, wBil);
  var outRgb = c0;
  if (ss > 0.005) {
    outRgb = mix(c0, smoothLow + high, ss);
  }
  if (tg > 0.005) {
    let lH = 0.2126 * high.x + 0.7152 * high.y + 0.0722 * high.z;
    outRgb = outRgb + vec3<f32>(lH * tg * 0.45);
  }
  fsOut[i] = packRgba(outRgb, aByte);
}

// 4. Studio Directional Relight (depth normals or luminance-relief fallback)
struct RelightUniform {
  w: u32,
  h: u32,
  hasDepth: u32,
  pad0: u32,
  lx: f32,
  ly: f32,
  strength: f32,
  warmth: f32,
}

@group(0) @binding(0) var<uniform> rlU: RelightUniform;
@group(0) @binding(1) var<storage, read> rlIn: array<u32>;
@group(0) @binding(2) var<storage, read> rlDepth: array<f32>;
@group(0) @binding(3) var<storage, read_write> rlOut: array<u32>;

fn reliefAt(x: i32, y: i32, w: i32, h: i32) -> f32 {
  let xx = clamp(x, 0, w - 1);
  let yy = clamp(y, 0, h - 1);
  let idx = yy * w + xx;
  if (rlU.hasDepth > 0u) { return rlDepth[idx]; }
  return pxLum(rlIn[idx]);
}

@compute @workgroup_size(16, 16)
fn studioRelight(@builtin(global_invocation_id) gid: vec3<u32>) {
  let w = i32(rlU.w);
  let h = i32(rlU.h);
  let x = i32(gid.x);
  let y = i32(gid.y);
  if (x >= w || y >= h) { return; }
  let i = y * w + x;
  let px = rlIn[i];
  let aByte = px & 0xff000000u;
  if (aByte == 0u) { rlOut[i] = px; return; }
  let c = unpackRgb(px);
  let step = max(1, min(w, h) / 180);
  let gx = (reliefAt(x + step, y, w, h) - reliefAt(x - step, y, w, h)) * 3.8;
  let gy = (reliefAt(x, y + step, w, h) - reliefAt(x, y - step, w, h)) * 3.8;
  let nrm = normalize(vec3<f32>(-gx, -gy, 1.0));
  let lVec = normalize(vec3<f32>(rlU.lx, rlU.ly, 0.72));
  let ndotl = clamp(dot(nrm, lVec), 0.0, 1.0);
  let rim = pow(clamp(1.0 - nrm.z, 0.0, 1.0), 2.0) * 0.35;
  let nx = (f32(x) / max(1.0, f32(w - 1))) * 2.0 - 1.0;
  let ny = (f32(y) / max(1.0, f32(h - 1))) * 2.0 - 1.0;
  let d2 = (nx - rlU.lx) * (nx - rlU.lx) + (ny - rlU.ly) * (ny - rlU.ly);
  let falloff = exp(-d2 * 0.45);
  let aw = 0.5 * (clamp(rlU.warmth, -1.0, 1.0) + 1.0);
  let tint = mix(vec3<f32>(0.84, 0.96, 1.15), vec3<f32>(1.14, 1.01, 0.84), aw);
  let shade = 0.58 + 0.58 * ndotl * falloff + rim;
  let s = clamp(rlU.strength, 0.0, 1.0);
  rlOut[i] = packRgba(c * mix(vec3<f32>(1.0), tint * shade, s), aByte);
}

// 5. 32-Tap Golden-Angle Vogel Disk Depth Bokeh with Occlusion Guard
struct DepthBokehUniform {
  w: u32,
  h: u32,
  focus: f32,
  aperture: f32,
}

@group(0) @binding(0) var<uniform> dbU: DepthBokehUniform;
@group(0) @binding(1) var<storage, read> dbIn: array<u32>;
@group(0) @binding(2) var<storage, read> dbDepth: array<f32>;
@group(0) @binding(3) var<storage, read_write> dbOut: array<u32>;

@compute @workgroup_size(16, 16)
fn depthBokeh(@builtin(global_invocation_id) gid: vec3<u32>) {
  let w = i32(dbU.w);
  let h = i32(dbU.h);
  let x = i32(gid.x);
  let y = i32(gid.y);
  if (x >= w || y >= h) { return; }
  let i = y * w + x;
  let px0 = dbIn[i];
  let aByte = px0 & 0xff000000u;
  if (aByte == 0u) { dbOut[i] = px0; return; }
  let d0 = dbDepth[i];
  let coc = clamp(abs(d0 - dbU.focus) * 2.4, 0.0, 1.0) * clamp(dbU.aperture, 0.0, 1.0);
  let maxR = max(2.0, f32(min(w, h)) * 0.022 * clamp(dbU.aperture, 0.0, 1.0));
  let rad = coc * maxR;
  if (rad < 0.75) { dbOut[i] = px0; return; }
  var acc = unpackRgb(px0);
  var wSum = 1.0;
  let goldenAngle = 2.39996323;
  for (var k = 1u; k <= 32u; k++) {
    let rf = sqrt(f32(k) / 32.0) * rad;
    let ang = f32(k) * goldenAngle;
    let sx = clamp(i32(round(f32(x) + cos(ang) * rf)), 0, w - 1);
    let sy = clamp(i32(round(f32(y) + sin(ang) * rf)), 0, h - 1);
    let sIdx = sy * w + sx;
    let sd = dbDepth[sIdx];
    let sCoc = clamp(abs(sd - dbU.focus) * 2.4, 0.0, 1.0) * clamp(dbU.aperture, 0.0, 1.0);
    // Occlusion guard: prevent sharp foreground from smearing into blurred background
    let wDepth = select(1.0, 0.15, sd > d0 + 0.18 && sCoc < coc * 0.5);
    let sc = unpackRgb(dbIn[sIdx]);
    // Gentle highlight bloom inside out-of-focus bokeh discs
    let lum = 0.2126 * sc.x + 0.7152 * sc.y + 0.0722 * sc.z;
    let wBloom = wDepth * (1.0 + max(0.0, lum - 0.72) * 1.8);
    acc += sc * wBloom;
    wSum += wBloom;
  }
  dbOut[i] = packRgba(acc / max(1e-5, wSum), aByte);
}

// 6. Lens Distortion & Vertical Architectural Keystone Warp
struct LensUniform {
  w: u32,
  h: u32,
  k1: f32,
  perspV: f32,
}

@group(0) @binding(0) var<uniform> lwU: LensUniform;
@group(0) @binding(1) var<storage, read> lwIn: array<u32>;
@group(0) @binding(2) var<storage, read_write> lwOut: array<u32>;

fn sampleRgbaBilinear(fx: f32, fy: f32, w: i32, h: i32) -> vec4<f32> {
  let x0 = clamp(i32(floor(fx)), 0, w - 1);
  let y0 = clamp(i32(floor(fy)), 0, h - 1);
  let x1 = min(w - 1, x0 + 1);
  let y1 = min(h - 1, y0 + 1);
  let tx = clamp(fx - floor(fx), 0.0, 1.0);
  let ty = clamp(fy - floor(fy), 0.0, 1.0);
  let p00 = lwIn[y0 * w + x0];
  let p10 = lwIn[y0 * w + x1];
  let p01 = lwIn[y1 * w + x0];
  let p11 = lwIn[y1 * w + x1];
  let c00 = vec4<f32>(unpackRgb(p00), f32((p00 >> 24u) & 0xffu) / 255.0);
  let c10 = vec4<f32>(unpackRgb(p10), f32((p10 >> 24u) & 0xffu) / 255.0);
  let c01 = vec4<f32>(unpackRgb(p01), f32((p01 >> 24u) & 0xffu) / 255.0);
  let c11 = vec4<f32>(unpackRgb(p11), f32((p11 >> 24u) & 0xffu) / 255.0);
  return mix(mix(c00, c10, tx), mix(c01, c11, tx), ty);
}

@compute @workgroup_size(16, 16)
fn lensWarp(@builtin(global_invocation_id) gid: vec3<u32>) {
  let w = i32(lwU.w);
  let h = i32(lwU.h);
  let x = i32(gid.x);
  let y = i32(gid.y);
  if (x >= w || y >= h) { return; }
  let fw = max(1.0, f32(w - 1));
  let fh = max(1.0, f32(h - 1));
  let nx = (f32(x) / fw) * 2.0 - 1.0;
  let ny = (f32(y) / fh) * 2.0 - 1.0;
  let k = lwU.k1 * 0.28;
  let pv = lwU.perspV;
  let zoom = 1.0 / ((1.0 + max(0.0, k) * 1.4) * (1.0 + abs(pv) * 0.22));
  let zx = nx * zoom;
  let zy = ny * zoom;
  let denom = max(0.45, 1.0 + pv * 0.14 * zy);
  let kx = zx * (1.0 + pv * 0.22 * zy);
  let ky = zy / denom;
  let r2 = kx * kx + ky * ky;
  let radial = 1.0 + k * r2;
  let sx = ((kx * radial + 1.0) * 0.5) * fw;
  let sy = ((ky * radial + 1.0) * 0.5) * fh;
  let c = sampleRgbaBilinear(sx, sy, w, h);
  let ab = u32(round(clamp(c.w, 0.0, 1.0) * 255.0)) << 24u;
  lwOut[y * w + x] = packRgba(c.xyz, ab);
}

@group(0) @binding(0) var<uniform> tgU: GradeUniform;
@group(0) @binding(1) var<storage, read> tgIn: array<u32>;
@group(0) @binding(2) var<storage, read_write> tgOut: array<u32>;
@group(0) @binding(3) var<storage, read> tgLut: array<f32>;

fn hash12(x: u32, y: u32, s: u32) -> f32 {
  var h = x * 374761393u + y * 668265263u + s * 1442695041u;
  h = (h ^ (h >> 13u)) * 1274126177u;
  h = h ^ (h >> 16u);
  return f32(h & 0xffffffu) / 16777216.0 - 0.5;
}

fn pxLum(px: u32) -> f32 {
  return (0.2126 * f32(px & 0xffu) + 0.7152 * f32((px >> 8u) & 0xffu) + 0.0722 * f32((px >> 16u) & 0xffu)) / 255.0;
}

@compute @workgroup_size(16, 16)
fn tonalPreGrade(@builtin(global_invocation_id) gid: vec3<u32>) {
  let w = i32(tgU.w);
  let h = i32(tgU.h);
  let x = i32(gid.x);
  let y = i32(gid.y);
  if (x >= w || y >= h) { return; }
  let i = y * w + x;
  let px = tgIn[i];
  let aByte = px & 0xff000000u;
  if (aByte == 0u) {
    tgOut[i] = px;
    return;
  }
  var r = f32(px & 0xffu) / 255.0;
  var g = f32((px >> 8u) & 0xffu) / 255.0;
  var b = f32((px >> 16u) & 0xffu) / 255.0;

  // 1. Edge-guided chromatic aberration defringe
  if (tgU.defringe > 0.005) {
    let x0 = max(0, x - 1); let x2 = min(w - 1, x + 1);
    let y0 = max(0, y - 1); let y2 = min(h - 1, y + 1);
    let lL = pxLum(tgIn[y * w + x0]); let lR = pxLum(tgIn[y * w + x2]);
    let lU = pxLum(tgIn[y0 * w + x]); let lD = pxLum(tgIn[y2 * w + x]);
    let grad = length(vec2<f32>(lR - lL, lD - lU));
    let edgeMask = clamp((grad - 0.08) / 0.24, 0.0, 1.0);
    let lum = 0.2126 * r + 0.7152 * g + 0.0722 * b;
    let pEx = max(0.0, min(r - g, b - g));
    let gEx = max(0.0, min(g - r, g - b));
    let pw = clamp(pEx * 4.5, 0.0, 1.0) * edgeMask * tgU.defringe;
    let gw = clamp(gEx * 4.5, 0.0, 1.0) * edgeMask * tgU.defringe;
    r = r * (1.0 - pw) + (lum + 0.15 * (r - lum)) * pw;
    b = b * (1.0 - pw) + (lum + 0.15 * (b - lum)) * pw;
    g = g * (1.0 - gw) + (lum + 0.15 * (g - lum)) * gw;
  }

  // 2. Luminance-preserving White Balance
  r = clamp(r * tgU.wbR, 0.0, 1.0);
  g = clamp(g * tgU.wbG, 0.0, 1.0);
  b = clamp(b * tgU.wbB, 0.0, 1.0);

  // 3. Fast atmospheric veil removal (Dark-Channel Prior)
  if (tgU.dehaze > 0.005) {
    let nd = min(r / max(0.2, tgU.atmR), min(g / max(0.2, tgU.atmG), b / max(0.2, tgU.atmB)));
    let trans = clamp(1.0 - (0.85 * tgU.dehaze) * nd, 0.30, 1.0);
    r = clamp((r - tgU.atmR) / trans + tgU.atmR, 0.0, 1.0);
    g = clamp((g - tgU.atmG) / trans + tgU.atmG, 0.0, 1.0);
    b = clamp((b - tgU.atmB) / trans + tgU.atmB, 0.0, 1.0);
  }

  // 4. Exposure
  r = clamp(r * tgU.exposureGain, 0.0, 1.0);
  g = clamp(g * tgU.exposureGain, 0.0, 1.0);
  b = clamp(b * tgU.exposureGain, 0.0, 1.0);

  // 5. Shadows & Highlights recovery
  if (abs(tgU.shadows) > 0.005 || abs(tgU.highlights) > 0.005) {
    let lum = 0.2126 * r + 0.7152 * g + 0.0722 * b;
    var dt = 0.0;
    if (abs(tgU.shadows) > 0.005) {
      dt += tgU.shadows * 0.28 * pow(max(0.0, 1.0 - lum), 2.2);
    }
    if (abs(tgU.highlights) > 0.005) {
      dt += tgU.highlights * 0.28 * pow(max(0.0, lum), 2.2);
    }
    r = r + dt; g = g + dt; b = b + dt;
  }

  // 6. Contrast
  r = clamp((r - 0.5) * tgU.contrast + 0.5, 0.0, 1.0);
  g = clamp((g - 0.5) * tgU.contrast + 0.5, 0.0, 1.0);
  b = clamp((b - 0.5) * tgU.contrast + 0.5, 0.0, 1.0);

  let rb = u32(round(r * 255.0));
  let gb = u32(round(g * 255.0));
  let bb = u32(round(b * 255.0));
  tgOut[i] = aByte | (bb << 16u) | (gb << 8u) | rb;
}

fn evalCurveLutAt(v: f32, base: u32) -> f32 {
  let s = clamp(v, 0.0, 1.0) * 255.0;
  let i0 = u32(floor(s));
  let i1 = min(i0 + 1u, 255u);
  let f = s - f32(i0);
  return clamp(tgLut[base + i0] * (1.0 - f) + tgLut[base + i1] * f, 0.0, 1.0);
}

// 7. 35mm Film Halation & Soft Optical Highlight Bloom
struct HalationUniform {
  w: u32,
  h: u32,
  halation: f32,
  bloom: f32,
}

@group(0) @binding(0) var<uniform> hbU: HalationUniform;
@group(0) @binding(1) var<storage, read> hbIn: array<u32>;
@group(0) @binding(2) var<storage, read_write> hbOut: array<u32>;

@compute @workgroup_size(16, 16)
fn filmHalationBloom(@builtin(global_invocation_id) gid: vec3<u32>) {
  let w = i32(hbU.w);
  let h = i32(hbU.h);
  let x = i32(gid.x);
  let y = i32(gid.y);
  if (x >= w || y >= h) { return; }
  let i = y * w + x;
  let px0 = hbIn[i];
  let aByte = px0 & 0xff000000u;
  if (aByte == 0u) { hbOut[i] = px0; return; }
  let c0 = unpackRgb(px0);
  let shortS = f32(min(w, h));
  let radH = max(2.0, shortS * 0.012);
  let radB = max(4.0, shortS * 0.022);
  var accH = vec3<f32>(0.0);
  var accB = vec3<f32>(0.0);
  let goldenAngle = 2.39996323;
  for (var k = 0u; k < 24u; k++) {
    let frac = sqrt((f32(k) + 0.5) / 24.0);
    let ang = f32(k) * goldenAngle;
    let dx = cos(ang);
    let dy = sin(ang);
    if (hbU.halation > 0.005) {
      let sx = clamp(i32(round(f32(x) + dx * frac * radH)), 0, w - 1);
      let sy = clamp(i32(round(f32(y) + dy * frac * radH)), 0, h - 1);
      let sc = unpackRgb(hbIn[sy * w + sx]);
      let lum = 0.2126 * sc.x + 0.7152 * sc.y + 0.0722 * sc.z;
      let ex = pow(clamp((lum - 0.68) / 0.30, 0.0, 1.0), 1.5);
      accH += sc * ex;
    }
    if (hbU.bloom > 0.005) {
      let sx = clamp(i32(round(f32(x) + dx * frac * radB)), 0, w - 1);
      let sy = clamp(i32(round(f32(y) + dy * frac * radB)), 0, h - 1);
      let sc = unpackRgb(hbIn[sy * w + sx]);
      let lum = 0.2126 * sc.x + 0.7152 * sc.y + 0.0722 * sc.z;
      let ex = pow(clamp((lum - 0.68) / 0.30, 0.0, 1.0), 1.5);
      accB += sc * ex;
    }
  }
  let glowH = (accH / 24.0) * vec3<f32>(1.0, 0.24, 0.06) * (hbU.halation * 0.95);
  let glowB = (accB / 24.0) * vec3<f32>(1.0, 0.98, 0.95) * (hbU.bloom * 0.68);
  let glow = clamp(glowH + glowB, vec3<f32>(0.0), vec3<f32>(1.0));
  let screened = vec3<f32>(1.0) - (vec3<f32>(1.0) - c0) * (vec3<f32>(1.0) - glow);
  hbOut[i] = packRgba(screened, aByte);
}

// 8. 3-Way Color Wheels (Lift / Gamma / Gain)
struct ColorWheelsUniform {
  w: u32,
  h: u32,
  pad0: u32,
  pad1: u32,
  lift: vec4<f32>,
  gamma: vec4<f32>,
  gain: vec4<f32>,
}

@group(0) @binding(0) var<uniform> cwU: ColorWheelsUniform;
@group(0) @binding(1) var<storage, read> cwIn: array<u32>;
@group(0) @binding(2) var<storage, read_write> cwOut: array<u32>;

@compute @workgroup_size(16, 16)
fn colorWheelsGrade(@builtin(global_invocation_id) gid: vec3<u32>) {
  if (gid.x >= cwU.w || gid.y >= cwU.h) { return; }
  let i = gid.y * cwU.w + gid.x;
  let px = cwIn[i];
  let aByte = px & 0xff000000u;
  if (aByte == 0u) { cwOut[i] = px; return; }
  var c = unpackRgb(px);
  c = c + cwU.lift.xyz * (vec3<f32>(1.0) - c);
  c = c * (vec3<f32>(1.0) + cwU.gain.xyz);
  c = clamp(c, vec3<f32>(0.0), vec3<f32>(1.0));
  if (c.x > 0.0) { c.x = pow(c.x, exp(-cwU.gamma.x * 1.15)); }
  if (c.y > 0.0) { c.y = pow(c.y, exp(-cwU.gamma.y * 1.15)); }
  if (c.z > 0.0) { c.z = pow(c.z, exp(-cwU.gamma.z * 1.15)); }
  cwOut[i] = packRgba(clamp(c, vec3<f32>(0.0), vec3<f32>(1.0)), aByte);
}

// 9. Local Masks (Radial Spotlight & Linear Grad ND, up to 4 active)
struct LocalMasksUniform {
  w: u32,
  h: u32,
  count: u32,
  pad: u32,
}

@group(0) @binding(0) var<uniform> lmU: LocalMasksUniform;
@group(0) @binding(1) var<storage, read> lmIn: array<u32>;
@group(0) @binding(2) var<storage, read> lmData: array<f32>;
@group(0) @binding(3) var<storage, read_write> lmOut: array<u32>;

@compute @workgroup_size(16, 16)
fn applyLocalMasks(@builtin(global_invocation_id) gid: vec3<u32>) {
  let w = lmU.w;
  let h = lmU.h;
  if (gid.x >= w || gid.y >= h) { return; }
  let i = gid.y * w + gid.x;
  let px = lmIn[i];
  let aByte = px & 0xff000000u;
  if (aByte == 0u) { lmOut[i] = px; return; }
  var c = unpackRgb(px);
  let nx = f32(gid.x) / max(1.0, f32(w - 1u));
  let ny = f32(gid.y) / max(1.0, f32(h - 1u));
  let nMasks = min(lmU.count, 4u);
  for (var m = 0u; m < nMasks; m = m + 1u) {
    let b = m * 16u;
    let kind = lmData[b];
    let invert = lmData[b + 1u];
    let mx = lmData[b + 2u];
    let my = lmData[b + 3u];
    let mrx = lmData[b + 4u];
    let mry = lmData[b + 5u];
    let cosA = lmData[b + 6u];
    let sinA = lmData[b + 7u];
    let feather = clamp(lmData[b + 8u], 0.05, 1.0);
    let mExp = lmData[b + 9u];
    let mCon = lmData[b + 10u];
    let mHi = lmData[b + 11u];
    let mSh = lmData[b + 12u];
    let mTemp = lmData[b + 13u];
    let mSat = lmData[b + 14u];

    var wMask = 0.0;
    if (kind < 0.5) {
      let dx = nx - mx;
      let dy = ny - my;
      let rxRot = dx * cosA + dy * sinA;
      let ryRot = -dx * sinA + dy * cosA;
      let ex = rxRot / max(0.01, mrx);
      let ey = ryRot / max(0.01, mry);
      let d = sqrt(ex * ex + ey * ey);
      let inner = max(0.0, 1.0 - feather);
      if (d <= inner) {
        wMask = 1.0;
      } else if (d < 1.0) {
        let t = clamp((d - inner) / max(0.001, 1.0 - inner), 0.0, 1.0);
        wMask = 0.5 * (1.0 + cos(t * 3.14159265));
      }
    } else {
      let vx = mrx - mx;
      let vy = mry - my;
      let denom = max(0.0001, vx * vx + vy * vy);
      let t = clamp(((nx - mx) * vx + (ny - my) * vy) / denom, 0.0, 1.0);
      wMask = 1.0 - t * t * (3.0 - 2.0 * t);
    }
    if (invert > 0.5) { wMask = 1.0 - wMask; }
    if (wMask <= 0.001) { continue; }

    if (abs(mExp) > 0.004) {
      c = clamp(c * pow(2.0, mExp * wMask), vec3<f32>(0.0), vec3<f32>(1.0));
    }
    if (abs(mTemp) > 0.004) {
      c.x = clamp(c.x * (1.0 + mTemp * 0.22 * wMask), 0.0, 1.0);
      c.z = clamp(c.z * (1.0 - mTemp * 0.22 * wMask), 0.0, 1.0);
    }
    if (abs(mSh) > 0.004 || abs(mHi) > 0.004) {
      let lum = 0.2126 * c.x + 0.7152 * c.y + 0.0722 * c.z;
      let dt = (mSh * 0.28 * pow(max(0.0, 1.0 - lum), 2.2) + mHi * 0.28 * pow(max(0.0, lum), 2.2)) * wMask;
      c = clamp(c + vec3<f32>(dt), vec3<f32>(0.0), vec3<f32>(1.0));
    }
    if (abs(mCon) > 0.004) {
      let cf = 1.0 + mCon * 0.72 * wMask;
      c = clamp((c - vec3<f32>(0.5)) * cf + vec3<f32>(0.5), vec3<f32>(0.0), vec3<f32>(1.0));
    }
    if (abs(mSat) > 0.004) {
      let lum = 0.2126 * c.x + 0.7152 * c.y + 0.0722 * c.z;
      c = clamp(vec3<f32>(lum) + (c - vec3<f32>(lum)) * max(0.0, 1.0 + mSat * wMask), vec3<f32>(0.0), vec3<f32>(1.0));
    }
  }
  lmOut[i] = packRgba(c, aByte);
}

// 10. Trilinear 3D .cube LUT Engine (R-fastest ordering)
struct LutUniform {
  w: u32,
  h: u32,
  lutSize: u32,
  strength: f32,
}

@group(0) @binding(0) var<uniform> ltU: LutUniform;
@group(0) @binding(1) var<storage, read> ltIn: array<u32>;
@group(0) @binding(2) var<storage, read> ltData: array<f32>;
@group(0) @binding(3) var<storage, read_write> ltOut: array<u32>;

fn sampleLutCorner(ri: u32, gi: u32, bi: u32, sz: u32) -> vec3<f32> {
  let idx = (bi * sz * sz + gi * sz + ri) * 3u;
  return vec3<f32>(ltData[idx], ltData[idx + 1u], ltData[idx + 2u]);
}

@compute @workgroup_size(16, 16)
fn applyLut3d(@builtin(global_invocation_id) gid: vec3<u32>) {
  if (gid.x >= ltU.w || gid.y >= ltU.h) { return; }
  let i = gid.y * ltU.w + gid.x;
  let px = ltIn[i];
  let aByte = px & 0xff000000u;
  if (aByte == 0u) { ltOut[i] = px; return; }
  let c = unpackRgb(px);
  let sz = ltU.lutSize;
  let maxF = f32(sz - 1u);
  let rf = clamp(c.x, 0.0, 1.0) * maxF;
  let gf = clamp(c.y, 0.0, 1.0) * maxF;
  let bf = clamp(c.z, 0.0, 1.0) * maxF;
  let r0 = u32(floor(rf));
  let g0 = u32(floor(gf));
  let b0 = u32(floor(bf));
  let r1 = min(sz - 1u, r0 + 1u);
  let g1 = min(sz - 1u, g0 + 1u);
  let b1 = min(sz - 1u, b0 + 1u);
  let tr = rf - f32(r0);
  let tg = gf - f32(g0);
  let tb = bf - f32(b0);
  let c00 = mix(sampleLutCorner(r0, g0, b0, sz), sampleLutCorner(r1, g0, b0, sz), tr);
  let c10 = mix(sampleLutCorner(r0, g1, b0, sz), sampleLutCorner(r1, g1, b0, sz), tr);
  let c01 = mix(sampleLutCorner(r0, g0, b1, sz), sampleLutCorner(r1, g0, b1, sz), tr);
  let c11 = mix(sampleLutCorner(r0, g1, b1, sz), sampleLutCorner(r1, g1, b1, sz), tr);
  let mapped = mix(mix(c00, c10, tg), mix(c01, c11, tg), tb);
  ltOut[i] = packRgba(mix(c, mapped, clamp(ltU.strength, 0.0, 1.0)), aByte);
}

@compute @workgroup_size(16, 16)
fn tonalPostGrade(@builtin(global_invocation_id) gid: vec3<u32>) {
  let w = i32(tgU.w);
  let h = i32(tgU.h);
  let x = i32(gid.x);
  let y = i32(gid.y);
  if (x >= w || y >= h) { return; }
  let i = y * w + x;
  let px = tgIn[i];
  let aByte = px & 0xff000000u;
  if (aByte == 0u) {
    tgOut[i] = px;
    return;
  }
  var r = f32(px & 0xffu) / 255.0;
  var g = f32((px >> 8u) & 0xffu) / 255.0;
  var b = f32((px >> 16u) & 0xffu) / 255.0;

  if (abs(tgU.vibrance) > 0.005) {
    let mx = max(r, max(g, b));
    let mn = min(r, min(g, b));
    let sat = mx - mn;
    let lum = 0.299 * r + 0.587 * g + 0.114 * b;
    let boost = 1.0 + tgU.vibrance * (1.0 - sat) * 0.8;
    r = clamp(lum + (r - lum) * boost, 0.0, 1.0);
    g = clamp(lum + (g - lum) * boost, 0.0, 1.0);
    b = clamp(lum + (b - lum) * boost, 0.0, 1.0);
  }

  if (tgU.useCurve > 0.5) {
    r = evalCurveLutAt(evalCurveLutAt(r, 0u), 256u);
    g = evalCurveLutAt(evalCurveLutAt(g, 0u), 512u);
    b = evalCurveLutAt(evalCurveLutAt(b, 0u), 768u);
  }

  if (tgU.splitShSat > 0.005 || tgU.splitHiSat > 0.005) {
    let lum = 0.2126 * r + 0.7152 * g + 0.0722 * b;
    var dt = vec3<f32>(0.0);
    if (tgU.splitShSat > 0.005) {
      let shTint = hueToRgb(tgU.splitShHue) - vec3<f32>(0.5);
      let invL = clamp(1.0 - lum, 0.0, 1.0);
      let wSh = pow(invL, 1.8) * (1.0 - pow(invL, 4.0));
      dt += shTint * (0.26 * tgU.splitShSat) * wSh;
    }
    if (tgU.splitHiSat > 0.005) {
      let hiTint = hueToRgb(tgU.splitHiHue) - vec3<f32>(0.5);
      let lC = clamp(lum, 0.0, 1.0);
      let wHi = pow(lC, 1.8) * (1.0 - pow(lC, 4.0));
      dt += hiTint * (0.26 * tgU.splitHiSat) * wHi;
    }
    r = clamp(r + dt.x, 0.0, 1.0);
    g = clamp(g + dt.y, 0.0, 1.0);
    b = clamp(b + dt.z, 0.0, 1.0);
  }

  if (abs(tgU.vignette) > 0.005) {
    let nx = (f32(x) / max(1.0, f32(w - 1))) * 2.0 - 1.0;
    let ny = (f32(y) / max(1.0, f32(h - 1))) * 2.0 - 1.0;
    let r2 = 0.5 * (nx * nx + ny * ny);
    let fall = clamp((r2 - 0.12) / 0.88, 0.0, 1.0);
    let gain = clamp(1.0 + tgU.vignette * 0.65 * fall, 0.15, 1.85);
    r = clamp(r * gain, 0.0, 1.0);
    g = clamp(g * gain, 0.0, 1.0);
    b = clamp(b * gain, 0.0, 1.0);
  }

  if (tgU.grainAmp > 0.0005) {
    let lum = 0.299 * r + 0.587 * g + 0.114 * b;
    let gw = clamp(1.0 - abs(lum - 0.5) * 1.4, 0.25, 1.0);
    let n = hash12(u32(x), u32(y), tgU.seed) * tgU.grainAmp * gw;
    r = clamp(r + n, 0.0, 1.0);
    g = clamp(g + n, 0.0, 1.0);
    b = clamp(b + n, 0.0, 1.0);
  }

  let rb = u32(round(r * 255.0));
  let gb = u32(round(g * 255.0));
  let bb = u32(round(b * 255.0));
  tgOut[i] = aByte | (bb << 16u) | (gb << 8u) | rb;
}
`;

export function buildToneCurveLut(points?: [number, number][] | null): { lut: Float32Array; isIdentity: boolean } {
  const lut = new Float32Array(256);
  for (let i = 0; i < 256; i++) lut[i] = i / 255;
  if (!points || points.length < 2) return { lut, isIdentity: true };
  const pts = points
    .map(([x, y]): [number, number] => [Math.max(0, Math.min(1, x)), Math.max(0, Math.min(1, y))])
    .sort((a, b) => a[0] - b[0]);
  const dedup: [number, number][] = [];
  for (const [x, y] of pts) {
    if (dedup.length && Math.abs(x - dedup[dedup.length - 1][0]) < 1e-4) {
      dedup[dedup.length - 1] = [x, y];
    } else {
      dedup.push([x, y]);
    }
  }
  if (dedup.length < 2) return { lut, isIdentity: true };
  if (dedup[0][0] > 0) dedup.unshift([0, dedup[0][1]]);
  if (dedup[dedup.length - 1][0] < 1) dedup.push([1, dedup[dedup.length - 1][1]]);
  const n = dedup.length;
  const xs = dedup.map((p) => p[0]);
  const ys = dedup.map((p) => p[1]);
  const dx: number[] = [];
  const m: number[] = [];
  for (let i = 0; i < n - 1; i++) {
    const h = Math.max(1e-6, xs[i + 1] - xs[i]);
    dx.push(h);
    m.push((ys[i + 1] - ys[i]) / h);
  }
  const tang = new Array<number>(n).fill(0);
  tang[0] = m[0];
  tang[n - 1] = m[n - 2];
  for (let i = 1; i < n - 1; i++) {
    tang[i] = m[i - 1] * m[i] <= 0 ? 0 : 0.5 * (m[i - 1] + m[i]);
  }
  for (let i = 0; i < n - 1; i++) {
    if (Math.abs(m[i]) < 1e-9) {
      tang[i] = 0;
      tang[i + 1] = 0;
    } else {
      const a = tang[i] / m[i];
      const b = tang[i + 1] / m[i];
      const s = a * a + b * b;
      if (s > 9) {
        const t = 3 / Math.sqrt(s);
        tang[i] = t * a * m[i];
        tang[i + 1] = t * b * m[i];
      }
    }
  }
  let maxDiff = 0;
  let seg = 0;
  for (let idx = 0; idx < 256; idx++) {
    const x = idx / 255;
    while (seg < n - 2 && x > xs[seg + 1]) seg++;
    const h = dx[seg];
    const u = (x - xs[seg]) / h;
    const u2 = u * u, u3 = u2 * u;
    const y =
      (2 * u3 - 3 * u2 + 1) * ys[seg] +
      (u3 - 2 * u2 + u) * h * tang[seg] +
      (-2 * u3 + 3 * u2) * ys[seg + 1] +
      (u3 - u2) * h * tang[seg + 1];
    const c = Math.max(0, Math.min(1, y));
    lut[idx] = c;
    const diff = Math.abs(c - x);
    if (diff > maxDiff) maxDiff = diff;
  }
  return { lut, isIdentity: maxDiff < 1e-3 };
}

let cachedDevice: GpuDeviceLike | null | false = null;
let cachedPipelines: Record<string, GpuPipelineLike> | null = null;
let residentInput: { key: string; w: number; h: number; buf: GpuBufferLike } | null = null;

function computeWhiteBalanceGains(temp: number, tint: number): [number, number, number] {
  const t = Math.max(-1, Math.min(1, temp)) * 0.25;
  const ti = Math.max(-1, Math.min(1, tint)) * 0.2;
  const gr = 1 + t + 0.5 * ti;
  const gg = 1 - ti;
  const gb = 1 - t + 0.5 * ti;
  const norm = Math.max(1e-4, 0.2126 * gr + 0.7152 * gg + 0.0722 * gb);
  return [gr / norm, gg / norm, gb / norm];
}

function estimateAtmosphericLight(rgba: Uint8ClampedArray, w: number, h: number): [number, number, number] {
  const step = Math.max(1, Math.floor(Math.sqrt((w * h) / 4096)));
  const candidates: { d: number; r: number; g: number; b: number }[] = [];
  for (let y = 0; y < h; y += step) {
    for (let x = 0; x < w; x += step) {
      const i = (y * w + x) * 4;
      if (rgba[i + 3] < 200) continue;
      const r = rgba[i] / 255, g = rgba[i + 1] / 255, b = rgba[i + 2] / 255;
      candidates.push({ d: Math.min(r, g, b), r, g, b });
    }
  }
  if (!candidates.length) return [0.9, 0.9, 0.9];
  candidates.sort((a, b) => b.d - a.d);
  const topN = Math.max(1, Math.floor(candidates.length * 0.02));
  let sr = 0, sg = 0, sb = 0;
  for (let i = 0; i < topN; i++) {
    sr += candidates[i].r; sg += candidates[i].g; sb += candidates[i].b;
  }
  return [
    Math.max(0.65, Math.min(0.99, sr / topN)),
    Math.max(0.65, Math.min(0.99, sg / topN)),
    Math.max(0.65, Math.min(0.99, sb / topN)),
  ];
}

function makeGaussianKernel1D(sigma: number): { kernel: Float32Array; rad: number } {
  const s = Math.max(0.35, sigma);
  const rad = Math.max(1, Math.min(18, Math.ceil(s * 2.8)));
  const len = rad * 2 + 1;
  const kernel = new Float32Array(len);
  let sum = 0;
  const inv = 1 / (2 * s * s);
  for (let i = -rad; i <= rad; i++) {
    const v = Math.exp(-(i * i) * inv);
    kernel[i + rad] = v;
    sum += v;
  }
  for (let i = 0; i < len; i++) kernel[i] /= sum;
  return { kernel, rad };
}

function estimateQuickNoise(data: Uint8ClampedArray, w: number, h: number): number {
  if (w < 16 || h < 16) return 0;
  const step = Math.max(1, Math.floor(Math.sqrt((w * h) / 10000)));
  const samples: number[] = [];
  const lumAt = (x: number, y: number) => {
    const i = (y * w + x) * 4;
    return (0.2126 * data[i] + 0.7152 * data[i + 1] + 0.0722 * data[i + 2]) / 255;
  };
  for (let y = 1; y < h - 1; y += step) {
    for (let x = 1; x < w - 1; x += step) {
      const v =
        lumAt(x - 1, y - 1) - 2 * lumAt(x, y - 1) + lumAt(x + 1, y - 1) -
        2 * lumAt(x - 1, y) + 4 * lumAt(x, y) - 2 * lumAt(x + 1, y) +
        lumAt(x - 1, y + 1) - 2 * lumAt(x, y + 1) + lumAt(x + 1, y + 1);
      samples.push(Math.abs(v));
    }
  }
  if (!samples.length) return 0;
  samples.sort((a, b) => a - b);
  return (samples[samples.length >> 1] * 1.4826) / 6;
}

async function ensureDevice(): Promise<{ device: GpuDeviceLike; pipes: Record<string, GpuPipelineLike> } | null> {
  if (cachedDevice === false) return null;
  if (cachedDevice && cachedPipelines) return { device: cachedDevice, pipes: cachedPipelines };
  try {
    const nav = navigator as Navigator & { gpu?: GpuLike };
    if (!nav.gpu) {
      cachedDevice = false;
      return null;
    }
    const adapter = await nav.gpu.requestAdapter();
    if (!adapter) {
      cachedDevice = false;
      return null;
    }
    const device = await adapter.requestDevice();
    const mod = device.createShaderModule({ code: WGSL_SRC });
    const pipes: Record<string, GpuPipelineLike> = {};
    for (const entry of [
      "rgbaToLstar",
      "gaussH",
      "gaussV",
      "sobelMag",
      "rlRatio",
      "rlUpdate",
      "rlPredict",
      "computeDetailDelta",
      "combineAndReconstruct",
      "tonalPreGrade",
      "tonalPostGrade",
      "bilateralDenoise",
      "lanczosH",
      "lanczosV",
      "hslMixer",
      "colorMatchLab",
      "freqSeparation",
      "studioRelight",
      "depthBokeh",
      "lensWarp",
      "filmHalationBloom",
      "applyLut3d",
      "colorWheelsGrade",
      "applyLocalMasks",
    ]) {
      pipes[entry] = device.createComputePipeline({
        layout: "auto",
        compute: { module: mod, entryPoint: entry },
      });
    }
    cachedDevice = device;
    cachedPipelines = pipes;
    return { device, pipes };
  } catch {
    cachedDevice = false;
    return null;
  }
}

export async function runWebGpuFullGradeAndSharpen(
  rgba: Uint8ClampedArray,
  w: number,
  h: number,
  opts: PipelineOptions,
  subjectMask?: Float32Array | null,
  cacheKey?: string,
  depthMap?: Float32Array | null
): Promise<{ data: Uint8ClampedArray; meta: OpticalSharpenMeta } | null> {
  const mode = opts.deblur_mode ?? "off";
  if (mode === "motion" || mode === "ai") return null;

  const ctx = await ensureDevice();
  if (!ctx) return null;

  const n = w * h;
  const fBytes = n * 4;
  if (fBytes > 256 * 1024 * 1024) return null;

  const t0 = performance.now();
  const { device, pipes } = ctx;
  const noiseSigma = estimateQuickNoise(rgba, w, h);
  const bypass = new Set(opts.bypass_stages ?? []);

  const hasLens = !bypass.has("lens") && (Math.abs(opts.lens_distortion ?? 0) > 0.005 || Math.abs(opts.perspective_v ?? 0) > 0.005);
  const hasDenoise = !bypass.has("denoise") && ((opts.denoise_luma ?? 0) > 0.005 || (opts.denoise_chroma ?? 0) > 0.005);
  const hasPreGrade =
    (opts.defringe ?? 0) > 0.005 ||
    Math.abs(opts.temperature ?? 0) > 0.005 ||
    Math.abs(opts.tint ?? 0) > 0.005 ||
    (opts.dehaze ?? 0) > 0.005 ||
    Math.abs(opts.exposure ?? 0) > 0.005 ||
    Math.abs(opts.shadows ?? 0) > 0.005 ||
    Math.abs(opts.highlights ?? 0) > 0.005 ||
    Math.abs(opts.contrast ?? 0) > 0.005;
  const hasOptical =
    !bypass.has("sharpen") &&
    (mode === "auto" ||
      mode === "defocus" ||
      (opts.sharpen_amount ?? 0) > 0.005 ||
      (opts.micro_detail ?? 0) > 0.005 ||
      (opts.clarity ?? 0) > 0.005);
  const hasFreq = !bypass.has("freq") && ((opts.freq_skin_smooth ?? 0) > 0.005 || (opts.freq_texture_guard ?? 0) > 0.005);
  const hasRelight = !bypass.has("relight") && (opts.relight_strength ?? 0) > 0.005;
  const hasColorMatch = !bypass.has("color_match") && Boolean(opts.color_match_profile) && (opts.color_match_strength ?? 0) > 0.005;
  const hasHsl = !bypass.has("hsl") && Boolean(opts.hsl_adjust && opts.hsl_adjust.length >= 24 && opts.hsl_adjust.some((v) => Math.abs(v) > 0.005));
  const curveInfo = bypass.has("curve")
    ? { lut: new Float32Array(256), isIdentity: true }
    : buildToneCurveLut(opts.tone_curve);
  const curveR = bypass.has("curve") ? { lut: new Float32Array(256), isIdentity: true } : buildToneCurveLut(opts.tone_curve_r);
  const curveG = bypass.has("curve") ? { lut: new Float32Array(256), isIdentity: true } : buildToneCurveLut(opts.tone_curve_g);
  const curveB = bypass.has("curve") ? { lut: new Float32Array(256), isIdentity: true } : buildToneCurveLut(opts.tone_curve_b);
  const anyCurveActive = !curveInfo.isIdentity || !curveR.isIdentity || !curveG.isIdentity || !curveB.isIdentity;
  const effHalation = bypass.has("halation") ? 0 : Math.max(0, Math.min(1, opts.halation ?? 0));
  const effBloom = bypass.has("halation") ? 0 : Math.max(0, Math.min(1, opts.bloom ?? 0));
  const hasHalationBloom = effHalation > 0.005 || effBloom > 0.005;
  const hasLut3d =
    !bypass.has("lut3d") &&
    Boolean(opts.lut3d && opts.lut3d.size >= 2 && opts.lut3d.data.length === opts.lut3d.size ** 3 * 3) &&
    (opts.lut_strength ?? 0) > 0.005;
  const effSplitShSat = bypass.has("split_tone") ? 0 : (opts.split_shadow_sat ?? 0);
  const effSplitHiSat = bypass.has("split_tone") ? 0 : (opts.split_highlight_sat ?? 0);
  const effVignette = bypass.has("vignette") ? 0 : (opts.vignette ?? 0);
  const hasLocalMasks =
    !bypass.has("local_masks") &&
    Boolean(
      opts.local_masks &&
        opts.local_masks.some(
          (m) =>
            m.enabled &&
            (Math.abs(m.exposure) > 0.004 ||
              Math.abs(m.contrast) > 0.004 ||
              Math.abs(m.highlights) > 0.004 ||
              Math.abs(m.shadows) > 0.004 ||
              Math.abs(m.temperature) > 0.004 ||
              Math.abs(m.saturation) > 0.004)
        )
    );
  const wheelActive = (wh?: [number, number, number] | null) =>
    Boolean(wh && (Math.abs(wh[1] ?? 0) > 0.004 || Math.abs(wh[2] ?? 0) > 0.004));
  const hasColorWheels =
    !bypass.has("color_wheels") &&
    (wheelActive(opts.wheel_lift) || wheelActive(opts.wheel_gamma) || wheelActive(opts.wheel_gain));
  const hasPostGrade =
    Math.abs(opts.vibrance ?? 0) > 0.005 ||
    (opts.film_grain ?? 0) > 0.005 ||
    Math.abs(effVignette) > 0.005 ||
    effSplitShSat > 0.005 ||
    effSplitHiSat > 0.005 ||
    anyCurveActive;

  const toDestroy: GpuBufferLike[] = [];
  const mkParams = (rad: number, p0 = 0, p1 = 0, p2 = 0, p3 = 0) => {
    const ab = new ArrayBuffer(32);
    const uv = new Uint32Array(ab);
    const fv = new Float32Array(ab);
    uv[0] = w;
    uv[1] = h;
    new Int32Array(ab)[2] = rad;
    fv[4] = p0;
    fv[5] = p1;
    fv[6] = p2;
    fv[7] = p3;
    const buf = device.createBuffer({ size: 32, usage: USAGE_UNIFORM | USAGE_COPY_DST });
    device.queue.writeBuffer(buf, 0, new Uint8Array(ab));
    toDestroy.push(buf);
    return buf;
  };
  const mkStorage = (usage = USAGE_STORAGE | USAGE_COPY_SRC | USAGE_COPY_DST, size = fBytes) => {
    const b = device.createBuffer({ size, usage });
    toDestroy.push(b);
    return b;
  };
  const mkDataBuf = (src: ArrayBufferView, usage = USAGE_STORAGE | USAGE_COPY_DST) => {
    const b = device.createBuffer({ size: src.byteLength, usage });
    device.queue.writeBuffer(b, 0, src);
    toDestroy.push(b);
    return b;
  };

  try {
    device.pushErrorScope("validation");
    let rawInBuf: GpuBufferLike;
    if (cacheKey && residentInput && residentInput.key === cacheKey && residentInput.w === w && residentInput.h === h) {
      rawInBuf = residentInput.buf;
    } else {
      const u32Src = new Uint32Array(rgba.buffer, rgba.byteOffset, n);
      const uploaded = device.createBuffer({ size: u32Src.byteLength, usage: USAGE_STORAGE | USAGE_COPY_DST | USAGE_COPY_SRC });
      device.queue.writeBuffer(uploaded, 0, u32Src);
      if (cacheKey) {
        if (residentInput) {
          try { residentInput.buf.destroy(); } catch { /* ignore */ }
        }
        residentInput = { key: cacheKey, w, h, buf: uploaded };
      } else {
        toDestroy.push(uploaded);
      }
      rawInBuf = uploaded;
    }

    const wgX = Math.ceil(w / 16);
    const wgY = Math.ceil(h / 16);
    const enc = device.createCommandEncoder();

    const dispatch = (pipeName: string, bindings: GpuBufferLike[]) => {
      const p = pipes[pipeName];
      const bg = device.createBindGroup({
        layout: p.getBindGroupLayout(0),
        entries: bindings.map((resource, binding) => ({ binding, resource: { buffer: resource } })),
      });
      const pass = enc.beginComputePass();
      pass.setPipeline(p);
      pass.setBindGroup(0, bg);
      pass.dispatchWorkgroups(wgX, wgY);
      pass.end();
    };

    const mkGradeUniform = () => {
      const ab = new ArrayBuffer(96);
      const uv = new Uint32Array(ab);
      const fv = new Float32Array(ab);
      const [wbR, wbG, wbB] = computeWhiteBalanceGains(opts.temperature ?? 0, opts.tint ?? 0);
      const [atmR, atmG, atmB] = (opts.dehaze ?? 0) > 0.005 ? estimateAtmosphericLight(rgba, w, h) : [0.9, 0.9, 0.9];
      uv[0] = w;
      uv[1] = h;
      uv[2] = 0;
      uv[3] = 42;
      fv[4] = wbR;
      fv[5] = wbG;
      fv[6] = wbB;
      fv[7] = Math.max(0, Math.min(1, opts.defringe ?? 0));
      fv[8] = Math.abs(opts.exposure ?? 0) > 0.005 ? Math.pow(2, opts.exposure ?? 0) : 1;
      fv[9] = Math.max(-1, Math.min(1, opts.shadows ?? 0));
      fv[10] = Math.max(-1, Math.min(1, opts.highlights ?? 0));
      fv[11] = 1 + Math.max(-0.8, Math.min(0.8, opts.contrast ?? 0)) * 0.75;
      fv[12] = Math.max(0, Math.min(1, opts.dehaze ?? 0));
      fv[13] = atmR;
      fv[14] = atmG;
      fv[15] = atmB;
      fv[16] = Math.max(-1, Math.min(1, opts.vibrance ?? 0));
      fv[17] = Math.max(0, Math.min(1, opts.film_grain ?? 0)) * 0.04;
      fv[18] = Math.max(-1, Math.min(1, effVignette));
      fv[19] = anyCurveActive ? 1 : 0;
      fv[20] = opts.split_shadow_hue ?? 215;
      fv[21] = Math.max(0, Math.min(1, effSplitShSat));
      fv[22] = opts.split_highlight_hue ?? 38;
      fv[23] = Math.max(0, Math.min(1, effSplitHiSat));
      const b = device.createBuffer({ size: 96, usage: USAGE_UNIFORM | USAGE_COPY_DST });
      device.queue.writeBuffer(b, 0, new Uint8Array(ab));
      toDestroy.push(b);
      return b;
    };

    const gUni = hasPreGrade || hasPostGrade ? mkGradeUniform() : null;
    let curBuf: GpuBufferLike = rawInBuf;

    if (hasLens) {
      const lwOut = mkStorage(USAGE_STORAGE | USAGE_COPY_SRC | USAGE_COPY_DST);
      const ab = new ArrayBuffer(16);
      new Uint32Array(ab)[0] = w;
      new Uint32Array(ab)[1] = h;
      new Float32Array(ab)[2] = Math.max(-1, Math.min(1, opts.lens_distortion ?? 0));
      new Float32Array(ab)[3] = Math.max(-1, Math.min(1, opts.perspective_v ?? 0));
      const lwU = device.createBuffer({ size: 16, usage: USAGE_UNIFORM | USAGE_COPY_DST });
      device.queue.writeBuffer(lwU, 0, new Uint8Array(ab));
      toDestroy.push(lwU);
      dispatch("lensWarp", [lwU, curBuf, lwOut]);
      curBuf = lwOut;
    }

    if (hasDenoise) {
      const bdOut = mkStorage(USAGE_STORAGE | USAGE_COPY_SRC | USAGE_COPY_DST);
      const bdP = mkParams(2, Math.max(0, Math.min(1, opts.denoise_luma ?? 0)), Math.max(0, Math.min(1, opts.denoise_chroma ?? 0)));
      dispatch("bilateralDenoise", [bdP, curBuf, bdOut]);
      curBuf = bdOut;
    }

    if (hasPreGrade && gUni) {
      const preOut = mkStorage(USAGE_STORAGE | USAGE_COPY_SRC | USAGE_COPY_DST);
      dispatch("tonalPreGrade", [gUni, curBuf, preOut]);
      curBuf = preOut;
    }

    if (hasLocalMasks && opts.local_masks) {
      const activeMasks = opts.local_masks
        .filter(
          (m) =>
            m.enabled &&
            (Math.abs(m.exposure) > 0.004 ||
              Math.abs(m.contrast) > 0.004 ||
              Math.abs(m.highlights) > 0.004 ||
              Math.abs(m.shadows) > 0.004 ||
              Math.abs(m.temperature) > 0.004 ||
              Math.abs(m.saturation) > 0.004)
        )
        .slice(0, 4);
      if (activeMasks.length > 0) {
        const lmOut = mkStorage(USAGE_STORAGE | USAGE_COPY_SRC | USAGE_COPY_DST);
        const packed = new Float32Array(activeMasks.length * 16);
        activeMasks.forEach((m, idx) => {
          const b = idx * 16;
          const ang = ((m.angle ?? 0) * Math.PI) / 180;
          packed[b] = m.kind === "linear" ? 1 : 0;
          packed[b + 1] = m.invert ? 1 : 0;
          packed[b + 2] = m.x;
          packed[b + 3] = m.y;
          packed[b + 4] = m.rx;
          packed[b + 5] = m.ry;
          packed[b + 6] = Math.cos(ang);
          packed[b + 7] = Math.sin(ang);
          packed[b + 8] = m.feather ?? 0.55;
          packed[b + 9] = m.exposure ?? 0;
          packed[b + 10] = m.contrast ?? 0;
          packed[b + 11] = m.highlights ?? 0;
          packed[b + 12] = m.shadows ?? 0;
          packed[b + 13] = m.temperature ?? 0;
          packed[b + 14] = m.saturation ?? 0;
          packed[b + 15] = 0;
        });
        const lmDataBuf = mkDataBuf(packed);
        const ab = new ArrayBuffer(16);
        new Uint32Array(ab)[0] = w;
        new Uint32Array(ab)[1] = h;
        new Uint32Array(ab)[2] = activeMasks.length;
        new Uint32Array(ab)[3] = 0;
        const lmU = device.createBuffer({ size: 16, usage: USAGE_UNIFORM | USAGE_COPY_DST });
        device.queue.writeBuffer(lmU, 0, new Uint8Array(ab));
        toDestroy.push(lmU);
        dispatch("applyLocalMasks", [lmU, curBuf, lmDataBuf, lmOut]);
        curBuf = lmOut;
      }
    }

    let deblurApplied: "off" | "auto" | "defocus" = "off";
    let estRadius = 0;

    if (hasOptical) {
      const rgbaOutBuf = mkStorage(USAGE_STORAGE | USAGE_COPY_SRC | USAGE_COPY_DST);
      const lRef = mkStorage();
      const lEst = mkStorage();
      const lPrev = mkStorage();
      const lPred = mkStorage();
      const lTmp = mkStorage();
      const lConv = mkStorage();
      const lRel = mkStorage();
      const lUpd = mkStorage();
      const gradBuf = mkStorage();
      const deltaBuf = mkStorage();
      const gFine = mkStorage();
      const gMed = mkStorage();
      const gBroad = mkStorage();
      const subjArr = subjectMask && subjectMask.length === n ? subjectMask : new Float32Array(1);
      const subjBuf = mkDataBuf(subjArr);

      const runGauss = (src: GpuBufferLike, dst: GpuBufferLike, sigma: number) => {
        const { kernel, rad } = makeGaussianKernel1D(sigma);
        const kBuf = mkDataBuf(kernel);
        const gp = mkParams(rad);
        dispatch("gaussH", [gp, src, kBuf, lTmp]);
        dispatch("gaussV", [gp, lTmp, kBuf, dst]);
      };

      const pBase = mkParams(0);
      dispatch("rgbaToLstar", [pBase, curBuf, lRef]);
      dispatch("sobelMag", [pBase, lRef, gradBuf]);
      enc.copyBufferToBuffer(lRef, 0, lEst, 0, fBytes);
      enc.copyBufferToBuffer(lRef, 0, lPrev, 0, fBytes);

      if (mode === "auto" || mode === "defocus") {
        deblurApplied = mode;
        estRadius = mode === "defocus" ? Math.max(0.4, Math.min(4.0, opts.deblur_radius ?? 1.4)) : 1.15;
        const nIter =
          mode === "defocus"
            ? Math.max(3, Math.min(10, opts.deblur_iterations ?? 7))
            : noiseSigma > 0.025
            ? 3
            : noiseSigma > 0.012
            ? 4
            : 6;
        const damp = Math.max(0, Math.min(0.03, noiseSigma * 1.4));
        const { kernel, rad } = makeGaussianKernel1D(estRadius);
        const kBuf = mkDataBuf(kernel);
        const gp = mkParams(rad);
        const rp = mkParams(0, damp);
        for (let it = 0; it < nIter; it++) {
          if (it > 0) {
            const beta = Math.min(0.72, it / (it + 1.8));
            const pp = mkParams(0, beta);
            dispatch("rlPredict", [pp, lEst, lPrev, lPred]);
          } else {
            enc.copyBufferToBuffer(lEst, 0, lPred, 0, fBytes);
          }
          dispatch("gaussH", [gp, lPred, kBuf, lTmp]);
          dispatch("gaussV", [gp, lTmp, kBuf, lConv]);
          dispatch("rlRatio", [rp, lRef, lConv, lRel]);
          dispatch("gaussH", [gp, lRel, kBuf, lTmp]);
          dispatch("gaussV", [gp, lTmp, kBuf, lUpd]);
          enc.copyBufferToBuffer(lEst, 0, lPrev, 0, fBytes);
          dispatch("rlUpdate", [pBase, lPred, lUpd, lEst]);
        }
      }

      runGauss(lEst, gFine, 0.72);
      runGauss(lEst, gMed, Math.max(0.4, Math.min(3.0, opts.sharpen_radius ?? 1.1)));
      runGauss(lEst, gBroad, 5.2);

      const edgeThresh = Math.max((opts.edge_masking ?? 0.015) * 2.2, noiseSigma * 8.5);
      const edgeSpan = Math.max(0.045, edgeThresh * 1.1);
      const haloStr = deblurApplied === "off" ? (opts.halo_guard ?? 0.9) : (opts.halo_guard ?? 0.9) * 0.35;
      const cParams = mkParams(
        0,
        Math.max(0, opts.micro_detail ?? 0) * 1.15,
        Math.max(0, opts.sharpen_amount ?? 0),
        Math.max(0, opts.clarity ?? 0) * 0.42,
        haloStr
      );
      const extraBuf = device.createBuffer({ size: 16, usage: USAGE_UNIFORM | USAGE_COPY_DST });
      device.queue.writeBuffer(
        extraBuf,
        0,
        new Float32Array([
          edgeThresh,
          edgeSpan,
          subjectMask && subjectMask.length === n ? 1.0 : 0.0,
          deblurApplied === "off" ? 0.0 : 1.0,
        ])
      );
      toDestroy.push(extraBuf);
      dispatch("computeDetailDelta", [cParams, lEst, gFine, gMed, gBroad, gradBuf, deltaBuf, extraBuf]);
      dispatch("combineAndReconstruct", [cParams, curBuf, lRef, lEst, gradBuf, deltaBuf, subjBuf, rgbaOutBuf, extraBuf]);
      curBuf = rgbaOutBuf;
    }

    if (hasFreq) {
      const fsOut = mkStorage(USAGE_STORAGE | USAGE_COPY_SRC | USAGE_COPY_DST);
      const fsP = mkParams(2, Math.max(0, Math.min(1, opts.freq_skin_smooth ?? 0)), Math.max(0, Math.min(1, opts.freq_texture_guard ?? 0)));
      dispatch("freqSeparation", [fsP, curBuf, fsOut]);
      curBuf = fsOut;
    }

    if (hasRelight) {
      const rlOut = mkStorage(USAGE_STORAGE | USAGE_COPY_SRC | USAGE_COPY_DST);
      const hasD = Boolean(depthMap && depthMap.length === n);
      const dBuf = mkDataBuf(hasD ? depthMap! : new Float32Array(1));
      const ab = new ArrayBuffer(32);
      const uv = new Uint32Array(ab);
      const fv = new Float32Array(ab);
      uv[0] = w; uv[1] = h; uv[2] = hasD ? 1 : 0; uv[3] = 0;
      fv[4] = opts.relight_x ?? 0.45;
      fv[5] = opts.relight_y ?? -0.45;
      fv[6] = Math.max(0, Math.min(1, opts.relight_strength ?? 0));
      fv[7] = Math.max(-1, Math.min(1, opts.relight_warmth ?? 0.25));
      const rlU = device.createBuffer({ size: 32, usage: USAGE_UNIFORM | USAGE_COPY_DST });
      device.queue.writeBuffer(rlU, 0, new Uint8Array(ab));
      toDestroy.push(rlU);
      dispatch("studioRelight", [rlU, curBuf, dBuf, rlOut]);
      curBuf = rlOut;
    }

    if (hasColorMatch && opts.color_match_profile) {
      const srcProf = computeLabStatsFromRgba(rgba, w, h);
      const refProf = opts.color_match_profile;
      const mat =
        refProf.cov && refProf.cov.length === 9
          ? computeMklMatrix3x3(srcProf.cov, refProf.cov)
          : [
              Math.max(0.45, Math.min(2.2, refProf.std[0] / Math.max(1, srcProf.std[0]))), 0, 0,
              0, Math.max(0.45, Math.min(2.2, refProf.std[1] / Math.max(1, srcProf.std[1]))), 0,
              0, 0, Math.max(0.45, Math.min(2.2, refProf.std[2] / Math.max(1, srcProf.std[2]))),
            ];
      const cmOut = mkStorage(USAGE_STORAGE | USAGE_COPY_SRC | USAGE_COPY_DST);
      const ab = new ArrayBuffer(96);
      const uv = new Uint32Array(ab);
      const fv = new Float32Array(ab);
      uv[0] = w; uv[1] = h; uv[2] = 0; uv[3] = 0;
      fv[4] = srcProf.mean[0]; fv[5] = srcProf.mean[1]; fv[6] = srcProf.mean[2];
      fv[7] = Math.max(0, Math.min(1, opts.color_match_strength ?? 0));
      fv[8] = refProf.mean[0]; fv[9] = refProf.mean[1]; fv[10] = refProf.mean[2]; fv[11] = 0;
      fv[12] = mat[0]; fv[13] = mat[1]; fv[14] = mat[2]; fv[15] = 0;
      fv[16] = mat[3]; fv[17] = mat[4]; fv[18] = mat[5]; fv[19] = 0;
      fv[20] = mat[6]; fv[21] = mat[7]; fv[22] = mat[8]; fv[23] = 0;
      const cmU = device.createBuffer({ size: 96, usage: USAGE_UNIFORM | USAGE_COPY_DST });
      device.queue.writeBuffer(cmU, 0, new Uint8Array(ab));
      toDestroy.push(cmU);
      dispatch("colorMatchLab", [cmU, curBuf, cmOut]);
      curBuf = cmOut;
    }

    if (hasHsl && opts.hsl_adjust) {
      const hmOut = mkStorage(USAGE_STORAGE | USAGE_COPY_SRC | USAGE_COPY_DST);
      const bands = new Float32Array(24);
      for (let i = 0; i < 24; i++) bands[i] = opts.hsl_adjust[i] ?? 0;
      const bBuf = mkDataBuf(bands);
      dispatch("hslMixer", [mkParams(0), curBuf, hmOut, bBuf]);
      curBuf = hmOut;
    }

    if (hasPostGrade && gUni) {
      const postOut = mkStorage(USAGE_STORAGE | USAGE_COPY_SRC | USAGE_COPY_DST);
      const packedLut = new Float32Array(1024);
      const fillIdentity = (off: number) => {
        for (let k = 0; k < 256; k++) packedLut[off + k] = k / 255;
      };
      if (curveInfo.isIdentity) fillIdentity(0); else packedLut.set(curveInfo.lut, 0);
      if (curveR.isIdentity) fillIdentity(256); else packedLut.set(curveR.lut, 256);
      if (curveG.isIdentity) fillIdentity(512); else packedLut.set(curveG.lut, 512);
      if (curveB.isIdentity) fillIdentity(768); else packedLut.set(curveB.lut, 768);
      const lutBuf = mkDataBuf(packedLut);
      dispatch("tonalPostGrade", [gUni, curBuf, postOut, lutBuf]);
      curBuf = postOut;
    }

    if (hasColorWheels) {
      const cwOut = mkStorage(USAGE_STORAGE | USAGE_COPY_SRC | USAGE_COPY_DST);
      const dLift = wheelToRgbDelta(opts.wheel_lift, 0.24, 0.24);
      const dGamma = wheelToRgbDelta(opts.wheel_gamma, 0.55, 0.65);
      const dGain = wheelToRgbDelta(opts.wheel_gain, 0.35, 0.42);
      const ab = new ArrayBuffer(64);
      const uv = new Uint32Array(ab);
      const fv = new Float32Array(ab);
      uv[0] = w; uv[1] = h; uv[2] = 0; uv[3] = 0;
      fv[4] = dLift[0]; fv[5] = dLift[1]; fv[6] = dLift[2]; fv[7] = 0;
      fv[8] = dGamma[0]; fv[9] = dGamma[1]; fv[10] = dGamma[2]; fv[11] = 0;
      fv[12] = dGain[0]; fv[13] = dGain[1]; fv[14] = dGain[2]; fv[15] = 0;
      const cwU = device.createBuffer({ size: 64, usage: USAGE_UNIFORM | USAGE_COPY_DST });
      device.queue.writeBuffer(cwU, 0, new Uint8Array(ab));
      toDestroy.push(cwU);
      dispatch("colorWheelsGrade", [cwU, curBuf, cwOut]);
      curBuf = cwOut;
    }

    if (hasLut3d && opts.lut3d) {
      const ltOut = mkStorage(USAGE_STORAGE | USAGE_COPY_SRC | USAGE_COPY_DST);
      const ltData = mkDataBuf(new Float32Array(opts.lut3d.data));
      const ab = new ArrayBuffer(16);
      new Uint32Array(ab)[0] = w;
      new Uint32Array(ab)[1] = h;
      new Uint32Array(ab)[2] = opts.lut3d.size;
      new Float32Array(ab)[3] = Math.max(0, Math.min(1, opts.lut_strength ?? 0));
      const ltU = device.createBuffer({ size: 16, usage: USAGE_UNIFORM | USAGE_COPY_DST });
      device.queue.writeBuffer(ltU, 0, new Uint8Array(ab));
      toDestroy.push(ltU);
      dispatch("applyLut3d", [ltU, curBuf, ltData, ltOut]);
      curBuf = ltOut;
    }

    if (hasHalationBloom) {
      const hbOut = mkStorage(USAGE_STORAGE | USAGE_COPY_SRC | USAGE_COPY_DST);
      const ab = new ArrayBuffer(16);
      new Uint32Array(ab)[0] = w;
      new Uint32Array(ab)[1] = h;
      new Float32Array(ab)[2] = effHalation;
      new Float32Array(ab)[3] = effBloom;
      const hbU = device.createBuffer({ size: 16, usage: USAGE_UNIFORM | USAGE_COPY_DST });
      device.queue.writeBuffer(hbU, 0, new Uint8Array(ab));
      toDestroy.push(hbU);
      dispatch("filmHalationBloom", [hbU, curBuf, hbOut]);
      curBuf = hbOut;
    }

    const readback = device.createBuffer({ size: fBytes, usage: USAGE_MAP_READ | USAGE_COPY_DST });
    toDestroy.push(readback);
    enc.copyBufferToBuffer(curBuf, 0, readback, 0, fBytes);
    device.queue.submit([enc.finish()]);
    const valErr = await device.popErrorScope();
    if (valErr) return null;

    await readback.mapAsync(MAP_MODE_READ);
    const outCopy = new Uint8ClampedArray(readback.getMappedRange().slice(0));
    readback.unmap();

    let inOpaque = 0, outOpaque = 0;
    const checkStep = Math.max(1, Math.floor(n / 256));
    for (let p = 0; p < n; p += checkStep) {
      if (rgba[p * 4 + 3] > 16) inOpaque++;
      if (outCopy[p * 4 + 3] > 16) outOpaque++;
    }
    if (inOpaque > 0 && outOpaque === 0) return null;

    return {
      data: outCopy,
      meta: {
        deblurApplied,
        estimatedBlurRadius: estRadius,
        noiseSigma: Math.round(noiseSigma * 100000) / 100000,
        elapsedMs: Math.round((performance.now() - t0) * 10) / 10,
        backend: "webgpu-wgsl",
      },
    };
  } catch {
    return null;
  } finally {
    for (const b of toDestroy) {
      try { b.destroy(); } catch { /* ignore */ }
    }
  }
}

export async function runWebGpuOpticalSharpen(
  rgba: Uint8ClampedArray,
  w: number,
  h: number,
  opts: PipelineOptions,
  subjectMask?: Float32Array | null
): Promise<{ data: Uint8ClampedArray; meta: OpticalSharpenMeta } | null> {
  return runWebGpuFullGradeAndSharpen(rgba, w, h, opts, subjectMask);
}

function lanczos3Weight(x: number): number {
  const ax = Math.abs(x);
  if (ax < 1e-5) return 1;
  if (ax >= 3) return 0;
  const px = Math.PI * ax;
  const px3 = px / 3;
  return (Math.sin(px) / px) * (Math.sin(px3) / px3);
}

function resizeLanczosCpu(src: Uint8ClampedArray, srcW: number, srcH: number, dstW: number, dstH: number): Uint8ClampedArray {
  const tmp = new Float32Array(dstW * srcH * 4);
  const scaleX = Math.max(1, srcW / Math.max(1, dstW));
  const supX = 3 * scaleX;
  for (let x = 0; x < dstW; x++) {
    const center = (x + 0.5) * (srcW / Math.max(1, dstW)) - 0.5;
    const s0 = Math.floor(center - supX);
    const s1 = Math.ceil(center + supX);
    const weights: number[] = [];
    const idxs: number[] = [];
    let wSum = 0;
    for (let sx = s0; sx <= s1; sx++) {
      const w = lanczos3Weight((sx - center) / scaleX);
      if (w === 0) continue;
      weights.push(w);
      idxs.push(Math.max(0, Math.min(srcW - 1, sx)));
      wSum += w;
    }
    const invW = Math.abs(wSum) > 1e-6 ? 1 / wSum : 1;
    for (let y = 0; y < srcH; y++) {
      let r = 0, g = 0, b = 0, a = 0;
      const rowOff = y * srcW;
      for (let k = 0; k < idxs.length; k++) {
        const si = (rowOff + idxs[k]) * 4;
        const wk = weights[k];
        const pa = src[si + 3] / 255;
        r += (src[si] / 255) * pa * wk;
        g += (src[si + 1] / 255) * pa * wk;
        b += (src[si + 2] / 255) * pa * wk;
        a += pa * wk;
      }
      const di = (y * dstW + x) * 4;
      tmp[di] = r * invW;
      tmp[di + 1] = g * invW;
      tmp[di + 2] = b * invW;
      tmp[di + 3] = a * invW;
    }
  }
  const out = new Uint8ClampedArray(dstW * dstH * 4);
  const scaleY = Math.max(1, srcH / Math.max(1, dstH));
  const supY = 3 * scaleY;
  for (let y = 0; y < dstH; y++) {
    const center = (y + 0.5) * (srcH / Math.max(1, dstH)) - 0.5;
    const s0 = Math.floor(center - supY);
    const s1 = Math.ceil(center + supY);
    const weights: number[] = [];
    const idxs: number[] = [];
    let wSum = 0;
    for (let sy = s0; sy <= s1; sy++) {
      const w = lanczos3Weight((sy - center) / scaleY);
      if (w === 0) continue;
      weights.push(w);
      idxs.push(Math.max(0, Math.min(srcH - 1, sy)));
      wSum += w;
    }
    const invW = Math.abs(wSum) > 1e-6 ? 1 / wSum : 1;
    for (let x = 0; x < dstW; x++) {
      let r = 0, g = 0, b = 0, a = 0;
      for (let k = 0; k < idxs.length; k++) {
        const si = (idxs[k] * dstW + x) * 4;
        const wk = weights[k];
        r += tmp[si] * wk;
        g += tmp[si + 1] * wk;
        b += tmp[si + 2] * wk;
        a += tmp[si + 3] * wk;
      }
      const ao = Math.max(0, Math.min(1, a * invW));
      const di = (y * dstW + x) * 4;
      if (ao > 1e-4) {
        out[di] = Math.round(Math.max(0, Math.min(1, (r * invW) / ao)) * 255);
        out[di + 1] = Math.round(Math.max(0, Math.min(1, (g * invW) / ao)) * 255);
        out[di + 2] = Math.round(Math.max(0, Math.min(1, (b * invW) / ao)) * 255);
      }
      out[di + 3] = Math.round(ao * 255);
    }
  }
  return out;
}

export async function resizeCanvasLanczos(
  src: HTMLCanvasElement,
  targetW: number,
  targetH: number
): Promise<HTMLCanvasElement> {
  const srcW = src.width;
  const srcH = src.height;
  const dstW = Math.max(1, Math.round(targetW));
  const dstH = Math.max(1, Math.round(targetH));
  if (srcW === dstW && srcH === dstH) {
    const same = document.createElement("canvas");
    same.width = dstW;
    same.height = dstH;
    same.getContext("2d")!.drawImage(src, 0, 0);
    return same;
  }

  const srcData = src.getContext("2d")!.getImageData(0, 0, srcW, srcH).data;
  const outCv = document.createElement("canvas");
  outCv.width = dstW;
  outCv.height = dstH;
  const oCtx = outCv.getContext("2d")!;

  const ctx = await ensureDevice();
  const midBytes = dstW * srcH * 4;
  const dstBytes = dstW * dstH * 4;
  if (ctx && midBytes <= 200 * 1024 * 1024 && dstBytes <= 200 * 1024 * 1024) {
    const { device, pipes } = ctx;
    const toDestroy: GpuBufferLike[] = [];
    try {
      device.pushErrorScope("validation");
      const u32Src = new Uint32Array(srcData.buffer, srcData.byteOffset, srcW * srcH);
      const inBuf = device.createBuffer({ size: u32Src.byteLength, usage: USAGE_STORAGE | USAGE_COPY_DST });
      device.queue.writeBuffer(inBuf, 0, u32Src);
      const midBuf = device.createBuffer({ size: midBytes, usage: USAGE_STORAGE | USAGE_COPY_SRC | USAGE_COPY_DST });
      const outBuf = device.createBuffer({ size: dstBytes, usage: USAGE_STORAGE | USAGE_COPY_SRC });
      const readBuf = device.createBuffer({ size: dstBytes, usage: USAGE_MAP_READ | USAGE_COPY_DST });
      const uniBuf = device.createBuffer({ size: 16, usage: USAGE_UNIFORM | USAGE_COPY_DST });
      device.queue.writeBuffer(uniBuf, 0, new Uint32Array([srcW, srcH, dstW, dstH]));
      toDestroy.push(inBuf, midBuf, outBuf, readBuf, uniBuf);

      const enc = device.createCommandEncoder();
      const bgH = device.createBindGroup({
        layout: pipes.lanczosH.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: uniBuf } },
          { binding: 1, resource: { buffer: inBuf } },
          { binding: 2, resource: { buffer: midBuf } },
        ],
      });
      const pH = enc.beginComputePass();
      pH.setPipeline(pipes.lanczosH);
      pH.setBindGroup(0, bgH);
      pH.dispatchWorkgroups(Math.ceil(dstW / 16), Math.ceil(srcH / 16));
      pH.end();

      const bgV = device.createBindGroup({
        layout: pipes.lanczosV.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: uniBuf } },
          { binding: 1, resource: { buffer: midBuf } },
          { binding: 2, resource: { buffer: outBuf } },
        ],
      });
      const pV = enc.beginComputePass();
      pV.setPipeline(pipes.lanczosV);
      pV.setBindGroup(0, bgV);
      pV.dispatchWorkgroups(Math.ceil(dstW / 16), Math.ceil(dstH / 16));
      pV.end();

      enc.copyBufferToBuffer(outBuf, 0, readBuf, 0, dstBytes);
      device.queue.submit([enc.finish()]);
      const valErr = await device.popErrorScope();
      if (!valErr) {
        await readBuf.mapAsync(MAP_MODE_READ);
        const resBytes = new Uint8ClampedArray(readBuf.getMappedRange().slice(0));
        readBuf.unmap();
        oCtx.putImageData(new ImageData(resBytes, dstW, dstH), 0, 0);
        return outCv;
      }
    } catch {
      // fall through to CPU Lanczos-3
    } finally {
      for (const b of toDestroy) {
        try { b.destroy(); } catch { /* ignore */ }
      }
    }
  }

  const cpuBytes = resizeLanczosCpu(srcData, srcW, srcH, dstW, dstH);
  const imgData = oCtx.createImageData(dstW, dstH);
  imgData.data.set(cpuBytes);
  oCtx.putImageData(imgData, 0, 0);
  return outCv;
}

function srgbToLinJs(c: number): number {
  return c <= 0.04045 ? c / 12.92 : Math.pow((c + 0.055) / 1.055, 2.4);
}
function labFJs(t: number): number {
  return t > 0.008856 ? Math.cbrt(t) : 7.787 * t + 16 / 116;
}
// Exact 3x3 symmetric Jacobi eigendecomposition & matrix power helper
function symEigen3x3(m: number[]): { vals: [number, number, number]; vecs: number[] } {
  const a = [m[0], m[1], m[2], m[3], m[4], m[5], m[6], m[7], m[8]];
  a[1] = a[3] = 0.5 * (a[1] + a[3]);
  a[2] = a[6] = 0.5 * (a[2] + a[6]);
  a[5] = a[7] = 0.5 * (a[5] + a[7]);
  const v = [1, 0, 0, 0, 1, 0, 0, 0, 1];
  for (let iter = 0; iter < 24; iter++) {
    let p = 0, q = 1, maxOff = Math.abs(a[1]);
    if (Math.abs(a[2]) > maxOff) { p = 0; q = 2; maxOff = Math.abs(a[2]); }
    if (Math.abs(a[5]) > maxOff) { p = 1; q = 2; maxOff = Math.abs(a[5]); }
    if (maxOff < 1e-8) break;
    const app = a[p * 3 + p];
    const aqq = a[q * 3 + q];
    const apq = a[p * 3 + q];
    const phi = 0.5 * Math.atan2(2 * apq, aqq - app);
    const c = Math.cos(phi);
    const s = Math.sin(phi);
    for (let r = 0; r < 3; r++) {
      if (r !== p && r !== q) {
        const arp = a[r * 3 + p];
        const arq = a[r * 3 + q];
        a[r * 3 + p] = a[p * 3 + r] = c * arp - s * arq;
        a[r * 3 + q] = a[q * 3 + r] = s * arp + c * arq;
      }
    }
    a[p * 3 + p] = c * c * app - 2 * s * c * apq + s * s * aqq;
    a[q * 3 + q] = s * s * app + 2 * s * c * apq + c * c * aqq;
    a[p * 3 + q] = a[q * 3 + p] = 0;
    for (let r = 0; r < 3; r++) {
      const vrp = v[r * 3 + p];
      const vrq = v[r * 3 + q];
      v[r * 3 + p] = c * vrp - s * vrq;
      v[r * 3 + q] = s * vrp + c * vrq;
    }
  }
  return { vals: [a[0], a[4], a[8]], vecs: v };
}

function mulMat3(A: number[], B: number[]): number[] {
  const C = new Array<number>(9).fill(0);
  for (let i = 0; i < 3; i++) {
    for (let j = 0; j < 3; j++) {
      C[i * 3 + j] =
        A[i * 3 + 0] * B[0 * 3 + j] +
        A[i * 3 + 1] * B[1 * 3 + j] +
        A[i * 3 + 2] * B[2 * 3 + j];
    }
  }
  return C;
}

function symMatPower3(M: number[], power: number, eigFloor = 0.25): number[] {
  const { vals, vecs } = symEigen3x3(M);
  const pv = [
    Math.pow(Math.max(eigFloor, vals[0]), power),
    Math.pow(Math.max(eigFloor, vals[1]), power),
    Math.pow(Math.max(eigFloor, vals[2]), power),
  ];
  const out = new Array<number>(9).fill(0);
  for (let i = 0; i < 3; i++) {
    for (let j = 0; j < 3; j++) {
      out[i * 3 + j] =
        vecs[i * 3 + 0] * pv[0] * vecs[j * 3 + 0] +
        vecs[i * 3 + 1] * pv[1] * vecs[j * 3 + 1] +
        vecs[i * 3 + 2] * pv[2] * vecs[j * 3 + 2];
    }
  }
  return out;
}

function computeMklMatrix3x3(covSrc: number[], covRef: number[]): number[] {
  const reg = (m: number[]) => [
    m[0] + 1.0, m[1], m[2],
    m[3], m[4] + 1.0, m[5],
    m[6], m[7], m[8] + 1.0,
  ];
  const cs = reg(covSrc);
  const cr = reg(covRef);
  const csSqrt = symMatPower3(cs, 0.5, 0.25);
  const csInvSqrt = symMatPower3(cs, -0.5, 0.25);
  const mid = mulMat3(mulMat3(csSqrt, cr), csSqrt);
  const midSqrt = symMatPower3(mid, 0.5, 0.25);
  const t = mulMat3(mulMat3(csInvSqrt, midSqrt), csInvSqrt);
  return t.map((x) => (Number.isFinite(x) ? Math.max(-2.2, Math.min(2.2, x)) : 0));
}

function computeLabStatsFromRgba(
  rgba: Uint8ClampedArray,
  w: number,
  h: number
): { mean: [number, number, number]; std: [number, number, number]; cov: number[] } {
  const step = Math.max(1, Math.floor(Math.sqrt((w * h) / 4096)));
  const ls: number[] = [];
  const as: number[] = [];
  const bs: number[] = [];
  let sL = 0, sA = 0, sB = 0;
  for (let y = 0; y < h; y += step) {
    for (let x = 0; x < w; x += step) {
      const i = (y * w + x) * 4;
      if (rgba[i + 3] < 200) continue;
      const r = srgbToLinJs(rgba[i] / 255);
      const g = srgbToLinJs(rgba[i + 1] / 255);
      const b = srgbToLinJs(rgba[i + 2] / 255);
      const X = (0.4124564 * r + 0.3575761 * g + 0.1804375 * b) / 0.95047;
      const Y = 0.2126729 * r + 0.7151522 * g + 0.072175 * b;
      const Z = (0.0193339 * r + 0.119192 * g + 0.9503041 * b) / 1.08883;
      const fx = labFJs(X), fy = labFJs(Y), fz = labFJs(Z);
      const L = 116 * fy - 16, A = 500 * (fx - fy), B = 200 * (fy - fz);
      ls.push(L); as.push(A); bs.push(B);
      sL += L; sA += A; sB += B;
    }
  }
  const cnt = ls.length;
  if (!cnt) {
    return { mean: [50, 0, 0], std: [20, 10, 10], cov: [400, 0, 0, 0, 100, 0, 0, 0, 100] };
  }
  const mL = sL / cnt, mA = sA / cnt, mB = sB / cnt;
  let cLL = 0, cLA = 0, cLB = 0, cAA = 0, cAB = 0, cBB = 0;
  for (let i = 0; i < cnt; i++) {
    const dL = ls[i] - mL;
    const dA = as[i] - mA;
    const dB = bs[i] - mB;
    cLL += dL * dL; cLA += dL * dA; cLB += dL * dB;
    cAA += dA * dA; cAB += dA * dB; cBB += dB * dB;
  }
  const inv = 1 / Math.max(1, cnt - 1);
  const r2 = (v: number) => Math.round(v * 100) / 100;
  const r3 = (v: number) => Math.round(v * 1000) / 1000;
  return {
    mean: [r2(mL), r2(mA), r2(mB)],
    std: [
      r2(Math.max(1, Math.sqrt(Math.max(0, cLL * inv)))),
      r2(Math.max(1, Math.sqrt(Math.max(0, cAA * inv)))),
      r2(Math.max(1, Math.sqrt(Math.max(0, cBB * inv)))),
    ],
    cov: [
      r3(cLL * inv + 0.01), r3(cLA * inv), r3(cLB * inv),
      r3(cLA * inv), r3(cAA * inv + 0.01), r3(cAB * inv),
      r3(cLB * inv), r3(cAB * inv), r3(cBB * inv + 0.01),
    ],
  };
}

export function computeCanvasLabProfile(source: HTMLImageElement | HTMLCanvasElement, name: string): ColorMatchProfile {
  const sw = source instanceof HTMLImageElement ? source.naturalWidth : source.width;
  const sh = source instanceof HTMLImageElement ? source.naturalHeight : source.height;
  const sc = Math.min(1, 256 / Math.max(1, Math.max(sw, sh)));
  const pw = Math.max(8, Math.round(sw * sc));
  const ph = Math.max(8, Math.round(sh * sc));
  const cv = document.createElement("canvas");
  cv.width = pw; cv.height = ph;
  cv.getContext("2d")!.drawImage(source, 0, 0, pw, ph);
  const stats = computeLabStatsFromRgba(cv.getContext("2d")!.getImageData(0, 0, pw, ph).data, pw, ph);
  return { name, mean: stats.mean, std: stats.std, cov: stats.cov };
}

export async function runWebGpuDepthBokeh(
  canvas: HTMLCanvasElement,
  depthMap: Float32Array,
  focusDepth: number,
  aperture: number
): Promise<boolean> {
  const w = canvas.width;
  const h = canvas.height;
  const n = w * h;
  if (depthMap.length !== n || aperture <= 0.005) return false;
  const ctx2d = canvas.getContext("2d")!;
  const id = ctx2d.getImageData(0, 0, w, h);
  const ctx = await ensureDevice();
  if (ctx && n * 4 <= 200 * 1024 * 1024) {
    const { device, pipes } = ctx;
    const toDestroy: GpuBufferLike[] = [];
    try {
      device.pushErrorScope("validation");
      const u32 = new Uint32Array(id.data.buffer, id.data.byteOffset, n);
      const inBuf = device.createBuffer({ size: u32.byteLength, usage: USAGE_STORAGE | USAGE_COPY_DST });
      device.queue.writeBuffer(inBuf, 0, u32);
      const dBuf = device.createBuffer({ size: depthMap.byteLength, usage: USAGE_STORAGE | USAGE_COPY_DST });
      device.queue.writeBuffer(dBuf, 0, depthMap);
      const outBuf = device.createBuffer({ size: u32.byteLength, usage: USAGE_STORAGE | USAGE_COPY_SRC });
      const readBuf = device.createBuffer({ size: u32.byteLength, usage: USAGE_MAP_READ | USAGE_COPY_DST });
      const ab = new ArrayBuffer(16);
      new Uint32Array(ab)[0] = w;
      new Uint32Array(ab)[1] = h;
      new Float32Array(ab)[2] = Math.max(0, Math.min(1, focusDepth));
      new Float32Array(ab)[3] = Math.max(0, Math.min(1, aperture));
      const uBuf = device.createBuffer({ size: 16, usage: USAGE_UNIFORM | USAGE_COPY_DST });
      device.queue.writeBuffer(uBuf, 0, new Uint8Array(ab));
      toDestroy.push(inBuf, dBuf, outBuf, readBuf, uBuf);

      const enc = device.createCommandEncoder();
      const bg = device.createBindGroup({
        layout: pipes.depthBokeh.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: uBuf } },
          { binding: 1, resource: { buffer: inBuf } },
          { binding: 2, resource: { buffer: dBuf } },
          { binding: 3, resource: { buffer: outBuf } },
        ],
      });
      const pass = enc.beginComputePass();
      pass.setPipeline(pipes.depthBokeh);
      pass.setBindGroup(0, bg);
      pass.dispatchWorkgroups(Math.ceil(w / 16), Math.ceil(h / 16));
      pass.end();
      enc.copyBufferToBuffer(outBuf, 0, readBuf, 0, u32.byteLength);
      device.queue.submit([enc.finish()]);
      const err = await device.popErrorScope();
      if (!err) {
        await readBuf.mapAsync(MAP_MODE_READ);
        id.data.set(new Uint8ClampedArray(readBuf.getMappedRange().slice(0)));
        readBuf.unmap();
        ctx2d.putImageData(id, 0, 0);
        return true;
      }
    } catch {
      // fall through
    } finally {
      for (const b of toDestroy) { try { b.destroy(); } catch { /* ignore */ } }
    }
  }
  // Simple CPU bokeh fallback using blurred canvas blended by CoC
  const bg = document.createElement("canvas");
  bg.width = w; bg.height = h;
  const bCtx = bg.getContext("2d")!;
  bCtx.filter = `blur(${Math.max(2, Math.round(aperture * 16))}px)`;
  bCtx.drawImage(canvas, 0, 0);
  const bData = bCtx.getImageData(0, 0, w, h).data;
  const d = id.data;
  for (let i = 0; i < n; i++) {
    const coc = Math.max(0, Math.min(1, Math.abs(depthMap[i] - focusDepth) * 2.4 * aperture));
    const i4 = i * 4;
    d[i4] = Math.round(d[i4] * (1 - coc) + bData[i4] * coc);
    d[i4 + 1] = Math.round(d[i4 + 1] * (1 - coc) + bData[i4 + 1] * coc);
    d[i4 + 2] = Math.round(d[i4 + 2] * (1 - coc) + bData[i4 + 2] * coc);
  }
  ctx2d.putImageData(id, 0, 0);
  return true;
}

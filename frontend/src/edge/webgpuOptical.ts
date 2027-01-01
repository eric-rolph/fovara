import type { PipelineOptions } from "../types";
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
`;

let cachedDevice: GpuDeviceLike | null | false = null;
let cachedPipelines: Record<string, GpuPipelineLike> | null = null;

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

export async function runWebGpuOpticalSharpen(
  rgba: Uint8ClampedArray,
  w: number,
  h: number,
  opts: PipelineOptions,
  subjectMask?: Float32Array | null
): Promise<{ data: Uint8ClampedArray; meta: OpticalSharpenMeta } | null> {
  // Motion PSF uses specialized directional kernel in Worker; handle off/auto/defocus on WebGPU WGSL
  const mode = opts.deblur_mode ?? "off";
  if (mode === "motion" || mode === "ai") return null;

  const ctx = await ensureDevice();
  if (!ctx) return null;

  const n = w * h;
  const fBytes = n * 4;
  // Bail cleanly to Worker if image exceeds safe WebGPU storage binding limit
  if (fBytes > 256 * 1024 * 1024) return null;

  const t0 = performance.now();
  const { device, pipes } = ctx;
  const noiseSigma = estimateQuickNoise(rgba, w, h);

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
    return buf;
  };

  const toDestroy: GpuBufferLike[] = [];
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
    const u32Src = new Uint32Array(rgba.buffer, rgba.byteOffset, n);
    const rgbaInBuf = mkDataBuf(u32Src, USAGE_STORAGE | USAGE_COPY_DST);
    const rgbaOutBuf = mkStorage(USAGE_STORAGE | USAGE_COPY_SRC);
    const readback = device.createBuffer({ size: fBytes, usage: USAGE_MAP_READ | USAGE_COPY_DST });
    toDestroy.push(readback);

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

    const runGauss = (src: GpuBufferLike, dst: GpuBufferLike, sigma: number) => {
      const { kernel, rad } = makeGaussianKernel1D(sigma);
      const kBuf = mkDataBuf(kernel);
      const gp = mkParams(rad);
      toDestroy.push(gp);
      dispatch("gaussH", [gp, src, kBuf, lTmp]);
      dispatch("gaussV", [gp, lTmp, kBuf, dst]);
    };

    // 1. RGBA -> CIE L*
    const pBase = mkParams(0);
    toDestroy.push(pBase);
    dispatch("rgbaToLstar", [pBase, rgbaInBuf, lRef]);

    // 2. Sobel gradient magnitude
    dispatch("sobelMag", [pBase, lRef, gradBuf]);

    // 3. Copy lRef -> lEst, lPrev
    enc.copyBufferToBuffer(lRef, 0, lEst, 0, fBytes);
    enc.copyBufferToBuffer(lRef, 0, lPrev, 0, fBytes);

    // 4. Optional GPU-resident accelerated damped RL deconvolution
    let deblurApplied: "off" | "auto" | "defocus" = "off";
    let estRadius = 0;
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
      toDestroy.push(gp, rp);

      for (let it = 0; it < nIter; it++) {
        if (it > 0) {
          const beta = Math.min(0.72, it / (it + 1.8));
          const pp = mkParams(0, beta);
          toDestroy.push(pp);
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

    // 5. 3-band multi-scale Gaussian blurs
    runGauss(lEst, gFine, 0.72);
    runGauss(lEst, gMed, Math.max(0.4, Math.min(3.0, opts.sharpen_radius ?? 1.1)));
    runGauss(lEst, gBroad, 5.2);

    // 6. Combine + halo guard + subject mask + CIE L* reconstruction
    const edgeThresh = Math.max((opts.edge_masking ?? 0.015) * 2.2, noiseSigma * 8.5);
    const edgeSpan = Math.max(0.045, edgeThresh * 1.1);
    const haloStr =
      deblurApplied === "off" ? (opts.halo_guard ?? 0.9) : (opts.halo_guard ?? 0.9) * 0.35;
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
    toDestroy.push(cParams, extraBuf);

    // Pass A: noise-adaptive Sobel-masked 3-band detail delta (6 storage buffers)
    dispatch("computeDetailDelta", [
      cParams,
      lEst,
      gFine,
      gMed,
      gBroad,
      gradBuf,
      deltaBuf,
      extraBuf,
    ]);

    // Pass B: combine RL residual + delta + halo guard + subject mask + CIE L* RGB (7 storage buffers)
    dispatch("combineAndReconstruct", [
      cParams,
      rgbaInBuf,
      lRef,
      lEst,
      gradBuf,
      deltaBuf,
      subjBuf,
      rgbaOutBuf,
      extraBuf,
    ]);

    enc.copyBufferToBuffer(rgbaOutBuf, 0, readback, 0, fBytes);
    device.queue.submit([enc.finish()]);
    const valErr = await device.popErrorScope();
    if (valErr) {
      return null;
    }
    await readback.mapAsync(MAP_MODE_READ);
    const outCopy = new Uint8ClampedArray(readback.getMappedRange().slice(0));
    readback.unmap();

    // Sanity guard: if input had opaque pixels and output was wiped transparent, fall back cleanly
    let inOpaque = 0;
    let outOpaque = 0;
    const checkStep = Math.max(1, Math.floor(n / 256));
    for (let p = 0; p < n; p += checkStep) {
      if (rgba[p * 4 + 3] > 16) inOpaque++;
      if (outCopy[p * 4 + 3] > 16) outOpaque++;
    }
    if (inOpaque > 0 && outOpaque === 0) {
      return null;
    }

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
      try {
        b.destroy();
      } catch {
        // ignore
      }
    }
  }
}

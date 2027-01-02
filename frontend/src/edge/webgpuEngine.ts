import type * as OrtNS from "onnxruntime-web";
import { applyOpticalSharpenImageData, type OpticalSharpenMeta } from "./opticalSharpen";
import { applyProtectMaskBrowser, inpaintCanvasBrowser } from "./inpaintBrowser";
import { evalLut3dPixel, wheelToRgbDelta } from "./lut3d";
import { applyWatermarkCanvas, encodeCanvasToTargetKb, type WatermarkOptions } from "./commercialTools";
import { applyPortraitPolishCanvas } from "./proPhotoTools";
import { injectPngRecipe } from "./pngRecipe";
import { buildLayeredPsdBlob } from "./psdWriter";
import { buildToneCurveLut, resizeCanvasLanczos, runWebGpuDepthBokeh, runWebGpuFullGradeAndSharpen } from "./webgpuOptical";
import { buildZipBlob, type ZipEntry } from "./zipStore";
import type {
  ArenaResult,
  CropRect,
  EnhanceResult,
  HardwareInfo,
  ImageDiagnostics,
  ImageRecord,
  ModelInfo,
  PipelineOptions,
  Preset,
  SamPromptPoint,
} from "../types";

// Lazy-load onnxruntime-web so 1x optical sharpening never parses/downloads the ORT bundle
let ortModulePromise: Promise<typeof OrtNS> | null = null;
async function getOrt(): Promise<typeof OrtNS> {
  if (!ortModulePromise) {
    ortModulePromise = import("onnxruntime-web").then((mod) => {
      mod.env.wasm.wasmPaths = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.1/dist/";
      mod.env.wasm.numThreads =
        typeof self !== "undefined" && (self as unknown as { crossOriginIsolated?: boolean }).crossOriginIsolated
          ? Math.max(1, Math.min(4, navigator.hardwareConcurrency || 2))
          : 1;
      return mod;
    });
  }
  return ortModulePromise;
}

// Reusable off-main-thread Web Worker for CPU optical sharpen fallback (zero UI freeze)
let opticalWorker: Worker | null = null;
let workerReqId = 0;
const workerPending = new Map<number, { resolve: (v: { data: Uint8ClampedArray; meta: OpticalSharpenMeta }) => void; reject: (e: unknown) => void }>();

function getOpticalWorker(): Worker | null {
  if (typeof Worker === "undefined") return null;
  if (opticalWorker) return opticalWorker;
  try {
    opticalWorker = new Worker(new URL("./opticalWorker.ts", import.meta.url), { type: "module" });
    opticalWorker.onmessage = (ev: MessageEvent<{ id: number; buffer: ArrayBuffer; meta: OpticalSharpenMeta }>) => {
      const p = workerPending.get(ev.data.id);
      if (!p) return;
      workerPending.delete(ev.data.id);
      p.resolve({ data: new Uint8ClampedArray(ev.data.buffer), meta: ev.data.meta });
    };
    opticalWorker.onerror = (err) => {
      for (const [, p] of workerPending) p.reject(err);
      workerPending.clear();
      opticalWorker = null;
    };
    return opticalWorker;
  } catch {
    return null;
  }
}

async function runOpticalBestBackend(
  data: Uint8ClampedArray,
  w: number,
  h: number,
  opts: PipelineOptions,
  subjectMask?: Float32Array | null,
  cacheKey?: string
): Promise<{ data: Uint8ClampedArray; meta: OpticalSharpenMeta }> {
  // 1. Try real GPU-accelerated fused WebGPU WGSL grade + optical compute shaders first
  const gpuRes = await runWebGpuFullGradeAndSharpen(data, w, h, opts, subjectMask, cacheKey);
  if (gpuRes) return gpuRes;

  // 2. Fallback to off-main-thread Web Worker (transferable ArrayBuffer, zero UI freeze)
  const worker = getOpticalWorker();
  if (worker) {
    const id = ++workerReqId;
    const copyBuf = data.slice(0).buffer;
    const subjBuf = subjectMask ? subjectMask.slice(0).buffer : null;
    const transfers: Transferable[] = subjBuf ? [copyBuf, subjBuf] : [copyBuf];
    return new Promise((resolve, reject) => {
      workerPending.set(id, { resolve, reject });
      worker.postMessage({ id, buffer: copyBuf, w, h, opts, subjectBuffer: subjBuf }, transfers);
    });
  }

  // 3. Final synchronous fallback (rare legacy env without Worker)
  const meta = applyOpticalSharpenImageData(data, w, h, opts, subjectMask);
  return { data, meta };
}

const SUBJECT_MASK_CACHE = new Map<string, Float32Array>();
const DEPTH_MAP_CACHE = new Map<string, { data: Float32Array; w: number; h: number }>();
const SAM_EMBED_CACHE = new Map<
  string,
  {
    emb: Float32Array;
    embDims: readonly number[];
    pos: Float32Array;
    posDims: readonly number[];
    resW: number;
    resH: number;
    origW: number;
    origH: number;
  }
>();

function resampleFloatMask(src: Float32Array, sw: number, sh: number, dw: number, dh: number): Float32Array {
  if (sw === dw && sh === dh) return src;
  const out = new Float32Array(dw * dh);
  const rx = sw > 1 ? (sw - 1) / Math.max(1, dw - 1) : 0;
  const ry = sh > 1 ? (sh - 1) / Math.max(1, dh - 1) : 0;
  for (let y = 0; y < dh; y++) {
    const sy = y * ry;
    const y0 = Math.floor(sy);
    const y1 = Math.min(sh - 1, y0 + 1);
    const fy = sy - y0;
    for (let x = 0; x < dw; x++) {
      const sx = x * rx;
      const x0 = Math.floor(sx);
      const x1 = Math.min(sw - 1, x0 + 1);
      const fx = sx - x0;
      const v00 = src[y0 * sw + x0];
      const v10 = src[y0 * sw + x1];
      const v01 = src[y1 * sw + x0];
      const v11 = src[y1 * sw + x1];
      out[y * dw + x] = (v00 * (1 - fx) + v10 * fx) * (1 - fy) + (v01 * (1 - fx) + v11 * fx) * fy;
    }
  }
  return out;
}

export function getCachedDepthMapEntry(imageId: string): { data: Float32Array; w: number; h: number } | null {
  for (const [k, v] of DEPTH_MAP_CACHE.entries()) {
    if (k.startsWith(`${imageId}|`)) return v;
  }
  return null;
}

export function getCachedDepthMap(imageId: string): Float32Array | null {
  return getCachedDepthMapEntry(imageId)?.data ?? null;
}

function parseHexColor(hex: string): [number, number, number] {
  const s = (hex || "").trim().replace(/^#/, "");
  const full = s.length === 3 ? s.split("").map((c) => c + c).join("") : s;
  if (full.length !== 6) return [255, 255, 255];
  const r = parseInt(full.slice(0, 2), 16);
  const g = parseInt(full.slice(2, 4), 16);
  const b = parseInt(full.slice(4, 6), 16);
  return [
    Number.isFinite(r) ? r : 255,
    Number.isFinite(g) ? g : 255,
    Number.isFinite(b) ? b : 255,
  ];
}

function applyEdgeBackgroundStudio(
  canvas: HTMLCanvasElement,
  mask: Float32Array,
  bgMode: "keep" | "remove" | "blur" | "solid",
  bgBlurRadius: number,
  bgColor: string
): boolean {
  if (bgMode === "keep") return false;
  const w = canvas.width;
  const h = canvas.height;
  const ctx = canvas.getContext("2d")!;
  const id = ctx.getImageData(0, 0, w, h);
  const d = id.data;

  if (bgMode === "remove") {
    for (let i = 0; i < w * h; i++) {
      const m = Math.max(0, Math.min(1, mask[i]));
      d[i * 4 + 3] = Math.round((d[i * 4 + 3] / 255) * m * 255);
    }
    ctx.putImageData(id, 0, 0);
    return true;
  }

  if (bgMode === "blur") {
    const bgCv = document.createElement("canvas");
    bgCv.width = w; bgCv.height = h;
    const bCtx = bgCv.getContext("2d")!;
    bCtx.filter = `blur(${Math.max(1, bgBlurRadius * 0.75).toFixed(1)}px)`;
    bCtx.drawImage(canvas, 0, 0);
    const bgData = bCtx.getImageData(0, 0, w, h).data;
    for (let i = 0; i < w * h; i++) {
      const m = Math.max(0, Math.min(1, mask[i]));
      const inv = 1 - m;
      const i4 = i * 4;
      d[i4] = Math.round(d[i4] * m + bgData[i4] * inv);
      d[i4 + 1] = Math.round(d[i4 + 1] * m + bgData[i4 + 1] * inv);
      d[i4 + 2] = Math.round(d[i4 + 2] * m + bgData[i4 + 2] * inv);
    }
    ctx.putImageData(id, 0, 0);
    return true;
  }

  if (bgMode === "solid") {
    const [cr, cg, cb] = parseHexColor(bgColor);
    for (let i = 0; i < w * h; i++) {
      const m = Math.max(0, Math.min(1, mask[i]));
      const inv = 1 - m;
      const i4 = i * 4;
      d[i4] = Math.round(d[i4] * m + cr * inv);
      d[i4 + 1] = Math.round(d[i4 + 1] * m + cg * inv);
      d[i4 + 2] = Math.round(d[i4 + 2] * m + cb * inv);
    }
    ctx.putImageData(id, 0, 0);
    return true;
  }
  return false;
}

export async function estimateHorizonAngle(imageId: string): Promise<number> {
  const entry = EDGE_IMAGES.get(imageId);
  if (!entry) return 0;
  const img = await loadHtmlImage(entry.url);
  const maxS = 256;
  const sc = Math.min(1, maxS / Math.max(img.naturalWidth, img.naturalHeight));
  const w = Math.max(24, Math.round(img.naturalWidth * sc));
  const h = Math.max(24, Math.round(img.naturalHeight * sc));
  const cv = document.createElement("canvas");
  cv.width = w; cv.height = h;
  const ctx = cv.getContext("2d")!;
  ctx.drawImage(img, 0, 0, w, h);
  const rgba = ctx.getImageData(0, 0, w, h).data;
  const lum = new Float32Array(w * h);
  for (let i = 0; i < w * h; i++) {
    lum[i] = (0.2126 * rgba[i * 4] + 0.7152 * rgba[i * 4 + 1] + 0.0722 * rgba[i * 4 + 2]) / 255;
  }
  // Weighted histogram of edge deviations within +-15 deg of horizontal/vertical axes
  const bins = new Float32Array(61); // -15..+15 in 0.5 deg steps
  for (let y = 1; y < h - 1; y++) {
    for (let x = 1; x < w - 1; x++) {
      const p = y * w + x;
      const gx = lum[p + 1] - lum[p - 1];
      const gy = lum[p + w] - lum[p - w];
      const mag = Math.hypot(gx, gy);
      if (mag < 0.08) continue;
      let ang = (Math.atan2(gy, gx) * 180) / Math.PI;
      // Fold to closest horizontal/vertical normal within [-45, 45]
      while (ang > 45) ang -= 90;
      while (ang < -45) ang += 90;
      if (Math.abs(ang) <= 15) {
        const bi = Math.round((ang + 15) * 2);
        if (bi >= 0 && bi < bins.length) bins[bi] += mag;
      }
    }
  }
  let bestIdx = 30;
  let bestScore = 0;
  for (let i = 0; i < bins.length; i++) {
    const sm = (bins[Math.max(0, i - 1)] + bins[i] * 2 + bins[Math.min(60, i + 1)]) * 0.25;
    if (sm > bestScore) {
      bestScore = sm;
      bestIdx = i;
    }
  }
  const detected = bestIdx * 0.5 - 15;
  if (Math.abs(detected) < 0.4) return 0;
  return Math.round(-detected * 2) / 2;
}

const AI_BASE_CACHE = new Map<
  string,
  {
    sig: string;
    canvas: HTMLCanvasElement;
    baseline: HTMLCanvasElement;
    alphaRef: HTMLCanvasElement;
    subjectMask: Float32Array | null;
    hasAlpha: boolean;
  }
>();

function estimateEdgeAutoTone(rgba: Uint8ClampedArray, w: number, h: number): {
  recipe: Record<string, number>;
  colorCast: "neutral" | "warm" | "cool" | "magenta" | "green";
  hazeScore: number;
  dynamicRange: number;
} {
  const step = Math.max(1, Math.floor(Math.sqrt((w * h) / 8192)));
  const lums: number[] = [];
  const darks: number[] = [];
  let mr = 0, mg = 0, mb = 0, mCnt = 0;
  let ar = 0, ag = 0, ab = 0, aCnt = 0;
  let satSum = 0;
  for (let y = 0; y < h; y += step) {
    for (let x = 0; x < w; x += step) {
      const i = (y * w + x) * 4;
      if (rgba[i + 3] < 200) continue;
      const r = rgba[i] / 255, g = rgba[i + 1] / 255, b = rgba[i + 2] / 255;
      const lum = 0.2126 * r + 0.7152 * g + 0.0722 * b;
      lums.push(lum);
      darks.push(Math.min(r, g, b));
      ar += r; ag += g; ab += b; aCnt++;
      satSum += Math.max(r, g, b) - Math.min(r, g, b);
      if (lum > 0.12 && lum < 0.88) {
        mr += r; mg += g; mb += b; mCnt++;
      }
    }
  }
  if (!lums.length) {
    return {
      recipe: { temperature: 0, tint: 0, exposure: 0, shadows: 0, highlights: 0, contrast: 0, dehaze: 0, vibrance: 0 },
      colorCast: "neutral",
      hazeScore: 0,
      dynamicRange: 100,
    };
  }
  lums.sort((a, b) => a - b);
  darks.sort((a, b) => a - b);
  const p02 = lums[Math.floor(lums.length * 0.02)];
  const p50 = lums[Math.floor(lums.length * 0.5)];
  const p98 = lums[Math.floor(lums.length * 0.98)];
  const rMean = mCnt > 40 ? mr / mCnt : ar / Math.max(1, aCnt);
  const gMean = mCnt > 40 ? mg / mCnt : ag / Math.max(1, aCnt);
  const bMean = mCnt > 40 ? mb / mCnt : ab / Math.max(1, aCnt);
  const mAvg = Math.max(1e-4, (rMean + gMean + bMean) / 3);
  const clamp = (v: number, lo: number, hi: number) => Math.max(lo, Math.min(hi, v));
  const round2 = (v: number) => Math.round(v * 100) / 100;

  const tempEst = clamp(((bMean - rMean) / mAvg) * 0.55, -0.45, 0.45);
  const tintEst = clamp(((gMean - 0.5 * (rMean + bMean)) / mAvg) * 0.55, -0.45, 0.45);
  let expEst = Math.abs(p50 - 0.46) > 0.06 ? clamp(Math.log2(0.46 / Math.max(0.08, p50)) * 0.45, -0.65, 0.75) : 0;
  if (p98 > 0.94 && expEst > 0) expEst *= Math.max(0.25, 1 - (p98 - 0.92) * 8);
  const shadowsEst = p02 < 0.1 ? clamp((0.1 - p02) * 3.2, -0.35, 0.55) : 0;
  const highlightsEst = p98 > 0.9 ? clamp((0.92 - p98) * 3.5, -0.55, 0.25) : 0;
  const hazeMed = darks[Math.floor(darks.length * 0.5)];
  const dehazeEst = hazeMed > 0.18 ? clamp((hazeMed - 0.16) * 1.15, 0, 0.45) : 0;
  const dr = Math.max(0, p98 - p02);
  const contrastEst = dr < 0.74 ? clamp((0.76 - dr) * 0.45, -0.1, 0.25) : 0;
  const meanSat = satSum / Math.max(1, aCnt);
  const vibranceEst = meanSat < 0.26 ? clamp((0.28 - meanSat) * 0.85, 0, 0.25) : 0;

  let colorCast: "neutral" | "warm" | "cool" | "magenta" | "green" = "neutral";
  if (Math.abs(tempEst) >= Math.abs(tintEst) && Math.abs(tempEst) >= 0.08) {
    colorCast = tempEst > 0 ? "cool" : "warm";
  } else if (Math.abs(tintEst) >= 0.08) {
    colorCast = tintEst > 0 ? "green" : "magenta";
  }

  return {
    recipe: {
      temperature: round2(tempEst),
      tint: round2(tintEst),
      exposure: round2(expEst),
      shadows: round2(shadowsEst),
      highlights: round2(highlightsEst),
      contrast: round2(contrastEst),
      dehaze: round2(dehazeEst),
      vibrance: round2(vibranceEst),
    },
    colorCast,
    hazeScore: Math.round(clamp((hazeMed - 0.12) * 200, 0, 100) * 10) / 10,
    dynamicRange: Math.round(clamp(dr * 100, 0, 100) * 10) / 10,
  };
}

const CACHE_NAME = "fovara-onnx-v1";
const PRESETS_KEY = "fovara-edge-presets-v1";

interface EdgeModelSpec {
  id: string;
  name: string;
  category: string;
  scale: number;
  arch: string;
  description: string;
  best_for: string;
  license: string;
  url: string;
  approxBytes: number;
  padMultiple: number;
  fixedSize?: number;
  preferWasm?: boolean;
  tileSize: number;
  overlap: number;
  hidden_in_picker?: boolean;
}

export const EDGE_MODELS: EdgeModelSpec[] = [
  {
    id: "general",
    name: "General v3 (WebGPU)",
    category: "photo",
    scale: 4,
    arch: "Compact (SRVGGNet ONNX)",
    description: "Fast 4x photo & web upscaler running directly inside your browser via WebGPU / WASM.",
    best_for: "Everyday photos, quick 4x enlargements, zero server upload",
    license: "BSD-3-Clause (code)",
    url: "/api/edge-model/general",
    approxBytes: 4_866_420,
    padMultiple: 1,
    tileSize: 160,
    overlap: 20,
  },
  {
    id: "web_photo",
    name: "Swin2SR Compressed 4x",
    category: "web",
    scale: 4,
    arch: "Swin2SR (INT8 ONNX)",
    description: "Transformer super-resolution tuned for compressed JPEGs and resized web photos.",
    best_for: "Social media downloads, heavily compressed web images",
    license: "Apache-2.0",
    url: "/api/edge-model/web_photo",
    approxBytes: 21_639_405,
    padMultiple: 8,
    preferWasm: true,
    tileSize: 128,
    overlap: 16,
  },
  {
    id: "balanced_2x",
    name: "Swin2SR Classical 2x",
    category: "photo",
    scale: 2,
    arch: "Swin2SR (INT8 ONNX)",
    description: "Crisp 2x classical super-resolution when 4x would overshoot your target size.",
    best_for: "Subtle 2x enlargement and clean originals",
    license: "Apache-2.0",
    url: "/api/edge-model/balanced_2x",
    approxBytes: 21_471_413,
    padMultiple: 8,
    preferWasm: true,
    tileSize: 128,
    overlap: 16,
  },
  {
    id: "text",
    name: "Monochrome Document & Text 2x",
    category: "text",
    scale: 2,
    arch: "RealPLKSR (ONNX)",
    description: "Purpose-built 2x upscaler for B&W scanned documents, PDFs, and monochrome book text (for colorful UI screenshots use Optical 1x/2x).",
    best_for: "B&W scans, PDFs, monochrome documents",
    license: "CC-BY-SA-4.0",
    url: "/api/edge-model/text",
    approxBytes: 29_722_757,
    padMultiple: 4,
    preferWasm: true,
    tileSize: 128,
    overlap: 16,
  },
  {
    id: "dejpeg",
    name: "De-JPEG (RealPLKSR)",
    category: "restore",
    scale: 1,
    arch: "RealPLKSR (ONNX 256px)",
    description: "Removes 8x8 JPEG macroblocking before upscaling.",
    best_for: "Pre-pass for compressed JPEGs",
    license: "CC-BY-4.0",
    url: "/api/edge-model/dejpeg",
    approxBytes: 29_620_809,
    padMultiple: 1,
    fixedSize: 256,
    preferWasm: true,
    tileSize: 256,
    overlap: 32,
    hidden_in_picker: true,
  },
  {
    id: "subject_mask",
    name: "Subject Mask (U2-Netp)",
    category: "restore",
    scale: 1,
    arch: "U2NetP (ONNX 320px)",
    description: "Lightweight Apache-2.0 subject segmenter protecting portrait bokeh backgrounds during sharpening.",
    best_for: "Sharpen subject only",
    license: "Apache-2.0",
    url: "/api/edge-model/subject_mask",
    approxBytes: 4_574_861,
    padMultiple: 1,
    fixedSize: 320,
    preferWasm: true,
    tileSize: 320,
    overlap: 0,
    hidden_in_picker: true,
  },
  {
    id: "nafnet_deblur",
    name: "NAFNet Blind Deblur (GoPro w32)",
    category: "restore",
    scale: 1,
    arch: "NAFNet (FP16 ONNX)",
    description: "Neural blind motion-blur and missed-focus recovery at native 1x resolution.",
    best_for: "Camera shake, missed focus, real-world blur",
    license: "MIT",
    url: "/api/edge-model/nafnet_deblur",
    approxBytes: 75_757_684,
    padMultiple: 16,
    preferWasm: true,
    tileSize: 256,
    overlap: 32,
    hidden_in_picker: true,
  },
  {
    id: "depth_anything",
    name: "Depth Anything V2 Small",
    category: "restore",
    scale: 1,
    arch: "ViT-S (INT8 ONNX)",
    description: "Monocular depth estimation powering true optical Depth Bokeh, click-to-refocus, and 3D relighting.",
    best_for: "Depth-aware bokeh & studio relight",
    license: "Apache-2.0",
    url: "/api/edge-model/depth_anything",
    approxBytes: 27_258_801,
    padMultiple: 14,
    fixedSize: 392,
    preferWasm: true,
    tileSize: 392,
    overlap: 0,
    hidden_in_picker: true,
  },
  {
    id: "birefnet",
    name: "BiRefNet Lite (Hair-Level Cutout)",
    category: "restore",
    scale: 1,
    arch: "BiRefNet Lite (FP16 ONNX)",
    description: "Commercial-grade 1024px matting model for wispy hair, glass, and fine fur cutouts.",
    best_for: "Pro cutouts, portrait bokeh, and product isolation",
    license: "MIT",
    url: "/api/edge-model/birefnet",
    approxBytes: 114_538_000,
    padMultiple: 1,
    fixedSize: 1024,
    preferWasm: true,
    tileSize: 1024,
    overlap: 0,
    hidden_in_picker: true,
  },
  {
    id: "sam_encoder",
    name: "SlimSAM-77 Encoder (AI Select)",
    category: "restore",
    scale: 1,
    arch: "SlimSAM-77 (INT8 ONNX)",
    description: "Fast 1-click semantic image encoder powering AI SAM mask selection in the browser.",
    best_for: "1-click object protect or erase masking",
    license: "Apache-2.0",
    url: "/api/edge-model/sam_encoder",
    approxBytes: 8_882_000,
    padMultiple: 1,
    fixedSize: 1024,
    preferWasm: true,
    tileSize: 1024,
    overlap: 0,
    hidden_in_picker: true,
  },
  {
    id: "sam_decoder",
    name: "SlimSAM-77 Decoder (AI Select)",
    category: "restore",
    scale: 1,
    arch: "SlimSAM-77 (INT8 ONNX)",
    description: "Sub-30ms point-prompt mask decoder paired with SlimSAM-77 encoder.",
    best_for: "Instant click-to-select masks",
    license: "Apache-2.0",
    url: "/api/edge-model/sam_decoder",
    approxBytes: 4_908_000,
    padMultiple: 1,
    preferWasm: true,
    tileSize: 256,
    overlap: 0,
    hidden_in_picker: true,
  },
  {
    id: "lama_inpaint",
    name: "LaMa Object Eraser (ONNX)",
    category: "restore",
    scale: 1,
    arch: "LaMa FFC (512px ONNX)",
    description: "Resolution-robust Fourier-convolution neural inpainter erasing objects, logos, tourists, and scratches in the browser.",
    best_for: "1-click AI SAM -> Erase object removal",
    license: "Apache-2.0",
    url: "/api/edge-model/lama_inpaint",
    approxBytes: 92_589_000,
    padMultiple: 1,
    fixedSize: 512,
    preferWasm: true,
    tileSize: 512,
    overlap: 0,
    hidden_in_picker: true,
  },
];

const BUILTIN_EDGE_PRESETS: Preset[] = [
  {
    name: "Pro Optical Sharpen 1x (Zero Halo)",
    builtin: true,
    description: "Zero-download full-res 1x WebGPU optical sharpening with auto-blur deconvolution and halo guard.",
    options: {
      model_id: "none",
      scale_factor: 1,
      dejpeg: false,
      color_lock: 0,
      deblur_mode: "auto",
      deblur_radius: 1.4,
      deblur_angle: 0,
      deblur_iterations: 7,
      sharpen_amount: 0.45,
      sharpen_radius: 1.1,
      micro_detail: 0.35,
      clarity: 0.2,
      edge_masking: 0.015,
      halo_guard: 0.92,
      luminance_only: true,
      ai_deblur: false,
      subject_mask_only: false,
      subject_feather: 8,
      film_grain: 0,
    },
  },
  {
    name: "Portrait Subject Sharpen 1x (Bokeh Safe)",
    builtin: true,
    description: "Uses U2-Netp (4.6 MB) to sharpen the subject while leaving portrait bokeh untouched.",
    options: {
      model_id: "none",
      scale_factor: 1,
      dejpeg: false,
      color_lock: 0,
      deblur_mode: "auto",
      deblur_radius: 1.4,
      deblur_angle: 0,
      deblur_iterations: 7,
      sharpen_amount: 0.5,
      sharpen_radius: 1.1,
      micro_detail: 0.35,
      clarity: 0.18,
      edge_masking: 0.015,
      halo_guard: 0.92,
      luminance_only: true,
      ai_deblur: false,
      subject_mask_only: true,
      subject_feather: 10,
      film_grain: 0,
    },
  },
  {
    name: "De-Blur & Crisp Photo 1x",
    builtin: true,
    description: "Fast 1x defocus deconvolution plus gentle micro-detail recovery — no model download needed.",
    options: {
      model_id: "none",
      scale_factor: 1,
      dejpeg: false,
      color_lock: 0,
      deblur_mode: "defocus",
      deblur_radius: 1.5,
      deblur_angle: 0,
      deblur_iterations: 8,
      sharpen_amount: 0.35,
      sharpen_radius: 1.1,
      micro_detail: 0.25,
      clarity: 0.15,
      edge_masking: 0.015,
      halo_guard: 0.9,
      luminance_only: true,
      film_grain: 0,
    },
  },
  {
    name: "Natural Photo 4x",
    builtin: true,
    description: "Fast WebGPU 4x enlargement with subtle color lock.",
    options: { model_id: "general", scale_factor: 4, dejpeg: false, color_lock: 0.4, sharpen_amount: 0.12 },
  },
  {
    name: "Web / Compressed Rescue",
    builtin: true,
    description: "Swin2SR compressed 4x rescue with color lock and mild sharpen.",
    options: { model_id: "web_photo", scale_factor: 4, dejpeg: false, color_lock: 0.45, sharpen_amount: 0.14 },
  },
  {
    name: "Crisp Text & UI 2x",
    builtin: true,
    description: "Zero-halo optical 2x sharpening with per-pixel chroma lock so UI button colors and small words stay exact.",
    options: {
      model_id: "none",
      scale_factor: 2,
      dejpeg: false,
      deblur_mode: "off",
      color_lock: 0.85,
      sharpen_amount: 0.38,
      micro_detail: 0.14,
      clarity: 0,
      edge_masking: 0.015,
      halo_guard: 0.94,
      luminance_only: true,
    },
  },
  {
    name: "Subtle Photo 2x",
    builtin: true,
    description: "Gentle 2x enlargement with Swin2SR Classical.",
    options: { model_id: "balanced_2x", scale_factor: 2, dejpeg: false, color_lock: 0.4, sharpen_amount: 0.1 },
  },
];

const EDGE_IMAGES = new Map<string, { record: ImageRecord; url: string; file?: File }>();
const SESSION_CACHE = new Map<string, OrtNS.InferenceSession>();
const PREVIEW_PROXY_CACHE = new Map<string, HTMLCanvasElement>();
let detectedEp: "webgpu" | "wasm" | null = null;
let edgeArtifacts = new Map<
  string,
  {
    blob: Blob;
    filename: string;
    canvas?: HTMLCanvasElement;
    baseline?: HTMLCanvasElement;
    subjectMask?: Float32Array | null;
    options?: PipelineOptions;
  }
>();

async function detectExecutionProvider(): Promise<"webgpu" | "wasm"> {
  if (detectedEp) return detectedEp;
  try {
    const nav = navigator as Navigator & { gpu?: { requestAdapter(): Promise<unknown | null> } };
    if (nav.gpu) {
      const adapter = await nav.gpu.requestAdapter();
      if (adapter) {
        detectedEp = "webgpu";
        return "webgpu";
      }
    }
  } catch {
    // fallback to wasm
  }
  detectedEp = "wasm";
  return "wasm";
}

export async function getEdgeHardwareInfo(): Promise<HardwareInfo> {
  const ep = await detectExecutionProvider();
  return {
    mode: "edge-webgpu",
    device: ep,
    gpu_name: ep === "webgpu" ? "Browser WebGPU" : "Browser WASM (CPU)",
    cuda_version: null,
    torch_version: "onnxruntime-web 1.31",
    vram_total_mb: 0,
    vram_free_mb: 0,
    vram_used_mb: 0,
    supports_bf16: false,
    supports_fp16: ep === "webgpu",
    platform_name: "Cloudflare Workers + Browser",
    python_version: ep.toUpperCase(),
    models_dir: "Browser Cache API",
    outputs_dir: "Browser Download",
    disk_free_gb: 0,
    available_devices: [{ id: ep, label: ep === "webgpu" ? "Browser WebGPU" : "Browser WASM (CPU)" }],
    heif_available: false,
    kandinsky_available: false,
  };
}

export async function isEdgeModelCached(url: string): Promise<boolean> {
  if (!("caches" in window)) return false;
  try {
    const cache = await caches.open(CACHE_NAME);
    const match = await cache.match(url);
    return Boolean(match);
  } catch {
    return false;
  }
}

export async function listEdgeModels(): Promise<ModelInfo[]> {
  const out: ModelInfo[] = [];
  for (const m of EDGE_MODELS) {
    const cached = await isEdgeModelCached(m.url);
    out.push({
      id: m.id,
      name: m.name,
      category: m.category,
      backend: "onnx-web",
      scale: m.scale,
      arch: m.arch,
      description: m.description,
      best_for: m.best_for,
      license: m.license,
      supports_denoise_blend: false,
      companion_id: null,
      hidden_in_picker: Boolean(m.hidden_in_picker),
      min_vram_gb: 0.5,
      tags: cached ? ["cached"] : ["edge"],
      installed: true, // downloadable lazily on demand in browser
      size_bytes: m.approxBytes,
      size_mb: Math.round((m.approxBytes / (1024 * 1024)) * 10) / 10,
      is_custom: false,
      sha256_pinned: false,
    });
  }
  return out;
}

export async function fetchModelBytes(
  modelId: string,
  onProgress?: (frac: number, msg: string) => void
): Promise<ArrayBuffer> {
  const spec = EDGE_MODELS.find((m) => m.id === modelId);
  if (!spec) throw new Error(`Unknown edge model: ${modelId}`);

  if ("caches" in window) {
    const cache = await caches.open(CACHE_NAME);
    const hit = await cache.match(spec.url);
    if (hit) {
      onProgress?.(0.15, `Loaded ${spec.name} from browser cache`);
      return hit.arrayBuffer();
    }
  }

  onProgress?.(0.04, `Downloading ${spec.name} (${(spec.approxBytes / 1e6).toFixed(1)} MB)...`);
  const resp = await fetch(spec.url);
  if (!resp.ok) throw new Error(`Failed to fetch ${spec.name} (HTTP ${resp.status})`);
  const total = Number(resp.headers.get("Content-Length") || spec.approxBytes || 1);

  let buffer: ArrayBuffer;
  if (resp.body) {
    const reader = resp.body.getReader();
    const chunks: Uint8Array[] = [];
    let received = 0;
    while (true) {
      const { done, value } = await reader.read();
      if (done) break;
      chunks.push(value);
      received += value.length;
      const frac = Math.min(0.24, 0.04 + 0.2 * (received / Math.max(total, received)));
      onProgress?.(frac, `Caching ${spec.name} (${(received / 1e6).toFixed(1)} / ${(total / 1e6).toFixed(1)} MB)...`);
    }
    const merged = new Uint8Array(received);
    let offset = 0;
    for (const c of chunks) {
      merged.set(c, offset);
      offset += c.length;
    }
    buffer = merged.buffer;
  } else {
    buffer = await resp.arrayBuffer();
  }

  if ("caches" in window) {
    try {
      const cache = await caches.open(CACHE_NAME);
      await cache.put(spec.url, new Response(buffer.slice(0), { headers: { "Content-Type": "application/octet-stream" } }));
    } catch {
      // ignore quota errors
    }
  }
  return buffer;
}

export async function removeEdgeModel(modelId: string): Promise<boolean> {
  SESSION_CACHE.delete(modelId);
  const spec = EDGE_MODELS.find((m) => m.id === modelId);
  if (!spec || !("caches" in window)) return false;
  const cache = await caches.open(CACHE_NAME);
  return cache.delete(spec.url);
}

async function getSession(
  modelId: string,
  onProgress?: (frac: number, msg: string) => void,
  forceWasm = false
): Promise<{ session: OrtNS.InferenceSession; ep: "webgpu" | "wasm"; ort: typeof OrtNS }> {
  const ort = await getOrt();
  const spec = EDGE_MODELS.find((m) => m.id === modelId) || EDGE_MODELS[0];
  const useWasm = forceWasm || Boolean(spec.preferWasm);
  const cacheKey = `${spec.id}|${useWasm ? "wasm" : "webgpu"}`;
  const existing = SESSION_CACHE.get(cacheKey);
  if (existing) return { session: existing, ep: useWasm ? "wasm" : "webgpu", ort };

  const bytes = await fetchModelBytes(spec.id, onProgress);
  const ep = useWasm ? "wasm" : await detectExecutionProvider();
  const providers: OrtNS.InferenceSession.ExecutionProviderConfig[] =
    ep === "webgpu" ? ["webgpu", "wasm"] : ["wasm"];

  try {
    onProgress?.(0.26, `Initializing ${ep.toUpperCase()} session...`);
    const sess = await ort.InferenceSession.create(bytes.slice(0), {
      executionProviders: providers,
      graphOptimizationLevel: "all",
    });
    SESSION_CACHE.set(cacheKey, sess);
    return { session: sess, ep, ort };
  } catch {
    if (ep === "webgpu") {
      onProgress?.(0.26, "WebGPU fallback: initializing WASM...");
      const sess = await ort.InferenceSession.create(bytes.slice(0), {
        executionProviders: ["wasm"],
        graphOptimizationLevel: "all",
      });
      SESSION_CACHE.set(`${spec.id}|wasm`, sess);
      return { session: sess, ep: "wasm", ort };
    }
    throw new Error(`Could not initialize ONNX runtime for ${spec.id}`);
  }
}

export async function getEdgeImageBlob(imageId: string): Promise<{ blob: Blob; filename: string } | null> {
  const entry = EDGE_IMAGES.get(imageId);
  if (!entry) return null;
  if (entry.file) return { blob: entry.file, filename: entry.record.name };
  const resp = await fetch(entry.url);
  if (!resp.ok) return null;
  return { blob: await resp.blob(), filename: entry.record.name };
}

export function isEdgeImageId(imageId: string): boolean {
  return EDGE_IMAGES.has(imageId);
}

export function registerEdgeSamples(samples: ImageRecord[]): void {
  for (const s of samples) {
    const url = s.url || `/samples/${s.name}`;
    EDGE_IMAGES.set(s.id, { record: { ...s, url, thumb_url: url }, url });
  }
}

export async function uploadEdgeImage(file: File): Promise<ImageRecord> {
  const url = URL.createObjectURL(file);
  const img = await loadHtmlImage(url);
  const id = `edge_${Date.now().toString(36)}_${Math.random().toString(36).slice(2, 7)}`;
  const rec: ImageRecord = {
    id,
    name: file.name || "image.png",
    url,
    thumb_url: url,
    width: img.naturalWidth,
    height: img.naturalHeight,
    has_alpha: file.type === "image/png" || file.type === "image/webp",
    bit_depth: 8,
    original_format: (file.type.split("/")[1] || "PNG").toUpperCase(),
    is_sample: false,
    size_bytes: file.size,
  };
  EDGE_IMAGES.set(id, { record: rec, url, file });
  return rec;
}

export function getEdgeImageUrl(imageId: string): string {
  return EDGE_IMAGES.get(imageId)?.url || "";
}

function loadHtmlImage(src: string): Promise<HTMLImageElement> {
  return new Promise((resolve, reject) => {
    const img = new Image();
    img.crossOrigin = "anonymous";
    img.onload = () => resolve(img);
    img.onerror = () => reject(new Error(`Failed to decode image: ${src}`));
    img.src = src;
  });
}

function imageToCanvas(img: HTMLImageElement, maxDim = 4096): HTMLCanvasElement {
  let w = img.naturalWidth;
  let h = img.naturalHeight;
  if (Math.max(w, h) > maxDim) {
    const sc = maxDim / Math.max(w, h);
    w = Math.max(1, Math.round(w * sc));
    h = Math.max(1, Math.round(h * sc));
  }
  const cv = document.createElement("canvas");
  cv.width = w;
  cv.height = h;
  const ctx = cv.getContext("2d")!;
  ctx.drawImage(img, 0, 0, w, h);
  return cv;
}

function computeSharpness(rgba: Uint8ClampedArray, w: number, h: number): number {
  let sum = 0;
  let sumSq = 0;
  let count = 0;
  // Subsample stride 2 above 1 MP for 4x faster metric computation with identical variance behavior
  const step = w * h > 1_000_000 ? 2 : 1;
  for (let y = 1; y < h - 1; y += step) {
    for (let x = 1; x < w - 1; x += step) {
      const i = (y * w + x) * 4;
      // Ignore transparent pixels and the 1px alpha-boundary step so cutouts report real interior sharpness
      if (
        rgba[i + 3] < 200 ||
        rgba[i - 1] < 200 ||
        rgba[i + 7] < 200 ||
        rgba[i - w * 4 + 3] < 200 ||
        rgba[i + w * 4 + 3] < 200
      ) {
        continue;
      }
      const c = 0.299 * rgba[i] + 0.587 * rgba[i + 1] + 0.114 * rgba[i + 2];
      const l = 0.299 * rgba[i - 4] + 0.587 * rgba[i - 3] + 0.114 * rgba[i - 2];
      const r = 0.299 * rgba[i + 4] + 0.587 * rgba[i + 5] + 0.114 * rgba[i + 6];
      const u = 0.299 * rgba[i - w * 4] + 0.587 * rgba[i - w * 4 + 1] + 0.114 * rgba[i - w * 4 + 2];
      const d = 0.299 * rgba[i + w * 4] + 0.587 * rgba[i + w * 4 + 1] + 0.114 * rgba[i + w * 4 + 2];
      const lap = l + r + u + d - 4 * c;
      sum += lap;
      sumSq += lap * lap;
      count++;
    }
  }
  if (count === 0) return 0;
  const mean = sum / count;
  return Math.max(0, sumSq / count - mean * mean);
}

export async function analyzeEdgeImage(imageId: string): Promise<ImageDiagnostics> {
  const entry = EDGE_IMAGES.get(imageId);
  if (!entry) throw new Error("Image not found");
  const img = await loadHtmlImage(entry.url);
  const w = img.naturalWidth;
  const h = img.naturalHeight;
  const scale = Math.min(1, 1400 / Math.max(w, h));
  const pw = Math.max(16, Math.round(w * scale));
  const ph = Math.max(16, Math.round(h * scale));
  const cv = document.createElement("canvas");
  cv.width = pw;
  cv.height = ph;
  const ctx = cv.getContext("2d")!;
  ctx.drawImage(img, 0, 0, pw, ph);
  const rgba = ctx.getImageData(0, 0, pw, ph).data;

  const gray = new Float32Array(pw * ph);
  let chromaMild = 0;
  let chromaVivid = 0;
  let opaqueTotal = 0;
  for (let i = 0, p = 0; i < rgba.length; i += 4, p++) {
    const r = rgba[i] / 255;
    const g = rgba[i + 1] / 255;
    const b = rgba[i + 2] / 255;
    gray[p] = 0.299 * r + 0.587 * g + 0.114 * b;
    if (rgba[i + 3] < 200) continue;
    opaqueTotal++;
    const ch = Math.max(Math.abs(r - g), Math.abs(g - b), Math.abs(r - b));
    if (ch > 0.04) chromaMild++;
    if (ch > 0.14) chromaVivid++;
  }
  const denom = Math.max(1, opaqueTotal);
  const isGrayscale = chromaMild / denom < 0.015 && chromaVivid / denom < 0.0008;

  // 8x8 JPEG blockiness measured strictly across opaque pixel pairs on both X and Y axes
  let bSum = 0, bCnt = 0, iSum = 0, iCnt = 0;
  for (let y = 0; y < ph; y++) {
    for (let x = 0; x < pw - 1; x++) {
      const p0 = y * pw + x;
      const p1 = p0 + 1;
      if (rgba[p0 * 4 + 3] < 200 || rgba[p1 * 4 + 3] < 200) continue;
      const diff = Math.abs(gray[p1] - gray[p0]);
      if (x % 8 === 7) {
        bSum += diff;
        bCnt++;
      } else {
        iSum += diff;
        iCnt++;
      }
    }
  }
  for (let y = 0; y < ph - 1; y++) {
    for (let x = 0; x < pw; x++) {
      const p0 = y * pw + x;
      const p1 = p0 + pw;
      if (rgba[p0 * 4 + 3] < 200 || rgba[p1 * 4 + 3] < 200) continue;
      const diff = Math.abs(gray[p1] - gray[p0]);
      if (y % 8 === 7) {
        bSum += diff;
        bCnt++;
      } else {
        iSum += diff;
        iCnt++;
      }
    }
  }
  const ratio = iCnt > 0 && bCnt > 0 ? (bSum / bCnt) / Math.max(1e-5, iSum / iCnt) : 1.0;
  const blockiness = Math.max(0, Math.min(100, (ratio - 1.0) * 180));

  // Flat-region ratio & sparse palette check (matches backend diagnostics.py)
  let flatCount = 0;
  let opaqueCount = 0;
  const palette = new Set<number>();
  for (let y = 1; y < ph - 1; y++) {
    for (let x = 1; x < pw - 1; x++) {
      const p = y * pw + x;
      if (rgba[p * 4 + 3] < 200) continue;
      opaqueCount++;
      const gx = Math.abs(gray[p + 1] - gray[p - 1]);
      const gy = Math.abs(gray[p + pw] - gray[p - pw]);
      if (Math.hypot(gx, gy) < 0.04) flatCount++;
      if ((p & 3) === 0) {
        const i4 = p * 4;
        palette.add(((rgba[i4] >> 4) << 8) | ((rgba[i4 + 1] >> 4) << 4) | (rgba[i4 + 2] >> 4));
      }
    }
  }
  const flatRatio = opaqueCount > 0 ? flatCount / opaqueCount : 0;
  const uniqueRatio = opaqueCount > 0 ? palette.size / Math.max(1, opaqueCount / 4) : 0;

  // Noise estimate (median absolute Laplacian approx)
  const samples: number[] = [];
  for (let y = 1; y < ph - 1; y += 2) {
    for (let x = 1; x < pw - 1; x += 2) {
      const idx = y * pw + x;
      if (rgba[idx * 4 + 3] < 200) continue;
      const v =
        Math.abs(
          gray[idx - pw - 1] - 2 * gray[idx - pw] + gray[idx - pw + 1] -
          2 * gray[idx - 1] + 4 * gray[idx] - 2 * gray[idx + 1] +
          gray[idx + pw - 1] - 2 * gray[idx + pw] + gray[idx + pw + 1]
        ) * 255;
      samples.push(v);
    }
  }
  samples.sort((a, b) => a - b);
  const med = samples[Math.floor(samples.length / 2)] || 0;
  const noiseSigma = Math.max(0, Math.min(50, (med * 1.4826) / 6));

  const lapVar = computeSharpness(rgba, pw, ph);
  const sharpnessScore = Math.max(0, Math.min(100, (Math.log1p(lapVar) / Math.log1p(2500)) * 100));

  // Hard-edge & background-dominance check for text_ui parity with backend diagnostics.py
  let hardEdgeCnt = 0;
  let bgDomCnt = 0;
  for (let y = 1; y < ph - 1; y++) {
    for (let x = 1; x < pw - 1; x++) {
      const p = y * pw + x;
      if (rgba[p * 4 + 3] < 200) continue;
      if (gray[p] > 0.90 || gray[p] < 0.12) bgDomCnt++;
      const gx = Math.abs(gray[p + 1] - gray[p - 1]);
      const gy = Math.abs(gray[p + pw] - gray[p - pw]);
      if (Math.hypot(gx, gy) > 0.22) hardEdgeCnt++;
    }
  }
  const bgDominant = opaqueCount > 0 ? bgDomCnt / opaqueCount > 0.45 : false;
  const hardEdgeRatio = opaqueCount > 0 ? hardEdgeCnt / opaqueCount : 0;

  // Blur profile estimation (sharp | defocus | motion) on proxy
  let jxx = 0, jyy = 0, jxy = 0, lapP = 0, gradP = 0;
  const gs: number[] = [];
  const ls: number[] = [];
  const bStep = Math.max(1, Math.floor(Math.sqrt((pw * ph) / 14000)));
  for (let y = 1; y < ph - 1; y += bStep) {
    for (let x = 1; x < pw - 1; x += bStep) {
      const p = y * pw + x;
      if (rgba[p * 4 + 3] < 200 || rgba[(p + 1) * 4 + 3] < 200 || rgba[(p - 1) * 4 + 3] < 200 || rgba[(p + pw) * 4 + 3] < 200 || rgba[(p - pw) * 4 + 3] < 200) continue;
      const gx = -gray[p - pw - 1] + gray[p - pw + 1] - 2 * gray[p - 1] + 2 * gray[p + 1] - gray[p + pw - 1] + gray[p + pw + 1];
      const gy = -gray[p - pw - 1] - 2 * gray[p - pw] - gray[p - pw + 1] + gray[p + pw - 1] + 2 * gray[p + pw] + gray[p + pw + 1];
      const g = Math.hypot(gx, gy);
      const lv = Math.abs(gray[p - pw] + gray[p + pw] + gray[p - 1] + gray[p + 1] - 4 * gray[p]);
      gs.push(g);
      ls.push(lv);
      if (g > 0.12) {
        jxx += gx * gx;
        jyy += gy * gy;
        jxy += gx * gy;
      }
    }
  }
  if (gs.length > 20) {
    gs.sort((a, b) => a - b);
    ls.sort((a, b) => a - b);
    gradP = gs[Math.floor(gs.length * 0.98)] + 1e-5;
    lapP = ls[Math.floor(ls.length * 0.98)];
  }
  const edgeRatio = Math.max(0, gradP > 0 ? lapP / gradP - (noiseSigma / 255) * 6.0 : 0.45);
  const tr = jxx + jyy + 1e-9;
  const det = Math.sqrt(Math.max(0, (jxx - jyy) ** 2 + 4 * jxy * jxy));
  const l1 = 0.5 * (tr + det);
  const l2 = Math.max(1e-9, 0.5 * (tr - det));
  const aniso = (l1 - l2) / (l1 + l2);
  let motDeg = ((0.5 * Math.atan2(2 * jxy, jxx - jyy) + Math.PI * 0.5) * 180) / Math.PI;
  while (motDeg > 90) motDeg -= 180;
  while (motDeg < -90) motDeg += 180;
  const estDef = Math.max(0.5, Math.min(2.5, 2.05 - edgeRatio * 3.4));
  const blurType: "sharp" | "defocus" | "motion" =
    edgeRatio < 0.36 && aniso >= 0.48 ? "motion" : edgeRatio < 0.34 ? "defocus" : "sharp";
  const blurProfile = {
    blur_type: blurType,
    defocus_radius: Math.round(estDef * 100) / 100,
    motion_angle_deg: blurType === "motion" ? Math.round(motDeg * 10) / 10 : 0,
    motion_length_px: blurType === "motion" ? Math.round(Math.max(3, Math.min(13, 3 + (0.4 - edgeRatio) * 32)) * 10) / 10 : 0,
    anisotropy: Math.round(aniso * 1000) / 1000,
    confidence: Math.round(Math.min(1, blurType === "motion" ? aniso * 1.1 : blurType === "defocus" ? (0.38 - edgeRatio) * 3 : (edgeRatio - 0.3) * 3.2) * 100) / 100,
  };

  let contentType: ImageDiagnostics["content_type"] = "photo";
  const reasons: string[] = [];
  if (isGrayscale && bgDominant && flatRatio > 0.62 && hardEdgeRatio > 0.012) {
    contentType = "text_ui";
    reasons.push("High-contrast monochrome document or text scan detected");
  } else if (bgDominant && flatRatio > 0.56 && uniqueRatio < 0.16 && hardEdgeRatio > 0.012) {
    contentType = "text_ui";
    reasons.push("Flat UI background with crisp typography edges detected");
  } else if (isGrayscale) {
    contentType = "scanned_vintage";
    reasons.push("Monochrome image detected in browser diagnostics.");
  } else if (blockiness >= 18) {
    contentType = "web_photo";
    reasons.push(`Significant 8x8 JPEG macroblocking detected (score ${Math.round(blockiness)}/100).`);
  } else if (flatRatio > 0.62 && uniqueRatio < 0.14) {
    contentType = "art_anime";
    reasons.push("Large flat color regions and sparse palette suggest illustration or anime");
  } else if (sharpnessScore > 30 && noiseSigma < 2.2) {
    contentType = "photo";
    reasons.push("Clean photographic detail detected.");
  } else {
    contentType = "web_photo";
    reasons.push("Ready for client-side WebGPU super-resolution.");
  }

  // Smart cache- & resolution-aware model routing
  const balancedCached = await isEdgeModelCached("/api/edge-model/balanced_2x");
  let recModel = "general";
  let recScale = maxSideScale(w, h);
  let useOptical1x = false;
  const isColorUi = contentType === "text_ui" && !isGrayscale;

  if (contentType === "text_ui") {
    if (isColorUi) {
      recModel = "none";
      recScale = Math.max(w, h) >= 960 && blockiness < 20 ? 1 : 2;
      useOptical1x = recScale === 1;
      reasons.unshift(
        "Colorful UI / typography detected — Zero-Halo Optical sharpening preserves exact button colors and small words without AI hallucination"
      );
    } else if (Math.max(w, h) >= 1400 && blockiness < 20) {
      recModel = "none";
      recScale = 1;
      useOptical1x = true;
      reasons.unshift("High-resolution clean document — Optical Sharpen 1x preserves native text with zero AI hallucination");
    } else {
      recModel = "text";
      recScale = 2;
    }
  } else if (Math.max(w, h) >= 1600 && blockiness < 20) {
    recModel = "none";
    recScale = 1;
    useOptical1x = true;
    reasons.unshift("High-resolution clean image — Optical Sharpen 1x preserves native detail with zero AI hallucination");
  } else if (contentType === "web_photo" && blockiness >= 22) {
    recModel = "web_photo";
    recScale = 4;
  } else if (contentType === "art_anime" || Math.max(w, h) < 800) {
    recModel = "general";
    recScale = 4;
  } else if (Math.max(w, h) >= 800) {
    recModel = balancedCached ? "balanced_2x" : "general";
    recScale = 2;
  }

  const allowAutoDeblur = contentType !== "text_ui" && contentType !== "art_anime" && sharpnessScore < 55;
  if (allowAutoDeblur && blurType === "motion") {
    reasons.push(`Directional motion blur detected (${blurProfile.motion_angle_deg >= 0 ? "+" : ""}${Math.round(blurProfile.motion_angle_deg)} deg, ~${Math.round(blurProfile.motion_length_px)} px)`);
  } else if (allowAutoDeblur && blurType === "defocus") {
    reasons.push(`Lens defocus softness detected (est. r=${blurProfile.defocus_radius.toFixed(1)})`);
  }

  const toneStats = estimateEdgeAutoTone(rgba, pw, ph);
  const recColorLock = isColorUi ? (recScale === 1 ? 0 : 0.85) : useOptical1x || isGrayscale ? 0 : 0.45;
  const recSharpen = isColorUi ? (recScale === 1 ? 0.32 : 0.38) : useOptical1x ? 0.45 : sharpnessScore < 35 ? 0.16 : 0.12;
  const recMicro = isColorUi ? (recScale === 1 ? 0.12 : 0.14) : useOptical1x ? 0.3 : 0;
  const recClarity = contentType === "text_ui" ? 0 : useOptical1x ? 0.15 : 0;
  const recHalo = contentType === "text_ui" ? 0.94 : useOptical1x ? 0.92 : 0.88;
  const recDenoiseChroma =
    (contentType === "photo" || contentType === "web_photo") && !isGrayscale && noiseSigma >= 5.5 && useOptical1x
      ? Math.round(Math.max(0.2, Math.min(0.65, (noiseSigma - 4) / 14)) * 100) / 100
      : 0;
  const recDenoiseLuma =
    (contentType === "photo" || contentType === "web_photo") && !isGrayscale && noiseSigma >= 5.5 && useOptical1x
      ? Math.round(Math.max(0.1, Math.min(0.38, (noiseSigma - 5) / 22)) * 100) / 100
      : 0;

  return {
    width: w,
    height: h,
    megapixels: Math.round((w * h) / 10_000) / 100,
    jpeg_blockiness: Math.round(blockiness * 10) / 10,
    noise_sigma: Math.round(noiseSigma * 100) / 100,
    sharpness_score: Math.round(sharpnessScore * 10) / 10,
    is_grayscale: isGrayscale,
    has_alpha: entry.record.has_alpha,
    content_type: contentType,
    faces: [],
    scratch_score: 0,
    color_cast: toneStats.colorCast,
    haze_score: toneStats.hazeScore,
    dynamic_range: toneStats.dynamicRange,
    auto_tone_recipe: toneStats.recipe,
    blur_profile: blurProfile,
    recommended_pipeline: {
      model_id: recModel,
      scale_factor: recScale,
      dejpeg: false,
      denoise_strength: 0,
      denoise_luma: recDenoiseLuma,
      denoise_chroma: recDenoiseChroma,
      scunet_denoise: false,
      face_restore: false,
      inpaint_auto: false,
      colorize: false,
      ai_deblur: false,
      color_lock: recColorLock,
      deblur_mode: useOptical1x && allowAutoDeblur ? (blurType === "motion" ? "motion" : blurType === "defocus" ? "defocus" : "auto") : "off",
      deblur_radius: blurType === "motion" ? blurProfile.motion_length_px : blurProfile.defocus_radius,
      deblur_angle: blurProfile.motion_angle_deg,
      sharpen_amount: recSharpen,
      micro_detail: recMicro,
      clarity: recClarity,
      edge_masking: 0.015,
      halo_guard: recHalo,
      luminance_only: true,
      split_shadow_sat: 0,
      split_highlight_sat: 0,
    },
    reasons,
  };
}

export async function resolveEdgeAutoOptions(
  imageId: string,
  options: PipelineOptions,
  existingDiag?: ImageDiagnostics | null
): Promise<{ resolved: PipelineOptions; diag: ImageDiagnostics | null; autoUsed: boolean }> {
  if (options.model_id !== "auto") {
    return { resolved: options, diag: existingDiag ?? null, autoUsed: false };
  }
  const diag = existingDiag ?? (await analyzeEdgeImage(imageId));
  const rec = diag.recommended_pipeline;
  const resolved: PipelineOptions = {
    ...options,
    model_id: rec.model_id ?? "general",
    scale_factor:
      options.target_width || options.target_height
        ? options.scale_factor
        : (rec.scale_factor ?? (rec.model_id === "none" ? 1 : 4)),
    deblur_mode: options.deblur_mode === "off" ? (rec.deblur_mode ?? "off") : options.deblur_mode,
    deblur_radius: options.deblur_mode === "off" ? (rec.deblur_radius ?? options.deblur_radius) : options.deblur_radius,
    deblur_angle: options.deblur_mode === "off" ? (rec.deblur_angle ?? options.deblur_angle) : options.deblur_angle,
    sharpen_amount: options.sharpen_amount <= 0.15 ? (rec.sharpen_amount ?? options.sharpen_amount) : options.sharpen_amount,
    micro_detail: options.micro_detail <= 0.01 ? (rec.micro_detail ?? options.micro_detail) : options.micro_detail,
    clarity: options.clarity <= 0.01 ? (rec.clarity ?? options.clarity) : options.clarity,
    halo_guard: rec.halo_guard ?? options.halo_guard,
    color_lock: rec.color_lock ?? options.color_lock,
    denoise_luma: options.denoise_luma <= 0.005 ? (rec.denoise_luma ?? options.denoise_luma) : options.denoise_luma,
    denoise_chroma: options.denoise_chroma <= 0.005 ? (rec.denoise_chroma ?? options.denoise_chroma) : options.denoise_chroma,
  };
  return { resolved, diag, autoUsed: true };
}

function maxSideScale(w: number, h: number): number {
  return Math.max(w, h) <= 640 ? 4 : 2;
}

function applyPreEditsCanvas(
  src: HTMLCanvasElement,
  crop: CropRect | null,
  rotateDeg: number,
  straightenDeg: number,
  flipH: boolean,
  flipV: boolean
): HTMLCanvasElement {
  let sx = 0, sy = 0, sw = src.width, sh = src.height;
  if (crop) {
    sx = Math.round(Math.max(0, Math.min(0.99, crop.x)) * src.width);
    sy = Math.round(Math.max(0, Math.min(0.99, crop.y)) * src.height);
    sw = Math.max(1, Math.min(src.width - sx, Math.round(crop.w * src.width)));
    sh = Math.max(1, Math.min(src.height - sy, Math.round(crop.h * src.height)));
  }
  const rot90 = ((Math.round(rotateDeg) % 360) + 360) % 360;
  const swap = rot90 === 90 || rot90 === 270;
  const out = document.createElement("canvas");
  out.width = swap ? sh : sw;
  out.height = swap ? sw : sh;
  const ctx = out.getContext("2d")!;
  ctx.translate(out.width / 2, out.height / 2);
  ctx.rotate(((rot90 + straightenDeg) * Math.PI) / 180);
  ctx.scale(flipH ? -1 : 1, flipV ? -1 : 1);
  ctx.drawImage(src, sx, sy, sw, sh, -sw / 2, -sh / 2, sw, sh);
  return out;
}

function computeTileStarts(size: number, tileSize: number, overlap: number): number[] {
  if (size <= tileSize) return [0];
  const step = Math.max(32, tileSize - overlap);
  const starts: number[] = [];
  for (let p = 0; p < size - tileSize; p += step) starts.push(p);
  const last = size - tileSize;
  if (!starts.length || starts[starts.length - 1] !== last) starts.push(last);
  return starts;
}

function hann1d(length: number, padStart: number, padEnd: number): Float32Array {
  const w = new Float32Array(length);
  w.fill(1);
  for (let i = 0; i < padStart; i++) {
    w[i] = Math.max(1e-4, 0.5 * (1 - Math.cos((Math.PI * i) / padStart)));
  }
  for (let i = 0; i < padEnd; i++) {
    const idx = length - padEnd + i;
    w[idx] = Math.max(1e-4, 0.5 * (1 + Math.cos((Math.PI * i) / padEnd)));
  }
  return w;
}

async function runOnnxTiled(
  srcCanvas: HTMLCanvasElement,
  modelId: string,
  onProgress?: (frac: number, msg: string) => void,
  onLivePreview?: (dataUrl: string) => void
): Promise<{ canvas: HTMLCanvasElement; scale: number }> {
  const spec = EDGE_MODELS.find((m) => m.id === modelId) || EDGE_MODELS[0];
  let { session: sess, ep, ort } = await getSession(spec.id, onProgress);
  let inName = sess.inputNames[0];
  let outName = sess.outputNames[0];
  const scale = spec.scale;

  const w = srcCanvas.width;
  const h = srcCanvas.height;
  const srcData = srcCanvas.getContext("2d")!.getImageData(0, 0, w, h).data;

  const tile = spec.fixedSize || spec.tileSize;
  const ov = spec.overlap;
  const ys = computeTileStarts(h, tile, ov);
  const xs = computeTileStarts(w, tile, ov);
  const total = ys.length * xs.length;

  const outW = w * scale;
  const outH = h * scale;
  const accum = new Float32Array(outW * outH * 3);
  const wSum = new Float32Array(outW * outH);

  let done = 0;
  for (let yi = 0; yi < ys.length; yi++) {
    const y0 = ys[yi];
    const y1 = Math.min(h, y0 + tile);
    const th = y1 - y0;
    for (let xi = 0; xi < xs.length; xi++) {
      const x0 = xs[xi];
      const x1 = Math.min(w, x0 + tile);
      const tw = x1 - x0;

      const padM = spec.padMultiple;
      const pH = spec.fixedSize ? spec.fixedSize : padM > 1 ? Math.ceil(th / padM) * padM : th;
      const pW = spec.fixedSize ? spec.fixedSize : padM > 1 ? Math.ceil(tw / padM) * padM : tw;

      const chw = new Float32Array(3 * pH * pW);
      for (let py = 0; py < pH; py++) {
        const sy = y0 + Math.min(th - 1, py);
        for (let px = 0; px < pW; px++) {
          const sx = x0 + Math.min(tw - 1, px);
          const si = (sy * w + sx) * 4;
          const di = py * pW + px;
          chw[di] = srcData[si] / 255;
          chw[pH * pW + di] = srcData[si + 1] / 255;
          chw[2 * pH * pW + di] = srcData[si + 2] / 255;
        }
      }

      const tensor = new ort.Tensor("float32", chw, [1, 3, pH, pW]);
      let results: OrtNS.InferenceSession.OnnxValueMapType;
      try {
        results = await sess.run({ [inName]: tensor });
      } catch (err) {
        if (ep === "webgpu") {
          onProgress?.(0.3, `WebGPU kernel unsupported on ${spec.name}; retrying in WASM...`);
          const fallback = await getSession(spec.id, onProgress, true);
          sess = fallback.session;
          ep = fallback.ep;
          inName = sess.inputNames[0];
          outName = sess.outputNames[0];
          results = await sess.run({ [inName]: tensor });
        } else {
          throw err;
        }
      }
      const outTensor = results[outName];
      const outArr = outTensor.data as Float32Array;
      const [, , resH, resW] = outTensor.dims;

      const thOut = th * scale;
      const twOut = tw * scale;
      const padTop = yi > 0 ? Math.min(ov * scale, Math.floor(thOut / 2)) : 0;
      const padBot = yi < ys.length - 1 ? Math.min(ov * scale, Math.floor(thOut / 2)) : 0;
      const padLeft = xi > 0 ? Math.min(ov * scale, Math.floor(twOut / 2)) : 0;
      const padRight = xi < xs.length - 1 ? Math.min(ov * scale, Math.floor(twOut / 2)) : 0;
      const wy = hann1d(thOut, padTop, padBot);
      const wx = hann1d(twOut, padLeft, padRight);

      for (let oy = 0; oy < thOut; oy++) {
        const gy = y0 * scale + oy;
        const rY = Math.min(resH - 1, oy);
        for (let ox = 0; ox < twOut; ox++) {
          const gx = x0 * scale + ox;
          const rX = Math.min(resW - 1, ox);
          const wgt = wy[oy] * wx[ox];
          const si = rY * resW + rX;
          const gi = gy * outW + gx;
          const gi3 = gi * 3;
          accum[gi3] += Math.max(0, Math.min(1, outArr[si])) * wgt;
          accum[gi3 + 1] += Math.max(0, Math.min(1, outArr[resH * resW + si])) * wgt;
          accum[gi3 + 2] += Math.max(0, Math.min(1, outArr[2 * resH * resW + si])) * wgt;
          wSum[gi] += wgt;
        }
      }

      done++;
      const frac = 0.28 + 0.62 * (done / Math.max(1, total));
      onProgress?.(frac, `WebGPU tile ${done}/${total} (${spec.name})...`);

      if (onLivePreview && total > 1 && (done === 1 || done % 2 === 0 || done === total)) {
        const pCv = bufferToCanvas(accum, wSum, outW, outH);
        onLivePreview(pCv.toDataURL("image/jpeg", 0.72));
      }
      // Yield to UI thread so progress & progressive tiles paint smoothly
      await new Promise((r) => setTimeout(r, 0));
    }
  }

  return { canvas: bufferToCanvas(accum, wSum, outW, outH), scale };
}

function bufferToCanvas(accum: Float32Array, wSum: Float32Array, w: number, h: number): HTMLCanvasElement {
  const cv = document.createElement("canvas");
  cv.width = w;
  cv.height = h;
  const ctx = cv.getContext("2d")!;
  const img = ctx.createImageData(w, h);
  const d = img.data;
  for (let i = 0; i < w * h; i++) {
    const inv = 1 / Math.max(1e-6, wSum[i]);
    const i3 = i * 3;
    const i4 = i * 4;
    d[i4] = Math.round(Math.max(0, Math.min(1, accum[i3] * inv)) * 255);
    d[i4 + 1] = Math.round(Math.max(0, Math.min(1, accum[i3 + 1] * inv)) * 255);
    d[i4 + 2] = Math.round(Math.max(0, Math.min(1, accum[i3 + 2] * inv)) * 255);
    d[i4 + 3] = 255;
  }
  ctx.putImageData(img, 0, 0);
  return cv;
}

function infernoColor(v: number): [number, number, number] {
  const t = Math.max(0, Math.min(1, v));
  if (t < 0.25) {
    const k = t / 0.25;
    return [Math.round(k * 80), Math.round(k * 18), Math.round(k * 110)];
  }
  if (t < 0.5) {
    const k = (t - 0.25) / 0.25;
    return [Math.round(80 + k * 115), Math.round(18 + k * 34), Math.round(110 - k * 10)];
  }
  if (t < 0.78) {
    const k = (t - 0.5) / 0.28;
    return [Math.round(195 + k * 52), Math.round(52 + k * 120), Math.round(100 - k * 78)];
  }
  const k = (t - 0.78) / 0.22;
  return [Math.round(247 + k * 5), Math.round(172 + k * 82), Math.round(22 + k * 170)];
}

function makeHeatmapDataUrl(enhanced: HTMLCanvasElement, baseline: HTMLCanvasElement): { url: string; mad: number } {
  // Downsample heatmap generation to max 1024px long edge for 6-10x faster browser turnaround
  const maxHm = 1024;
  const sc = Math.min(1, maxHm / Math.max(enhanced.width, enhanced.height));
  const w = Math.max(1, Math.round(enhanced.width * sc));
  const h = Math.max(1, Math.round(enhanced.height * sc));
  const eCv = document.createElement("canvas");
  eCv.width = w; eCv.height = h;
  eCv.getContext("2d")!.drawImage(enhanced, 0, 0, w, h);
  const bCv = document.createElement("canvas");
  bCv.width = w; bCv.height = h;
  bCv.getContext("2d")!.drawImage(baseline, 0, 0, w, h);
  const eData = eCv.getContext("2d")!.getImageData(0, 0, w, h).data;
  const bData = bCv.getContext("2d")!.getImageData(0, 0, w, h).data;
  const cv = document.createElement("canvas");
  cv.width = w;
  cv.height = h;
  const ctx = cv.getContext("2d")!;
  const out = ctx.createImageData(w, h);
  let sumDiff = 0;
  let opaqueCnt = 0;
  const samples: number[] = [];
  const sampleStep = Math.max(1, Math.floor((w * h) / 12000));
  for (let p = 0; p < w * h; p += sampleStep) {
    const i = p * 4;
    if (eData[i + 3] < 8) continue;
    const d = (Math.abs(eData[i] - bData[i]) + Math.abs(eData[i + 1] - bData[i + 1]) + Math.abs(eData[i + 2] - bData[i + 2])) / (3 * 255);
    if (d > 0.002) samples.push(d);
  }
  samples.sort((a, b) => a - b);
  const p99 = samples.length ? samples[Math.min(samples.length - 1, Math.floor(samples.length * 0.99))] : 0.1;
  const gain = Math.min(20, Math.max(5.5, 0.72 / Math.max(0.015, p99)));
  for (let i = 0; i < eData.length; i += 4) {
    const a = eData[i + 3];
    if (a < 8) {
      out.data[i] = 0; out.data[i + 1] = 0; out.data[i + 2] = 0; out.data[i + 3] = 0;
      continue;
    }
    const d = (Math.abs(eData[i] - bData[i]) + Math.abs(eData[i + 1] - bData[i + 1]) + Math.abs(eData[i + 2] - bData[i + 2])) / (3 * 255);
    sumDiff += d;
    opaqueCnt++;
    const [r, g, b] = infernoColor(d * gain);
    out.data[i] = r; out.data[i + 1] = g; out.data[i + 2] = b; out.data[i + 3] = a;
  }
  ctx.putImageData(out, 0, 0);
  return { url: cv.toDataURL("image/png"), mad: sumDiff / Math.max(1, opaqueCnt) };
}

export async function computeEdgeSubjectMask(
  srcCanvas: HTMLCanvasElement,
  featherPx: number,
  onProgress?: (frac: number, msg: string) => void,
  cutoutModel: "fast" | "pro" = "fast"
): Promise<Float32Array> {
  const isPro = cutoutModel === "pro";
  const modelId = isPro ? "birefnet" : "subject_mask";
  const sz = isPro ? 1024 : 320;
  const { session, ort } = await getSession(modelId, onProgress);
  const off = document.createElement("canvas");
  off.width = sz;
  off.height = sz;
  const oCtx = off.getContext("2d")!;
  oCtx.drawImage(srcCanvas, 0, 0, sz, sz);
  const rgba = oCtx.getImageData(0, 0, sz, sz).data;
  const chw = new Float32Array(3 * sz * sz);
  const mean = [0.485, 0.456, 0.406];
  const std = [0.229, 0.224, 0.225];
  for (let i = 0; i < sz * sz; i++) {
    const si = i * 4;
    chw[i] = (rgba[si] / 255 - mean[0]) / std[0];
    chw[sz * sz + i] = (rgba[si + 1] / 255 - mean[1]) / std[1];
    chw[2 * sz * sz + i] = (rgba[si + 2] / 255 - mean[2]) / std[2];
  }
  const tensor = new ort.Tensor("float32", chw, [1, 3, sz, sz]);
  const outMap = await session.run({ [session.inputNames[0]]: tensor });
  const pred = outMap[session.outputNames[0]].data as Float32Array;
  let mn = Infinity, mx = -Infinity;
  if (!isPro) {
    for (let i = 0; i < pred.length; i++) {
      if (pred[i] < mn) mn = pred[i];
      if (pred[i] > mx) mx = pred[i];
    }
  }
  const rng = Math.max(1e-6, mx - mn);
  // Render mask into canvas and smoothly resize to target dimensions
  const mCv = document.createElement("canvas");
  mCv.width = sz;
  mCv.height = sz;
  const mCtx = mCv.getContext("2d")!;
  const mImg = mCtx.createImageData(sz, sz);
  for (let i = 0; i < sz * sz; i++) {
    const p01 = isPro
      ? 1 / (1 + Math.exp(-Math.max(-20, Math.min(20, pred[i])))) // BiRefNet raw logits -> sigmoid
      : Math.max(0, Math.min(1, (pred[i] - mn) / rng));
    const v = Math.round(p01 * 255);
    const o4 = i * 4;
    mImg.data[o4] = v;
    mImg.data[o4 + 1] = v;
    mImg.data[o4 + 2] = v;
    mImg.data[o4 + 3] = 255;
  }
  mCtx.putImageData(mImg, 0, 0);

  const dst = document.createElement("canvas");
  dst.width = srcCanvas.width;
  dst.height = srcCanvas.height;
  const dCtx = dst.getContext("2d")!;
  const fSig = isPro ? featherPx * 0.28 : featherPx * 0.45;
  if (featherPx > 0.5) dCtx.filter = `blur(${Math.max(0.5, fSig).toFixed(1)}px)`;
  dCtx.drawImage(mCv, 0, 0, dst.width, dst.height);
  const res = dCtx.getImageData(0, 0, dst.width, dst.height).data;
  const mask = new Float32Array(dst.width * dst.height);
  for (let i = 0; i < mask.length; i++) mask[i] = res[i * 4] / 255;
  return mask;
}

export async function runEdgeSamClickMask(
  imageId: string,
  rx: number,
  ry: number,
  onProgress?: (frac: number, msg: string) => void,
  promptPoints?: SamPromptPoint[]
): Promise<{ maskCanvas: HTMLCanvasElement; iou: number }> {
  const entry = EDGE_IMAGES.get(imageId);
  if (!entry) throw new Error("Image not found");
  const samSize = 1024;
  let cached = SAM_EMBED_CACHE.get(imageId);
  const ort = await getOrt();

  if (!cached) {
    const img = await loadHtmlImage(entry.url);
    const origW = img.naturalWidth;
    const origH = img.naturalHeight;
    const scale = samSize / Math.max(1, Math.max(origW, origH));
    const resW = Math.max(1, Math.min(samSize, Math.round(origW * scale)));
    const resH = Math.max(1, Math.min(samSize, Math.round(origH * scale)));
    const off = document.createElement("canvas");
    off.width = resW;
    off.height = resH;
    const oCtx = off.getContext("2d")!;
    oCtx.drawImage(img, 0, 0, resW, resH);
    const rgba = oCtx.getImageData(0, 0, resW, resH).data;
    const chw = new Float32Array(3 * samSize * samSize);
    const mean = [0.485, 0.456, 0.406];
    const std = [0.229, 0.224, 0.225];
    for (let y = 0; y < resH; y++) {
      for (let x = 0; x < resW; x++) {
        const si = (y * resW + x) * 4;
        const di = y * samSize + x;
        chw[di] = (rgba[si] / 255 - mean[0]) / std[0];
        chw[samSize * samSize + di] = (rgba[si + 1] / 255 - mean[1]) / std[1];
        chw[2 * samSize * samSize + di] = (rgba[si + 2] / 255 - mean[2]) / std[2];
      }
    }
    const { session: enc } = await getSession("sam_encoder", onProgress);
    onProgress?.(0.55, "Encoding image for SlimSAM...");
    const encOut = await enc.run({
      pixel_values: new ort.Tensor("float32", chw, [1, 3, samSize, samSize]),
    });
    const embT = encOut.image_embeddings;
    const posT = encOut.image_positional_embeddings;
    cached = {
      emb: new Float32Array(embT.data as Float32Array),
      embDims: [...embT.dims],
      pos: new Float32Array(posT.data as Float32Array),
      posDims: [...posT.dims],
      resW,
      resH,
      origW,
      origH,
    };
    SAM_EMBED_CACHE.set(imageId, cached);
    if (SAM_EMBED_CACHE.size > 4) {
      const oldest = SAM_EMBED_CACHE.keys().next().value;
      if (oldest) SAM_EMBED_CACHE.delete(oldest);
    }
  }

  const { session: dec } = await getSession("sam_decoder", onProgress);
  const ptsList: SamPromptPoint[] =
    promptPoints && promptPoints.length > 0
      ? promptPoints.slice(0, 12)
      : [{ x: rx, y: ry, label: 1 }];
  const nPts = ptsList.length;
  const ptArr = new Float32Array(nPts * 2);
  const lbArr = new BigInt64Array(nPts);
  for (let i = 0; i < nPts; i++) {
    ptArr[i * 2] = Math.max(0, Math.min(1, ptsList[i].x)) * cached.resW;
    ptArr[i * 2 + 1] = Math.max(0, Math.min(1, ptsList[i].y)) * cached.resH;
    lbArr[i] = BigInt(ptsList[i].label === 0 ? 0 : 1);
  }
  const decOut = await dec.run({
    input_points: new ort.Tensor("float32", ptArr, [1, 1, nPts, 2]),
    input_labels: new ort.Tensor("int64", lbArr, [1, 1, nPts]),
    image_embeddings: new ort.Tensor("float32", cached.emb, cached.embDims),
    image_positional_embeddings: new ort.Tensor("float32", cached.pos, cached.posDims),
  });
  const iouArr = decOut.iou_scores.data as Float32Array;
  let bestIdx = 0;
  for (let i = 1; i < iouArr.length; i++) {
    if (iouArr[i] > iouArr[bestIdx]) bestIdx = i;
  }
  const bestIou = iouArr[bestIdx] ?? 0;
  const masksData = decOut.pred_masks.data as Float32Array;
  const maskDims = decOut.pred_masks.dims;
  const mh = maskDims[maskDims.length - 2] ?? 256;
  const mw = maskDims[maskDims.length - 1] ?? 256;
  const plane = mw * mh;
  const offset = bestIdx * plane;
  const cropW = Math.max(1, Math.min(mw, Math.round(cached.resW * (mw / samSize))));
  const cropH = Math.max(1, Math.min(mh, Math.round(cached.resH * (mh / samSize))));

  const mCv = document.createElement("canvas");
  mCv.width = cropW;
  mCv.height = cropH;
  const mCtx = mCv.getContext("2d")!;
  const mImg = mCtx.createImageData(cropW, cropH);
  for (let y = 0; y < cropH; y++) {
    for (let x = 0; x < cropW; x++) {
      const logit = masksData[offset + y * mw + x];
      const o4 = (y * cropW + x) * 4;
      if (logit > 0) {
        mImg.data[o4] = 255;
        mImg.data[o4 + 1] = 255;
        mImg.data[o4 + 2] = 255;
        mImg.data[o4 + 3] = 255;
      }
    }
  }
  mCtx.putImageData(mImg, 0, 0);

  const outCv = document.createElement("canvas");
  outCv.width = cached.origW;
  outCv.height = cached.origH;
  outCv.getContext("2d")!.drawImage(mCv, 0, 0, cached.origW, cached.origH);
  return { maskCanvas: outCv, iou: bestIou };
}

/**
 * Neural LaMa FFC 512px cropped-ROI object eraser with harmonic diffusion fallback.
 * Leaves unmasked pixels bit-identical by feather-blending strictly inside the mask.
 */
export async function computeEdgeSubjectMaskById(
  imageId: string,
  cutoutModel: "fast" | "pro" = "fast"
): Promise<Float32Array | null> {
  const entry = EDGE_IMAGES.get(imageId);
  if (!entry) return null;
  const img = await loadHtmlImage(entry.url);
  const cv = imageToCanvas(img, 1800);
  return computeEdgeSubjectMask(cv, 4, undefined, cutoutModel);
}

export async function runEdgeLamaInpaint(
  srcCanvas: HTMLCanvasElement,
  maskDataUrl: string,
  onProgress?: (frac: number, msg: string) => void
): Promise<{ canvas: HTMLCanvasElement; maskedPixels: number; usedNeural: boolean }> {
  const w = srcCanvas.width;
  const h = srcCanvas.height;
  const maskImg = await loadHtmlImage(maskDataUrl);
  const mCv = document.createElement("canvas");
  mCv.width = w;
  mCv.height = h;
  const mCtx = mCv.getContext("2d")!;
  mCtx.drawImage(maskImg, 0, 0, w, h);
  const mRgba = mCtx.getImageData(0, 0, w, h).data;

  let minX = w, minY = h, maxX = -1, maxY = -1, maskedPixels = 0;
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      const i4 = (y * w + x) * 4;
      if (mRgba[i4] > 100 && mRgba[i4 + 3] > 100) {
        maskedPixels++;
        if (x < minX) minX = x;
        if (x > maxX) maxX = x;
        if (y < minY) minY = y;
        if (y > maxY) maxY = y;
      }
    }
  }
  if (maskedPixels === 0 || maxX < minX || maxY < minY) {
    return { canvas: srcCanvas, maskedPixels: 0, usedNeural: false };
  }

  try {
    const { session, ort } = await getSession("lama_inpaint", onProgress);
    onProgress?.(0.18, "Running neural LaMa object eraser...");

    // Expand tight bbox into a context-rich square ROI
    const bw = maxX - minX + 1;
    const bh = maxY - minY + 1;
    const pad = Math.max(48, Math.round(Math.max(bw, bh) * 0.45));
    let side = Math.max(Math.min(Math.min(w, h), 256), Math.max(bw, bh) + pad * 2);
    side = Math.min(side, Math.max(w, h));
    const cx = (minX + maxX) * 0.5;
    const cy = (minY + maxY) * 0.5;
    const rx0 = Math.max(0, Math.min(w - Math.min(w, side), Math.round(cx - side * 0.5)));
    const ry0 = Math.max(0, Math.min(h - Math.min(h, side), Math.round(cy - side * 0.5)));
    const rw = Math.min(w - rx0, side);
    const rh = Math.min(h - ry0, side);

    const sz = 512;
    const roiImgCv = document.createElement("canvas");
    roiImgCv.width = sz; roiImgCv.height = sz;
    roiImgCv.getContext("2d")!.drawImage(srcCanvas, rx0, ry0, rw, rh, 0, 0, sz, sz);
    const roiRgba = roiImgCv.getContext("2d")!.getImageData(0, 0, sz, sz).data;

    const roiMaskCv = document.createElement("canvas");
    roiMaskCv.width = sz; roiMaskCv.height = sz;
    const rmCtx = roiMaskCv.getContext("2d")!;
    rmCtx.filter = "blur(1.5px)";
    rmCtx.drawImage(mCv, rx0, ry0, rw, rh, 0, 0, sz, sz);
    const rmRgba = rmCtx.getImageData(0, 0, sz, sz).data;

    const imgChw = new Float32Array(3 * sz * sz);
    const rawBin = new Uint8Array(sz * sz);
    for (let i = 0; i < sz * sz; i++) {
      const i4 = i * 4;
      imgChw[i] = roiRgba[i4] / 255;
      imgChw[sz * sz + i] = roiRgba[i4 + 1] / 255;
      imgChw[2 * sz * sz + i] = roiRgba[i4 + 2] / 255;
      if (rmRgba[i4] > 64 && rmRgba[i4 + 3] > 64) rawBin[i] = 1;
    }
    // 3px dilation in 512 space so object boundaries leave zero halo
    const mChw = new Float32Array(sz * sz);
    for (let y = 0; y < sz; y++) {
      const y0 = Math.max(0, y - 3), y1 = Math.min(sz - 1, y + 3);
      for (let x = 0; x < sz; x++) {
        const x0 = Math.max(0, x - 3), x1 = Math.min(sz - 1, x + 3);
        let hit = 0;
        for (let yy = y0; yy <= y1 && !hit; yy++) {
          const row = yy * sz;
          for (let xx = x0; xx <= x1; xx++) {
            if (rawBin[row + xx]) { hit = 1; break; }
          }
        }
        mChw[y * sz + x] = hit;
      }
    }

    const inNames = session.inputNames;
    const feeds: Record<string, OrtNS.Tensor> = {
      [inNames[0]]: new ort.Tensor("float32", imgChw, [1, 3, sz, sz]),
      [inNames[1]]: new ort.Tensor("float32", mChw, [1, 1, sz, sz]),
    };
    const outMap = await session.run(feeds);
    const outArr = outMap[session.outputNames[0]].data as Float32Array;
    const plane = sz * sz;
    const patchCv = document.createElement("canvas");
    patchCv.width = sz; patchCv.height = sz;
    const pCtx = patchCv.getContext("2d")!;
    const pImg = pCtx.createImageData(sz, sz);
    for (let i = 0; i < plane; i++) {
      const i4 = i * 4;
      pImg.data[i4] = Math.round(Math.max(0, Math.min(255, outArr[i])));
      pImg.data[i4 + 1] = Math.round(Math.max(0, Math.min(255, outArr[plane + i])));
      pImg.data[i4 + 2] = Math.round(Math.max(0, Math.min(255, outArr[2 * plane + i])));
      pImg.data[i4 + 3] = 255;
    }
    pCtx.putImageData(pImg, 0, 0);

    const outCv = document.createElement("canvas");
    outCv.width = w; outCv.height = h;
    const oCtx = outCv.getContext("2d")!;
    oCtx.drawImage(srcCanvas, 0, 0);

    const roiPatch = document.createElement("canvas");
    roiPatch.width = rw; roiPatch.height = rh;
    roiPatch.getContext("2d")!.drawImage(patchCv, 0, 0, rw, rh);
    const patchRgba = roiPatch.getContext("2d")!.getImageData(0, 0, rw, rh).data;

    // Feather-blend back onto output STRICTLY inside mask so unmasked pixels stay untouched
    const featherCv = document.createElement("canvas");
    featherCv.width = rw; featherCv.height = rh;
    const fCtx = featherCv.getContext("2d")!;
    fCtx.filter = "blur(2px)";
    fCtx.drawImage(mCv, rx0, ry0, rw, rh, 0, 0, rw, rh);
    const fRgba = fCtx.getImageData(0, 0, rw, rh).data;

    const dstImg = oCtx.getImageData(rx0, ry0, rw, rh);
    const dstD = dstImg.data;
    for (let i = 0; i < rw * rh; i++) {
      const i4 = i * 4;
      const a = (fRgba[i4] / 255) * (fRgba[i4 + 3] / 255);
      if (a <= 0.01) continue;
      const inv = 1 - a;
      dstD[i4] = Math.round(dstD[i4] * inv + patchRgba[i4] * a);
      dstD[i4 + 1] = Math.round(dstD[i4 + 1] * inv + patchRgba[i4 + 1] * a);
      dstD[i4 + 2] = Math.round(dstD[i4 + 2] * inv + patchRgba[i4 + 2] * a);
    }
    oCtx.putImageData(dstImg, rx0, ry0);
    return { canvas: outCv, maskedPixels, usedNeural: true };
  } catch {
    const fb = await inpaintCanvasBrowser(srcCanvas, maskDataUrl);
    return { canvas: fb.canvas, maskedPixels: fb.maskedPixels, usedNeural: false };
  }
}

async function computeEdgeDepthMap(
  srcCanvas: HTMLCanvasElement,
  onProgress?: (frac: number, msg: string) => void
): Promise<Float32Array> {
  const { session, ort } = await getSession("depth_anything", onProgress);
  const sz = 392; // 28 * 14 (fast ViT-S multiple of 14)
  const off = document.createElement("canvas");
  off.width = sz;
  off.height = sz;
  const oCtx = off.getContext("2d")!;
  oCtx.drawImage(srcCanvas, 0, 0, sz, sz);
  const rgba = oCtx.getImageData(0, 0, sz, sz).data;
  const chw = new Float32Array(3 * sz * sz);
  const mean = [0.485, 0.456, 0.406];
  const std = [0.229, 0.224, 0.225];
  for (let i = 0; i < sz * sz; i++) {
    const si = i * 4;
    chw[i] = (rgba[si] / 255 - mean[0]) / std[0];
    chw[sz * sz + i] = (rgba[si + 1] / 255 - mean[1]) / std[1];
    chw[2 * sz * sz + i] = (rgba[si + 2] / 255 - mean[2]) / std[2];
  }
  const tensor = new ort.Tensor("float32", chw, [1, 3, sz, sz]);
  const outMap = await session.run({ [session.inputNames[0]]: tensor });
  const pred = outMap[session.outputNames[0]].data as Float32Array;
  const dims = outMap[session.outputNames[0]].dims;
  const outH = dims.length >= 2 ? dims[dims.length - 2] : sz;
  const outW = dims.length >= 1 ? dims[dims.length - 1] : sz;
  let mn = Infinity, mx = -Infinity;
  for (let i = 0; i < pred.length; i++) {
    if (pred[i] < mn) mn = pred[i];
    if (pred[i] > mx) mx = pred[i];
  }
  const rng = Math.max(1e-6, mx - mn);
  const mCv = document.createElement("canvas");
  mCv.width = outW; mCv.height = outH;
  const mCtx = mCv.getContext("2d")!;
  const mImg = mCtx.createImageData(outW, outH);
  for (let i = 0; i < outW * outH; i++) {
    const v = Math.round(Math.max(0, Math.min(1, (pred[i] - mn) / rng)) * 255);
    const o4 = i * 4;
    mImg.data[o4] = v; mImg.data[o4 + 1] = v; mImg.data[o4 + 2] = v; mImg.data[o4 + 3] = 255;
  }
  mCtx.putImageData(mImg, 0, 0);

  const dst = document.createElement("canvas");
  dst.width = srcCanvas.width;
  dst.height = srcCanvas.height;
  dst.getContext("2d")!.drawImage(mCv, 0, 0, dst.width, dst.height);
  const res = dst.getContext("2d")!.getImageData(0, 0, dst.width, dst.height).data;
  const depth = new Float32Array(dst.width * dst.height);
  for (let i = 0; i < depth.length; i++) depth[i] = res[i * 4] / 255;
  return depth;
}

async function applyPolishCanvasAsync(
  enhanced: HTMLCanvasElement,
  baseline: HTMLCanvasElement,
  opts: PipelineOptions,
  subjectMask?: Float32Array | null,
  cacheKey?: string,
  depthMap?: Float32Array | null
): Promise<OpticalSharpenMeta> {
  const w = enhanced.width;
  const h = enhanced.height;
  const ctx = enhanced.getContext("2d")!;
  const id = ctx.getImageData(0, 0, w, h);
  const d = id.data;
  const bData = opts.color_lock > 0.01 ? baseline.getContext("2d")!.getImageData(0, 0, w, h).data : null;

  if (bData) {
    // Per-pixel BT.709 YCbCr chroma lock preserves small colored UI buttons/accents while keeping crisp enhanced Y luminance
    const s = Math.max(0, Math.min(1, opts.color_lock));
    const krOverKg = 0.2126 / 0.7152;
    const kbOverKg = 0.0722 / 0.7152;
    for (let i = 0; i < d.length; i += 4) {
      if (d[i + 3] === 0) continue;
      const er = d[i], eg = d[i + 1], eb = d[i + 2];
      const br = bData[i], bg = bData[i + 1], bb = bData[i + 2];
      const ye = 0.2126 * er + 0.7152 * eg + 0.0722 * eb;
      const cbe = eb - ye;
      const cre = er - ye;
      const yb = 0.2126 * br + 0.7152 * bg + 0.0722 * bb;
      const cbb = bb - yb;
      const crb = br - yb;
      const cb = cbe * (1 - s) + cbb * s;
      const cr = cre * (1 - s) + crb * s;
      d[i] = Math.max(0, Math.min(255, Math.round(ye + cr)));
      d[i + 1] = Math.max(0, Math.min(255, Math.round(ye - krOverKg * cr - kbOverKg * cb)));
      d[i + 2] = Math.max(0, Math.min(255, Math.round(ye + cb)));
    }
  }

  // Try fused GPU-resident path first (denoise + defringe + WB + dehaze + exposure + sh/hi + contrast + optical + freq + relight + color match + HSL + split + curve + vignette + grain)
  const gpuRes = await runWebGpuFullGradeAndSharpen(d, w, h, opts, subjectMask, cacheKey, depthMap);
  if (gpuRes) {
    id.data.set(gpuRes.data);
    ctx.putImageData(id, 0, 0);
    return gpuRes.meta;
  }

  // CPU parity fallback
  const t = Math.max(-1, Math.min(1, opts.temperature ?? 0)) * 0.25;
  const ti = Math.max(-1, Math.min(1, opts.tint ?? 0)) * 0.2;
  const gr = 1 + t + 0.5 * ti, gg = 1 - ti, gb = 1 - t + 0.5 * ti;
  const wbNorm = Math.max(1e-4, 0.2126 * gr + 0.7152 * gg + 0.0722 * gb);
  const wbR = gr / wbNorm, wbG = gg / wbNorm, wbB = gb / wbNorm;
  const defr = Math.max(0, Math.min(1, opts.defringe ?? 0));
  const deh = Math.max(0, Math.min(1, opts.dehaze ?? 0));
  const gain = Math.abs(opts.exposure) > 0.005 ? Math.pow(2, opts.exposure) : 1;
  const cFactor = 1 + opts.contrast * 0.75;
  const shAmt = Math.abs(opts.shadows ?? 0) > 0.005 ? Math.max(-1, Math.min(1, opts.shadows)) * 0.28 : 0;
  const hiAmt = Math.abs(opts.highlights ?? 0) > 0.005 ? Math.max(-1, Math.min(1, opts.highlights)) * 0.28 : 0;
  const vibAmt = Math.abs(opts.vibrance ?? 0) > 0.005 ? Math.max(-1, Math.min(1, opts.vibrance)) : 0;

  if (defr > 0.005 || deh > 0.005 || wbR !== 1 || wbG !== 1 || wbB !== 1 || gain !== 1 || cFactor !== 1 || shAmt !== 0 || hiAmt !== 0) {
    const srcCopy = defr > 0.005 ? d.slice(0) : null;
    for (let y = 0; y < h; y++) {
      for (let x = 0; x < w; x++) {
        const i = (y * w + x) * 4;
        if (d[i + 3] === 0) continue;
        let r = d[i] / 255, g = d[i + 1] / 255, b = d[i + 2] / 255;
        if (srcCopy && defr > 0.005) {
          const x0 = Math.max(0, x - 1), x2 = Math.min(w - 1, x + 1);
          const y0 = Math.max(0, y - 1), y2 = Math.min(h - 1, y + 1);
          const lAt = (xx: number, yy: number) => {
            const j = (yy * w + xx) * 4;
            return (0.2126 * srcCopy[j] + 0.7152 * srcCopy[j + 1] + 0.0722 * srcCopy[j + 2]) / 255;
          };
          const grad = Math.hypot(lAt(x2, y) - lAt(x0, y), lAt(x, y2) - lAt(x, y0));
          const em = Math.max(0, Math.min(1, (grad - 0.08) / 0.24));
          const lum = 0.2126 * r + 0.7152 * g + 0.0722 * b;
          const pw = Math.max(0, Math.min(1, Math.min(r - g, b - g) * 4.5)) * em * defr;
          const gw = Math.max(0, Math.min(1, Math.min(g - r, g - b) * 4.5)) * em * defr;
          r = r * (1 - pw) + (lum + 0.15 * (r - lum)) * pw;
          b = b * (1 - pw) + (lum + 0.15 * (b - lum)) * pw;
          g = g * (1 - gw) + (lum + 0.15 * (g - lum)) * gw;
        }
        r = Math.max(0, Math.min(1, r * wbR));
        g = Math.max(0, Math.min(1, g * wbG));
        b = Math.max(0, Math.min(1, b * wbB));
        if (deh > 0.005) {
          const nd = Math.min(r, g, b) / 0.9;
          const tr = Math.max(0.3, Math.min(1, 1 - 0.85 * deh * nd));
          r = (r - 0.9) / tr + 0.9;
          g = (g - 0.9) / tr + 0.9;
          b = (b - 0.9) / tr + 0.9;
        }
        r = Math.max(0, Math.min(1, r * gain));
        g = Math.max(0, Math.min(1, g * gain));
        b = Math.max(0, Math.min(1, b * gain));
        if (shAmt !== 0 || hiAmt !== 0) {
          const lum = 0.2126 * r + 0.7152 * g + 0.0722 * b;
          const dt = (shAmt !== 0 ? shAmt * Math.pow(Math.max(0, 1 - lum), 2.2) : 0) + (hiAmt !== 0 ? hiAmt * Math.pow(Math.max(0, lum), 2.2) : 0);
          r += dt; g += dt; b += dt;
        }
        r = (r - 0.5) * cFactor + 0.5;
        g = (g - 0.5) * cFactor + 0.5;
        b = (b - 0.5) * cFactor + 0.5;
        d[i] = Math.round(Math.max(0, Math.min(1, r)) * 255);
        d[i + 1] = Math.round(Math.max(0, Math.min(1, g)) * 255);
        d[i + 2] = Math.round(Math.max(0, Math.min(1, b)) * 255);
      }
    }
  }

  const { data: outBytes, meta } = await runOpticalBestBackend(d, w, h, {
    ...opts,
    denoise_luma: 0,
    denoise_chroma: 0,
    defringe: 0,
    temperature: 0,
    tint: 0,
    dehaze: 0,
    exposure: 0,
    shadows: 0,
    highlights: 0,
    contrast: 0,
    vibrance: 0,
    split_shadow_sat: 0,
    split_highlight_sat: 0,
    film_grain: 0,
  }, subjectMask);
  id.data.set(outBytes);

  // CPU fallback for 3-way split toning
  const shSat = Math.max(0, Math.min(1, opts.split_shadow_sat ?? 0));
  const hiSat = Math.max(0, Math.min(1, opts.split_highlight_sat ?? 0));
  if (shSat > 0.005 || hiSat > 0.005) {
    const hueRgb = (deg: number): [number, number, number] => {
      const h = (((deg % 360) + 360) % 360) / 60;
      const x = 1 - Math.abs((h % 2) - 1);
      if (h < 1) return [1, x, 0];
      if (h < 2) return [x, 1, 0];
      if (h < 3) return [0, 1, x];
      if (h < 4) return [0, x, 1];
      if (h < 5) return [x, 0, 1];
      return [1, 0, x];
    };
    const [sr, sg, sb] = hueRgb(opts.split_shadow_hue ?? 215);
    const [hr, hg, hb] = hueRgb(opts.split_highlight_hue ?? 38);
    for (let i = 0; i < id.data.length; i += 4) {
      if (id.data[i + 3] === 0) continue;
      const r = id.data[i] / 255, g = id.data[i + 1] / 255, b = id.data[i + 2] / 255;
      const lum = 0.2126 * r + 0.7152 * g + 0.0722 * b;
      let dr = 0, dg = 0, db = 0;
      if (shSat > 0.005) {
        const invL = Math.max(0, Math.min(1, 1 - lum));
        const wSh = Math.pow(invL, 1.8) * (1 - Math.pow(invL, 4)) * (0.26 * shSat);
        dr += (sr - 0.5) * wSh; dg += (sg - 0.5) * wSh; db += (sb - 0.5) * wSh;
      }
      if (hiSat > 0.005) {
        const lC = Math.max(0, Math.min(1, lum));
        const wHi = Math.pow(lC, 1.8) * (1 - Math.pow(lC, 4)) * (0.26 * hiSat);
        dr += (hr - 0.5) * wHi; dg += (hg - 0.5) * wHi; db += (hb - 0.5) * wHi;
      }
      id.data[i] = Math.round(Math.max(0, Math.min(1, r + dr)) * 255);
      id.data[i + 1] = Math.round(Math.max(0, Math.min(1, g + dg)) * 255);
      id.data[i + 2] = Math.round(Math.max(0, Math.min(1, b + db)) * 255);
    }
  }

  if (vibAmt !== 0) {
    for (let i = 0; i < id.data.length; i += 4) {
      const r = id.data[i] / 255, g = id.data[i + 1] / 255, b = id.data[i + 2] / 255;
      const mx = Math.max(r, g, b), mn = Math.min(r, g, b);
      const sat = mx - mn;
      const lum = 0.299 * r + 0.587 * g + 0.114 * b;
      const boost = 1 + vibAmt * (1 - sat) * 0.8;
      id.data[i] = Math.round(Math.max(0, Math.min(1, lum + (r - lum) * boost)) * 255);
      id.data[i + 1] = Math.round(Math.max(0, Math.min(1, lum + (g - lum) * boost)) * 255);
      id.data[i + 2] = Math.round(Math.max(0, Math.min(1, lum + (b - lum) * boost)) * 255);
    }
  }
  if (opts.film_grain > 0.005) {
    const amp = opts.film_grain * 10.2;
    for (let i = 0; i < id.data.length; i += 4) {
      const n = (Math.random() - 0.5) * amp;
      id.data[i] = Math.round(Math.max(0, Math.min(255, id.data[i] + n)));
      id.data[i + 1] = Math.round(Math.max(0, Math.min(255, id.data[i + 1] + n)));
      id.data[i + 2] = Math.round(Math.max(0, Math.min(255, id.data[i + 2] + n)));
    }
  }
  const curveInfo = buildToneCurveLut(opts.tone_curve);
  const cR = buildToneCurveLut(opts.tone_curve_r);
  const cG = buildToneCurveLut(opts.tone_curve_g);
  const cB = buildToneCurveLut(opts.tone_curve_b);
  if (!curveInfo.isIdentity || !cR.isIdentity || !cG.isIdentity || !cB.isIdentity) {
    for (let i = 0; i < id.data.length; i += 4) {
      if (id.data[i + 3] === 0) continue;
      id.data[i] = Math.round(cR.lut[Math.round(curveInfo.lut[id.data[i]] * 255)] * 255);
      id.data[i + 1] = Math.round(cG.lut[Math.round(curveInfo.lut[id.data[i + 1]] * 255)] * 255);
      id.data[i + 2] = Math.round(cB.lut[Math.round(curveInfo.lut[id.data[i + 2]] * 255)] * 255);
    }
  }
  if (opts.local_masks && opts.local_masks.length > 0 && !(opts.bypass_stages ?? []).includes("local_masks")) {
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
      for (let y = 0; y < h; y++) {
        const ny = y / Math.max(1, h - 1);
        for (let x = 0; x < w; x++) {
          const i = (y * w + x) * 4;
          if (id.data[i + 3] === 0) continue;
          const nx = x / Math.max(1, w - 1);
          let r = id.data[i] / 255;
          let g = id.data[i + 1] / 255;
          let b = id.data[i + 2] / 255;
          for (const m of activeMasks) {
            let wMask = 0;
            if (m.kind === "radial") {
              const ang = ((m.angle ?? 0) * Math.PI) / 180;
              const dx = nx - m.x;
              const dy = ny - m.y;
              const rxR = dx * Math.cos(ang) + dy * Math.sin(ang);
              const ryR = -dx * Math.sin(ang) + dy * Math.cos(ang);
              const d = Math.hypot(rxR / Math.max(0.01, m.rx), ryR / Math.max(0.01, m.ry));
              const inner = Math.max(0, 1 - Math.max(0.05, Math.min(1, m.feather ?? 0.55)));
              if (d <= inner) wMask = 1;
              else if (d < 1) {
                const t = Math.max(0, Math.min(1, (d - inner) / Math.max(0.001, 1 - inner)));
                wMask = 0.5 * (1 + Math.cos(t * Math.PI));
              }
            } else {
              const vx = m.rx - m.x;
              const vy = m.ry - m.y;
              const t = Math.max(0, Math.min(1, ((nx - m.x) * vx + (ny - m.y) * vy) / Math.max(0.0001, vx * vx + vy * vy)));
              wMask = 1 - t * t * (3 - 2 * t);
            }
            if (m.invert) wMask = 1 - wMask;
            if (wMask <= 0.001) continue;
            if (Math.abs(m.exposure) > 0.004) {
              const eg = Math.pow(2, m.exposure * wMask);
              r = Math.max(0, Math.min(1, r * eg));
              g = Math.max(0, Math.min(1, g * eg));
              b = Math.max(0, Math.min(1, b * eg));
            }
            if (Math.abs(m.temperature) > 0.004) {
              r = Math.max(0, Math.min(1, r * (1 + m.temperature * 0.22 * wMask)));
              b = Math.max(0, Math.min(1, b * (1 - m.temperature * 0.22 * wMask)));
            }
            if (Math.abs(m.shadows) > 0.004 || Math.abs(m.highlights) > 0.004) {
              const lum = 0.2126 * r + 0.7152 * g + 0.0722 * b;
              const dt = (m.shadows * 0.28 * Math.pow(Math.max(0, 1 - lum), 2.2) + m.highlights * 0.28 * Math.pow(Math.max(0, lum), 2.2)) * wMask;
              r = Math.max(0, Math.min(1, r + dt));
              g = Math.max(0, Math.min(1, g + dt));
              b = Math.max(0, Math.min(1, b + dt));
            }
            if (Math.abs(m.contrast) > 0.004) {
              const cf = 1 + m.contrast * 0.72 * wMask;
              r = Math.max(0, Math.min(1, (r - 0.5) * cf + 0.5));
              g = Math.max(0, Math.min(1, (g - 0.5) * cf + 0.5));
              b = Math.max(0, Math.min(1, (b - 0.5) * cf + 0.5));
            }
            if (Math.abs(m.saturation) > 0.004) {
              const lum = 0.2126 * r + 0.7152 * g + 0.0722 * b;
              const sf = Math.max(0, 1 + m.saturation * wMask);
              r = Math.max(0, Math.min(1, lum + (r - lum) * sf));
              g = Math.max(0, Math.min(1, lum + (g - lum) * sf));
              b = Math.max(0, Math.min(1, lum + (b - lum) * sf));
            }
          }
          id.data[i] = Math.round(r * 255);
          id.data[i + 1] = Math.round(g * 255);
          id.data[i + 2] = Math.round(b * 255);
        }
      }
    }
  }
  const hasWheelCpu =
    !(opts.bypass_stages ?? []).includes("color_wheels") &&
    ([opts.wheel_lift, opts.wheel_gamma, opts.wheel_gain].some(
      (wh) => wh && (Math.abs(wh[1] ?? 0) > 0.004 || Math.abs(wh[2] ?? 0) > 0.004)
    ));
  if (hasWheelCpu) {
    const dl = wheelToRgbDelta(opts.wheel_lift, 0.24, 0.24);
    const dg = wheelToRgbDelta(opts.wheel_gamma, 0.55, 0.65);
    const dgn = wheelToRgbDelta(opts.wheel_gain, 0.35, 0.42);
    const pr = Math.exp(-dg[0] * 1.15), pg = Math.exp(-dg[1] * 1.15), pb = Math.exp(-dg[2] * 1.15);
    for (let i = 0; i < id.data.length; i += 4) {
      if (id.data[i + 3] === 0) continue;
      let r = id.data[i] / 255, g = id.data[i + 1] / 255, b = id.data[i + 2] / 255;
      r = Math.max(0, Math.min(1, (r + dl[0] * (1 - r)) * (1 + dgn[0])));
      g = Math.max(0, Math.min(1, (g + dl[1] * (1 - g)) * (1 + dgn[1])));
      b = Math.max(0, Math.min(1, (b + dl[2] * (1 - b)) * (1 + dgn[2])));
      id.data[i] = Math.round(Math.max(0, Math.min(1, r > 0 ? Math.pow(r, pr) : 0)) * 255);
      id.data[i + 1] = Math.round(Math.max(0, Math.min(1, g > 0 ? Math.pow(g, pg) : 0)) * 255);
      id.data[i + 2] = Math.round(Math.max(0, Math.min(1, b > 0 ? Math.pow(b, pb) : 0)) * 255);
    }
  }
  if (opts.lut3d && opts.lut3d.size >= 2 && (opts.lut_strength ?? 0) > 0.005) {
    const s = Math.max(0, Math.min(1, opts.lut_strength ?? 0));
    const sz = opts.lut3d.size;
    const ld = opts.lut3d.data;
    for (let i = 0; i < id.data.length; i += 4) {
      if (id.data[i + 3] === 0) continue;
      const r0 = id.data[i] / 255, g0 = id.data[i + 1] / 255, b0 = id.data[i + 2] / 255;
      const [lr, lg, lb] = evalLut3dPixel(r0, g0, b0, sz, ld);
      id.data[i] = Math.round((r0 * (1 - s) + lr * s) * 255);
      id.data[i + 1] = Math.round((g0 * (1 - s) + lg * s) * 255);
      id.data[i + 2] = Math.round((b0 * (1 - s) + lb * s) * 255);
    }
  }
  const vig = Math.max(-1, Math.min(1, opts.vignette ?? 0));
  if (Math.abs(vig) > 0.005) {
    for (let y = 0; y < h; y++) {
      const ny = (y / Math.max(1, h - 1)) * 2 - 1;
      for (let x = 0; x < w; x++) {
        const i = (y * w + x) * 4;
        if (id.data[i + 3] === 0) continue;
        const nx = (x / Math.max(1, w - 1)) * 2 - 1;
        const r2 = 0.5 * (nx * nx + ny * ny);
        const fall = Math.max(0, Math.min(1, (r2 - 0.12) / 0.88));
        const g = Math.max(0.15, Math.min(1.85, 1 + vig * 0.65 * fall));
        id.data[i] = Math.round(Math.max(0, Math.min(255, id.data[i] * g)));
        id.data[i + 1] = Math.round(Math.max(0, Math.min(255, id.data[i + 1] * g)));
        id.data[i + 2] = Math.round(Math.max(0, Math.min(255, id.data[i + 2] * g)));
      }
    }
  }
  ctx.putImageData(id, 0, 0);
  if (!(opts.bypass_stages ?? []).includes("portrait")) {
    applyPortraitPolishCanvas(ctx.canvas, {
      teethWhiten: opts.portrait_teeth_whiten ?? 0,
      eyePop: opts.portrait_eye_pop ?? 0,
      undereyeLift: opts.portrait_undereye_lift ?? 0,
      shineMatte: opts.portrait_shine_matte ?? 0,
    });
  }
  return meta;
}

export async function buildBeforeAfterCardBlob(
  beforeUrl: string,
  afterUrl: string,
  opts: { labelBefore: string; labelAfter: string; footerText: string; splitPct?: number }
): Promise<Blob> {
  const [bImg, aImg] = await Promise.all([loadHtmlImage(beforeUrl), loadHtmlImage(afterUrl)]);
  const maxW = 1920;
  const sc = Math.min(1, maxW / Math.max(aImg.naturalWidth, 1));
  const w = Math.max(400, Math.round(aImg.naturalWidth * sc));
  const h = Math.max(240, Math.round(aImg.naturalHeight * sc));
  const footerH = 44;
  const splitX = Math.round(w * Math.max(0.15, Math.min(0.85, opts.splitPct ?? 0.5)));

  const cv = document.createElement("canvas");
  cv.width = w;
  cv.height = h + footerH;
  const ctx = cv.getContext("2d")!;
  ctx.fillStyle = "#0d0e11";
  ctx.fillRect(0, 0, w, h + footerH);

  // Draw Before on left, After on right
  ctx.save();
  ctx.beginPath();
  ctx.rect(0, 0, splitX, h);
  ctx.clip();
  ctx.drawImage(bImg, 0, 0, w, h);
  ctx.restore();

  ctx.save();
  ctx.beginPath();
  ctx.rect(splitX, 0, w - splitX, h);
  ctx.clip();
  ctx.drawImage(aImg, 0, 0, w, h);
  ctx.restore();

  // Gold divider
  ctx.fillStyle = "#e5a93c";
  ctx.fillRect(splitX - 1.5, 0, 3, h);

  // Badges
  ctx.font = "600 14px Inter, system-ui, sans-serif";
  const drawBadge = (text: string, x: number, y: number, align: "left" | "right", accent = false) => {
    const padX = 10;
    const tw = ctx.measureText(text).width;
    const bx = align === "left" ? x : x - tw - padX * 2;
    ctx.fillStyle = "rgba(13, 14, 17, 0.86)";
    ctx.strokeStyle = accent ? "rgba(229, 169, 60, 0.8)" : "rgba(255, 255, 255, 0.16)";
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.roundRect(bx, y, tw + padX * 2, 28, 6);
    ctx.fill();
    ctx.stroke();
    ctx.fillStyle = accent ? "#e5a93c" : "#f4f5f7";
    ctx.textBaseline = "middle";
    ctx.fillText(text, bx + padX, y + 14);
  };
  drawBadge(opts.labelBefore, 14, 14, "left", false);
  drawBadge(opts.labelAfter, w - 14, 14, "right", true);

  // Footer strip
  ctx.fillStyle = "#15171c";
  ctx.fillRect(0, h, w, footerH);
  ctx.fillStyle = "#e5a93c";
  ctx.font = "700 14px Inter, system-ui, sans-serif";
  ctx.textBaseline = "middle";
  ctx.fillText("FOVARA", 16, h + footerH / 2);
  ctx.fillStyle = "#a3a8b3";
  ctx.font = "500 13px Inter, system-ui, sans-serif";
  ctx.textAlign = "right";
  ctx.fillText(opts.footerText, w - 16, h + footerH / 2);
  ctx.textAlign = "left";

  return canvasToBlob(cv, "image/png");
}

function canvasToBlob(cv: HTMLCanvasElement, mime = "image/png", quality = 0.92): Promise<Blob> {
  return new Promise((resolve, reject) => {
    cv.toBlob((b) => (b ? resolve(b) : reject(new Error("Canvas encode failed"))), mime, quality);
  });
}

function preserveAlphaChannel(src: HTMLCanvasElement, dst: HTMLCanvasElement): void {
  const w = dst.width;
  const h = dst.height;
  const aCv = document.createElement("canvas");
  aCv.width = w;
  aCv.height = h;
  const aCtx = aCv.getContext("2d")!;
  aCtx.imageSmoothingEnabled = true;
  aCtx.imageSmoothingQuality = "high";
  aCtx.drawImage(src, 0, 0, w, h);
  const srcA = aCtx.getImageData(0, 0, w, h).data;
  const dCtx = dst.getContext("2d")!;
  const dstId = dCtx.getImageData(0, 0, w, h);
  for (let i = 3; i < dstId.data.length; i += 4) {
    dstId.data[i] = srcA[i];
  }
  dCtx.putImageData(dstId, 0, 0);
}

export async function runEdgeOpticalPreview(
  imageId: string,
  rawOptions: PipelineOptions,
  preferredSourceUrl?: string | null
): Promise<string | null> {
  const entry = EDGE_IMAGES.get(imageId);
  if (!entry) return null;
  const { resolved: options } = await resolveEdgeAutoOptions(imageId, rawOptions);
  const depthEntry = getCachedDepthMapEntry(imageId);

  // Instant non-destructive re-grade on cached post-AI canvas (when available)
  const aiCached = AI_BASE_CACHE.get(imageId);
  if (aiCached && options.model_id !== "none" && !preferredSourceUrl) {
    const maxPrev = 1080;
    const sc = Math.min(1, maxPrev / Math.max(aiCached.canvas.width, aiCached.canvas.height));
    const pw = Math.max(1, Math.round(aiCached.canvas.width * sc));
    const ph = Math.max(1, Math.round(aiCached.canvas.height * sc));
    const clone = document.createElement("canvas");
    clone.width = pw; clone.height = ph;
    clone.getContext("2d")!.drawImage(aiCached.canvas, 0, 0, pw, ph);
    const bClone = document.createElement("canvas");
    bClone.width = pw; bClone.height = ph;
    bClone.getContext("2d")!.drawImage(aiCached.baseline, 0, 0, pw, ph);
    const resDepth = depthEntry ? resampleFloatMask(depthEntry.data, depthEntry.w, depthEntry.h, pw, ph) : null;
    await applyPolishCanvasAsync(
      clone,
      bClone,
      options,
      null,
      `ai_prev_${imageId}_${aiCached.sig}_${pw}x${ph}`,
      resDepth
    );
    if (options.bg_mode === "depth_bokeh" && resDepth) {
      await runWebGpuDepthBokeh(clone, resDepth, options.depth_focus ?? 0.75, options.depth_aperture ?? 0.55);
    }
    const blob = await canvasToBlob(clone, entry.record.has_alpha ? "image/png" : "image/jpeg", 0.9);
    return URL.createObjectURL(blob);
  }

  // Grade crisp preferred source (e.g. RTX 5090 showcase after_url or enhanced result) live on WebGPU!
  const srcUrl = preferredSourceUrl || entry.url;
  const proxyKey = preferredSourceUrl ? `${imageId}::${preferredSourceUrl}` : imageId;
  let proxy = PREVIEW_PROXY_CACHE.get(proxyKey);
  if (!proxy) {
    const img = await loadHtmlImage(srcUrl);
    proxy = imageToCanvas(img, preferredSourceUrl ? 1080 : 960);
    PREVIEW_PROXY_CACHE.set(proxyKey, proxy);
  }
  const work = applyPreEditsCanvas(
    proxy,
    options.crop,
    options.rotate_deg,
    options.straighten_deg,
    options.flip_h,
    options.flip_v
  );
  const clone = document.createElement("canvas");
  clone.width = work.width;
  clone.height = work.height;
  clone.getContext("2d")!.drawImage(work, 0, 0);
  const resDepth = depthEntry ? resampleFloatMask(depthEntry.data, depthEntry.w, depthEntry.h, work.width, work.height) : null;
  await applyPolishCanvasAsync(
    clone,
    work,
    options,
    null,
    `opt_prev_${proxyKey}_${work.width}x${work.height}_${options.rotate_deg}_${options.flip_h}_${options.flip_v}`,
    resDepth
  );
  if (options.bg_mode === "depth_bokeh" && resDepth) {
    await runWebGpuDepthBokeh(clone, resDepth, options.depth_focus ?? 0.75, options.depth_aperture ?? 0.55);
  }
  const blob = await canvasToBlob(clone, entry.record.has_alpha ? "image/png" : "image/jpeg", 0.9);
  return URL.createObjectURL(blob);
}

export async function runEdgeEnhance(
  imageId: string,
  rawOptions: PipelineOptions,
  onProgress?: (frac: number, msg: string) => void,
  onLivePreview?: (url: string) => void,
  masks?: { inpaintMaskDataUrl?: string | null; protectMaskDataUrl?: string | null }
): Promise<{ jobId: string; result: EnhanceResult }> {
  const entry = EDGE_IMAGES.get(imageId);
  if (!entry) throw new Error("Image not found");

  const t0 = performance.now();
  const { resolved: options, diag: autoDiag, autoUsed } = await resolveEdgeAutoOptions(imageId, rawOptions);
  const img = await loadHtmlImage(entry.url);
  const isOpticalOnly = options.model_id === "none";
  // Full native resolution (up to 8192px) for 1x optical sharpening; safe VRAM cap for neural 2x/4x upscaling
  const maxInSide = isOpticalOnly ? 8192 : options.scale_factor >= 4 ? 1536 : 2048;
  const rawCanvas = imageToCanvas(img, maxInSide);
  const notes: string[] = [];
  if (autoUsed && autoDiag) {
    notes.push(`Autopilot chose '${options.model_id}' (${options.scale_factor}×): ${autoDiag.reasons[0] || autoDiag.content_type}`);
  }
  if (Math.max(img.naturalWidth, img.naturalHeight) > maxInSide) {
    notes.push(`Input clamped to ${rawCanvas.width}×${rawCanvas.height} for browser memory safety`);
  }

  let work = applyPreEditsCanvas(
    rawCanvas,
    options.crop,
    options.rotate_deg,
    options.straighten_deg,
    options.flip_h,
    options.flip_v
  );

  const origPreInpaint = work;
  // Neural LaMa cropped-ROI object eraser (falls back cleanly to harmonic diffusion)
  if (masks?.inpaintMaskDataUrl) {
    onProgress?.(0.08, "Preparing LaMa object eraser...");
    const inp = await runEdgeLamaInpaint(work, masks.inpaintMaskDataUrl, onProgress);
    if (inp.maskedPixels > 0) {
      work = inp.canvas;
      notes.push(
        inp.usedNeural
          ? `Neural LaMa object eraser applied (${inp.maskedPixels} px)`
          : `Browser harmonic inpaint applied (${inp.maskedPixels} px)`
      );
    }
  }

  const alphaRef = document.createElement("canvas");
  alphaRef.width = work.width;
  alphaRef.height = work.height;
  alphaRef.getContext("2d")!.drawImage(work, 0, 0);

  let targetW = options.target_width || Math.round(work.width * options.scale_factor);
  let targetH = options.target_height || Math.round(work.height * options.scale_factor);
  if (options.target_width && !options.target_height) {
    targetH = Math.round((work.height * options.target_width) / work.width);
  } else if (!options.target_width && options.target_height) {
    targetW = Math.round((work.width * options.target_height) / work.height);
  }
  const outCap = isOpticalOnly ? 8192 : 4096;
  if (Math.max(targetW, targetH) > outCap) {
    const cap = outCap / Math.max(targetW, targetH);
    targetW = Math.max(1, Math.round(targetW * cap));
    targetH = Math.max(1, Math.round(targetH * cap));
  }

  const baseCv = await resizeCanvasLanczos(origPreInpaint, targetW, targetH);
  const bCtx = baseCv.getContext("2d")!;

  // Merge Auto-Tone recipe if requested
  let effOpts = options;
  if (options.auto_tone) {
    const est = estimateEdgeAutoTone(bCtx.getImageData(0, 0, Math.min(targetW, 512), Math.min(targetH, 512)).data, Math.min(targetW, 512), Math.min(targetH, 512)).recipe;
    effOpts = {
      ...options,
      temperature: Math.abs(options.temperature) < 1e-3 ? est.temperature : options.temperature,
      tint: Math.abs(options.tint) < 1e-3 ? est.tint : options.tint,
      exposure: Math.abs(options.exposure) < 1e-3 ? est.exposure : options.exposure,
      shadows: Math.abs(options.shadows) < 1e-3 ? est.shadows : options.shadows,
      highlights: Math.abs(options.highlights) < 1e-3 ? est.highlights : options.highlights,
      contrast: Math.abs(options.contrast) < 1e-3 ? est.contrast : options.contrast,
      dehaze: Math.abs(options.dehaze) < 1e-3 ? est.dehaze : options.dehaze,
      vibrance: Math.abs(options.vibrance) < 1e-3 ? est.vibrance : options.vibrance,
    };
  }

  const baseSig = `${effOpts.model_id}|${targetW}x${targetH}|${effOpts.dejpeg}|${effOpts.ai_deblur}|${effOpts.rotate_deg}|${effOpts.flip_h}|${effOpts.flip_v}|${JSON.stringify(effOpts.crop)}|${masks?.inpaintMaskDataUrl ? "inp" : "no"}`;
  const cachedBase = AI_BASE_CACHE.get(imageId);

  let enhCv: HTMLCanvasElement;
  let subjectMask: Float32Array | null = null;
  if (cachedBase && cachedBase.sig === baseSig && !effOpts.subject_mask_only && !masks?.inpaintMaskDataUrl) {
    enhCv = document.createElement("canvas");
    enhCv.width = cachedBase.canvas.width;
    enhCv.height = cachedBase.canvas.height;
    enhCv.getContext("2d")!.drawImage(cachedBase.canvas, 0, 0);
  } else {
    let aiWork = work;
    if (effOpts.dejpeg) {
      const dj = await runOnnxTiled(aiWork, "dejpeg", onProgress);
      aiWork = dj.canvas;
    }

    if (effOpts.ai_deblur || effOpts.deblur_mode === "ai") {
      onProgress?.(0.3, "Running NAFNet neural blind deblur...");
      const nb = await runOnnxTiled(aiWork, "nafnet_deblur", onProgress, onLivePreview);
      aiWork = nb.canvas;
      notes.push("NAFNet blind deblur applied in browser");
    }

    enhCv = aiWork;
    if (effOpts.model_id !== "none") {
      const sr = await runOnnxTiled(aiWork, effOpts.model_id, onProgress, onLivePreview);
      enhCv = sr.canvas;
    }

    if (enhCv.width !== targetW || enhCv.height !== targetH) {
      enhCv = await resizeCanvasLanczos(enhCv, targetW, targetH);
    }

    // Restore original alpha channel cleanly after RGB neural passes
    if (entry.record.has_alpha) {
      preserveAlphaChannel(alphaRef, enhCv);
    }

    // Cache pre-polish AI canvas so subsequent slider tweaks re-grade instantaneously on GPU
    const cacheSnap = document.createElement("canvas");
    cacheSnap.width = enhCv.width; cacheSnap.height = enhCv.height;
    cacheSnap.getContext("2d")!.drawImage(enhCv, 0, 0);
    AI_BASE_CACHE.set(imageId, {
      sig: baseSig,
      canvas: cacheSnap,
      baseline: baseCv,
      alphaRef,
      subjectMask: null,
      hasAlpha: entry.record.has_alpha,
    });
  }

  // Apply Protect Mask (blends crisp Lanczos original back inside painted regions)
  if (masks?.protectMaskDataUrl) {
    const applied = await applyProtectMaskBrowser(enhCv, baseCv, masks.protectMaskDataUrl);
    if (applied) notes.push("Protect mask applied (original detail preserved)");
  }

  const needSubj = effOpts.subject_mask_only || effOpts.bg_mode === "remove" || effOpts.bg_mode === "blur" || effOpts.bg_mode === "solid";
  if (needSubj) {
    const cModel: "fast" | "pro" = effOpts.cutout_model === "pro" ? "pro" : "fast";
    const maskKey = `${imageId}|${enhCv.width}x${enhCv.height}|${Math.round(effOpts.subject_feather ?? 8)}|${cModel}`;
    const cachedMask = SUBJECT_MASK_CACHE.get(maskKey);
    if (cachedMask) {
      subjectMask = cachedMask;
    } else {
      onProgress?.(0.76, cModel === "pro" ? "Running BiRefNet hair-level cutout..." : "Running U2-Netp background studio...");
      subjectMask = await computeEdgeSubjectMask(enhCv, effOpts.subject_feather ?? 8, onProgress, cModel);
      SUBJECT_MASK_CACHE.set(maskKey, subjectMask);
    }
    if (effOpts.subject_mask_only) {
      notes.push(cModel === "pro" ? "BiRefNet pro subject mask applied" : "Subject-only mask applied (bokeh protected)");
    }
  }

  let depthMap: Float32Array | null = null;
  if (effOpts.bg_mode === "depth_bokeh") {
    const dKey = `${imageId}|${enhCv.width}x${enhCv.height}`;
    const cachedD = DEPTH_MAP_CACHE.get(dKey);
    if (cachedD) {
      depthMap = cachedD.data;
    } else {
      onProgress?.(0.79, "Estimating depth map (Depth Anything V2)...");
      depthMap = await computeEdgeDepthMap(enhCv, onProgress);
      DEPTH_MAP_CACHE.set(dKey, { data: depthMap, w: enhCv.width, h: enhCv.height });
    }
  } else {
    const dEntry = getCachedDepthMapEntry(imageId);
    if (dEntry) {
      depthMap = resampleFloatMask(dEntry.data, dEntry.w, dEntry.h, enhCv.width, enhCv.height);
    }
  }

  onProgress?.(0.86, isOpticalOnly ? "Running WebGPU / Worker optical sharpen..." : "Computing heatmap and polish...");
  const optOpts: PipelineOptions = effOpts.deblur_mode === "ai" ? { ...effOpts, deblur_mode: "off" } : effOpts;
  const opticalMeta = await applyPolishCanvasAsync(
    enhCv,
    baseCv,
    optOpts,
    effOpts.subject_mask_only ? subjectMask : null,
    `enh_${imageId}_${baseSig}`,
    depthMap && depthMap.length === enhCv.width * enhCv.height ? depthMap : null
  );

  // Apply AI Background Studio composite (remove / studio bokeh blur / solid color backdrop / Depth Anything bokeh)
  if (effOpts.bg_mode === "depth_bokeh" && depthMap && depthMap.length === enhCv.width * enhCv.height) {
    onProgress?.(0.94, "Rendering optical depth bokeh...");
    await runWebGpuDepthBokeh(enhCv, depthMap, effOpts.depth_focus ?? 0.75, effOpts.depth_aperture ?? 0.55);
    notes.push("Depth Anything V2 optical bokeh applied");
  } else if (effOpts.bg_mode && effOpts.bg_mode !== "keep" && effOpts.bg_mode !== "depth_bokeh" && subjectMask) {
    onProgress?.(0.94, "Applying studio background...");
    applyEdgeBackgroundStudio(enhCv, subjectMask, effOpts.bg_mode, effOpts.bg_blur_radius ?? 14, effOpts.bg_color ?? "#ffffff");
    notes.push(`Background Studio applied (${effOpts.bg_mode})`);
  }

  const sharpBefore = computeSharpness(baseCv.getContext("2d")!.getImageData(0, 0, targetW, targetH).data, targetW, targetH);
  const sharpAfter = computeSharpness(enhCv.getContext("2d")!.getImageData(0, 0, targetW, targetH).data, targetW, targetH);
  const gainPct = ((sharpAfter - sharpBefore) / Math.max(1e-4, sharpBefore)) * 100;
  const { url: heatmapUrl, mad } = makeHeatmapDataUrl(enhCv, baseCv);

  // Fast baseline reuse when 1x unedited optical sharpen matches native source directly (skips 2nd 2.8M-px PNG encode)
  const canReuseBaseline =
    isOpticalOnly &&
    targetW === rawCanvas.width &&
    targetH === rawCanvas.height &&
    !effOpts.crop &&
    !effOpts.rotate_deg &&
    Math.abs(effOpts.straighten_deg) < 0.05 &&
    !effOpts.flip_h &&
    !effOpts.flip_v &&
    !masks?.inpaintMaskDataUrl;

  const resBlobRaw = await canvasToBlob(enhCv, "image/png");
  const resBlob = await injectPngRecipe(resBlobRaw, effOpts);
  const resUrl = URL.createObjectURL(resBlob);
  let baseUrl = entry.url;
  if (!canReuseBaseline) {
    const baseBlob = entry.record.has_alpha ? await canvasToBlob(baseCv, "image/png") : await canvasToBlob(baseCv, "image/jpeg", 0.9);
    baseUrl = URL.createObjectURL(baseBlob);
  }
  const jobId = `edgejob_${Date.now().toString(36)}`;
  edgeArtifacts.set(jobId, {
    blob: resBlob,
    filename: `${entry.record.name.replace(/\.[^.]+$/, "")}_${effOpts.model_id}.png`,
    canvas: enhCv,
    baseline: baseCv,
    subjectMask,
    options: effOpts,
  });

  const totalMs = Math.round(performance.now() - t0);
  onProgress?.(1, `Done in ${(totalMs / 1000).toFixed(2)}s`);

  if (isOpticalOnly) {
    notes.push(
      `Optical ${opticalMeta.deblurApplied}${opticalMeta.estimatedBlurRadius ? ` r=${opticalMeta.estimatedBlurRadius}` : ""} via ${opticalMeta.backend || "cpu"} (${opticalMeta.elapsedMs}ms)`
    );
  } else {
    notes.push(`Executed locally in browser via ${detectedEp?.toUpperCase() || "WebGPU/WASM"}`);
  }

  return {
    jobId,
    result: {
      image_id: imageId,
      input_size: [rawCanvas.width, rawCanvas.height],
      output_size: [targetW, targetH],
      total_ms: totalMs,
      stage_timings_ms: {
        ...(effOpts.model_id !== "none" ? { webgpu_total: totalMs } : {}),
        optical_sharpen: opticalMeta.elapsedMs,
      },
      metrics: {
        sharpness_before: Math.round(sharpBefore * 100) / 100,
        sharpness_after: Math.round(sharpAfter * 100) / 100,
        sharpness_gain_pct: Math.round(gainPct * 10) / 10,
        mean_abs_diff: Math.round(mad * 10000) / 10000,
        faces_restored: 0,
        resolved_model_id: effOpts.model_id,
      },
      notes,
      result_url: resUrl,
      baseline_url: baseUrl,
      heatmap_url: heatmapUrl,
    },
  };
}

export async function runEdgeBatchZip(
  imageIds: string[],
  options: PipelineOptions,
  fmt: string,
  quality: number,
  onProgress?: (frac: number, msg: string) => void,
  exportExtras?: { watermark?: WatermarkOptions; targetKb?: number }
): Promise<{ blob: Blob; filename: string; count: number }> {
  const entries: ZipEntry[] = [];
  for (let i = 0; i < imageIds.length; i++) {
    const id = imageIds[i];
    onProgress?.(i / Math.max(1, imageIds.length), `Batch ${i + 1}/${imageIds.length}...`);
    const { jobId } = await runEdgeEnhance(id, options);
    const { blob, filename } = await exportEdgeJob(jobId, fmt, quality, undefined, exportExtras);
    entries.push({ name: filename, data: new Uint8Array(await blob.arrayBuffer()) });
  }
  onProgress?.(1, `Bundled ${entries.length} image(s) into ZIP`);
  return {
    blob: buildZipBlob(entries),
    filename: `fovara_batch_${entries.length}.zip`,
    count: entries.length,
  };
}

export async function runEdgeArena(
  imageId: string,
  modelIds: string[],
  scaleFactor: number,
  crop: CropRect | null,
  onProgress?: (msg: string) => void
): Promise<ArenaResult> {
  const entries = [];
  for (let i = 0; i < modelIds.length; i++) {
    const mid = modelIds[i];
    const isOpt = mid === "none";
    const spec = isOpt ? null : EDGE_MODELS.find((m) => m.id === mid);
    if (!isOpt && !spec) continue;
    const label = isOpt ? "Optical 1x (Zero Halo)" : spec!.name;
    onProgress?.(`Comparing ${label} (${i + 1}/${modelIds.length})...`);
    try {
      const { result } = await runEdgeEnhance(imageId, {
        model_id: mid,
        scale_factor: isOpt ? 1 : scaleFactor,
        target_width: null,
        target_height: null,
        dejpeg: false,
        use_fbcnn: false,
        fbcnn_quality: 0.5,
        denoise_strength: 0,
        scunet_denoise: false,
        face_restore: false,
        face_strength: 0,
        enabled_face_indices: null,
        inpaint_auto: false,
        scratch_sensitivity: 0.5,
        colorize: false,
        colorize_vibrance: 1,
        creativity: 4,
        crop,
        rotate_deg: 0,
        straighten_deg: 0,
        flip_h: false,
        flip_v: false,
        color_lock: isOpt ? 0 : 0.35,
        deblur_mode: isOpt ? "auto" : "off",
        deblur_radius: 1.4,
        deblur_angle: 0,
        deblur_iterations: 7,
        sharpen_amount: isOpt ? 0.45 : 0.1,
        sharpen_radius: 1.1,
        micro_detail: isOpt ? 0.3 : 0,
        clarity: isOpt ? 0.15 : 0,
        edge_masking: 0.015,
        halo_guard: isOpt ? 0.92 : 0.9,
        luminance_only: true,
        ai_deblur: false,
        subject_mask_only: false,
        subject_feather: 8,
        film_grain: 0,
        exposure: 0,
        contrast: 0,
        shadows: 0,
        highlights: 0,
        vibrance: 0,
        temperature: 0,
        tint: 0,
        dehaze: 0,
        defringe: 0,
        denoise_luma: 0,
        denoise_chroma: 0,
        split_shadow_hue: 215,
        split_shadow_sat: 0,
        split_highlight_hue: 38,
        split_highlight_sat: 0,
        depth_focus: 0.75,
        depth_aperture: 0.55,
        hsl_adjust: null,
        color_match_profile: null,
        color_match_strength: 0,
        freq_skin_smooth: 0,
        freq_texture_guard: 0,
        relight_strength: 0,
        relight_x: 0.45,
        relight_y: -0.45,
        relight_warmth: 0.25,
        relight_mode: "studio",
        cutout_model: "fast",
        portrait_teeth_whiten: 0,
        portrait_eye_pop: 0,
        portrait_undereye_lift: 0,
        portrait_shine_matte: 0,
        bypass_stages: [],
        lens_distortion: 0,
        perspective_v: 0,
        auto_tone: false,
        bg_mode: "keep",
        bg_blur_radius: 14,
        bg_color: "#ffffff",
        vignette: 0,
        tone_curve: null,
        tone_curve_r: null,
        tone_curve_g: null,
        tone_curve_b: null,
        wheel_lift: [0, 0, 0],
        wheel_gamma: [0, 0, 0],
        wheel_gain: [0, 0, 0],
        local_masks: [],
        halation: 0,
        bloom: 0,
        lut3d: null,
        lut_strength: 0,
      });
      entries.push({
        model_id: mid,
        name: label,
        total_ms: result.total_ms,
        output_size: result.output_size,
        metrics: result.metrics,
        image_url: result.result_url,
      });
    } catch (err) {
      entries.push({ model_id: mid, name: label, error: err instanceof Error ? err.message : String(err) });
    }
  }
  return { entries, baseline_url: "", input_size: [0, 0] };
}

export function applyStudioFrameCanvas(
  src: HTMLCanvasElement,
  style: "none" | "white" | "dark" | "polaroid",
  caption = ""
): HTMLCanvasElement {
  if (style === "none") return src;
  const w = src.width;
  const h = src.height;
  const shortSide = Math.min(w, h);
  const pad = Math.max(16, Math.round(shortSide * (style === "polaroid" ? 0.06 : 0.055)));
  const bottom =
    style === "polaroid"
      ? Math.max(48, Math.round(shortSide * 0.16))
      : caption.trim()
      ? Math.max(40, Math.round(shortSide * 0.10))
      : pad;
  const out = document.createElement("canvas");
  out.width = w + pad * 2;
  out.height = h + pad + bottom;
  const ctx = out.getContext("2d")!;
  const isDark = style === "dark";
  ctx.fillStyle = isDark ? "#121318" : "#f7f6f2";
  ctx.fillRect(0, 0, out.width, out.height);
  ctx.drawImage(src, pad, pad);
  // Subtle gallery hairline around print
  ctx.strokeStyle = isDark ? "rgba(255,255,255,0.14)" : "rgba(0,0,0,0.12)";
  ctx.lineWidth = Math.max(1, Math.round(shortSide * 0.002));
  ctx.strokeRect(pad - 0.5, pad - 0.5, w + 1, h + 1);
  if (caption.trim()) {
    const fSize = Math.max(14, Math.round(shortSide * 0.032));
    ctx.fillStyle = isDark ? "#c8cdd8" : "#3a3d45";
    ctx.font = `500 ${fSize}px Inter, system-ui, sans-serif`;
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    ctx.fillText(caption.trim(), out.width / 2, h + pad + bottom / 2);
  }
  return out;
}

export async function exportEdgeJob(
  jobId: string,
  fmt: string,
  quality: number,
  frameOpts?: { style: "none" | "white" | "dark" | "polaroid"; caption?: string },
  extras?: { watermark?: WatermarkOptions; targetKb?: number }
): Promise<{ blob: Blob; filename: string }> {
  const art = edgeArtifacts.get(jobId);
  if (!art) throw new Error("Enhanced image not found in memory");
  const stem = art.filename.replace(/\.[^.]+$/, "");
  if (fmt === "psd") {
    const topCv = art.canvas || (await (async () => {
      const url = URL.createObjectURL(art.blob);
      const img = await loadHtmlImage(url);
      const cv = imageToCanvas(img, 4096);
      URL.revokeObjectURL(url);
      return cv;
    })());
    const layers = [];
    if (art.baseline) layers.push({ name: "Original / Background", canvas: art.baseline });
    layers.push({ name: "Enhanced (Fovara)", canvas: topCv });
    return { blob: buildLayeredPsdBlob(layers), filename: `${stem}.psd` };
  }
  const mime = fmt === "jpg" || fmt === "jpeg" ? "image/jpeg" : fmt === "webp" ? "image/webp" : "image/png";
  const ext = fmt === "jpg" || fmt === "jpeg" ? "jpg" : fmt === "webp" ? "webp" : "png";
  const wantFrame = Boolean(frameOpts && frameOpts.style !== "none");
  const wantWm = Boolean(extras?.watermark?.text.trim() && extras.watermark.opacity > 0.01);
  const wantTargetKb = Boolean(extras?.targetKb && extras.targetKb > 0 && (mime === "image/jpeg" || mime === "image/webp"));
  if (mime === "image/png" && !wantFrame && !wantWm) return { blob: art.blob, filename: `${stem}.png` };
  const url = URL.createObjectURL(art.blob);
  const img = await loadHtmlImage(url);
  let cv = imageToCanvas(img, 4096);
  URL.revokeObjectURL(url);
  if (wantWm && extras?.watermark) {
    cv = applyWatermarkCanvas(cv, extras.watermark);
  }
  if (wantFrame && frameOpts) {
    cv = applyStudioFrameCanvas(cv, frameOpts.style, frameOpts.caption || "");
  }
  if (wantTargetKb && extras?.targetKb && (mime === "image/jpeg" || mime === "image/webp")) {
    const { blob } = await encodeCanvasToTargetKb(cv, mime, extras.targetKb);
    return { blob, filename: `${stem}.${ext}` };
  }
  const rawBlob = await canvasToBlob(cv, mime, Math.max(0.1, Math.min(1, quality / 100)));
  const blob = mime === "image/png" && art.options ? await injectPngRecipe(rawBlob, art.options) : rawBlob;
  return { blob, filename: `${stem}.${ext}` };
}

export function listEdgePresets(): Preset[] {
  let user: Preset[] = [];
  try {
    const raw = localStorage.getItem(PRESETS_KEY);
    if (raw) user = JSON.parse(raw) as Preset[];
  } catch {
    user = [];
  }
  return [...BUILTIN_EDGE_PRESETS, ...user];
}

export function saveEdgePreset(name: string, options: Partial<PipelineOptions>, description = ""): Preset {
  const entry: Preset = { name: name.trim(), builtin: false, description, options };
  const existing = listEdgePresets().filter((p) => !p.builtin && p.name.toLowerCase() !== entry.name.toLowerCase());
  localStorage.setItem(PRESETS_KEY, JSON.stringify([...existing, entry]));
  return entry;
}

export function deleteEdgePreset(name: string): boolean {
  const existing = listEdgePresets().filter((p) => !p.builtin);
  const kept = existing.filter((p) => p.name.toLowerCase() !== name.toLowerCase());
  localStorage.setItem(PRESETS_KEY, JSON.stringify(kept));
  return kept.length !== existing.length;
}

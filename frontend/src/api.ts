import {
  analyzeEdgeImage,
  buildBeforeAfterCardBlob,
  deleteEdgePreset,
  estimateHorizonAngle,
  exportEdgeJob,
  fetchModelBytes,
  getEdgeHardwareInfo,
  getEdgeImageBlob,
  getEdgeImageUrl,
  isEdgeImageId,
  listEdgeModels,
  listEdgePresets,
  registerEdgeSamples,
  removeEdgeModel,
  runEdgeArena,
  runEdgeBatchZip,
  runEdgeEnhance,
  runEdgeOpticalPreview,
  runEdgeSamClickMask,
  saveEdgePreset,
  uploadEdgeImage,
} from "./edge/webgpuEngine";
import type { WatermarkOptions } from "./edge/commercialTools";
import type {
  ArenaResult,
  CropRect,
  EnhanceResult,
  HardwareInfo,
  ImageDiagnostics,
  ImageRecord,
  JobRecord,
  ModelInfo,
  PipelineOptions,
  Preset,
  SamPromptPoint,
} from "./types";

async function jsonFetch<T>(url: string, init?: RequestInit): Promise<T> {
  const res = await fetch(url, init);
  if (!res.ok) {
    let detail = `HTTP ${res.status}`;
    try {
      const err = await res.json();
      if (err?.detail) detail = String(err.detail);
    } catch {
      // ignore non-json errors
    }
    throw new Error(detail);
  }
  return res.json() as Promise<T>;
}

const BRIDGE_URL_KEY = "fovara-bridge-url-v1";
const DEFAULT_BRIDGE_URL = "http://127.0.0.1:8765";

export interface BridgePingResult {
  ok: boolean;
  app?: string;
  gpu_name?: string;
  device?: string;
  model_count?: number;
  vram_total_mb?: number;
}

export interface BridgeState {
  hostedOnEdge: boolean;
  active: boolean;
  online: boolean;
  url: string;
  info: BridgePingResult | null;
}

let hostedOnEdge = false;
let edgeMode = false;
let bridgeActive = false;
let bridgeOnline = false;
let bridgeInfo: BridgePingResult | null = null;
let bridgeUrl = (() => {
  try {
    return (localStorage.getItem(BRIDGE_URL_KEY) || DEFAULT_BRIDGE_URL).replace(/\/+$/, "");
  } catch {
    return DEFAULT_BRIDGE_URL;
  }
})();

export function isEdgeMode(): boolean {
  return edgeMode;
}

export function getBridgeState(): BridgeState {
  return {
    hostedOnEdge,
    active: bridgeActive,
    online: bridgeOnline,
    url: bridgeUrl,
    info: bridgeInfo,
  };
}

export function getApiBase(): string {
  return bridgeActive ? bridgeUrl : "";
}

export function getWsUrl(): string {
  if (bridgeActive) {
    const u = new URL(bridgeUrl);
    const proto = u.protocol === "https:" ? "wss:" : "ws:";
    return `${proto}//${u.host}/ws`;
  }
  const proto = window.location.protocol === "https:" ? "wss:" : "ws:";
  return `${proto}//${window.location.host}/ws`;
}

export function resolveApiUrl(url: string): string {
  if (!url) return url;
  if (/^(https?:|data:|blob:)/i.test(url)) return url;
  if (bridgeActive && url.startsWith("/")) return `${bridgeUrl}${url}`;
  return url;
}

export function resolveEnhanceResultUrls(res: EnhanceResult): EnhanceResult {
  if (!bridgeActive) return res;
  return {
    ...res,
    result_url: resolveApiUrl(res.result_url),
    baseline_url: resolveApiUrl(res.baseline_url),
    heatmap_url: resolveApiUrl(res.heatmap_url),
  };
}

export async function probeLocalBridge(customUrl?: string): Promise<BridgePingResult | null> {
  const target = (customUrl ?? bridgeUrl).replace(/\/+$/, "");
  if (customUrl) {
    bridgeUrl = target;
    try {
      localStorage.setItem(BRIDGE_URL_KEY, target);
    } catch {
      // ignore storage errors
    }
  }
  try {
    const res = await fetch(`${target}/api/bridge/ping`, {
      signal: AbortSignal.timeout(1200),
    });
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    const data = (await res.json()) as BridgePingResult;
    if (data && (data.ok || data.app === "fovara" || data.gpu_name || data.device)) {
      bridgeOnline = true;
      bridgeInfo = data;
      return data;
    }
    bridgeOnline = false;
    bridgeInfo = null;
    return null;
  } catch {
    bridgeOnline = false;
    bridgeInfo = null;
    return null;
  }
}

export async function setEngineTarget(
  target: "edge" | "local",
  customUrl?: string
): Promise<{ ok: boolean; hardware: HardwareInfo; bridge: BridgeState }> {
  if (target === "edge") {
    bridgeActive = false;
    edgeMode = true;
    return {
      ok: true,
      hardware: await getEdgeHardwareInfo(),
      bridge: getBridgeState(),
    };
  }
  const ping = await probeLocalBridge(customUrl);
  if (!ping) {
    bridgeActive = false;
    edgeMode = true;
    return {
      ok: false,
      hardware: await getEdgeHardwareInfo(),
      bridge: getBridgeState(),
    };
  }
  bridgeActive = true;
  edgeMode = false;
  try {
    const hw = await jsonFetch<HardwareInfo>(`${bridgeUrl}/api/system`);
    return { ok: true, hardware: hw, bridge: getBridgeState() };
  } catch {
    bridgeActive = false;
    bridgeOnline = false;
    edgeMode = true;
    return {
      ok: false,
      hardware: await getEdgeHardwareInfo(),
      bridge: getBridgeState(),
    };
  }
}

function apiUrl(path: string): string {
  return `${getApiBase()}${path}`;
}

export function getImageSrc(image: ImageRecord): string {
  if (image.url) return resolveApiUrl(image.url);
  if (edgeMode) return getEdgeImageUrl(image.id) || `/samples/${image.name}`;
  return apiUrl(`/api/images/${encodeURIComponent(image.id)}`);
}

export function getThumbSrc(image: ImageRecord): string {
  if (image.thumb_url) return resolveApiUrl(image.thumb_url);
  if (image.url) return resolveApiUrl(image.url);
  if (edgeMode) return getEdgeImageUrl(image.id) || `/samples/${image.name}`;
  return apiUrl(`/api/images/${encodeURIComponent(image.id)}?thumb=true`);
}

export const api = {
  getSystem: async (): Promise<HardwareInfo> => {
    try {
      const info = await jsonFetch<HardwareInfo>("/api/system");
      if (info.mode === "edge-webgpu") {
        hostedOnEdge = true;
        bridgeActive = false;
        edgeMode = true;
        return getEdgeHardwareInfo();
      }
      hostedOnEdge = false;
      bridgeActive = false;
      edgeMode = false;
      return info;
    } catch {
      hostedOnEdge = true;
      bridgeActive = false;
      edgeMode = true;
      return getEdgeHardwareInfo();
    }
  },
  setDevice: (device: string) =>
    jsonFetch<HardwareInfo>(apiUrl("/api/system/device"), {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ device }),
    }),
  getModels: async (): Promise<{ models: ModelInfo[] }> => {
    if (edgeMode) return { models: await listEdgeModels() };
    return jsonFetch<{ models: ModelInfo[] }>(apiUrl("/api/models"));
  },
  downloadModel: async (id: string, onProgress?: (frac: number, msg: string) => void) => {
    if (edgeMode) {
      await fetchModelBytes(id, onProgress);
      return { job: { id: `dl_${id}`, kind: "download" as const, status: "done" as const, progress: 1, message: "Cached in browser", error: null, result: {}, meta: { model_id: id } } };
    }
    return jsonFetch<{ job: JobRecord }>(apiUrl(`/api/models/${encodeURIComponent(id)}/download`), {
      method: "POST",
    });
  },
  deleteModel: async (id: string) => {
    if (edgeMode) return { removed: await removeEdgeModel(id) };
    return jsonFetch<{ removed: boolean }>(apiUrl(`/api/models/${encodeURIComponent(id)}`), {
      method: "DELETE",
    });
  },
  importModel: async (file: File) => {
    if (edgeMode) {
      throw new Error("Custom PyTorch/Safetensors import requires the local Python CUDA server.");
    }
    const fd = new FormData();
    fd.append("file", file);
    return jsonFetch<{ model: Record<string, unknown> }>(apiUrl("/api/models/import"), {
      method: "POST",
      body: fd,
    });
  },
  getSamples: async (): Promise<{ samples: ImageRecord[] }> => {
    try {
      const data = await jsonFetch<{ samples: ImageRecord[] }>(apiUrl("/api/samples"));
      if (edgeMode) registerEdgeSamples(data.samples);
      return data;
    } catch {
      const fallback: ImageRecord[] = [
        {
          id: "sample_compressed_landscape", name: "compressed_landscape.jpg", url: "/samples/compressed_landscape.jpg",
          width: 640, height: 426, has_alpha: false, bit_depth: 8, original_format: "JPEG", is_sample: true, size_bytes: 24731,
          showcase: { after_url: "/samples/showcase/compressed_landscape_after.jpg", heatmap_url: "/samples/showcase/compressed_landscape_heatmap.jpg", output_size: [2560, 1704], total_ms: 3905.7, sharpness_gain_pct: 27390.5, model_id: "web_photo", method_en: "De-JPEG + Web Photo 4×", method_zh: "去块 + 网络照片 4×" },
        },
        {
          id: "sample_soft_ui_screenshot", name: "soft_ui_screenshot.jpg", url: "/samples/soft_ui_screenshot.jpg",
          width: 960, height: 600, has_alpha: false, bit_depth: 8, original_format: "JPEG", is_sample: true, size_bytes: 63364,
          showcase: { after_url: "/samples/showcase/soft_ui_screenshot_after.png", heatmap_url: "/samples/showcase/soft_ui_screenshot_heatmap.jpg", output_size: [1920, 1200], total_ms: 1667.3, sharpness_gain_pct: 806.5, model_id: "general", method_en: "Crisp UI 2×", method_zh: "清晰界面 2×" },
        },
        {
          id: "sample_cel_illustration", name: "cel_illustration.png", url: "/samples/cel_illustration.png",
          width: 384, height: 384, has_alpha: false, bit_depth: 8, original_format: "PNG", is_sample: true, size_bytes: 269612,
          showcase: { after_url: "/samples/showcase/cel_illustration_after.jpg", heatmap_url: "/samples/showcase/cel_illustration_heatmap.jpg", output_size: [1536, 1536], total_ms: 414.7, sharpness_gain_pct: 596.9, model_id: "art", method_en: "Art & Anime 4×", method_zh: "动漫插画 4×" },
        },
        {
          id: "sample_vintage_scratched_bw", name: "vintage_scratched_bw.png", url: "/samples/vintage_scratched_bw.png",
          width: 640, height: 426, has_alpha: false, bit_depth: 8, original_format: "PNG", is_sample: true, size_bytes: 350964,
          showcase: { after_url: "/samples/showcase/vintage_scratched_bw_after.jpg", heatmap_url: "/samples/showcase/vintage_scratched_bw_heatmap.jpg", output_size: [1280, 852], total_ms: 1885.5, sharpness_gain_pct: 826.1, model_id: "general", method_en: "LaMa + Colorize 2×", method_zh: "去划痕 + 上色 2×" },
        },
      ];
      registerEdgeSamples(fallback);
      return { samples: fallback };
    }
  },
  uploadImage: async (file: File): Promise<{ image: ImageRecord }> => {
    if (edgeMode) return { image: await uploadEdgeImage(file) };
    const fd = new FormData();
    fd.append("file", file);
    return jsonFetch<{ image: ImageRecord }>(apiUrl("/api/images/upload"), {
      method: "POST",
      body: fd,
    });
  },
  analyzeImage: async (imageId: string): Promise<{ image_id: string; diagnostics: ImageDiagnostics }> => {
    if (edgeMode) return { image_id: imageId, diagnostics: await analyzeEdgeImage(imageId) };
    return jsonFetch<{ image_id: string; diagnostics: ImageDiagnostics }>(
      apiUrl(`/api/images/${encodeURIComponent(imageId)}/analyze`)
    );
  },
  autoScratchMask: (
    imageId: string,
    payload: {
      sensitivity: number;
      crop: CropRect | null;
      rotate_deg: number;
      straighten_deg: number;
      flip_h: boolean;
      flip_v: boolean;
    }
  ) => {
    if (edgeMode) {
      throw new Error("Auto scratch detection (LaMa) requires the local Python CUDA server.");
    }
    return jsonFetch<{ mask_data_url: string; coverage_pct: number; width: number; height: number }>(
      apiUrl(`/api/images/${encodeURIComponent(imageId)}/auto-scratch-mask`),
      {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      }
    );
  },
  startEnhance: (payload: {
    image_id: string;
    options: PipelineOptions;
    inpaint_mask_data_url?: string | null;
    protect_mask_data_url?: string | null;
  }) =>
    jsonFetch<{ job: JobRecord }>(apiUrl("/api/enhance"), {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    }),
  runEdgeEnhance: (
    imageId: string,
    options: PipelineOptions,
    onProgress?: (frac: number, msg: string) => void,
    onLivePreview?: (url: string) => void,
    masks?: { inpaintMaskDataUrl?: string | null; protectMaskDataUrl?: string | null }
  ): Promise<{ jobId: string; result: EnhanceResult }> =>
    runEdgeEnhance(imageId, options, onProgress, onLivePreview, masks),
  buildBeforeAfterCardBlob: (
    beforeUrl: string,
    afterUrl: string,
    opts: { labelBefore: string; labelAfter: string; footerText: string; splitPct?: number }
  ) => buildBeforeAfterCardBlob(beforeUrl, afterUrl, opts),
  requestAutoTone: async (imageId: string): Promise<Record<string, number>> => {
    if (edgeMode) {
      const diag = await analyzeEdgeImage(imageId);
      return diag.auto_tone_recipe ?? {};
    }
    const res = await jsonFetch<{ recipe: Record<string, number> }>(
      apiUrl(`/api/images/${encodeURIComponent(imageId)}/auto-tone`),
      { method: "POST" }
    );
    return res.recipe;
  },
  runEdgeOpticalPreview: (imageId: string, options: PipelineOptions, preferredSourceUrl?: string | null): Promise<string | null> =>
    runEdgeOpticalPreview(imageId, options, preferredSourceUrl),
  runSamPointSelect: async (
    imageId: string,
    rx: number,
    ry: number,
    onProgress?: (frac: number, msg: string) => void,
    points?: SamPromptPoint[]
  ): Promise<{ maskCanvas: HTMLCanvasElement; iou: number }> => {
    if (edgeMode) return runEdgeSamClickMask(imageId, rx, ry, onProgress, points);
    const res = await jsonFetch<{ mask_data_url: string; iou: number; width: number; height: number }>(
      apiUrl(`/api/images/${encodeURIComponent(imageId)}/sam-select`),
      {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ rx, ry, ...(points && points.length > 0 ? { points } : {}) }),
      }
    );
    const img = await new Promise<HTMLImageElement>((resolve, reject) => {
      const im = new Image();
      im.onload = () => resolve(im);
      im.onerror = () => reject(new Error("Failed to decode SAM mask"));
      im.src = res.mask_data_url;
    });
    const cv = document.createElement("canvas");
    cv.width = img.naturalWidth || res.width;
    cv.height = img.naturalHeight || res.height;
    cv.getContext("2d")!.drawImage(img, 0, 0);
    return { maskCanvas: cv, iou: res.iou };
  },
  sampleDepthPoint: async (imageId: string, rx: number, ry: number): Promise<number | null> => {
    if (edgeMode) return null;
    try {
      const res = await jsonFetch<{ depth: number }>(
        apiUrl(`/api/images/${encodeURIComponent(imageId)}/depth-sample`),
        {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ rx, ry }),
        }
      );
      return res.depth;
    } catch {
      return null;
    }
  },
  estimateHorizonAngle: (imageId: string): Promise<number> => estimateHorizonAngle(imageId),
  runEdgeBatchZip: (
    imageIds: string[],
    options: PipelineOptions,
    fmt: string,
    quality: number,
    onProgress?: (frac: number, msg: string) => void,
    exportExtras?: { watermark?: WatermarkOptions; targetKb?: number }
  ) => runEdgeBatchZip(imageIds, options, fmt, quality, onProgress, exportExtras),
  uploadEdgeBlobToLocal: async (edgeImageId: string): Promise<ImageRecord | null> => {
    if (!isEdgeImageId(edgeImageId)) return null;
    const item = await getEdgeImageBlob(edgeImageId);
    if (!item) return null;
    const fd = new FormData();
    fd.append("file", new File([item.blob], item.filename, { type: item.blob.type || "image/png" }));
    const res = await jsonFetch<{ image: ImageRecord }>(`${bridgeUrl}/api/images/upload`, {
      method: "POST",
      body: fd,
    });
    return res.image;
  },
  startArena: (payload: {
    image_id: string;
    model_ids: string[];
    scale_factor: number;
    crop: CropRect | null;
    dejpeg: boolean;
    color_lock: number;
  }) =>
    jsonFetch<{ job: JobRecord }>(apiUrl("/api/arena"), {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    }),
  runEdgeArena: (
    imageId: string,
    modelIds: string[],
    scaleFactor: number,
    crop: CropRect | null,
    onProgress?: (msg: string) => void
  ): Promise<ArenaResult> => runEdgeArena(imageId, modelIds, scaleFactor, crop, onProgress),
  startBatch: (payload: {
    image_ids: string[];
    options: PipelineOptions;
    fmt: string;
    quality: number;
    preserve_exif: boolean;
    preserve_mtime: boolean;
    filename_template: string;
  }) =>
    jsonFetch<{ job: JobRecord }>(apiUrl("/api/batch"), {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    }),
  getJob: (jobId: string) =>
    jsonFetch<{ job: JobRecord }>(apiUrl(`/api/jobs/${encodeURIComponent(jobId)}`)),
  cancelJob: (jobId: string) => {
    if (edgeMode || jobId.startsWith("edge_")) {
      return Promise.resolve({ cancelled: true });
    }
    return jsonFetch<{ cancelled: boolean }>(apiUrl(`/api/jobs/${encodeURIComponent(jobId)}/cancel`), {
      method: "POST",
    });
  },
  exportJob: async (
    jobId: string,
    payload: {
      fmt: string;
      quality: number;
      preserve_exif: boolean;
      preserve_mtime: boolean;
      filename?: string;
      frameOpts?: { style: "none" | "white" | "dark" | "polaroid"; caption?: string };
      exportExtras?: { watermark?: WatermarkOptions; targetKb?: number };
    }
  ) => {
    if (edgeMode) {
      return exportEdgeJob(jobId, payload.fmt, payload.quality, payload.frameOpts, payload.exportExtras);
    }
    const res = await fetch(apiUrl(`/api/jobs/${encodeURIComponent(jobId)}/export`), {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    if (!res.ok) {
      throw new Error(`Export failed (HTTP ${res.status})`);
    }
    const blob = await res.blob();
    const cd = res.headers.get("content-disposition") || "";
    const match = cd.match(/filename="?([^";]+)"?/i);
    const filename = match ? match[1] : `fovara_export.${payload.fmt === "png16" ? "png" : payload.fmt}`;
    return { blob, filename };
  },
  getPresets: async (): Promise<{ presets: Preset[] }> => {
    if (edgeMode) return { presets: listEdgePresets() };
    return jsonFetch<{ presets: Preset[] }>(apiUrl("/api/presets"));
  },
  savePreset: async (name: string, options: Partial<PipelineOptions>, description = "") => {
    if (edgeMode) return { preset: saveEdgePreset(name, options, description) };
    return jsonFetch<{ preset: Preset }>(apiUrl("/api/presets"), {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ name, options, description }),
    });
  },
  deletePreset: async (name: string) => {
    if (edgeMode) return { deleted: deleteEdgePreset(name) };
    return jsonFetch<{ deleted: boolean }>(apiUrl(`/api/presets/${encodeURIComponent(name)}`), {
      method: "DELETE",
    });
  },
};

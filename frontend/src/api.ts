import type {
  CropRect,
  HardwareInfo,
  ImageDiagnostics,
  ImageRecord,
  JobRecord,
  ModelInfo,
  PipelineOptions,
  Preset,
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

export const api = {
  getSystem: () => jsonFetch<HardwareInfo>("/api/system"),
  getModels: () => jsonFetch<{ models: ModelInfo[] }>("/api/models"),
  downloadModel: (id: string) =>
    jsonFetch<{ job: JobRecord }>(`/api/models/${encodeURIComponent(id)}/download`, {
      method: "POST",
    }),
  deleteModel: (id: string) =>
    jsonFetch<{ removed: boolean }>(`/api/models/${encodeURIComponent(id)}`, {
      method: "DELETE",
    }),
  importModel: async (file: File) => {
    const fd = new FormData();
    fd.append("file", file);
    return jsonFetch<{ model: Record<string, unknown> }>("/api/models/import", {
      method: "POST",
      body: fd,
    });
  },
  getSamples: () => jsonFetch<{ samples: ImageRecord[] }>("/api/samples"),
  uploadImage: async (file: File) => {
    const fd = new FormData();
    fd.append("file", file);
    return jsonFetch<{ image: ImageRecord }>("/api/images/upload", {
      method: "POST",
      body: fd,
    });
  },
  analyzeImage: (imageId: string) =>
    jsonFetch<{ image_id: string; diagnostics: ImageDiagnostics }>(
      `/api/images/${encodeURIComponent(imageId)}/analyze`
    ),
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
  ) =>
    jsonFetch<{ mask_data_url: string; coverage_pct: number; width: number; height: number }>(
      `/api/images/${encodeURIComponent(imageId)}/auto-scratch-mask`,
      {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      }
    ),
  startEnhance: (payload: {
    image_id: string;
    options: PipelineOptions;
    inpaint_mask_data_url?: string | null;
    protect_mask_data_url?: string | null;
  }) =>
    jsonFetch<{ job: JobRecord }>("/api/enhance", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    }),
  startArena: (payload: {
    image_id: string;
    model_ids: string[];
    scale_factor: number;
    crop: CropRect | null;
    dejpeg: boolean;
    color_lock: number;
  }) =>
    jsonFetch<{ job: JobRecord }>("/api/arena", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    }),
  startBatch: (payload: {
    image_ids: string[];
    options: PipelineOptions;
    fmt: string;
    quality: number;
    preserve_exif: boolean;
    preserve_mtime: boolean;
    filename_template: string;
  }) =>
    jsonFetch<{ job: JobRecord }>("/api/batch", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    }),
  getJob: (jobId: string) =>
    jsonFetch<{ job: JobRecord }>(`/api/jobs/${encodeURIComponent(jobId)}`),
  cancelJob: (jobId: string) =>
    jsonFetch<{ cancelled: boolean }>(`/api/jobs/${encodeURIComponent(jobId)}/cancel`, {
      method: "POST",
    }),
  exportJob: async (
    jobId: string,
    payload: {
      fmt: string;
      quality: number;
      preserve_exif: boolean;
      preserve_mtime: boolean;
      filename?: string;
    }
  ) => {
    const res = await fetch(`/api/jobs/${encodeURIComponent(jobId)}/export`, {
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
  getPresets: () => jsonFetch<{ presets: Preset[] }>("/api/presets"),
  savePreset: (name: string, options: Partial<PipelineOptions>, description = "") =>
    jsonFetch<{ preset: Preset }>("/api/presets", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ name, options, description }),
    }),
  deletePreset: (name: string) =>
    jsonFetch<{ deleted: boolean }>(`/api/presets/${encodeURIComponent(name)}`, {
      method: "DELETE",
    }),
};

import React, { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  Aperture,
  FolderOpen,
  LayoutGrid,
  Cpu,
  Download,
  Save,
  Trash2,
  Play,
  Layers,
  ChevronDown,
  ChevronUp,
} from "lucide-react";
import {
  api,
  getBridgeState,
  getThumbSrc,
  getWsUrl,
  isEdgeMode,
  probeLocalBridge,
  resolveApiUrl,
  resolveEnhanceResultUrls,
  setEngineTarget,
  type BridgeState,
} from "./api";
import { ArenaModal } from "./components/ArenaModal";
import { ModelManagerModal } from "./components/ModelManagerModal";
import { ViewportCanvas } from "./components/ViewportCanvas";
import { t, type Lang } from "./i18n";
import {
  DEFAULT_OPTIONS,
  type EnhanceResult,
  type HardwareInfo,
  type ImageRecord,
  type JobRecord,
  type ModelInfo,
  type PipelineOptions,
  type Preset,
  type SessionImageItem,
  type ToolMode,
  type ViewMode,
} from "./types";

function exportMaskDataUrl(canvas: HTMLCanvasElement | null): string | null {
  if (!canvas) return null;
  const ctx = canvas.getContext("2d");
  if (!ctx) return null;
  const { width, height } = canvas;
  if (width === 0 || height === 0) return null;
  const imgData = ctx.getImageData(0, 0, width, height);
  let hasAny = false;
  // Convert RGBA canvas alpha into a clean grayscale mask
  const out = new ImageData(width, height);
  for (let i = 0; i < imgData.data.length; i += 4) {
    const a = imgData.data[i + 3];
    if (a > 24) hasAny = true;
    const v = a > 24 ? 255 : 0;
    out.data[i] = v;
    out.data[i + 1] = v;
    out.data[i + 2] = v;
    out.data[i + 3] = 255;
  }
  if (!hasAny) return null;
  const off = document.createElement("canvas");
  off.width = width;
  off.height = height;
  off.getContext("2d")!.putImageData(out, 0, 0);
  return off.toDataURL("image/png");
}

function Toggle({
  title,
  desc,
  checked,
  disabled,
  onChange,
}: {
  title: string;
  desc?: string;
  checked: boolean;
  disabled?: boolean;
  onChange: (next: boolean) => void;
}) {
  return (
    <div
      className="toggle-row"
      style={{ opacity: disabled ? 0.5 : 1, cursor: disabled ? "not-allowed" : "pointer" }}
      onClick={() => !disabled && onChange(!checked)}
    >
      <div className="toggle-meta">
        <span className="toggle-title">{title}</span>
        {desc && <span className="toggle-desc">{desc}</span>}
      </div>
      <button
        type="button"
        role="switch"
        aria-checked={checked}
        disabled={disabled}
        className={`switch ${checked ? "on" : ""}`}
        onClick={(e) => {
          e.stopPropagation();
          if (!disabled) onChange(!checked);
        }}
      />
    </div>
  );
}

export default function App() {
  const fileInputRef = useRef<HTMLInputElement>(null);
  const inpaintCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const protectCanvasRef = useRef<HTMLCanvasElement | null>(null);

  const [hardware, setHardware] = useState<HardwareInfo | null>(null);
  const [models, setModels] = useState<ModelInfo[]>([]);
  const [presets, setPresets] = useState<Preset[]>([]);
  const [samples, setSamples] = useState<ImageRecord[]>([]);
  const [items, setItems] = useState<SessionImageItem[]>([]);
  const [activeId, setActiveId] = useState<string | null>(null);
  const [options, setOptions] = useState<PipelineOptions>(DEFAULT_OPTIONS);
  const [selectedPreset, setSelectedPreset] = useState<string>("");
  const [viewMode, setViewMode] = useState<ViewMode>("split");
  const [toolMode, setToolMode] = useState<ToolMode>("inspect");
  const [zoom, setZoom] = useState<number>(1);
  const [heatmapOpacity, setHeatmapOpacity] = useState<number>(0.78);
  const [loupePower, setLoupePower] = useState<number>(4);
  const [maskTick, setMaskTick] = useState<number>(0);

  const [activeJob, setActiveJob] = useState<JobRecord | null>(null);
  const [activeDownloads, setActiveDownloads] = useState<Record<string, JobRecord>>({});
  const [showArena, setShowArena] = useState(false);
  const [showModels, setShowModels] = useState(false);
  const [showOptical, setShowOptical] = useState(true);
  const [showPolish, setShowPolish] = useState(true);
  const [showExport, setShowExport] = useState(false);
  const [exportFmt, setExportFmt] = useState("png");
  const [exportQuality, setExportQuality] = useState(92);
  const [preserveExif, setPreserveExif] = useState(true);
  const [preserveMtime, setPreserveMtime] = useState(false);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const [lang, setLang] = useState<Lang>("en");
  const [livePreviewUrl, setLivePreviewUrl] = useState<string | null>(null);
  const [edgeReady, setEdgeReady] = useState<boolean>(false);
  const [bridgeState, setBridgeState] = useState<BridgeState>(() => getBridgeState());
  const [showBridgePopover, setShowBridgePopover] = useState(false);
  const [bridgeInput, setBridgeInput] = useState<string>(() => getBridgeState().url);
  const [bridgeBusy, setBridgeBusy] = useState(false);

  const activeItem = useMemo(
    () => items.find((it) => it.record.id === activeId) ?? null,
    [items, activeId]
  );

  const pickerModels = useMemo(
    () => models.filter((m) => !m.hidden_in_picker),
    [models]
  );

  const currentModel = useMemo(
    () => models.find((m) => m.id === options.model_id) ?? null,
    [models, options.model_id]
  );

  const isInstalled = useCallback(
    (id: string) => models.some((m) => m.id === id && m.installed),
    [models]
  );

  const refreshModels = useCallback(async () => {
    try {
      const { models: list } = await api.getModels();
      setModels(list);
    } catch {
      // ignore transient errors
    }
  }, []);

  const refreshPresets = useCallback(async () => {
    try {
      const { presets: list } = await api.getPresets();
      setPresets(list);
    } catch {
      // ignore
    }
  }, []);

  // Boot load: probe /api/system first so edgeMode is known before models/presets/samples load
  useEffect(() => {
    let mounted = true;
    (async () => {
      try {
        const hw = await api.getSystem();
        if (!mounted) return;
        setHardware(hw);
        setEdgeReady(hw.mode === "edge-webgpu");
        setBridgeState(getBridgeState());
        if (hw.mode === "edge-webgpu") {
          // Silent background PNA probe so topbar reflects local workstation availability
          probeLocalBridge().then(() => {
            if (mounted) setBridgeState(getBridgeState());
          });
        }
      } catch {
        // ignore
      }
      await refreshModels();
      await refreshPresets();
      try {
        const { samples: s } = await api.getSamples();
        if (mounted) setSamples(s);
      } catch {
        // ignore
      }
    })();
    return () => {
      mounted = false;
    };
  }, [refreshModels, refreshPresets]);

  // WebSocket live updates (local FastAPI mode only)
  useEffect(() => {
    if (!hardware || hardware.mode === "edge-webgpu") return;
    let ws: WebSocket | null = null;
    let alive = true;
    const connect = () => {
      if (!alive) return;
      ws = new WebSocket(getWsUrl());
      ws.onmessage = (ev) => {
        try {
          const msg = JSON.parse(ev.data);
          if (msg.type === "hello" && msg.system) {
            setHardware(msg.system);
          } else if (msg.type === "live_preview" && msg.url) {
            setLivePreviewUrl(resolveApiUrl(String(msg.url)));
          } else if (msg.type === "models_changed") {
            refreshModels();
          } else if (msg.type === "job_update" && msg.job) {
            const job = msg.job as JobRecord;
            if (typeof msg.vram_used_mb === "number") {
              setHardware((prev) =>
                prev
                  ? {
                      ...prev,
                      vram_used_mb: msg.vram_used_mb,
                      vram_total_mb: msg.vram_total_mb ?? prev.vram_total_mb,
                    }
                  : prev
              );
            }
            if (job.kind === "download") {
              const mid = String(job.meta?.model_id || "");
              setActiveDownloads((prev) => ({ ...prev, [mid]: job }));
              if (job.status === "done") refreshModels();
            } else if (job.kind === "enhance" || job.kind === "batch") {
              setActiveJob(job);
              if (job.kind === "enhance") {
                const imgId = String(job.meta?.image_id || "");
                if (job.status === "done") {
                  setLivePreviewUrl(null);
                  const res = resolveEnhanceResultUrls(job.result as unknown as EnhanceResult);
                  setItems((prev) =>
                    prev.map((it) =>
                      it.record.id === imgId
                        ? { ...it, result: res, jobId: job.id, status: "done", error: undefined }
                        : it
                    )
                  );
                } else if (job.status === "error" || job.status === "cancelled") {
                  setLivePreviewUrl(null);
                  if (job.status === "error") {
                    setItems((prev) =>
                      prev.map((it) =>
                        it.record.id === imgId
                          ? { ...it, status: "error", error: job.error || job.message }
                          : it
                      )
                    );
                    setErrorMsg(job.error || job.message);
                  }
                }
              }
            }
          }
        } catch {
          // ignore malformed messages
        }
      };
      ws.onclose = () => {
        if (alive) setTimeout(connect, 2500);
      };
    };
    connect();
    return () => {
      alive = false;
      ws?.close();
    };
  }, [hardware?.mode, refreshModels]);

  // Run diagnostics automatically when selecting an unanalyzed image
  useEffect(() => {
    if (!activeItem || activeItem.diagnostics) return;
    const id = activeItem.record.id;
    api
      .analyzeImage(id)
      .then(({ diagnostics }) => {
        setItems((prev) =>
          prev.map((it) => (it.record.id === id ? { ...it, diagnostics } : it))
        );
      })
      .catch(() => {});
  }, [activeItem]);

  const addImageRecord = useCallback((rec: ImageRecord) => {
    setItems((prev) => {
      if (prev.some((x) => x.record.id === rec.id)) return prev;
      return [
        ...prev,
        {
          record: rec,
          diagnostics: null,
          result: null,
          jobId: null,
          status: "idle",
        },
      ];
    });
    setActiveId(rec.id);
    setZoom(1);
    setErrorMsg(null);
    setOptions((prev) => ({ ...prev, crop: null, rotate_deg: 0, straighten_deg: 0, flip_h: false, flip_v: false, enabled_face_indices: null }));
    if (inpaintCanvasRef.current) {
      inpaintCanvasRef.current.getContext("2d")?.clearRect(0, 0, inpaintCanvasRef.current.width, inpaintCanvasRef.current.height);
    }
    if (protectCanvasRef.current) {
      protectCanvasRef.current.getContext("2d")?.clearRect(0, 0, protectCanvasRef.current.width, protectCanvasRef.current.height);
    }
  }, []);

  const handleFiles = useCallback(
    async (files: FileList | File[]) => {
      setErrorMsg(null);
      const arr = Array.from(files);
      for (const f of arr) {
        try {
          const { image } = await api.uploadImage(f);
          addImageRecord(image);
        } catch (err) {
          setErrorMsg(err instanceof Error ? err.message : String(err));
        }
      }
    },
    [addImageRecord]
  );

  // Global clipboard paste support
  useEffect(() => {
    const onPaste = (e: ClipboardEvent) => {
      const imgs = Array.from(e.clipboardData?.files ?? []).filter((f) => f.type.startsWith("image/"));
      if (imgs.length > 0) {
        e.preventDefault();
        handleFiles(imgs);
      }
    };
    window.addEventListener("paste", onPaste);
    return () => window.removeEventListener("paste", onPaste);
  }, [handleFiles]);

  const updateOpt = <K extends keyof PipelineOptions>(key: K, value: PipelineOptions[K]) => {
    setOptions((prev) => ({ ...prev, [key]: value }));
  };

  const applyPreset = (name: string) => {
    setSelectedPreset(name);
    const p = presets.find((x) => x.name === name);
    if (p) {
      setOptions((prev) => ({ ...prev, ...p.options, target_width: null, target_height: null }));
    }
  };

  const saveCurrentPreset = async () => {
    const name = window.prompt("Save current settings as preset:");
    if (!name || !name.trim()) return;
    try {
      await api.savePreset(name.trim(), options);
      await refreshPresets();
      setSelectedPreset(name.trim());
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : String(err));
    }
  };

  const deleteSelectedPreset = async () => {
    const p = presets.find((x) => x.name === selectedPreset);
    if (!p || p.builtin) return;
    await api.deletePreset(p.name);
    setSelectedPreset("");
    await refreshPresets();
  };

  const applyRecommended = () => {
    if (!activeItem?.diagnostics) return;
    setOptions((prev) => ({
      ...prev,
      ...activeItem.diagnostics!.recommended_pipeline,
      target_width: null,
      target_height: null,
    }));
  };

  const handleEnhance = async () => {
    if (!activeItem) return;
    setErrorMsg(null);
    setLivePreviewUrl(null);
    setItems((prev) =>
      prev.map((it) => (it.record.id === activeItem.record.id ? { ...it, status: "running", error: undefined } : it))
    );

    if (isEdgeMode()) {
      const localId = `edge_run_${Date.now()}`;
      setActiveJob({ id: localId, kind: "enhance", status: "running", progress: 0.05, message: "Preparing WebGPU...", error: null, result: {}, meta: { image_id: activeItem.record.id } });
      try {
        const { jobId, result } = await api.runEdgeEnhance(
          activeItem.record.id,
          options,
          (frac, msg) => {
            setActiveJob((prev) => (prev ? { ...prev, progress: frac, message: msg } : prev));
          },
          (url) => setLivePreviewUrl(url)
        );
        setLivePreviewUrl(null);
        setActiveJob({ id: jobId, kind: "enhance", status: "done", progress: 1, message: "Done", error: null, result: result as unknown as Record<string, unknown>, meta: { image_id: activeItem.record.id } });
        setItems((prev) =>
          prev.map((it) =>
            it.record.id === activeItem.record.id
              ? { ...it, result, jobId, status: "done", error: undefined }
              : it
          )
        );
        // Refresh cached status tags in Model Manager after a model runs
        if (options.model_id !== "none") {
          refreshModels();
        }
      } catch (err) {
        const msg = err instanceof Error ? err.message : String(err);
        setLivePreviewUrl(null);
        setErrorMsg(msg);
        setActiveJob(null);
        setItems((prev) =>
          prev.map((it) => (it.record.id === activeItem.record.id ? { ...it, status: "error", error: msg } : it))
        );
      }
      return;
    }

    const inpaintUrl = exportMaskDataUrl(inpaintCanvasRef.current);
    const protectUrl = exportMaskDataUrl(protectCanvasRef.current);
    try {
      const { job } = await api.startEnhance({
        image_id: activeItem.record.id,
        options,
        inpaint_mask_data_url: inpaintUrl,
        protect_mask_data_url: protectUrl,
      });
      setActiveJob(job);
      // Fallback poll in case WS reconnects during job
      const poll = async () => {
        try {
          const { job: cur } = await api.getJob(job.id);
          setActiveJob(cur);
          if (cur.status === "queued" || cur.status === "running") {
            setTimeout(poll, 400);
          } else if (cur.status === "done") {
            setLivePreviewUrl(null);
            const res = resolveEnhanceResultUrls(cur.result as unknown as EnhanceResult);
            setItems((prev) =>
              prev.map((it) =>
                it.record.id === activeItem.record.id
                  ? { ...it, result: res, jobId: cur.id, status: "done" }
                  : it
              )
            );
          } else if (cur.status === "error") {
            setLivePreviewUrl(null);
            setItems((prev) =>
              prev.map((it) =>
                it.record.id === activeItem.record.id
                  ? { ...it, status: "error", error: cur.error || cur.message }
                  : it
              )
            );
            setErrorMsg(cur.error || cur.message);
          }
        } catch {
          // ignore
        }
      };
      setTimeout(poll, 450);
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      setErrorMsg(msg);
      setItems((prev) =>
        prev.map((it) => (it.record.id === activeItem.record.id ? { ...it, status: "error", error: msg } : it))
      );
    }
  };

  const handleBatchAll = async () => {
    if (items.length === 0) return;
    setErrorMsg(null);
    try {
      const { job } = await api.startBatch({
        image_ids: items.map((i) => i.record.id),
        options,
        fmt: exportFmt,
        quality: exportQuality,
        preserve_exif: preserveExif,
        preserve_mtime: preserveMtime,
        filename_template: "{name}_{model}_{scale}x",
      });
      setActiveJob(job);
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : String(err));
    }
  };

  const handleExport = async () => {
    if (!activeItem?.jobId) return;
    try {
      const { blob, filename } = await api.exportJob(activeItem.jobId, {
        fmt: exportFmt,
        quality: exportQuality,
        preserve_exif: preserveExif,
        preserve_mtime: preserveMtime,
      });
      const url = URL.createObjectURL(blob);
      const a = document.createElement("a");
      a.href = url;
      a.download = filename;
      document.body.appendChild(a);
      a.click();
      a.remove();
      URL.revokeObjectURL(url);
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : String(err));
    }
  };

  const handleSwitchEngine = async (target: "edge" | "local", customUrl?: string) => {
    setBridgeBusy(true);
    setErrorMsg(null);
    try {
      const outcome = await setEngineTarget(target, customUrl);
      setHardware(outcome.hardware);
      setBridgeState(outcome.bridge);
      setEdgeReady(outcome.hardware.mode === "edge-webgpu");
      if (target === "local" && !outcome.ok) {
        setShowBridgePopover(true);
        setErrorMsg(t(lang, "localBridgeOffline"));
      } else {
        setShowBridgePopover(false);
        await refreshModels();
        await refreshPresets();
      }
    } finally {
      setBridgeBusy(false);
    }
  };

  const isRunning = activeJob?.status === "queued" || activeJob?.status === "running";
  const vramText = hardware
    ? hardware.vram_total_mb > 0
      ? `${hardware.gpu_name.replace(/^NVIDIA GeForce\s+/i, "")} · ${(hardware.vram_used_mb / 1024).toFixed(1)} / ${(hardware.vram_total_mb / 1024).toFixed(0)} GB`
      : hardware.gpu_name
    : "Detecting GPU";

  const viewModes: { id: ViewMode; label: string }[] = [
    { id: "split", label: t(lang, "split") },
    { id: "side_by_side", label: t(lang, "sideBySide") },
    { id: "loupe", label: t(lang, "loupe") },
    { id: "heatmap", label: t(lang, "heatmap") },
    { id: "enhanced", label: t(lang, "enhanced") },
    { id: "original", label: t(lang, "original") },
  ];

  const diag = activeItem?.diagnostics;
  const res = activeItem?.result;

  return (
    <div className="studio-shell">
      <input
        ref={fileInputRef}
        type="file"
        accept="image/*"
        multiple
        style={{ display: "none" }}
        onChange={(e) => {
          if (e.target.files) handleFiles(e.target.files);
          e.target.value = "";
        }}
      />

      {/* Top Command Bar */}
      <header className="topbar">
        <div className="topbar-left">
          <div className="brand-mark">
            <span className="brand-glyph">
              <Aperture size={14} strokeWidth={2.5} />
            </span>
            Fovara
          </div>
          <button className="tool-btn" onClick={() => fileInputRef.current?.click()}>
            <FolderOpen size={14} /> {t(lang, "open")}
          </button>
        </div>

        <div className="topbar-center">
          <div className="segmented" role="tablist" aria-label="Comparison view mode">
            {viewModes.map((vm) => (
              <button
                key={vm.id}
                role="tab"
                aria-selected={viewMode === vm.id}
                className={`segmented-btn ${viewMode === vm.id ? "active" : ""}`}
                disabled={!activeItem || (vm.id !== "original" && !res && vm.id !== "split")}
                onClick={() => setViewMode(vm.id)}
              >
                {vm.label}
              </button>
            ))}
          </div>
        </div>

        <div className="topbar-right">
          <div className="segmented" aria-label="Zoom">
            {[
              { label: "Fit", val: 1 },
              { label: "2×", val: 2 },
              { label: "4×", val: 4 },
            ].map((z) => (
              <button
                key={z.label}
                className={`segmented-btn tabular ${Math.abs(zoom - z.val) < 0.08 ? "active" : ""}`}
                onClick={() => setZoom(z.val)}
                disabled={!activeItem}
              >
                {z.label}
              </button>
            ))}
          </div>
          <button className="tool-btn" onClick={() => setShowArena(true)} disabled={!activeItem}>
            <LayoutGrid size={14} /> {t(lang, "arena")}
          </button>
          <button className="tool-btn" onClick={() => setShowModels(true)}>
            <Layers size={14} /> {t(lang, "models")}
          </button>
          <button
            className="tool-btn tool-btn-quiet"
            onClick={() => setLang((l) => (l === "en" ? "zh" : "en"))}
            title="Switch language"
          >
            {lang === "en" ? "中文" : "EN"}
          </button>
          {bridgeState.hostedOnEdge && (
            <div className="bridge-switcher">
              <div className="segmented" aria-label="Execution engine">
                <button
                  type="button"
                  className={`segmented-btn ${edgeReady ? "active" : ""}`}
                  disabled={bridgeBusy}
                  onClick={() => handleSwitchEngine("edge")}
                >
                  {t(lang, "engineBrowser")}
                </button>
                <button
                  type="button"
                  className={`segmented-btn ${!edgeReady ? "active" : ""}`}
                  disabled={bridgeBusy}
                  onClick={() => {
                    if (!edgeReady) {
                      setShowBridgePopover((v) => !v);
                    } else if (bridgeState.online) {
                      handleSwitchEngine("local");
                    } else {
                      setShowBridgePopover((v) => !v);
                    }
                  }}
                >
                  <span
                    className={`bridge-dot ${bridgeState.online ? "online" : ""}`}
                    aria-hidden="true"
                  />
                  {t(lang, "engineLocal")}
                </button>
              </div>
              {showBridgePopover && (
                <div className="bridge-popover" role="dialog" aria-label="Local workstation bridge">
                  <div className="bridge-popover-title">
                    {bridgeState.online ? t(lang, "localBridgeOnline") : t(lang, "localBridgeOffline")}
                  </div>
                  <div className="bridge-popover-row">
                    <input
                      type="text"
                      className="num-input"
                      placeholder={t(lang, "bridgeUrlPlaceholder")}
                      value={bridgeInput}
                      onChange={(e) => setBridgeInput(e.target.value)}
                    />
                    <button
                      type="button"
                      className="tool-btn"
                      disabled={bridgeBusy}
                      onClick={() => handleSwitchEngine("local", bridgeInput)}
                    >
                      {t(lang, "connectBridge")}
                    </button>
                  </div>
                  <code className="bridge-cmd">fovara serve --port 8765</code>
                </div>
              )}
            </div>
          )}
          <div className="gpu-readout tabular" title="Active compute device">
            <span className="gpu-dot" />
            <Cpu size={13} />
            {!edgeReady && hardware?.available_devices && hardware.available_devices.length > 1 ? (
              <select
                aria-label="Compute device"
                className="device-select"
                value={hardware.device}
                onChange={async (e) => {
                  try {
                    const updated = await api.setDevice(e.target.value);
                    setHardware(updated);
                  } catch (err) {
                    setErrorMsg(err instanceof Error ? err.message : String(err));
                  }
                }}
              >
                {hardware.available_devices.map((d) => (
                  <option key={d.id} value={d.id}>
                    {d.label.replace(/^NVIDIA GeForce\s+/i, "")}
                  </option>
                ))}
              </select>
            ) : (
              <span>{vramText}</span>
            )}
          </div>
        </div>
      </header>

      {/* Main Workbench */}
      <main className="workbench">
        <div className="workbench-left">
          <ViewportCanvas
            image={activeItem?.record ?? null}
            result={res ?? null}
            livePreviewUrl={livePreviewUrl}
            edgeMode={edgeReady}
            samples={samples}
            viewMode={viewMode}
            toolMode={toolMode}
            onToolModeChange={setToolMode}
            zoom={zoom}
            onZoomChange={setZoom}
            heatmapOpacity={heatmapOpacity}
            onHeatmapOpacityChange={setHeatmapOpacity}
            loupePower={loupePower}
            onLoupePowerChange={setLoupePower}
            activeJob={activeJob}
            onCancelJob={() => activeJob && api.cancelJob(activeJob.id)}
            onFilesDropped={handleFiles}
            onPickSample={(s) => addImageRecord(s)}
            onOpenFileDialog={() => fileInputRef.current?.click()}
            crop={options.crop}
            onCropChange={(c) => updateOpt("crop", c)}
            rotateDeg={options.rotate_deg}
            onRotate={() => updateOpt("rotate_deg", (options.rotate_deg + 90) % 360)}
            flipH={options.flip_h}
            onFlipH={() => updateOpt("flip_h", !options.flip_h)}
            flipV={options.flip_v}
            onFlipV={() => updateOpt("flip_v", !options.flip_v)}
            straightenDeg={options.straighten_deg}
            onStraightenChange={(d) => updateOpt("straighten_deg", d)}
            onAutoScratchMask={async () => {
              if (!activeItem) return null;
              const r = await api.autoScratchMask(activeItem.record.id, {
                sensitivity: options.scratch_sensitivity,
                crop: options.crop,
                rotate_deg: options.rotate_deg,
                straighten_deg: options.straighten_deg,
                flip_h: options.flip_h,
                flip_v: options.flip_v,
              });
              return r.mask_data_url;
            }}
            inpaintCanvasRef={inpaintCanvasRef}
            protectCanvasRef={protectCanvasRef}
            maskTick={maskTick}
            onMaskChanged={() => setMaskTick((t) => t + 1)}
          />

          {/* Compact telemetry strip */}
          <div className="status-strip tabular">
            <div>
              {activeItem ? (
                <>
                  <strong>{activeItem.record.name}</strong> · {activeItem.record.width}×{activeItem.record.height}
                  {res && (
                    <>
                      {" "}
                      → <strong>{res.output_size[0]}×{res.output_size[1]}</strong>
                    </>
                  )}
                </>
              ) : (
                <span>{edgeReady ? t(lang, "readyEdge") : t(lang, "readyLocal")}</span>
              )}
            </div>
            <div>
              {res ? (
                <>
                  <span>{(res.total_ms / 1000).toFixed(2)}s</span> ·{" "}
                  <span>
                    sharpness{" "}
                    <span className="status-gain">
                      {res.metrics.sharpness_gain_pct >= 0 ? "+" : ""}
                      {res.metrics.sharpness_gain_pct.toFixed(1)}%
                    </span>
                  </span>
                  {res.metrics.faces_restored > 0 && (
                    <> · {res.metrics.faces_restored} face{res.metrics.faces_restored !== 1 ? "s" : ""} restored</>
                  )}
                </>
              ) : (
                <span className="tabular">Zoom {Math.round(zoom * 100)}%</span>
              )}
            </div>
          </div>
        </div>

        {/* Right Inspector Rail */}
        <aside className="inspector">
          <div className="inspector-scroll">
            {/* Auto-Pilot Diagnostics */}
            {diag && (
              <section className="section">
                <div className="section-header">
                  <h2 className="section-title">{t(lang, "diagnostics")}</h2>
                  <button className="link-btn" onClick={applyRecommended}>
                    {t(lang, "applyRecommended")}
                  </button>
                </div>
                <div className="diag-grid tabular">
                  <div className="diag-cell">
                    <span>{t(lang, "type")}</span>
                    <strong>{diag.content_type.replace("_", " ")}</strong>
                  </div>
                  <div className="diag-cell">
                    <span>{t(lang, "blockiness")}</span>
                    <strong>{Math.round(diag.jpeg_blockiness)}/100</strong>
                  </div>
                  <div className="diag-cell">
                    <span>{t(lang, "noise")}</span>
                    <strong>{diag.noise_sigma.toFixed(1)} σ</strong>
                  </div>
                  <div className="diag-cell">
                    <span>{t(lang, "sharpness")}</span>
                    <strong>{Math.round(diag.sharpness_score)}/100</strong>
                  </div>
                  <div className="diag-cell">
                    <span>{t(lang, "faces")}</span>
                    <strong>{diag.faces.length}</strong>
                  </div>
                  <div className="diag-cell">
                    <span>{t(lang, "scratches")}</span>
                    <strong>{Math.round(diag.scratch_score)}/100</strong>
                  </div>
                </div>
                {diag.reasons[0] && <p className="diag-reason">{diag.reasons[0]}</p>}
              </section>
            )}

            {/* Presets */}
            <section className="section">
              <div className="section-header">
                <h2 className="section-title">{t(lang, "preset")}</h2>
                <div style={{ display: "flex", gap: 8 }}>
                  <button className="link-btn" onClick={saveCurrentPreset} title="Save current settings as preset">
                    <Save size={13} /> {t(lang, "save")}
                  </button>
                  {selectedPreset && !presets.find((p) => p.name === selectedPreset)?.builtin && (
                    <button
                      className="link-btn"
                      style={{ color: "var(--danger)" }}
                      onClick={deleteSelectedPreset}
                    >
                      <Trash2 size={13} />
                    </button>
                  )}
                </div>
              </div>
              <select
                id="preset-select"
                name="preset"
                className="select-input"
                value={selectedPreset}
                onChange={(e) => applyPreset(e.target.value)}
              >
                <option value="">{t(lang, "customSettings")}</option>
                {presets.map((p) => (
                  <option key={p.name} value={p.name}>
                    {p.name}
                  </option>
                ))}
              </select>
            </section>

            {/* Upscale & Sizing */}
            <section className="section">
              <div className="section-header">
                <h2 className="section-title">{t(lang, "upscaleModel")}</h2>
              </div>
              <div className="field">
                <select
                  id="model-select"
                  name="model"
                  className="select-input"
                  value={options.model_id}
                  onChange={(e) => updateOpt("model_id", e.target.value)}
                >
                  {pickerModels.map((m) => (
                    <option key={m.id} value={m.id}>
                      {m.name} ({m.scale}×){m.installed ? "" : " - not installed"}
                    </option>
                  ))}
                  <option value="none">{t(lang, "opticalOnlyModel")}</option>
                </select>
                {currentModel && !currentModel.installed && (
                  <p className="diag-reason" style={{ marginTop: 6, color: "var(--accent)" }}>
                    Weights not installed yet.{" "}
                    <button className="link-btn" onClick={() => setShowModels(true)}>
                      Open Model Manager
                    </button>
                  </p>
                )}
              </div>

              <div className="field">
                <div className="field-label">
                  <span>{t(lang, "scaleFactor")}</span>
                  <span className="field-value tabular">
                    {options.target_width || options.target_height
                      ? `${options.target_width || "auto"} × ${options.target_height || "auto"}`
                      : `${options.scale_factor}×`}
                  </span>
                </div>
                <div className="segmented" style={{ width: "100%" }}>
                  {[1, 2, 4, 8].map((sf) => (
                    <button
                      key={sf}
                      className={`segmented-btn tabular ${
                        !options.target_width && !options.target_height && options.scale_factor === sf ? "active" : ""
                      }`}
                      style={{ flex: 1 }}
                      onClick={() =>
                        setOptions((prev) => ({
                          ...prev,
                          scale_factor: sf,
                          target_width: null,
                          target_height: null,
                        }))
                      }
                    >
                      {sf}×
                    </button>
                  ))}
                </div>
              </div>

              <div className="two-col field">
                <div>
                  <div className="field-label"><span>{t(lang, "exactWidth")}</span></div>
                  <input
                    id="target-width"
                    name="target_width"
                    type="number"
                    className="num-input tabular"
                    placeholder="Auto"
                    value={options.target_width ?? ""}
                    onChange={(e) =>
                      updateOpt("target_width", e.target.value ? Number(e.target.value) : null)
                    }
                  />
                </div>
                <div>
                  <div className="field-label"><span>{t(lang, "exactHeight")}</span></div>
                  <input
                    id="target-height"
                    name="target_height"
                    type="number"
                    className="num-input tabular"
                    placeholder="Auto"
                    value={options.target_height ?? ""}
                    onChange={(e) =>
                      updateOpt("target_height", e.target.value ? Number(e.target.value) : null)
                    }
                  />
                </div>
              </div>

              {options.model_id === "general" && isInstalled("general_wdn") && (
                <div className="field">
                  <div className="field-label">
                    <span>Denoise blend (WDN)</span>
                    <span className="field-value tabular">{Math.round(options.denoise_strength * 100)}%</span>
                  </div>
                  <input
                    type="range"
                    className="slider"
                    min={0}
                    max={1}
                    step={0.05}
                    value={options.denoise_strength}
                    onChange={(e) => updateOpt("denoise_strength", Number(e.target.value))}
                  />
                </div>
              )}

              {currentModel?.backend === "kandinsky" && (
                <div className="field">
                  <div className="field-label">
                    <span>Creativity</span>
                    <span className="field-value tabular">{options.creativity}/8</span>
                  </div>
                  <input
                    type="range"
                    className="slider"
                    min={0}
                    max={8}
                    step={1}
                    value={options.creativity}
                    onChange={(e) => updateOpt("creativity", Number(e.target.value))}
                  />
                </div>
              )}
            </section>

            {/* Restoration Pipeline */}
            <section className="section">
              <div className="section-header">
                <h2 className="section-title">{t(lang, "restoration")}</h2>
              </div>

              <Toggle
                title={t(lang, "compressionRepair")}
                desc={edgeReady ? "Run 1x De-JPEG ONNX before upscaling" : isInstalled("dejpeg") ? "Remove JPEG blocks before upscaling" : "Install De-JPEG in Model Manager"}
                checked={options.dejpeg}
                disabled={!edgeReady && !isInstalled("dejpeg") && !isInstalled("fbcnn")}
                onChange={(v) => updateOpt("dejpeg", v)}
              />

              {!edgeReady && (
                <>
              <Toggle
                title={t(lang, "blindDenoise")}
                desc={isInstalled("denoise") ? "Strip high-ISO chroma and luma noise" : "Optional download in Model Manager"}
                checked={options.scunet_denoise}
                disabled={!isInstalled("denoise")}
                onChange={(v) => updateOpt("scunet_denoise", v)}
              />

              <Toggle
                title="Restore faces"
                desc={isInstalled("face_restore") ? "GFPGAN v1.4 with FFHQ alignment" : "Install Face Restore in Model Manager"}
                checked={options.face_restore}
                disabled={!isInstalled("face_restore")}
                onChange={(v) => updateOpt("face_restore", v)}
              />
              {options.face_restore && (
                <div className="sub-control">
                  <div className="field-label">
                    <span>Blend strength</span>
                    <span className="field-value tabular">{Math.round(options.face_strength * 100)}%</span>
                  </div>
                  <input
                    type="range"
                    className="slider"
                    min={0.1}
                    max={1}
                    step={0.02}
                    value={options.face_strength}
                    onChange={(e) => updateOpt("face_strength", Number(e.target.value))}
                  />
                  {diag && diag.faces.length > 1 && (
                    <div style={{ marginTop: 8, display: "flex", flexWrap: "wrap", gap: 6 }}>
                      {diag.faces.map((f) => {
                        const list = options.enabled_face_indices;
                        const active = list === null || list.includes(f.index);
                        return (
                          <button
                            key={f.index}
                            className={`tool-btn ${active ? "active" : ""}`}
                            style={{ height: 26, fontSize: 11.5 }}
                            onClick={() => {
                              const all = diag.faces.map((x) => x.index);
                              const cur = options.enabled_face_indices ?? all;
                              const next = cur.includes(f.index)
                                ? cur.filter((x) => x !== f.index)
                                : [...cur, f.index];
                              updateOpt("enabled_face_indices", next.length === all.length ? null : next);
                            }}
                          >
                            Face {f.index + 1}
                          </button>
                        );
                      })}
                    </div>
                  )}
                </div>
              )}

              <Toggle
                title="Auto dust & scratches"
                desc={isInstalled("inpaint_lama") ? "LaMa inpainting on detected defects" : "Install LaMa in Model Manager"}
                checked={options.inpaint_auto}
                disabled={!isInstalled("inpaint_lama")}
                onChange={(v) => updateOpt("inpaint_auto", v)}
              />
              {options.inpaint_auto && (
                <div className="sub-control">
                  <div className="field-label">
                    <span>Sensitivity</span>
                    <span className="field-value tabular">{Math.round(options.scratch_sensitivity * 100)}%</span>
                  </div>
                  <input
                    type="range"
                    className="slider"
                    min={0.15}
                    max={0.95}
                    step={0.05}
                    value={options.scratch_sensitivity}
                    onChange={(e) => updateOpt("scratch_sensitivity", Number(e.target.value))}
                  />
                </div>
              )}

              <Toggle
                title="Colorize black & white"
                desc={isInstalled("colorize") ? "SIGGRAPH17 preserving native luminance" : "Install Colorize in Model Manager"}
                checked={options.colorize}
                disabled={!isInstalled("colorize")}
                onChange={(v) => updateOpt("colorize", v)}
              />
              {options.colorize && (
                <div className="sub-control">
                  <div className="field-label">
                    <span>Color vibrance</span>
                    <span className="field-value tabular">{Math.round(options.colorize_vibrance * 100)}%</span>
                  </div>
                  <input
                    type="range"
                    className="slider"
                    min={0.4}
                    max={1.5}
                    step={0.05}
                    value={options.colorize_vibrance}
                    onChange={(e) => updateOpt("colorize_vibrance", Number(e.target.value))}
                  />
                </div>
              )}
                </>
              )}
            </section>

            {/* Optical Sharpen & Deblur */}
            <section className="section">
              <div className="section-header" style={{ cursor: "pointer" }} onClick={() => setShowOptical((v) => !v)}>
                <h2 className="section-title">{t(lang, "opticalSharpen")}</h2>
                {showOptical ? <ChevronUp size={15} color="var(--ink-secondary)" /> : <ChevronDown size={15} color="var(--ink-secondary)" />}
              </div>
              {showOptical && (
                <>
                  <div className="field">
                    <div className="field-label">
                      <span>{t(lang, "deblurMode")}</span>
                    </div>
                    <select
                      id="deblur-mode-select"
                      className="select-input"
                      value={options.deblur_mode}
                      onChange={(e) =>
                        updateOpt("deblur_mode", e.target.value as PipelineOptions["deblur_mode"])
                      }
                    >
                      <option value="off">{t(lang, "deblurOff")}</option>
                      <option value="auto">{t(lang, "deblurAuto")}</option>
                      <option value="defocus">{t(lang, "deblurDefocus")}</option>
                      <option value="motion">{t(lang, "deblurMotion")}</option>
                    </select>
                  </div>
                  {(options.deblur_mode === "defocus" || options.deblur_mode === "motion") && (
                    <div className="field">
                      <div className="field-label">
                        <span>{t(lang, "deblurRadius")}</span>
                        <span className="field-value tabular">
                          {options.deblur_mode === "motion"
                            ? `${Math.round(options.deblur_radius)} px`
                            : `${options.deblur_radius.toFixed(1)} σ`}
                        </span>
                      </div>
                      <input
                        type="range"
                        className="slider"
                        min={options.deblur_mode === "motion" ? 3 : 0.6}
                        max={options.deblur_mode === "motion" ? 15 : 4.0}
                        step={options.deblur_mode === "motion" ? 1 : 0.1}
                        value={options.deblur_radius}
                        onChange={(e) => updateOpt("deblur_radius", Number(e.target.value))}
                      />
                    </div>
                  )}
                  {options.deblur_mode === "motion" && (
                    <div className="field">
                      <div className="field-label">
                        <span>{t(lang, "deblurAngle")}</span>
                        <span className="field-value tabular">{Math.round(options.deblur_angle)}°</span>
                      </div>
                      <input
                        type="range"
                        className="slider"
                        min={-90}
                        max={90}
                        step={1}
                        value={options.deblur_angle}
                        onChange={(e) => updateOpt("deblur_angle", Number(e.target.value))}
                      />
                    </div>
                  )}
                  <div className="field">
                    <div className="field-label">
                      <span>{t(lang, "adaptiveSharpen")}</span>
                      <span className="field-value tabular">{Math.round(options.sharpen_amount * 100)}%</span>
                    </div>
                    <input
                      type="range"
                      className="slider"
                      min={0}
                      max={1.2}
                      step={0.02}
                      value={options.sharpen_amount}
                      onChange={(e) => updateOpt("sharpen_amount", Number(e.target.value))}
                    />
                  </div>
                  <div className="field">
                    <div className="field-label">
                      <span>{t(lang, "microDetail")}</span>
                      <span className="field-value tabular">{Math.round(options.micro_detail * 100)}%</span>
                    </div>
                    <input
                      type="range"
                      className="slider"
                      min={0}
                      max={1.0}
                      step={0.02}
                      value={options.micro_detail}
                      onChange={(e) => updateOpt("micro_detail", Number(e.target.value))}
                    />
                  </div>
                  <div className="field">
                    <div className="field-label">
                      <span>{t(lang, "clarity")}</span>
                      <span className="field-value tabular">{Math.round(options.clarity * 100)}%</span>
                    </div>
                    <input
                      type="range"
                      className="slider"
                      min={0}
                      max={1.0}
                      step={0.02}
                      value={options.clarity}
                      onChange={(e) => updateOpt("clarity", Number(e.target.value))}
                    />
                  </div>
                  <div className="field">
                    <div className="field-label">
                      <span>{t(lang, "edgeMasking")}</span>
                      <span className="field-value tabular">{Math.round(options.edge_masking * 1000) / 10}%</span>
                    </div>
                    <input
                      type="range"
                      className="slider"
                      min={0}
                      max={0.08}
                      step={0.002}
                      value={options.edge_masking}
                      onChange={(e) => updateOpt("edge_masking", Number(e.target.value))}
                    />
                  </div>
                  <div className="field">
                    <div className="field-label">
                      <span>{t(lang, "haloGuard")}</span>
                      <span className="field-value tabular">{Math.round(options.halo_guard * 100)}%</span>
                    </div>
                    <input
                      type="range"
                      className="slider"
                      min={0}
                      max={1.0}
                      step={0.02}
                      value={options.halo_guard}
                      onChange={(e) => updateOpt("halo_guard", Number(e.target.value))}
                    />
                  </div>
                  <Toggle
                    title={t(lang, "luminanceOnly")}
                    desc={t(lang, "luminanceOnlyDesc")}
                    checked={options.luminance_only}
                    onChange={(v) => updateOpt("luminance_only", v)}
                  />
                </>
              )}
            </section>

            {/* Polish & Color */}
            <section className="section">
              <div className="section-header" style={{ cursor: "pointer" }} onClick={() => setShowPolish((v) => !v)}>
                <h2 className="section-title">{t(lang, "colorPolish")}</h2>
                {showPolish ? <ChevronUp size={15} color="var(--ink-secondary)" /> : <ChevronDown size={15} color="var(--ink-secondary)" />}
              </div>
              {showPolish && (
                <>
                  <div className="field">
                    <div className="field-label">
                      <span>{t(lang, "colorLock")}</span>
                      <span className="field-value tabular">{Math.round(options.color_lock * 100)}%</span>
                    </div>
                    <input
                      type="range"
                      className="slider"
                      min={0}
                      max={1}
                      step={0.05}
                      value={options.color_lock}
                      onChange={(e) => updateOpt("color_lock", Number(e.target.value))}
                    />
                  </div>
                  <div className="field">
                    <div className="field-label">
                      <span>{t(lang, "filmGrain")}</span>
                      <span className="field-value tabular">{Math.round(options.film_grain * 100)}%</span>
                    </div>
                    <input
                      type="range"
                      className="slider"
                      min={0}
                      max={1}
                      step={0.02}
                      value={options.film_grain}
                      onChange={(e) => updateOpt("film_grain", Number(e.target.value))}
                    />
                  </div>
                  <div className="field">
                    <div className="field-label">
                      <span>{t(lang, "exposure")}</span>
                      <span className="field-value tabular">{options.exposure >= 0 ? "+" : ""}{options.exposure.toFixed(2)} EV</span>
                    </div>
                    <input
                      type="range"
                      className="slider"
                      min={-1}
                      max={1}
                      step={0.05}
                      value={options.exposure}
                      onChange={(e) => updateOpt("exposure", Number(e.target.value))}
                    />
                  </div>
                  <div className="field">
                    <div className="field-label">
                      <span>{t(lang, "contrast")}</span>
                      <span className="field-value tabular">{Math.round(options.contrast * 100)}%</span>
                    </div>
                    <input
                      type="range"
                      className="slider"
                      min={-0.6}
                      max={0.6}
                      step={0.02}
                      value={options.contrast}
                      onChange={(e) => updateOpt("contrast", Number(e.target.value))}
                    />
                  </div>
                </>
              )}
            </section>
          </div>

          <div className="inspector-footer">
            {errorMsg && <div className="error-banner">{errorMsg}</div>}
            {isRunning ? (
              <button className="primary-btn danger-btn" onClick={() => activeJob && api.cancelJob(activeJob.id)}>
                {t(lang, "cancelProcessing")}
              </button>
            ) : (
              <button
                className="primary-btn"
                disabled={!activeItem}
                onClick={handleEnhance}
              >
                <Play size={15} /> {t(lang, "enhanceImage")}
              </button>
            )}

            {res && (
              <div>
                <div style={{ display: "flex", gap: 6 }}>
                  <button className="tool-btn" style={{ flex: 1, justifyContent: "center" }} onClick={handleExport}>
                    <Download size={14} /> {t(lang, "exportLabel")} {exportFmt.toUpperCase()}
                  </button>
                  <button
                    className="tool-btn"
                    onClick={() => setShowExport((v) => !v)}
                    title="Export options"
                  >
                    {t(lang, "options")}
                  </button>
                </div>
                {showExport && (
                  <div style={{ marginTop: 8, paddingTop: 8, borderTop: "1px solid var(--border-subtle)" }}>
                    <div className="two-col field">
                      <select
                        className="select-input"
                        value={exportFmt}
                        onChange={(e) => setExportFmt(e.target.value)}
                      >
                        <option value="png">PNG (8-bit)</option>
                        <option value="png16">PNG (16-bit)</option>
                        <option value="jpg">JPEG</option>
                        <option value="webp">WebP</option>
                        <option value="tiff">TIFF (LZW)</option>
                      </select>
                      <input
                        type="number"
                        className="num-input tabular"
                        min={50}
                        max={100}
                        value={exportQuality}
                        onChange={(e) => setExportQuality(Number(e.target.value))}
                        disabled={exportFmt === "png" || exportFmt === "png16" || exportFmt === "tiff"}
                      />
                    </div>
                    <Toggle title="Keep EXIF metadata" checked={preserveExif} onChange={setPreserveExif} />
                    <Toggle title="Keep original file date" checked={preserveMtime} onChange={setPreserveMtime} />
                  </div>
                )}
              </div>
            )}
          </div>
        </aside>
      </main>

      {/* Bottom Batch Filmstrip */}
      {items.length > 0 && (
        <footer className="filmstrip">
          <div className="filmstrip-controls">
            <span className="tabular" style={{ fontSize: 11.5, color: "var(--ink-secondary)" }}>
              {t(lang, "queue")} ({items.length})
            </span>
            <button
              className="link-btn"
              disabled={isRunning || items.length < 2}
              style={{ opacity: items.length < 2 ? 0.4 : 1 }}
              onClick={handleBatchAll}
            >
              {t(lang, "exportAll")}
            </button>
          </div>
          {items.map((it) => (
            <button
              key={it.record.id}
              className={`film-item ${it.record.id === activeId ? "active" : ""}`}
              onClick={() => {
                setActiveId(it.record.id);
                setZoom(1);
              }}
              title={it.record.name}
            >
              <img src={getThumbSrc(it.record)} alt={it.record.name} />
              {it.status !== "idle" && <span className={`film-dot ${it.status}`} />}
            </button>
          ))}
        </footer>
      )}

      {/* Arena Modal */}
      {showArena && activeItem && (
        <ArenaModal
          imageId={activeItem.record.id}
          models={models}
          scaleFactor={options.scale_factor}
          crop={options.crop}
          dejpeg={options.dejpeg}
          colorLock={options.color_lock}
          onUseWinner={(mid) => updateOpt("model_id", mid)}
          onClose={() => setShowArena(false)}
        />
      )}

      {/* Model Manager Modal */}
      {showModels && (
        <ModelManagerModal
          models={models}
          diskFreeGb={hardware?.disk_free_gb}
          onRefresh={refreshModels}
          onClose={() => setShowModels(false)}
          activeDownloads={activeDownloads}
        />
      )}
    </div>
  );
}

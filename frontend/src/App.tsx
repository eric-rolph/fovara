import React, { Suspense, lazy, useCallback, useEffect, useMemo, useRef, useState } from "react";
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
  Undo2,
  Redo2,
  RotateCcw,
  Copy,
  Check,
  Command,
  Sparkles,
  Image as ImageIcon,
  Keyboard,
  Eye,
  EyeOff,
  Crosshair,
  Plus,
  PanelRightClose,
  PanelRightOpen,
} from "lucide-react";
import {
  api,
  getBridgeState,
  getImageSrc,
  getThumbSrc,
  getWsUrl,
  isEdgeMode,
  probeLocalBridge,
  resolveApiUrl,
  resolveEnhanceResultUrls,
  setEngineTarget,
  type BridgeState,
} from "./api";
import { type CommandItem } from "./components/CommandPalette";
import { ColorWheelsPanel } from "./components/ColorWheelsPanel";
import { HistogramPanel } from "./components/HistogramPanel";
import { HslMixerPanel } from "./components/HslMixerPanel";
import { RelightOrb } from "./components/RelightOrb";
import { ResettableSlider } from "./components/ResettableSlider";
import { ToneCurvePanel } from "./components/ToneCurvePanel";
import { ViewportCanvas, type GuideMode } from "./components/ViewportCanvas";
import { extractPngRecipe } from "./edge/pngRecipe";
import {
  BUILTIN_STUDIO_LUTS,
  evalLut3dPixel,
  generateCubeLutText,
  getBuiltinStudioLut,
  parseCubeLut,
  wheelToRgbDelta,
} from "./edge/lut3d";
import { getCachedDepthMap, computeEdgeSubjectMaskById, runEdgeLamaInpaint } from "./edge/webgpuEngine";
import { buildContactSheetCanvas, type WatermarkOptions } from "./edge/commercialTools";
import { cullQueueEntries, estimateVerticalKeystoneCanvas, type CullScore } from "./edge/proPhotoTools";
import type { StudioToolTab } from "./components/StudioToolsModal";
import { buildToneCurveLut, computeCanvasLabProfile } from "./edge/webgpuOptical";

const ArenaModal = lazy(() => import("./components/ArenaModal").then((m) => ({ default: m.ArenaModal })));
const CommandPalette = lazy(() => import("./components/CommandPalette").then((m) => ({ default: m.CommandPalette })));
const ModelManagerModal = lazy(() => import("./components/ModelManagerModal").then((m) => ({ default: m.ModelManagerModal })));
const ShortcutsModal = lazy(() => import("./components/ShortcutsModal").then((m) => ({ default: m.ShortcutsModal })));
const StudioToolsModal = lazy(() => import("./components/StudioToolsModal").then((m) => ({ default: m.StudioToolsModal })));
import {
  t,
  translateDiagReason,
  translateModelName,
  translatePresetName,
  translateRuntimeStatus,
  type Lang,
} from "./i18n";
import {
  DEFAULT_OPTIONS,
  type EnhanceResult,
  type HardwareInfo,
  type ImageRecord,
  type JobRecord,
  type LocalMask,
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

function InspectorAccordion({
  title,
  open,
  onToggle,
  modified,
  onReset,
  resetTitle,
  children,
}: {
  title: string;
  open: boolean;
  onToggle: () => void;
  modified?: boolean;
  onReset?: () => void;
  resetTitle?: string;
  children: React.ReactNode;
}) {
  return (
    <div className={`acc-card ${open ? "open" : ""}`}>
      <div className="acc-head" onClick={onToggle} role="button" tabIndex={0} onKeyDown={(e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); onToggle(); } }}>
        <span className="acc-title">
          <span>{title}</span>
          {modified && <span className="acc-mod-dot" aria-hidden="true" />}
        </span>
        <div className="acc-actions">
          {modified && onReset && (
            <button
              type="button"
              className="link-btn"
              title={resetTitle}
              onClick={(e) => {
                e.stopPropagation();
                onReset();
              }}
            >
              <RotateCcw size={11} />
            </button>
          )}
          {open ? <ChevronUp size={13} color="var(--ink-secondary)" /> : <ChevronDown size={13} color="var(--ink-secondary)" />}
        </div>
      </div>
      {open && <div className="acc-body">{children}</div>}
    </div>
  );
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
  const colorMatchInputRef = useRef<HTMLInputElement>(null);
  const lutInputRef = useRef<HTMLInputElement>(null);
  const [showSamplesMenu, setShowSamplesMenu] = useState(false);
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
  const [studioTab, setStudioTab] = useState<"enhance" | "optics" | "color" | "export">("enhance");
  const [exportFmt, setExportFmt] = useState("png");
  const [exportQuality, setExportQuality] = useState(92);
  const [exportFrame, setExportFrame] = useState<"none" | "white" | "dark" | "polaroid">("none");
  const [exportCaption, setExportCaption] = useState<string>("");
  const [preserveExif, setPreserveExif] = useState(true);
  const [preserveMtime, setPreserveMtime] = useState(false);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const [lang, setLang] = useState<Lang>("en");
  const [livePreviewUrl, setLivePreviewUrl] = useState<string | null>(null);
  const [livePreviewOn, setLivePreviewOn] = useState<boolean>(true);
  const [edgeReady, setEdgeReady] = useState<boolean>(false);
  const [bridgeState, setBridgeState] = useState<BridgeState>(() => getBridgeState());
  const [showBridgePopover, setShowBridgePopover] = useState(false);
  const [bridgeInput, setBridgeInput] = useState<string>(() => getBridgeState().url);
  const [bridgeBusy, setBridgeBusy] = useState(false);
  const [bridgeNoteKey, setBridgeNoteKey] = useState<{ key: "handedOffToLocal" | "autoToneApplied" | "syncedAll" | "matchedAllHero"; count?: number } | null>(null);
  const [undoStack, setUndoStack] = useState<PipelineOptions[]>([]);
  const [redoStack, setRedoStack] = useState<PipelineOptions[]>([]);
  const [displayScalePct, setDisplayScalePct] = useState<number>(100);
  const [showClipping, setShowClipping] = useState<boolean>(false);
  const [softProofCmyk, setSoftProofCmyk] = useState<boolean>(false);
  const [guideMode, setGuideMode] = useState<GuideMode>("off");
  const [activeMaskId, setActiveMaskId] = useState<string | null>(null);
  const [showTelemetry, setShowTelemetry] = useState<boolean>(false);
  const [showStudioTools, setShowStudioTools] = useState<boolean>(false);
  const [studioToolsTab, setStudioToolsTab] = useState<StudioToolTab>("product");
  const [wmText, setWmText] = useState<string>("");
  const [wmOpacity, setWmOpacity] = useState<number>(0.45);
  const [wmPosition, setWmPosition] = useState<WatermarkOptions["position"]>("bottom-right");
  const [targetKb, setTargetKb] = useState<number>(0);
  const [cullMap, setCullMap] = useState<Record<string, CullScore>>({});
  const [cullBusy, setCullBusy] = useState<boolean>(false);
  const [focusMode, setFocusMode] = useState<boolean>(false);
  const [scopesCollapsed, setScopesCollapsed] = useState<boolean>(false);
  const [showDiagDetails, setShowDiagDetails] = useState<boolean>(false);
  const [openColorAcc, setOpenColorAcc] = useState<{
    light: boolean;
    wheels: boolean;
    curvesLut: boolean;
    localMasks: boolean;
    splitTone: boolean;
    advanced: boolean;
  }>({
    light: true,
    wheels: true,
    curvesLut: false,
    localMasks: false,
    splitTone: false,
    advanced: false,
  });
  const [lastRenderedSig, setLastRenderedSig] = useState<string>("");
  const [showCmdPalette, setShowCmdPalette] = useState<boolean>(false);
  const [showCustomSize, setShowCustomSize] = useState<boolean>(false);
  const [showShortcuts, setShowShortcuts] = useState<boolean>(false);
  const [pendingRecipe, setPendingRecipe] = useState<Partial<PipelineOptions> | null>(null);
  const [toastMsg, setToastMsg] = useState<string | null>(null);
  const toastTimerRef = useRef<number | null>(null);
  const [copiedPng, setCopiedPng] = useState<boolean>(false);
  const showToast = useCallback((msg: string) => {
    setToastMsg(msg);
    if (toastTimerRef.current) window.clearTimeout(toastTimerRef.current);
    toastTimerRef.current = window.setTimeout(() => setToastMsg(null), 2600);
  }, []);
  const [hasGradedSinceOpen, setHasGradedSinceOpen] = useState<boolean>(false);
  const prevEdgeViewRef = useRef<ViewMode>("split");
  const desiredLocalViewRef = useRef<ViewMode | null>(null);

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

  // Expose crossOriginIsolated on <html> for clean diagnostics/audits
  useEffect(() => {
    document.documentElement.dataset.coi = String(Boolean(window.crossOriginIsolated));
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
                  if (desiredLocalViewRef.current) {
                    setViewMode(desiredLocalViewRef.current);
                    desiredLocalViewRef.current = null;
                  }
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
    const showcaseResult: EnhanceResult | null = rec.showcase
      ? {
          image_id: rec.id,
          input_size: [rec.width, rec.height],
          output_size: rec.showcase.output_size,
          total_ms: rec.showcase.total_ms,
          stage_timings_ms: { showcase_rtx5090: rec.showcase.total_ms },
          metrics: {
            sharpness_before: 1,
            sharpness_after: 1 + rec.showcase.sharpness_gain_pct / 100,
            sharpness_gain_pct: rec.showcase.sharpness_gain_pct,
            mean_abs_diff: 0.08,
            faces_restored: 0,
            resolved_model_id: rec.showcase.model_id,
          },
          notes: [`Showcase processed with Fovara (${rec.showcase.method_en})`],
          result_url: resolveApiUrl(rec.showcase.after_url),
          baseline_url: getImageSrc(rec),
          heatmap_url: resolveApiUrl(rec.showcase.heatmap_url),
        }
      : null;
    setItems((prev) => {
      if (prev.some((x) => x.record.id === rec.id)) return prev;
      return [
        ...prev,
        {
          record: rec,
          diagnostics: null,
          result: showcaseResult,
          edgeResult: showcaseResult,
          jobId: null,
          status: showcaseResult ? "done" : "idle",
        },
      ];
    });
    setActiveId(rec.id);
    setHasGradedSinceOpen(false);
    setLivePreviewUrl(null);
    if (showcaseResult) setViewMode("split");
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
          if (f.type === "image/png" || f.name.toLowerCase().endsWith(".png")) {
            const embedded = await extractPngRecipe(f);
            if (embedded) setPendingRecipe(embedded);
          }
          const { image } = await api.uploadImage(f);
          addImageRecord(image);
        } catch (err) {
          setErrorMsg(err instanceof Error ? err.message : String(err));
        }
      }
    },
    [addImageRecord]
  );

  // Global clipboard paste support (gives unnamed screenshots clean timestamped filenames)
  useEffect(() => {
    const onPaste = (e: ClipboardEvent) => {
      const rawImgs = Array.from(e.clipboardData?.files ?? []).filter((f) => f.type.startsWith("image/"));
      if (rawImgs.length > 0) {
        e.preventDefault();
        const now = new Date();
        const stamp = [now.getHours(), now.getMinutes(), now.getSeconds()]
          .map((n) => String(n).padStart(2, "0"))
          .join("");
        const named = rawImgs.map((f, idx) => {
          if (f.name && f.name !== "image.png") return f;
          const ext = (f.type.split("/")[1] || "png").replace("jpeg", "jpg");
          return new File([f], `clipboard_${stamp}${idx ? `_${idx + 1}` : ""}.${ext}`, { type: f.type });
        });
        void handleFiles(named);
        showToast(t(lang, "pastedToast"));
      }
    };
    window.addEventListener("paste", onPaste);
    return () => window.removeEventListener("paste", onPaste);
  }, [handleFiles, showToast, lang]);

  const commitOptions = useCallback((updater: (prev: PipelineOptions) => PipelineOptions) => {
    setHasGradedSinceOpen(true);
    setOptions((prev) => {
      const next = updater(prev);
      if (next === prev) return prev;
      setUndoStack((st) => [...st.slice(-29), prev]);
      setRedoStack([]);
      return next;
    });
  }, []);

  const handleUndo = useCallback(() => {
    setUndoStack((st) => {
      if (!st.length) return st;
      const prev = st[st.length - 1];
      setRedoStack((rs) => [...rs.slice(-29), options]);
      setOptions(prev);
      return st.slice(0, -1);
    });
  }, [options]);

  const handleRedo = useCallback(() => {
    setRedoStack((rs) => {
      if (!rs.length) return rs;
      const next = rs[rs.length - 1];
      setUndoStack((st) => [...st.slice(-29), options]);
      setOptions(next);
      return rs.slice(0, -1);
    });
  }, [options]);

  // Global keyboard shortcuts: Ctrl+Z / Ctrl+Y undo-redo, 1-6 view modes
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (
        e.target instanceof HTMLInputElement ||
        e.target instanceof HTMLTextAreaElement ||
        e.target instanceof HTMLSelectElement
      ) {
        return;
      }
      if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "k") {
        e.preventDefault();
        setShowCmdPalette((v) => !v);
      } else if ((e.ctrlKey || e.metaKey) && e.key === "Enter") {
        if (activeItem && activeJob?.status !== "running") {
          e.preventDefault();
          void handleEnhance();
        }
      } else if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "z") {
        e.preventDefault();
        if (e.shiftKey) handleRedo();
        else handleUndo();
      } else if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "y") {
        e.preventDefault();
        handleRedo();
      } else if ((e.ctrlKey || e.metaKey) && e.shiftKey && e.key.toLowerCase() === "c") {
        if (activeItem?.jobId) {
          e.preventDefault();
          void handleCopyPng();
        }
      } else if (!e.ctrlKey && !e.metaKey && !e.altKey) {
        if (e.key === "Tab" && activeItem) {
          e.preventDefault();
          setFocusMode((v) => !v);
          return;
        }
        if (e.key === "?") {
          e.preventDefault();
          setShowShortcuts((v) => !v);
          return;
        }
        if (e.key.toLowerCase() === "j" && activeItem) {
          setShowClipping((v) => !v);
          return;
        }
        if (e.key.toLowerCase() === "g" && activeItem) {
          const seq: GuideMode[] = ["off", "thirds", "golden", "spiral", "cinema"];
          setGuideMode((prev) => seq[(seq.indexOf(prev) + 1) % seq.length]);
          return;
        }
        const map: Record<string, ViewMode> = {
          "1": "split",
          "2": "side_by_side",
          "3": "loupe",
          "4": "heatmap",
          "5": "enhanced",
          "6": "original",
        };
        if (map[e.key] && activeItem) setViewMode(map[e.key]);
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [handleUndo, handleRedo, activeItem]);

  const updateOpt = <K extends keyof PipelineOptions>(key: K, value: PipelineOptions[K]) => {
    commitOptions((prev) => ({ ...prev, [key]: value }));
  };

  const applyPreset = (name: string) => {
    setSelectedPreset(name);
    const p = presets.find((x) => x.name === name);
    if (p) {
      commitOptions((prev) => ({ ...prev, ...p.options, target_width: null, target_height: null }));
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
    commitOptions((prev) => ({
      ...DEFAULT_OPTIONS,
      crop: prev.crop,
      rotate_deg: prev.rotate_deg,
      straighten_deg: prev.straighten_deg,
      flip_h: prev.flip_h,
      flip_v: prev.flip_v,
      ...activeItem.diagnostics!.recommended_pipeline,
      target_width: null,
      target_height: null,
    }));
  };

  const handleEnhance = async (overrideOpts?: Partial<PipelineOptions>): Promise<EnhanceResult | null> => {
    if (!activeItem) return null;
    const runOpts: PipelineOptions = overrideOpts ? { ...options, ...overrideOpts } : options;
    setErrorMsg(null);
    setLivePreviewUrl(null);
    setItems((prev) =>
      prev.map((it) => (it.record.id === activeItem.record.id ? { ...it, status: "running", error: undefined } : it))
    );

    if (isEdgeMode()) {
      const localId = `edge_run_${Date.now()}`;
      const inpaintUrl = exportMaskDataUrl(inpaintCanvasRef.current);
      const protectUrl = exportMaskDataUrl(protectCanvasRef.current);
      setActiveJob({ id: localId, kind: "enhance", status: "running", progress: 0.05, message: "Preparing WebGPU...", error: null, result: {}, meta: { image_id: activeItem.record.id } });
      try {
        const { jobId, result } = await api.runEdgeEnhance(
          activeItem.record.id,
          runOpts,
          (frac, msg) => {
            setActiveJob((prev) => (prev ? { ...prev, progress: frac, message: msg } : prev));
          },
          (url) => setLivePreviewUrl(url),
          { inpaintMaskDataUrl: inpaintUrl, protectMaskDataUrl: protectUrl }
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
        if (runOpts.model_id !== "none") {
          refreshModels();
        }
        setLastRenderedSig(JSON.stringify(options));
        return result;
      } catch (err) {
        const msg = err instanceof Error ? err.message : String(err);
        setLivePreviewUrl(null);
        setErrorMsg(msg);
        setActiveJob(null);
        setItems((prev) =>
          prev.map((it) => (it.record.id === activeItem.record.id ? { ...it, status: "error", error: msg } : it))
        );
        return null;
      }
    }

    const inpaintUrl = exportMaskDataUrl(inpaintCanvasRef.current);
    const protectUrl = exportMaskDataUrl(protectCanvasRef.current);
    try {
      const { job } = await api.startEnhance({
        image_id: activeItem.record.id,
        options: runOpts,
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
            if (desiredLocalViewRef.current) {
              setViewMode(desiredLocalViewRef.current);
              desiredLocalViewRef.current = null;
            }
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
    return null;
  };

  // Real-time live GPU grade & optical slider preview across ALL controls & upscaled showcase images (45ms debounce)
  const previewOptsSig = JSON.stringify({
    crop: options.crop,
    curve: options.tone_curve,
    curveR: options.tone_curve_r,
    curveG: options.tone_curve_g,
    curveB: options.tone_curve_b,
    hsl: options.hsl_adjust,
    cm: options.color_match_profile,
    lut: options.lut3d ? `${options.lut3d.name}:${options.lut3d.size}` : null,
    bp: options.bypass_stages,
  });
  useEffect(() => {
    const isShowcaseClean = Boolean(activeItem?.result && !activeItem.jobId && !hasGradedSinceOpen);
    if (!edgeReady || !livePreviewOn || !activeItem || isShowcaseClean || options.deblur_mode === "ai") {
      return;
    }
    const isRunningNow = activeJob?.status === "queued" || activeJob?.status === "running";
    if (isRunningNow) return;
    const preferredSrc = activeItem.result && !activeItem.jobId ? activeItem.result.result_url : null;
    let cancelled = false;
    const timer = window.setTimeout(async () => {
      try {
        const url = await api.runEdgeOpticalPreview(activeItem.record.id, options, preferredSrc);
        if (!cancelled && url) {
          setLivePreviewUrl((prev) => {
            if (prev && prev.startsWith("blob:")) URL.revokeObjectURL(prev);
            return url;
          });
        }
      } catch {
        // ignore transient preview failures
      }
    }, 45);
    return () => {
      cancelled = true;
      window.clearTimeout(timer);
    };
  }, [
    edgeReady,
    livePreviewOn,
    activeItem?.record.id,
    activeItem?.diagnostics?.recommended_pipeline?.model_id,
    activeItem?.result?.result_url,
    activeItem?.jobId,
    hasGradedSinceOpen,
    activeJob?.status,
    options.model_id,
    options.rotate_deg,
    options.straighten_deg,
    options.flip_h,
    options.flip_v,
    options.lens_distortion,
    options.perspective_v,
    options.deblur_mode,
    options.deblur_radius,
    options.deblur_angle,
    options.sharpen_amount,
    options.sharpen_radius,
    options.micro_detail,
    options.clarity,
    options.edge_masking,
    options.halo_guard,
    options.luminance_only,
    options.denoise_luma,
    options.denoise_chroma,
    options.freq_skin_smooth,
    options.freq_texture_guard,
    options.relight_strength,
    options.relight_x,
    options.relight_y,
    options.relight_warmth,
    options.color_match_strength,
    options.temperature,
    options.tint,
    options.dehaze,
    options.defringe,
    options.exposure,
    options.contrast,
    options.shadows,
    options.highlights,
    options.vibrance,
    options.split_shadow_hue,
    options.split_shadow_sat,
    options.split_highlight_hue,
    options.split_highlight_sat,
    options.vignette,
    options.halation,
    options.bloom,
    options.lut_strength,
    options.bg_mode,
    options.depth_focus,
    options.depth_aperture,
    options.film_grain,
    options.color_lock,
    previewOptsSig,
  ]);

  const handleExportCubeLut = () => {
    const lutM = buildToneCurveLut(options.tone_curve).lut;
    const lutR = buildToneCurveLut(options.tone_curve_r).lut;
    const lutG = buildToneCurveLut(options.tone_curve_g).lut;
    const lutB = buildToneCurveLut(options.tone_curve_b).lut;
    const dLift = wheelToRgbDelta(options.wheel_lift, 0.24, 0.24);
    const dGamma = wheelToRgbDelta(options.wheel_gamma, 0.55, 0.65);
    const dGain = wheelToRgbDelta(options.wheel_gain, 0.35, 0.42);
    const hasWh = [options.wheel_lift, options.wheel_gamma, options.wheel_gain].some(
      (wh) => wh && (Math.abs(wh[1] ?? 0) > 0.004 || Math.abs(wh[2] ?? 0) > 0.004)
    );
    const pGamR = Math.exp(-dGamma[0] * 1.15);
    const pGamG = Math.exp(-dGamma[1] * 1.15);
    const pGamB = Math.exp(-dGamma[2] * 1.15);
    const tWb = Math.max(-1, Math.min(1, options.temperature ?? 0)) * 0.25;
    const tiWb = Math.max(-1, Math.min(1, options.tint ?? 0)) * 0.2;
    const gr = 1 + tWb + 0.5 * tiWb;
    const gg = 1 - tiWb;
    const gb = 1 - tWb + 0.5 * tiWb;
    const wbNorm = Math.max(1e-4, 0.2126 * gr + 0.7152 * gg + 0.0722 * gb);
    const wbR = gr / wbNorm, wbG = gg / wbNorm, wbB = gb / wbNorm;
    const expGain = Math.abs(options.exposure ?? 0) > 0.005 ? Math.pow(2, options.exposure) : 1;
    const cFactor = 1 + Math.max(-0.8, Math.min(0.8, options.contrast ?? 0)) * 0.75;
    const shAmt = (options.shadows ?? 0) * 0.28;
    const hiAmt = (options.highlights ?? 0) * 0.28;
    const vibAmt = options.vibrance ?? 0;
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
    const [sr, sg, sb] = hueRgb(options.split_shadow_hue ?? 215);
    const [hr, hg, hb] = hueRgb(options.split_highlight_hue ?? 38);
    const shSat = options.split_shadow_sat ?? 0;
    const hiSat = options.split_highlight_sat ?? 0;
    const extLut = options.lut3d && options.lut_strength > 0.005 ? options.lut3d : null;
    const extStr = options.lut_strength ?? 0;

    const text = generateCubeLutText(
      activeItem ? `Fovara - ${activeItem.record.name}` : "Fovara Grade",
      33,
      (r0, g0, b0) => {
        let r = Math.max(0, Math.min(1, r0 * wbR * expGain));
        let g = Math.max(0, Math.min(1, g0 * wbG * expGain));
        let b = Math.max(0, Math.min(1, b0 * wbB * expGain));
        if (Math.abs(shAmt) > 0.001 || Math.abs(hiAmt) > 0.001) {
          const lum = 0.2126 * r + 0.7152 * g + 0.0722 * b;
          const dt = shAmt * Math.pow(Math.max(0, 1 - lum), 2.2) + hiAmt * Math.pow(Math.max(0, lum), 2.2);
          r += dt; g += dt; b += dt;
        }
        r = Math.max(0, Math.min(1, (r - 0.5) * cFactor + 0.5));
        g = Math.max(0, Math.min(1, (g - 0.5) * cFactor + 0.5));
        b = Math.max(0, Math.min(1, (b - 0.5) * cFactor + 0.5));
        if (Math.abs(vibAmt) > 0.005) {
          const mx = Math.max(r, g, b), mn = Math.min(r, g, b);
          const lum = 0.299 * r + 0.587 * g + 0.114 * b;
          const boost = 1 + vibAmt * (1 - (mx - mn)) * 0.8;
          r = Math.max(0, Math.min(1, lum + (r - lum) * boost));
          g = Math.max(0, Math.min(1, lum + (g - lum) * boost));
          b = Math.max(0, Math.min(1, lum + (b - lum) * boost));
        }
        r = lutR[Math.round(lutM[Math.round(r * 255)] * 255)];
        g = lutG[Math.round(lutM[Math.round(g * 255)] * 255)];
        b = lutB[Math.round(lutM[Math.round(b * 255)] * 255)];
        if (hasWh) {
          r = Math.max(0, Math.min(1, (r + dLift[0] * (1 - r)) * (1 + dGain[0])));
          g = Math.max(0, Math.min(1, (g + dLift[1] * (1 - g)) * (1 + dGain[1])));
          b = Math.max(0, Math.min(1, (b + dLift[2] * (1 - b)) * (1 + dGain[2])));
          r = r > 0 ? Math.pow(r, pGamR) : 0;
          g = g > 0 ? Math.pow(g, pGamG) : 0;
          b = b > 0 ? Math.pow(b, pGamB) : 0;
        }
        if (shSat > 0.005 || hiSat > 0.005) {
          const lum = 0.2126 * r + 0.7152 * g + 0.0722 * b;
          let dr = 0, dg = 0, db = 0;
          if (shSat > 0.005) {
            const invL = Math.max(0, Math.min(1, 1 - lum));
            const wSh = Math.pow(invL, 1.8) * (1 - Math.pow(invL, 4)) * (0.26 * shSat);
            dr += (sr - 0.5) * wSh; dg += (sg - 0.5) * wSh; db += (sb - 0.5) * wSh;
          }
          if (hiSat > 0.005) {
            const wHi = Math.pow(lum, 1.8) * (1 - Math.pow(lum, 4)) * (0.26 * hiSat);
            dr += (hr - 0.5) * wHi; dg += (hg - 0.5) * wHi; db += (hb - 0.5) * wHi;
          }
          r = Math.max(0, Math.min(1, r + dr));
          g = Math.max(0, Math.min(1, g + dg));
          b = Math.max(0, Math.min(1, b + db));
        }
        if (extLut) {
          const [lr, lg, lb] = evalLut3dPixel(r, g, b, extLut.size, extLut.data);
          r = r * (1 - extStr) + lr * extStr;
          g = g * (1 - extStr) + lg * extStr;
          b = b * (1 - extStr) + lb * extStr;
        }
        return [r, g, b];
      }
    );
    const blob = new Blob([text], { type: "text/plain;charset=utf-8" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `${(activeItem?.record.name || "fovara_grade").replace(/\.[^.]+$/, "")}.cube`;
    document.body.appendChild(a);
    a.click();
    a.remove();
    URL.revokeObjectURL(url);
    showToast(t(lang, "lutExportedToast"));
  };

  const handleBatchAll = async () => {
    if (items.length === 0) return;
    setErrorMsg(null);
    if (isEdgeMode()) {
      const localId = `edge_batch_${Date.now()}`;
      setActiveJob({ id: localId, kind: "batch", status: "running", progress: 0.05, message: "Starting browser batch ZIP...", error: null, result: {}, meta: {} });
      try {
        const { blob, filename, count } = await api.runEdgeBatchZip(
          items.map((i) => i.record.id),
          options,
          exportFmt,
          exportQuality,
          (frac, msg) => setActiveJob((prev) => (prev ? { ...prev, progress: frac, message: msg } : prev)),
          {
            watermark: wmText.trim() ? { text: wmText, opacity: wmOpacity, position: wmPosition } : undefined,
            targetKb: targetKb > 0 ? targetKb : undefined,
          }
        );
        const url = URL.createObjectURL(blob);
        const a = document.createElement("a");
        a.href = url;
        a.download = filename;
        document.body.appendChild(a);
        a.click();
        a.remove();
        URL.revokeObjectURL(url);
        setActiveJob({ id: localId, kind: "batch", status: "done", progress: 1, message: `Exported ${count} image(s) as ZIP`, error: null, result: {}, meta: {} });
      } catch (err) {
        setErrorMsg(err instanceof Error ? err.message : String(err));
        setActiveJob(null);
      }
      return;
    }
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
    if (!activeItem) return;
    try {
      let blob: Blob;
      let filename: string;
      if (activeItem.jobId) {
        const out = await api.exportJob(activeItem.jobId, {
          fmt: exportFmt,
          quality: exportQuality,
          preserve_exif: preserveExif,
          preserve_mtime: preserveMtime,
          frameOpts: { style: exportFrame, caption: exportCaption },
          exportExtras: {
            watermark: wmText.trim() ? { text: wmText, opacity: wmOpacity, position: wmPosition } : undefined,
            targetKb: targetKb > 0 ? targetKb : undefined,
          },
        });
        blob = out.blob;
        filename = out.filename;
      } else if (activeItem.result?.result_url) {
        const resp = await fetch(activeItem.result.result_url);
        if (!resp.ok) throw new Error(`Export failed (HTTP ${resp.status})`);
        blob = await resp.blob();
        const ext = activeItem.result.result_url.toLowerCase().endsWith(".png") ? "png" : "jpg";
        filename = `${activeItem.record.name.replace(/\.[^.]+$/, "")}_fovara_after.${ext}`;
      } else {
        return;
      }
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

  const handleCopyPng = async () => {
    if (!activeItem) return;
    try {
      let blob: Blob;
      if (activeItem.jobId) {
        const out = await api.exportJob(activeItem.jobId, {
          fmt: "png",
          quality: 100,
          preserve_exif: false,
          preserve_mtime: false,
        });
        blob = out.blob;
      } else if (activeItem.result?.result_url) {
        const resp = await fetch(activeItem.result.result_url);
        if (!resp.ok) throw new Error(`Copy failed (HTTP ${resp.status})`);
        const raw = await resp.blob();
        if (raw.type === "image/png") {
          blob = raw;
        } else {
          const bm = await createImageBitmap(raw);
          const cv = document.createElement("canvas");
          cv.width = bm.width; cv.height = bm.height;
          cv.getContext("2d")!.drawImage(bm, 0, 0);
          blob = await new Promise<Blob>((res, rej) => cv.toBlob((b) => (b ? res(b) : rej(new Error("PNG encode failed"))), "image/png"));
        }
      } else {
        return;
      }
      if (navigator.clipboard && typeof ClipboardItem !== "undefined") {
        await navigator.clipboard.write([new ClipboardItem({ "image/png": blob })]);
      }
      setCopiedPng(true);
      window.setTimeout(() => setCopiedPng(false), 1800);
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : String(err));
    }
  };

  const handleAutoTone = async () => {
    if (!activeItem) return;
    try {
      const recipe =
        activeItem.diagnostics?.auto_tone_recipe ?? (await api.requestAutoTone(activeItem.record.id));
      commitOptions((prev) => ({
        ...prev,
        temperature: recipe.temperature ?? prev.temperature,
        tint: recipe.tint ?? prev.tint,
        exposure: recipe.exposure ?? prev.exposure,
        shadows: recipe.shadows ?? prev.shadows,
        highlights: recipe.highlights ?? prev.highlights,
        contrast: recipe.contrast ?? prev.contrast,
        dehaze: recipe.dehaze ?? prev.dehaze,
        vibrance: recipe.vibrance ?? prev.vibrance,
      }));
      setBridgeNoteKey({ key: "autoToneApplied" });
      window.setTimeout(() => setBridgeNoteKey(null), 2200);
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : String(err));
    }
  };

  const handleExportSplitCard = async () => {
    if (!activeItem?.result) return;
    try {
      const r = activeItem.result;
      const blob = await api.buildBeforeAfterCardBlob(r.baseline_url, r.result_url, {
        labelBefore: t(lang, "before"),
        labelAfter: t(lang, "after"),
        footerText: `${r.input_size[0]}×${r.input_size[1]} → ${r.output_size[0]}×${r.output_size[1]} · ${(r.total_ms / 1000).toFixed(2)}s · ${t(lang, "sharpnessLabel")} ${r.metrics.sharpness_gain_pct >= 0 ? "+" : ""}${r.metrics.sharpness_gain_pct.toFixed(1)}%`,
      });
      const url = URL.createObjectURL(blob);
      const a = document.createElement("a");
      a.href = url;
      a.download = `${activeItem.record.name.replace(/\.[^.]+$/, "")}_fovara_compare.png`;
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
    setBridgeNoteKey(null);
    setActiveJob((cur) => (cur && (cur.status === "queued" || cur.status === "running") ? null : cur));
    try {
      const prevItems = items;
      const prevActiveId = activeId;
      const outcome = await setEngineTarget(target, customUrl);
      setHardware(outcome.hardware);
      setBridgeState(outcome.bridge);
      setEdgeReady(outcome.hardware.mode === "edge-webgpu");
      if (target === "local" && !outcome.ok) {
        setShowBridgePopover(true);
        setErrorMsg(t(lang, "localBridgeOffline"));
      } else {
        setShowBridgePopover(false);
        setLivePreviewUrl(null);
        if (target === "local") {
          prevEdgeViewRef.current = viewMode;
          desiredLocalViewRef.current = viewMode === "heatmap" ? "heatmap" : null;
          setViewMode("split");
        } else {
          desiredLocalViewRef.current = null;
        }
        await refreshModels();
        await refreshPresets();
        // Seamless Browser -> Local handoff: upload any open browser-only images to the local workstation
        if (target === "local" && outcome.ok && prevItems.length > 0) {
          let moved = 0;
          const idMap = new Map<string, ImageRecord>();
          for (const it of prevItems) {
            try {
              const uploaded = await api.uploadEdgeBlobToLocal(it.edgeRecord?.id ?? it.record.id);
              if (uploaded) {
                idMap.set(it.record.id, uploaded);
                moved++;
              }
            } catch {
              // skip individual upload error
            }
          }
          if (moved > 0) {
            setItems((curr) =>
              curr.map((it) => {
                const nextRec = idMap.get(it.record.id);
                if (!nextRec) return it;
                return {
                  ...it,
                  edgeRecord: it.edgeRecord ?? it.record,
                  edgeResult: it.result ?? it.edgeResult ?? null,
                  edgeJobId: it.jobId ?? it.edgeJobId ?? null,
                  record: nextRec,
                  diagnostics: null,
                  result: null,
                  jobId: null,
                  status: "idle",
                };
              })
            );
            if (prevActiveId && idMap.has(prevActiveId)) {
              setActiveId(idMap.get(prevActiveId)!.id);
            }
            setBridgeNoteKey({ key: "handedOffToLocal", count: moved });
          }
        } else if (target === "edge") {
          // Restore original browser-local ImageRecords synchronously so activeId never clears to null
          const activePrev = prevItems.find((it) => it.record.id === prevActiveId);
          const restoredActive = activePrev ? (activePrev.edgeRecord?.id ?? activePrev.record.id) : null;
          setItems((curr) =>
            curr.map((it) => {
              if (!it.edgeRecord) return it;
              return {
                ...it,
                record: it.edgeRecord,
                diagnostics: null,
                result: it.edgeResult ?? null,
                jobId: it.edgeJobId ?? null,
                status: it.edgeResult ? "done" : "idle",
              };
            })
          );
          if (restoredActive) setActiveId(restoredActive);
          setViewMode(prevEdgeViewRef.current || "split");
        }
      }
    } finally {
      setBridgeBusy(false);
    }
  };

  const handleSaveSnapshot = () => {
    if (!activeItem) return;
    const count = (activeItem.snapshots?.length ?? 0) + 1;
    const snap = {
      id: `snap_${Date.now().toString(36)}`,
      name: `Look ${count}`,
      options: { ...options, tone_curve: options.tone_curve ? options.tone_curve.map(([x, y]): [number, number] => [x, y]) : null },
    };
    setItems((prev) =>
      prev.map((it) =>
        it.record.id === activeItem.record.id
          ? { ...it, snapshots: [...(it.snapshots ?? []).slice(-7), snap] }
          : it
      )
    );
  };

  const handleSyncAll = () => {
    if (items.length < 2) return;
    const snapOpts: PipelineOptions = {
      ...options,
      crop: null,
      rotate_deg: 0,
      straighten_deg: 0,
      flip_h: false,
      flip_v: false,
      tone_curve: options.tone_curve ? options.tone_curve.map(([x, y]): [number, number] => [x, y]) : null,
    };
    setItems((prev) => prev.map((it) => ({ ...it, savedOptions: { ...snapOpts } })));
    setBridgeNoteKey({ key: "syncedAll" });
    window.setTimeout(() => setBridgeNoteKey(null), 1800);
  };

  const handleMatchAllToHero = () => {
    if (!activeItem || items.length < 2) return;
    const heroId = activeItem.record.id;
    const heroSrc = getImageSrc(activeItem.record);
    const heroName = activeItem.record.name.replace(/\.[^.]+$/, "");
    const im = new Image();
    im.crossOrigin = "anonymous";
    im.onload = () => {
      const prof = computeCanvasLabProfile(im, heroName);
      setItems((prev) =>
        prev.map((it) => {
          if (it.record.id === heroId) return it;
          const baseOpts = it.savedOptions ? { ...it.savedOptions } : { ...DEFAULT_OPTIONS };
          return {
            ...it,
            savedOptions: {
              ...baseOpts,
              color_match_profile: prof,
              color_match_strength: 0.72,
            },
          };
        })
      );
      setBridgeNoteKey({ key: "matchedAllHero" });
      window.setTimeout(() => setBridgeNoteKey(null), 2200);
    };
    im.src = heroSrc;
  };

  const handleSelectQueueItem = (targetId: string) => {
    if (targetId === activeId) return;
    const curId = activeId;
    const targetItem = items.find((it) => it.record.id === targetId);
    setItems((prev) =>
      prev.map((it) => (it.record.id === curId ? { ...it, savedOptions: { ...options } } : it))
    );
    setActiveId(targetId);
    setZoom(1);
    setLivePreviewUrl(null);
    if (targetItem?.savedOptions) {
      setOptions({ ...targetItem.savedOptions });
    }
  };

  const handleRemoveItem = (remId: string) => {
    setItems((prev) => {
      const kept = prev.filter((it) => it.record.id !== remId);
      if (activeId === remId) {
        setActiveId(kept[0]?.record.id ?? null);
      }
      return kept;
    });
  };

  const handleAutoLevel = async () => {
    if (!activeItem) return;
    try {
      const angle = await api.estimateHorizonAngle(activeItem.record.id);
      updateOpt("straighten_deg", angle);
    } catch {
      // ignore
    }
  };

  const estimateExportSizeLabel = (outW: number, outH: number, fmt: string, qual: number): string => {
    const px = Math.max(1, outW * outH);
    let bpp = 1.65;
    if (fmt === "png") bpp = 1.75;
    else if (fmt === "png16") bpp = 3.8;
    else if (fmt === "tiff") bpp = 2.4;
    else if (fmt === "tiff16") bpp = 5.4;
    else if (fmt === "jpg") bpp = 0.08 + Math.pow(Math.max(0.3, qual / 100), 2.8) * 0.42;
    else if (fmt === "webp") bpp = 0.05 + Math.pow(Math.max(0.3, qual / 100), 2.6) * 0.28;
    const bytes = px * bpp;
    return bytes >= 1024 * 1024
      ? `~${(bytes / (1024 * 1024)).toFixed(1)} MB`
      : `~${Math.max(1, Math.round(bytes / 1024))} KB`;
  };

  const isRunning = activeJob?.status === "queued" || activeJob?.status === "running";
  const vramFull = hardware
    ? hardware.vram_total_mb > 0
      ? `${hardware.gpu_name.replace(/^NVIDIA GeForce\s+/i, "")} · ${(hardware.vram_used_mb / 1024).toFixed(1)} / ${(hardware.vram_total_mb / 1024).toFixed(0)} GB`
      : hardware.device === "webgpu"
      ? t(lang, "browserWebGpu")
      : hardware.mode === "edge-webgpu"
      ? t(lang, "browserWasmCpu")
      : hardware.gpu_name
    : t(lang, "detectingGpu");
  const vramText = hardware
    ? hardware.vram_total_mb > 0
      ? hardware.gpu_name.replace(/^NVIDIA GeForce\s+/i, "")
      : hardware.device === "webgpu"
      ? "WebGPU"
      : hardware.mode === "edge-webgpu"
      ? "WASM"
      : hardware.gpu_name.replace(/^NVIDIA GeForce\s+/i, "")
    : t(lang, "detectingGpu");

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
    <div
      className="studio-shell"
      data-coi={String(typeof window !== "undefined" && Boolean(window.crossOriginIsolated))}
    >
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
          {samples.length > 0 && (
            <div className="samples-menu-wrap">
              <button
                type="button"
                className={`tool-btn tool-btn-quiet ${showSamplesMenu ? "active" : ""}`}
                onClick={() => setShowSamplesMenu((v) => !v)}
                title={t(lang, "samplesTitle")}
              >
                <Plus size={14} /> {t(lang, "samplesBtn")}
              </button>
              {showSamplesMenu && (
                <div className="samples-popover" role="menu" aria-label={t(lang, "samplesTitle")}>
                  <div className="samples-popover-title">{t(lang, "samplesTitle")}</div>
                  <div className="samples-popover-grid">
                    {samples.map((s) => (
                      <button
                        key={s.id}
                        type="button"
                        className="samples-popover-item"
                        onClick={() => {
                          addImageRecord(s);
                          setShowSamplesMenu(false);
                        }}
                      >
                        <img src={getThumbSrc(s)} alt={s.name} />
                        <span>{s.name.replace(/\.[^.]+$/, "").replace(/_/g, " ")}</span>
                      </button>
                    ))}
                  </div>
                </div>
              )}
            </div>
          )}
          <div className="topbar-undo-group">
            <button
              type="button"
              className="tool-btn tool-btn-quiet"
              style={{ width: 28, padding: 0, justifyContent: "center" }}
              onClick={handleUndo}
              disabled={!undoStack.length}
              title={t(lang, "tipUndo")}
              aria-label={t(lang, "undo")}
            >
              <Undo2 size={14} />
            </button>
            <button
              type="button"
              className="tool-btn tool-btn-quiet"
              style={{ width: 28, padding: 0, justifyContent: "center" }}
              onClick={handleRedo}
              disabled={!redoStack.length}
              title={t(lang, "tipRedo")}
              aria-label={t(lang, "redo")}
            >
              <Redo2 size={14} />
            </button>
          </div>
        </div>

        <div className="topbar-center">
          <div className="segmented" role="tablist" aria-label={t(lang, "ariaCompareMode")}>
            {viewModes.map((vm) => (
              <button
                key={vm.id}
                role="tab"
                aria-selected={viewMode === vm.id}
                className={`segmented-btn ${viewMode === vm.id ? "active" : ""}`}
                disabled={
                  !activeItem ||
                  (vm.id !== "original" && !res && !livePreviewUrl && vm.id !== "split") ||
                  (vm.id === "heatmap" && !res)
                }
                onClick={() => setViewMode(vm.id)}
              >
                {vm.label}
              </button>
            ))}
          </div>
        </div>

        <div className="topbar-right">
          <button className="tool-btn" onClick={() => setShowArena(true)} disabled={!activeItem}>
            <LayoutGrid size={14} /> {t(lang, "arena")}
          </button>
          <button className="tool-btn" onClick={() => setShowModels(true)}>
            <Layers size={14} /> {t(lang, "models")}
          </button>
          <button
            className="tool-btn tool-btn-quiet"
            onClick={() => setShowCmdPalette(true)}
            title={`${t(lang, "commandPalette")} (Ctrl+K)`}
            aria-label={t(lang, "commandPalette")}
          >
            <Command size={14} />
          </button>
          <button
            className="tool-btn tool-btn-quiet"
            onClick={() => setShowShortcuts(true)}
            title={`${t(lang, "shortcutsTitle")} (?)`}
            aria-label={t(lang, "shortcutsTitle")}
          >
            <Keyboard size={14} />
          </button>
          <button
            className="tool-btn tool-btn-quiet"
            onClick={() => setLang((l) => (l === "en" ? "zh" : "en"))}
            title={t(lang, "tipSwitchLang")}
          >
            {lang === "en" ? "中文" : "EN"}
          </button>
          {bridgeState.hostedOnEdge && (
            <div className="bridge-switcher">
              <div className="segmented" aria-label={t(lang, "ariaExecEngine")}>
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
                  <code className="bridge-cmd">fovara bridge --port 8765</code>
                  <span style={{ fontSize: 11, color: "var(--ink-muted)" }}>{t(lang, "bridgeCmdHint")}</span>
                </div>
              )}
            </div>
          )}
          <div className="gpu-readout tabular" title={vramFull}>
            <span className="gpu-dot" />
            <Cpu size={13} />
            {!edgeReady && hardware?.available_devices && hardware.available_devices.length > 1 ? (
              <select
                aria-label={t(lang, "tipActiveDevice")}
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
                    {d.label.replace(/^NVIDIA GeForce\s+/i, "").replace(/\s*\(CUDA\s*\d+\)/i, "")}
                  </option>
                ))}
              </select>
            ) : (
              <span>{vramText}</span>
            )}
          </div>
          {activeItem && (
            <button
              type="button"
              className={`tool-btn tool-btn-quiet ${focusMode ? "active" : ""}`}
              style={{ width: 30, padding: 0, justifyContent: "center" }}
              onClick={() => setFocusMode((v) => !v)}
              title={t(lang, "tipFocusMode")}
              aria-label={t(lang, "focusMode")}
            >
              {focusMode ? <PanelRightOpen size={15} /> : <PanelRightClose size={15} />}
            </button>
          )}
        </div>
      </header>

      {/* Main Workbench */}
      <main className={`workbench ${!activeItem || focusMode ? "no-inspector" : ""}`}>
        <div className="workbench-left">
          <ViewportCanvas
            lang={lang}
            image={activeItem?.record ?? null}
            result={res ?? null}
            livePreviewUrl={livePreviewUrl}
            edgeMode={edgeReady}
            samples={samples}
            viewMode={viewMode}
            toolMode={toolMode}
            onToolModeChange={(m) => {
              setToolMode(m);
              if (m === "local_mask") {
                setStudioTab("color");
                setOpenColorAcc((p) => ({ ...p, localMasks: true }));
              }
            }}
            zoom={zoom}
            onZoomChange={setZoom}
            displayScalePct={displayScalePct}
            onDisplayScaleChange={setDisplayScalePct}
            heatmapOpacity={heatmapOpacity}
            onHeatmapOpacityChange={setHeatmapOpacity}
            loupePower={loupePower}
            onLoupePowerChange={setLoupePower}
            showClipping={showClipping}
            softProofCmyk={softProofCmyk}
            guideMode={guideMode}
            onGuideModeChange={setGuideMode}
            localMasks={options.local_masks ?? []}
            activeMaskId={activeMaskId}
            onLocalMasksChange={(next) => updateOpt("local_masks", next)}
            activeJob={activeJob}
            onCancelJob={() => {
              if (activeJob) void api.cancelJob(activeJob.id).catch(() => {});
              setActiveJob(null);
            }}
            onFilesDropped={handleFiles}
            onPickSample={(s) => addImageRecord(s)}
            onOpenFileDialog={() => fileInputRef.current?.click()}
            onOpenStudioTools={() => { setStudioToolsTab("product"); setShowStudioTools(true); }}
            onQuickIntent={(intent) => {
              const targetSample =
                intent === "erase"
                  ? samples.find((s) => s.id.includes("vintage")) ?? samples[0]
                  : intent === "bg"
                  ? samples.find((s) => s.id.includes("landscape")) ?? samples[0]
                  : intent === "color"
                  ? samples.find((s) => s.id.includes("landscape")) ?? samples[0]
                  : samples[0];
              if (targetSample) {
                addImageRecord(targetSample);
              } else {
                fileInputRef.current?.click();
              }
              if (intent === "upscale") {
                setStudioTab("enhance");
              } else if (intent === "erase") {
                setStudioTab("enhance");
                setToolMode("paint_inpaint");
              } else if (intent === "bg") {
                setStudioTab("optics");
              } else if (intent === "color") {
                setStudioTab("color");
                setOpenColorAcc((p) => ({ ...p, wheels: true, curvesLut: true }));
              }
            }}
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
            onAutoLevel={edgeReady ? handleAutoLevel : undefined}
            onPickWhiteBalance={(temp, tint) => {
              commitOptions((prev) => ({ ...prev, temperature: temp, tint }));
              showToast(t(lang, "wbPickedToast"));
            }}
            onPickFocusPoint={(rx, ry) => {
              if (!activeItem) return;
              const dMap = getCachedDepthMap(activeItem.record.id);
              if (dMap && dMap.length > 0) {
                const w = activeItem.result?.output_size[0] ?? activeItem.record.width;
                const h = activeItem.result?.output_size[1] ?? activeItem.record.height;
                const sx = Math.max(0, Math.min(w - 1, Math.floor(rx * w)));
                const sy = Math.max(0, Math.min(h - 1, Math.floor(ry * h)));
                const idx = sy * w + sx;
                if (idx >= 0 && idx < dMap.length) {
                  updateOpt("depth_focus", Math.round(dMap[idx] * 100) / 100);
                  return;
                }
              }
              if (!edgeReady) {
                void api.sampleDepthPoint(activeItem.record.id, rx, ry).then((d) => {
                  if (d !== null) updateOpt("depth_focus", Math.round(d * 100) / 100);
                  else updateOpt("depth_focus", Math.round((1 - ry) * 100) / 100);
                });
                return;
              }
              updateOpt("depth_focus", Math.round((1 - ry) * 100) / 100);
            }}
            onSamClick={async (rx, ry, points) => {
              if (!activeItem) return null;
              try {
                const res = await api.runSamPointSelect(
                  activeItem.record.id,
                  rx,
                  ry,
                  (frac, msg) => {
                    setActiveJob({
                      id: `sam_${Date.now()}`,
                      kind: "enhance",
                      status: "running",
                      progress: frac,
                      message: msg,
                      error: null,
                      result: {},
                      meta: {},
                    });
                  },
                  points
                );
                setActiveJob((prev) => (prev?.id.startsWith("sam_") ? null : prev));
                return res;
              } catch (err) {
                setActiveJob((prev) => (prev?.id.startsWith("sam_") ? null : prev));
                setErrorMsg(err instanceof Error ? err.message : String(err));
                return null;
              }
            }}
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
            hasInpaintMask={Boolean(maskTick >= 0 && exportMaskDataUrl(inpaintCanvasRef.current))}
            onEraseMaskNow={() => {
              void handleEnhance({ model_id: "none", scale_factor: 1 }).then((outRes) => {
                const cv = inpaintCanvasRef.current;
                if (cv) {
                  cv.getContext("2d")?.clearRect(0, 0, cv.width, cv.height);
                  setMaskTick((tk) => tk + 1);
                }
                setToolMode("inspect");
                if (outRes) {
                  const eraseNote = outRes.notes.find((nt) => /lama|inpaint/i.test(nt)) || t(lang, "eraseDoneToast");
                  showToast(eraseNote);
                }
              });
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
                  <button
                    type="button"
                    className="status-time-btn"
                    title={t(lang, "stageTelemetryTitle")}
                    onClick={() => setShowTelemetry((v) => !v)}
                  >
                    {(res.total_ms / 1000).toFixed(2)}s
                  </button>{" "}
                  ·{" "}
                  <span>
                    {t(lang, "sharpnessLabel")}{" "}
                    <span className="status-gain">
                      {res.metrics.sharpness_gain_pct >= 0 ? "+" : ""}
                      {res.metrics.sharpness_gain_pct.toFixed(1)}%
                    </span>
                  </span>
                  {res.metrics.faces_restored > 0 && (
                    <> · {res.metrics.faces_restored} {t(lang, "facesRestored")}</>
                  )}
                  {(() => {
                    const eraseNote = res.notes.find((nt) => /lama|inpaint/i.test(nt));
                    if (!eraseNote) return null;
                    const pxMatch = eraseNote.match(/\(([\d,]+)\s*px\)/i);
                    const isLama = /lama/i.test(eraseNote);
                    return (
                      <span className="status-neural-badge" title={eraseNote}>
                        {isLama ? "LaMa" : "Inpaint"}{pxMatch ? ` · ${pxMatch[1]} px` : ""}
                      </span>
                    );
                  })()}
                </>
              ) : (
                <span className="tabular">
                  {Math.abs(zoom - 1) < 0.05 ? `${t(lang, "fit")} (${displayScalePct}%)` : `${t(lang, "zoom")} ${displayScalePct}%`}
                </span>
              )}
            </div>
          </div>
          {showTelemetry && res && (
            <div className="telemetry-popover tabular">
              <div className="field-label" style={{ marginBottom: 6 }}>
                <span>{t(lang, "stageTelemetryTitle")}</span>
                <button type="button" className="link-btn" onClick={() => setShowTelemetry(false)}>×</button>
              </div>
              <div style={{ fontSize: 10.5, color: "var(--ink-secondary)", marginBottom: 6 }}>
                {res.input_size[0]}×{res.input_size[1]} → {res.output_size[0]}×{res.output_size[1]} · {res.metrics.resolved_model_id || options.model_id} · MAD {res.metrics.mean_abs_diff}
              </div>
              {Object.entries(res.stage_timings_ms || {}).map(([k, ms]) => (
                <div key={k} className="telemetry-bar-row">
                  <span style={{ color: "var(--ink-secondary)", overflow: "hidden", textOverflow: "ellipsis", whiteSpace: "nowrap" }}>{k}</span>
                  <div className="telemetry-bar-track">
                    <div className="telemetry-bar-fill" style={{ width: `${Math.max(4, Math.min(100, (ms / Math.max(1, res.total_ms)) * 100))}%` }} />
                  </div>
                  <span style={{ textAlign: "right" }}>{Math.round(ms)}ms</span>
                </div>
              ))}
              <div style={{ marginTop: 8, paddingTop: 6, borderTop: "1px solid var(--border-subtle)", display: "flex", flexDirection: "column", gap: 3 }}>
                {res.notes.length > 0 ? res.notes.map((nt, i) => (
                  <div key={i} style={{ fontSize: 10.5, color: "var(--ink-secondary)" }}>• {nt}</div>
                )) : (
                  <div style={{ fontSize: 10.5, color: "var(--ink-muted)" }}>{t(lang, "noNotesLabel")}</div>
                )}
              </div>
            </div>
          )}
        </div>

        {/* Right Inspector Rail (hidden on empty welcome & Focus Mode) */}
        {activeItem && !focusMode && (
        <aside className="inspector">
          {/* Pinned Scopes + Studio Tab Bar */}
          <div className="inspector-pinned">
            {pendingRecipe && (
              <div className="recipe-banner" style={{ marginBottom: 6 }}>
                <span>{t(lang, "pngRecipeFound")}</span>
                <div style={{ display: "flex", gap: 6 }}>
                  <button
                    type="button"
                    className="link-btn"
                    onClick={() => {
                      commitOptions((prev) => ({ ...prev, ...pendingRecipe }));
                      setPendingRecipe(null);
                      showToast(t(lang, "recipeRestoredToast"));
                    }}
                  >
                    {t(lang, "restoreRecipe")}
                  </button>
                  <button
                    type="button"
                    className="link-btn"
                    style={{ color: "var(--ink-muted)" }}
                    onClick={() => setPendingRecipe(null)}
                  >
                    ×
                  </button>
                </div>
              </div>
            )}
            <HistogramPanel
              lang={lang}
              sourceUrl={livePreviewUrl || res?.result_url || getImageSrc(activeItem.record)}
              result={res ?? null}
              showClipping={showClipping}
              onToggleClipping={() => setShowClipping((v) => !v)}
              softProofCmyk={softProofCmyk}
              onToggleSoftProofCmyk={() => setSoftProofCmyk((v) => !v)}
              collapsed={scopesCollapsed}
              onToggleCollapse={() => setScopesCollapsed((v) => !v)}
              haloGuard={options.halo_guard}
            />
            <div className="studio-tab-bar pinned" role="tablist" aria-label="Studio Inspector Tabs">
              {(
                [
                  { id: "enhance", label: t(lang, "tabEnhance"), dot: options.dejpeg || options.face_restore || options.inpaint_auto || options.colorize },
                  { id: "optics", label: t(lang, "tabOptics"), dot: options.deblur_mode !== "off" || (options.denoise_luma ?? 0) > 0.005 || (options.denoise_chroma ?? 0) > 0.005 || (options.freq_skin_smooth ?? 0) > 0.005 || Math.abs(options.lens_distortion ?? 0) > 0.005 || Math.abs(options.perspective_v ?? 0) > 0.005 || options.bg_mode !== "keep" },
                  {
                    id: "color",
                    label: t(lang, "tabColor"),
                    dot:
                      Math.abs(options.temperature ?? 0) > 0.005 ||
                      Math.abs(options.exposure) > 0.005 ||
                      Math.abs(options.contrast) > 0.005 ||
                      Math.abs(options.vibrance) > 0.005 ||
                      (options.relight_strength ?? 0) > 0.005 ||
                      (options.halation ?? 0) > 0.005 ||
                      (options.bloom ?? 0) > 0.005 ||
                      Boolean(options.lut3d) ||
                      Boolean(options.hsl_adjust?.some((v) => Math.abs(v) > 0.005)) ||
                      Boolean(options.color_match_profile) ||
                      [options.wheel_lift, options.wheel_gamma, options.wheel_gain].some((wh) => wh && (Math.abs(wh[1] ?? 0) > 0.004 || Math.abs(wh[2] ?? 0) > 0.004)) ||
                      Boolean(options.local_masks?.some((m) => m.enabled)),
                  },
                  { id: "export", label: t(lang, "tabExport"), dot: exportFrame !== "none" || exportFmt !== "png" },
                ] as const
              ).map((tb) => (
                <button
                  key={tb.id}
                  type="button"
                  role="tab"
                  aria-selected={studioTab === tb.id}
                  className={`studio-tab-btn ${studioTab === tb.id ? "active" : ""}`}
                  onClick={() => setStudioTab(tb.id)}
                >
                  <span>{tb.label}</span>
                  {tb.dot && <span className="tab-mod-dot" aria-hidden="true" />}
                </button>
              ))}
            </div>
          </div>

          <div className="inspector-scroll">
            {/* Hidden Color Match reference & 3D .cube LUT file pickers */}
            <input
              ref={lutInputRef}
              type="file"
              accept=".cube,.txt"
              style={{ display: "none" }}
              onChange={(e) => {
                const f = e.target.files?.[0];
                e.target.value = "";
                if (!f) return;
                void f.text().then((txt) => {
                  try {
                    const parsed = parseCubeLut(txt, f.name.replace(/\.[^.]+$/, ""));
                    commitOptions((prev) => ({
                      ...prev,
                      lut3d: parsed,
                      lut_strength: prev.lut_strength > 0.05 ? prev.lut_strength : 0.85,
                    }));
                    showToast(`${t(lang, "lutLoadedToast")}: ${parsed.name}`);
                  } catch {
                    showToast(t(lang, "lutInvalidToast"));
                  }
                });
              }}
            />
            <input
              ref={colorMatchInputRef}
              type="file"
              accept="image/*"
              style={{ display: "none" }}
              onChange={(e) => {
                const f = e.target.files?.[0];
                e.target.value = "";
                if (!f) return;
                const url = URL.createObjectURL(f);
                const im = new Image();
                im.onload = () => {
                  const prof = computeCanvasLabProfile(im, f.name.replace(/\.[^.]+$/, ""));
                  URL.revokeObjectURL(url);
                  commitOptions((prev) => ({
                    ...prev,
                    color_match_profile: prof,
                    color_match_strength: prev.color_match_strength > 0.05 ? prev.color_match_strength : 0.7,
                  }));
                };
                im.src = url;
              }}
            />

            {/* Non-Destructive Active Pipeline Stage Eye-Toggles */}
            {activeItem && (() => {
              const bypass = options.bypass_stages ?? [];
              const stageList: { id: string; label: string; active: boolean }[] = [
                { id: "lens", label: lang === "zh" ? "镜头" : "Lens", active: Math.abs(options.lens_distortion ?? 0) > 0.005 || Math.abs(options.perspective_v ?? 0) > 0.005 },
                { id: "denoise", label: lang === "zh" ? "降噪" : "Denoise", active: (options.denoise_luma ?? 0) > 0.005 || (options.denoise_chroma ?? 0) > 0.005 },
                { id: "sharpen", label: lang === "zh" ? "锐化" : "Sharpen", active: options.sharpen_amount > 0.005 || options.micro_detail > 0.005 || options.clarity > 0.005 || options.deblur_mode !== "off" },
                { id: "freq", label: lang === "zh" ? "高低频" : "Freq Sep", active: (options.freq_skin_smooth ?? 0) > 0.005 || (options.freq_texture_guard ?? 0) > 0.005 },
                { id: "portrait", label: lang === "zh" ? "人像精修" : "Portrait", active: (options.portrait_teeth_whiten ?? 0) > 0.005 || (options.portrait_eye_pop ?? 0) > 0.005 || (options.portrait_undereye_lift ?? 0) > 0.005 || (options.portrait_shine_matte ?? 0) > 0.005 },
                { id: "relight", label: lang === "zh" ? "布光" : "Relight", active: (options.relight_strength ?? 0) > 0.005 },
                { id: "color_match", label: lang === "zh" ? "色彩匹配" : "Color Match", active: Boolean(options.color_match_profile) && (options.color_match_strength ?? 0) > 0.005 },
                { id: "hsl", label: "HSL", active: Boolean(options.hsl_adjust?.some((v) => Math.abs(v) > 0.005)) },
                { id: "split_tone", label: lang === "zh" ? "分离色调" : "Split Tone", active: (options.split_shadow_sat ?? 0) > 0.005 || (options.split_highlight_sat ?? 0) > 0.005 },
                { id: "curve", label: lang === "zh" ? "曲线" : "Curve", active: Boolean((options.tone_curve && options.tone_curve.length >= 2) || (options.tone_curve_r && options.tone_curve_r.length >= 2) || (options.tone_curve_g && options.tone_curve_g.length >= 2) || (options.tone_curve_b && options.tone_curve_b.length >= 2)) },
                { id: "color_wheels", label: lang === "zh" ? "色轮" : "Wheels", active: [options.wheel_lift, options.wheel_gamma, options.wheel_gain].some((wh) => wh && (Math.abs(wh[1] ?? 0) > 0.004 || Math.abs(wh[2] ?? 0) > 0.004)) },
                { id: "local_masks", label: lang === "zh" ? "局部蒙版" : "Local Mask", active: Boolean(options.local_masks?.some((m) => m.enabled)) },
                { id: "lut3d", label: "3D LUT", active: Boolean(options.lut3d) && (options.lut_strength ?? 0) > 0.005 },
                { id: "halation", label: lang === "zh" ? "胶片光晕" : "Halation", active: (options.halation ?? 0) > 0.005 || (options.bloom ?? 0) > 0.005 },
                { id: "vignette", label: lang === "zh" ? "暗角" : "Vignette", active: Math.abs(options.vignette ?? 0) > 0.005 },
              ].filter((st) => st.active);
              if (!stageList.length) return null;
              return (
                <section className="section" style={{ paddingTop: 6, paddingBottom: 8 }}>
                  <div className="field-label" style={{ marginBottom: 2 }}>
                    <span>{t(lang, "pipelineStack")}</span>
                  </div>
                  <div className="pipeline-stack">
                    {stageList.map((st) => {
                      const isBypassed = bypass.includes(st.id);
                      return (
                        <button
                          key={st.id}
                          type="button"
                          className={`stage-pill ${isBypassed ? "bypassed" : ""}`}
                          onClick={() =>
                            commitOptions((prev) => {
                              const cur = prev.bypass_stages ?? [];
                              return {
                                ...prev,
                                bypass_stages: cur.includes(st.id) ? cur.filter((x) => x !== st.id) : [...cur, st.id],
                              };
                            })
                          }
                        >
                          {isBypassed ? <EyeOff size={10} /> : <Eye size={10} />}
                          {st.label}
                        </button>
                      );
                    })}
                  </div>
                </section>
              );
            })()}

            {studioTab === "enhance" && (
            <>
            {/* Compact Expandable Auto-Pilot Diagnostics */}
            {diag && (
              <section className="section diag-compact-section">
                <div className="diag-compact-bar">
                  <div className="diag-compact-info">
                    <span className="diag-type-pill">
                      {diag.content_type === "photo"
                        ? t(lang, "diagTypePhoto")
                        : diag.content_type === "web_photo"
                        ? t(lang, "diagTypeWeb")
                        : diag.content_type === "art_anime"
                        ? t(lang, "diagTypeArt")
                        : diag.content_type === "text_ui"
                        ? t(lang, "diagTypeText")
                        : t(lang, "diagTypeVintage")}
                    </span>
                    <button
                      type="button"
                      className="link-btn"
                      style={{ fontSize: 11, color: "var(--ink-secondary)" }}
                      onClick={() => setShowDiagDetails((v) => !v)}
                    >
                      {t(lang, "diagDetails")} {showDiagDetails ? "▴" : "▾"}
                    </button>
                  </div>
                  <button className="link-btn" style={{ fontSize: 11.5 }} onClick={applyRecommended}>
                    {t(lang, "applyRecommended")}
                  </button>
                </div>
                {diag.reasons[0] && (
                  <p className="diag-reason" style={{ marginTop: 4, marginBottom: showDiagDetails ? 8 : 0 }}>
                    {translateDiagReason(lang, diag.reasons[0])}
                  </p>
                )}
                {showDiagDetails && (
                  <div className="diag-grid tabular">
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
                    <div className="diag-cell">
                      <span>{t(lang, "dynamicRange")}</span>
                      <strong>{diag.dynamic_range ?? "—"}</strong>
                    </div>
                  </div>
                )}
              </section>
            )}

            {/* Presets */}
            <section className="section">
              <div className="section-header">
                <h2 className="section-title">{t(lang, "preset")}</h2>
                <div style={{ display: "flex", gap: 6, alignItems: "center" }}>
                  <button
                    className="link-btn"
                    onClick={handleUndo}
                    disabled={!undoStack.length}
                    style={{ opacity: undoStack.length ? 1 : 0.35 }}
                    title={t(lang, "tipUndo")}
                    aria-label={t(lang, "undo")}
                  >
                    <Undo2 size={13} />
                  </button>
                  <button
                    className="link-btn"
                    onClick={handleRedo}
                    disabled={!redoStack.length}
                    style={{ opacity: redoStack.length ? 1 : 0.35 }}
                    title={t(lang, "tipRedo")}
                    aria-label={t(lang, "redo")}
                  >
                    <Redo2 size={13} />
                  </button>
                  <button
                    className="link-btn"
                    onClick={() => {
                      setSelectedPreset("");
                      commitOptions(() => ({ ...DEFAULT_OPTIONS }));
                    }}
                    title={t(lang, "resetSettings")}
                    aria-label={t(lang, "resetSettings")}
                  >
                    <RotateCcw size={12} />
                  </button>
                  <button className="link-btn" onClick={saveCurrentPreset} title={t(lang, "tipSavePreset")}>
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
                    {translatePresetName(lang, p.name)}
                  </option>
                ))}
              </select>
              {activeItem && (
                <div className="snapshot-strip">
                  <button type="button" className="snap-chip" onClick={handleSaveSnapshot}>
                    {t(lang, "saveSnapshot")}
                  </button>
                  {(activeItem.snapshots ?? []).map((snap) => (
                    <button
                      key={snap.id}
                      type="button"
                      className="snap-chip"
                      onClick={() => commitOptions(() => ({ ...snap.options }))}
                    >
                      {lang === "zh" ? snap.name.replace(/^Look /, "造型 ") : snap.name}
                    </button>
                  ))}
                </div>
              )}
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
                  <option value="auto">{t(lang, "autoBestModel")}</option>
                  {pickerModels.map((m) => (
                    <option key={m.id} value={m.id}>
                      {translateModelName(lang, m.id, m.name)} ({m.scale}×){m.installed ? "" : ` - ${t(lang, "mmDownload")}`}
                    </option>
                  ))}
                  <option value="none">{t(lang, "opticalOnlyModel")}</option>
                </select>
                {options.model_id === "auto" && diag && (
                  <div
                    style={{
                      marginTop: 7,
                      padding: "7px 9px",
                      borderRadius: 6,
                      background: "var(--bg-canvas)",
                      border: "1px solid var(--border-subtle)",
                      fontSize: 11.5,
                    }}
                  >
                    <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", gap: 6 }}>
                      <strong style={{ color: "var(--accent)" }}>
                        {t(lang, "autoPickedPrefix")}{" "}
                        {translateModelName(
                          lang,
                          String(diag.recommended_pipeline.model_id || "general"),
                          diag.recommended_pipeline.model_id === "none"
                            ? t(lang, "opticalShort")
                            : models.find((m) => m.id === diag.recommended_pipeline.model_id)?.name ||
                              String(diag.recommended_pipeline.model_id || "general")
                        )}{" "}
                        ({diag.recommended_pipeline.scale_factor ?? (diag.recommended_pipeline.model_id === "none" ? 1 : 4)}×)
                      </strong>
                      <button
                        type="button"
                        className="link-btn"
                        onClick={() => {
                          setSelectedPreset("");
                          commitOptions((prev) => ({
                            ...prev,
                            ...diag.recommended_pipeline,
                            model_id: String(diag.recommended_pipeline.model_id || "general"),
                          }));
                        }}
                      >
                        {t(lang, "customize")}
                      </button>
                    </div>
                    {diag.reasons[0] && (
                      <div style={{ marginTop: 3, color: "var(--ink-secondary)", lineHeight: 1.35 }}>
                        {translateDiagReason(lang, diag.reasons[0])}
                      </div>
                    )}
                  </div>
                )}
                {options.model_id !== "auto" && currentModel && !currentModel.installed && (
                  <p className="diag-reason" style={{ marginTop: 6, color: "var(--accent)" }}>
                    {t(lang, "notInstalledPrompt")}{" "}
                    <button className="link-btn" onClick={() => setShowModels(true)}>
                      {t(lang, "openModelManager")}
                    </button>
                  </p>
                )}
              </div>

              {(() => {
                const effectiveScale =
                  options.model_id === "auto" && diag?.recommended_pipeline
                    ? Number(
                        diag.recommended_pipeline.scale_factor ??
                          (diag.recommended_pipeline.model_id === "none" ? 1 : options.scale_factor)
                      )
                    : Number(options.scale_factor);
                return (
                  <div className="field">
                    <div className="field-label">
                      <span>{t(lang, "scaleFactor")}</span>
                      <span className="field-value tabular">
                        {options.target_width || options.target_height
                          ? `${options.target_width || "auto"} × ${options.target_height || "auto"}`
                          : `${effectiveScale}×`}
                      </span>
                    </div>
                    <div className="segmented" style={{ width: "100%" }}>
                      {[1, 2, 4, 8].map((sf) => (
                        <button
                          key={sf}
                          className={`segmented-btn tabular ${
                            !options.target_width && !options.target_height && Math.abs(effectiveScale - sf) < 0.01 ? "active" : ""
                          }`}
                          style={{ flex: 1 }}
                          onClick={() =>
                            commitOptions((prev) => ({
                              ...prev,
                              model_id:
                                prev.model_id === "auto" && diag?.recommended_pipeline
                                  ? diag.recommended_pipeline.model_id === "none" && sf > 1
                                    ? "general"
                                    : String(diag.recommended_pipeline.model_id || "general")
                                  : prev.model_id,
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
                );
              })()}

              <div style={{ display: "flex", justifyContent: "flex-end", marginBottom: 4 }}>
                <button
                  type="button"
                  className="link-btn"
                  style={{ fontSize: 11.5 }}
                  onClick={() => setShowCustomSize((v) => !v)}
                >
                  {t(lang, "sizingOptions")} {showCustomSize || options.target_width || options.target_height ? "▴" : "▾"}
                </button>
              </div>
              {(showCustomSize || options.target_width || options.target_height) && (
                <div className="field">
                  <div className="size-preset-row">
                    {[
                      { label: t(lang, "preset4k"), w: 3840, h: 2160 },
                      { label: t(lang, "presetIg"), w: 1080, h: 1350 },
                      { label: t(lang, "presetYt"), w: 1920, h: 1080 },
                      { label: t(lang, "presetSquare"), w: 2048, h: 2048 },
                      { label: t(lang, "presetPrint"), w: 2400, h: 3000 },
                    ].map((sp) => (
                      <button
                        key={sp.label}
                        type="button"
                        className="curve-chip"
                        onClick={() =>
                          commitOptions((prev) => ({
                            ...prev,
                            model_id: prev.model_id === "auto" ? "general" : prev.model_id,
                            target_width: sp.w,
                            target_height: sp.h,
                          }))
                        }
                      >
                        {sp.label}
                      </button>
                    ))}
                  </div>
                  <div className="two-col">
                    <div>
                      <div className="field-label"><span>{t(lang, "exactWidth")}</span></div>
                      <input
                        id="target-width"
                        name="target_width"
                        type="number"
                        className="num-input tabular"
                        placeholder={t(lang, "autoPlaceholder")}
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
                        placeholder={t(lang, "autoPlaceholder")}
                        value={options.target_height ?? ""}
                        onChange={(e) =>
                          updateOpt("target_height", e.target.value ? Number(e.target.value) : null)
                        }
                      />
                    </div>
                  </div>
                </div>
              )}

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

              {(currentModel?.backend === "kandinsky" || currentModel?.backend === "seedvr2") && (
                <div className="field">
                  <div className="field-label">
                    <span>{currentModel?.backend === "seedvr2" ? "Realism ↔ Fidelity" : "Creativity"}</span>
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
                desc={edgeReady || isInstalled("dejpeg") ? t(lang, "compressionRepairDesc") : t(lang, "installHintInManager")}
                checked={options.dejpeg}
                disabled={!edgeReady && !isInstalled("dejpeg") && !isInstalled("fbcnn")}
                onChange={(v) => updateOpt("dejpeg", v)}
              />

              {!edgeReady && (
                <>
              <Toggle
                title={t(lang, "blindDenoise")}
                desc={isInstalled("denoise") ? t(lang, "blindDenoiseDesc") : t(lang, "installHintInManager")}
                checked={options.scunet_denoise}
                disabled={!isInstalled("denoise")}
                onChange={(v) => updateOpt("scunet_denoise", v)}
              />

              <Toggle
                title={t(lang, "restoreFaces")}
                desc={isInstalled("face_restore") ? t(lang, "restoreFacesDesc") : t(lang, "installHintInManager")}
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
                title={t(lang, "autoDust")}
                desc={isInstalled("inpaint_lama") ? t(lang, "autoDustDesc") : t(lang, "installHintInManager")}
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
                title={t(lang, "colorizeBw")}
                desc={isInstalled("colorize") ? t(lang, "colorizeDesc") : t(lang, "installHintInManager")}
                checked={options.colorize}
                disabled={!isInstalled("colorize")}
                onChange={(v) => updateOpt("colorize", v)}
              />
              {options.colorize && (
                <div className="sub-control">
                  <div className="field-label">
                    <span>{t(lang, "colorizeVibrance")}</span>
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

            </>
            )}

            {studioTab === "optics" && (
            <>
            {/* Optical Sharpen & Deblur */}
            <section className="section">
              <div className="section-header" style={{ cursor: "pointer" }} onClick={() => setShowOptical((v) => !v)}>
                <h2 className="section-title">{t(lang, "opticalSharpen")}</h2>
                <div style={{ display: "flex", alignItems: "center", gap: 6 }}>
                  <button
                    type="button"
                    className="link-btn"
                    title={t(lang, "resetSection")}
                    aria-label={t(lang, "resetSection")}
                    onClick={(e) => {
                      e.stopPropagation();
                      commitOptions((prev) => ({
                        ...prev,
                        deblur_mode: "off",
                        sharpen_amount: 0,
                        micro_detail: 0,
                        clarity: 0,
                        edge_masking: 0.015,
                        halo_guard: 0.9,
                        denoise_luma: 0,
                        denoise_chroma: 0,
                      }));
                    }}
                  >
                    <RotateCcw size={12} />
                  </button>
                  {showOptical ? <ChevronUp size={15} color="var(--ink-secondary)" /> : <ChevronDown size={15} color="var(--ink-secondary)" />}
                </div>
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
                      <option value="auto_motion">{t(lang, "deblurAutoMotion")}</option>
                      <option value="defocus">{t(lang, "deblurDefocus")}</option>
                      <option value="motion">{t(lang, "deblurMotion")}</option>
                      <option value="ai">{t(lang, "deblurAi")}</option>
                    </select>
                  </div>
                  {(options.deblur_mode === "defocus" || options.deblur_mode === "motion") && (
                    <ResettableSlider
                      label={t(lang, "deblurRadius")}
                      value={options.deblur_radius}
                      defaultValue={1.4}
                      min={options.deblur_mode === "motion" ? 3 : 0.6}
                      max={options.deblur_mode === "motion" ? 15 : 4.0}
                      step={options.deblur_mode === "motion" ? 1 : 0.1}
                      formatValue={(v) => (options.deblur_mode === "motion" ? `${Math.round(v)} px` : `${v.toFixed(1)} σ`)}
                      onChange={(v) => updateOpt("deblur_radius", v)}
                      resetTitle={t(lang, "dblClickReset")}
                    />
                  )}
                  {options.deblur_mode === "motion" && (
                    <ResettableSlider
                      label={t(lang, "deblurAngle")}
                      value={options.deblur_angle}
                      defaultValue={0}
                      min={-90}
                      max={90}
                      step={1}
                      bipolar
                      formatValue={(v) => `${Math.round(v)}°`}
                      onChange={(v) => updateOpt("deblur_angle", v)}
                      resetTitle={t(lang, "dblClickReset")}
                    />
                  )}
                  <ResettableSlider
                    label={t(lang, "adaptiveSharpen")}
                    value={options.sharpen_amount}
                    defaultValue={0.12}
                    min={0}
                    max={1.2}
                    step={0.01}
                    formatValue={(v) => `${Math.round(v * 100)}%`}
                    onChange={(v) => updateOpt("sharpen_amount", v)}
                    resetTitle={t(lang, "dblClickReset")}
                  />
                  <ResettableSlider
                    label={t(lang, "microDetail")}
                    value={options.micro_detail}
                    defaultValue={0}
                    min={0}
                    max={1.0}
                    step={0.01}
                    formatValue={(v) => `${Math.round(v * 100)}%`}
                    onChange={(v) => updateOpt("micro_detail", v)}
                    resetTitle={t(lang, "dblClickReset")}
                  />
                  <ResettableSlider
                    label={t(lang, "clarity")}
                    value={options.clarity}
                    defaultValue={0}
                    min={0}
                    max={1.0}
                    step={0.01}
                    formatValue={(v) => `${Math.round(v * 100)}%`}
                    onChange={(v) => updateOpt("clarity", v)}
                    resetTitle={t(lang, "dblClickReset")}
                  />
                  <ResettableSlider
                    label={t(lang, "denoiseLuma")}
                    value={options.denoise_luma ?? 0}
                    defaultValue={0}
                    min={0}
                    max={1.0}
                    step={0.02}
                    formatValue={(v) => `${Math.round(v * 100)}%`}
                    onChange={(v) => updateOpt("denoise_luma", v)}
                    resetTitle={t(lang, "dblClickReset")}
                  />
                  <ResettableSlider
                    label={t(lang, "denoiseChroma")}
                    value={options.denoise_chroma ?? 0}
                    defaultValue={0}
                    min={0}
                    max={1.0}
                    step={0.02}
                    formatValue={(v) => `${Math.round(v * 100)}%`}
                    onChange={(v) => updateOpt("denoise_chroma", v)}
                    resetTitle={t(lang, "dblClickReset")}
                  />
                  <ResettableSlider
                    label={t(lang, "edgeMasking")}
                    value={options.edge_masking}
                    defaultValue={0.015}
                    min={0}
                    max={0.08}
                    step={0.002}
                    formatValue={(v) => `${Math.round(v * 1000) / 10}%`}
                    onChange={(v) => updateOpt("edge_masking", v)}
                    resetTitle={t(lang, "dblClickReset")}
                  />
                  <ResettableSlider
                    label={t(lang, "haloGuard")}
                    value={options.halo_guard}
                    defaultValue={0.9}
                    min={0}
                    max={1.0}
                    step={0.01}
                    formatValue={(v) => `${Math.round(v * 100)}%`}
                    onChange={(v) => updateOpt("halo_guard", v)}
                    resetTitle={t(lang, "dblClickReset")}
                  />
                  <ResettableSlider
                    label={t(lang, "freqSkinSmooth")}
                    value={options.freq_skin_smooth ?? 0}
                    min={0}
                    max={1.0}
                    step={0.02}
                    formatValue={(v) => `${Math.round(v * 100)}%`}
                    onChange={(v) => updateOpt("freq_skin_smooth", v)}
                    resetTitle={t(lang, "dblClickReset")}
                  />
                  <ResettableSlider
                    label={t(lang, "freqTextureGuard")}
                    value={options.freq_texture_guard ?? 0}
                    min={0}
                    max={1.0}
                    step={0.02}
                    formatValue={(v) => `${Math.round(v * 100)}%`}
                    onChange={(v) => updateOpt("freq_texture_guard", v)}
                    resetTitle={t(lang, "dblClickReset")}
                  />
                  <Toggle
                    title={t(lang, "luminanceOnly")}
                    desc={t(lang, "luminanceOnlyDesc")}
                    checked={options.luminance_only}
                    onChange={(v) => updateOpt("luminance_only", v)}
                  />
                  <Toggle
                    title={t(lang, "subjectMaskOnly")}
                    desc={t(lang, "subjectMaskDesc")}
                    checked={options.subject_mask_only}
                    onChange={(v) => updateOpt("subject_mask_only", v)}
                  />
                  {options.subject_mask_only && (
                    <div className="sub-control">
                      <div className="field-label">
                        <span>{t(lang, "subjectFeather")}</span>
                        <span className="field-value tabular">{Math.round(options.subject_feather)} px</span>
                      </div>
                      <input
                        type="range"
                        className="slider"
                        min={0}
                        max={24}
                        step={1}
                        value={options.subject_feather}
                        onChange={(e) => updateOpt("subject_feather", Number(e.target.value))}
                      />
                    </div>
                  )}
                  {edgeReady && options.model_id === "none" && (
                    <Toggle
                      title={t(lang, "livePreview")}
                      desc={t(lang, "livePreviewDesc")}
                      checked={livePreviewOn}
                      onChange={setLivePreviewOn}
                    />
                  )}
                  <div className="colormatch-box" style={{ marginTop: 10 }}>
                    <div className="field-label" style={{ marginBottom: 4 }}>
                      <span>{t(lang, "lensGeometry")}</span>
                    </div>
                    <ResettableSlider
                      label={t(lang, "lensDistortion")}
                      value={options.lens_distortion ?? 0}
                      min={-1}
                      max={1}
                      step={0.02}
                      bipolar
                      formatValue={(v) => `${Math.round(v * 100)}%`}
                      onChange={(v) => updateOpt("lens_distortion", v)}
                      resetTitle={t(lang, "dblClickReset")}
                    />
                    <ResettableSlider
                      label={t(lang, "perspectiveV")}
                      value={options.perspective_v ?? 0}
                      min={-1}
                      max={1}
                      step={0.02}
                      bipolar
                      formatValue={(v) => `${Math.round(v * 100)}%`}
                      onChange={(v) => updateOpt("perspective_v", v)}
                      resetTitle={t(lang, "dblClickReset")}
                    />
                    <button
                      type="button"
                      className="tool-btn"
                      style={{ width: "100%", justifyContent: "center", marginTop: 4, fontSize: 11.5, height: 28 }}
                      disabled={!activeItem}
                      onClick={() => {
                        if (!activeItem) return;
                        void estimateVerticalKeystoneCanvas(getImageSrc(activeItem.record)).then((val) => {
                          updateOpt("perspective_v", val);
                          showToast(`${t(lang, "autoVerticalsDone")}: ${Math.round(val * 100)}%`);
                        });
                      }}
                    >
                      <Sparkles size={12} color="var(--accent)" /> {t(lang, "autoVerticals")}
                    </button>
                  </div>
                  <div className="colormatch-box" style={{ marginTop: 8 }}>
                    <div className="field-label" style={{ marginBottom: 4 }}>
                      <span>{t(lang, "portraitPolishTitle")}</span>
                    </div>
                    <ResettableSlider
                      label={t(lang, "portraitTeeth")}
                      value={options.portrait_teeth_whiten ?? 0}
                      min={0}
                      max={1}
                      step={0.05}
                      formatValue={(v) => `${Math.round(v * 100)}%`}
                      onChange={(v) => updateOpt("portrait_teeth_whiten", v)}
                      resetTitle={t(lang, "dblClickReset")}
                    />
                    <ResettableSlider
                      label={t(lang, "portraitEyes")}
                      value={options.portrait_eye_pop ?? 0}
                      min={0}
                      max={1}
                      step={0.05}
                      formatValue={(v) => `${Math.round(v * 100)}%`}
                      onChange={(v) => updateOpt("portrait_eye_pop", v)}
                      resetTitle={t(lang, "dblClickReset")}
                    />
                    <ResettableSlider
                      label={t(lang, "portraitUnderEye")}
                      value={options.portrait_undereye_lift ?? 0}
                      min={0}
                      max={1}
                      step={0.05}
                      formatValue={(v) => `${Math.round(v * 100)}%`}
                      onChange={(v) => updateOpt("portrait_undereye_lift", v)}
                      resetTitle={t(lang, "dblClickReset")}
                    />
                    <ResettableSlider
                      label={t(lang, "portraitShine")}
                      value={options.portrait_shine_matte ?? 0}
                      min={0}
                      max={1}
                      step={0.05}
                      formatValue={(v) => `${Math.round(v * 100)}%`}
                      onChange={(v) => updateOpt("portrait_shine_matte", v)}
                      resetTitle={t(lang, "dblClickReset")}
                    />
                  </div>
                  <div className="field" style={{ marginTop: 8 }}>
                    <div className="field-label">
                      <span>{t(lang, "bgStudio")}</span>
                    </div>
                    <div className="segmented" style={{ width: "100%" }}>
                      {(
                        [
                          { id: "keep", label: t(lang, "bgKeep") },
                          { id: "remove", label: t(lang, "bgRemove") },
                          { id: "blur", label: t(lang, "bgBlur") },
                          { id: "depth_bokeh", label: t(lang, "bgDepthBokeh") },
                          { id: "solid", label: t(lang, "bgSolid") },
                        ] as const
                      ).map((bm) => (
                        <button
                          key={bm.id}
                          type="button"
                          className={`segmented-btn ${options.bg_mode === bm.id ? "active" : ""}`}
                          style={{ flex: 1, fontSize: 10.5, padding: "4px 2px" }}
                          onClick={() => updateOpt("bg_mode", bm.id)}
                        >
                          {bm.label}
                        </button>
                      ))}
                    </div>
                    {(options.subject_mask_only || options.bg_mode === "remove" || options.bg_mode === "blur" || options.bg_mode === "solid") && (
                      <div style={{ marginTop: 8 }}>
                        <div className="field-label" style={{ marginBottom: 4 }}>
                          <span>{t(lang, "cutoutEngine")}</span>
                        </div>
                        <div className="segmented" style={{ width: "100%" }}>
                          <button
                            type="button"
                            className={`segmented-btn ${(options.cutout_model ?? "fast") === "fast" ? "active" : ""}`}
                            style={{ flex: 1, fontSize: 10.5, padding: "4px 4px" }}
                            onClick={() => updateOpt("cutout_model", "fast")}
                          >
                            {t(lang, "cutoutFast")}
                          </button>
                          <button
                            type="button"
                            className={`segmented-btn ${options.cutout_model === "pro" ? "active" : ""}`}
                            style={{ flex: 1, fontSize: 10.5, padding: "4px 4px" }}
                            onClick={() => updateOpt("cutout_model", "pro")}
                          >
                            {t(lang, "cutoutPro")}
                          </button>
                        </div>
                      </div>
                    )}
                    {options.bg_mode === "depth_bokeh" && (
                      <div className="sub-control" style={{ marginTop: 6 }}>
                        <ResettableSlider
                          label={t(lang, "depthFocus")}
                          value={options.depth_focus ?? 0.75}
                          defaultValue={0.75}
                          min={0}
                          max={1}
                          step={0.01}
                          formatValue={(v) => `${Math.round(v * 100)}%`}
                          onChange={(v) => updateOpt("depth_focus", v)}
                          resetTitle={t(lang, "dblClickReset")}
                        />
                        <ResettableSlider
                          label={t(lang, "depthAperture")}
                          value={options.depth_aperture ?? 0.55}
                          defaultValue={0.55}
                          min={0}
                          max={1}
                          step={0.02}
                          formatValue={(v) => `${Math.round(v * 100)}%`}
                          onChange={(v) => updateOpt("depth_aperture", v)}
                          resetTitle={t(lang, "dblClickReset")}
                        />
                        <button
                          type="button"
                          className={`tool-btn ${toolMode === "refocus" ? "active" : ""}`}
                          style={{ width: "100%", justifyContent: "center", marginTop: 4, height: 28 }}
                          onClick={() => setToolMode(toolMode === "refocus" ? "inspect" : "refocus")}
                        >
                          <Crosshair size={13} /> {t(lang, "clickRefocus")}
                        </button>
                      </div>
                    )}
                    {options.bg_mode === "blur" && (
                      <div className="sub-control" style={{ marginTop: 6 }}>
                        <div className="field-label">
                          <span>{t(lang, "bgBlurAmount")}</span>
                          <span className="field-value tabular">{Math.round(options.bg_blur_radius)} px</span>
                        </div>
                        <input
                          type="range"
                          className="slider"
                          min={4}
                          max={40}
                          step={1}
                          value={options.bg_blur_radius}
                          onChange={(e) => updateOpt("bg_blur_radius", Number(e.target.value))}
                        />
                      </div>
                    )}
                    {options.bg_mode === "solid" && (
                      <div className="bg-swatch-row">
                        {["#ffffff", "#14161b", "#e8edf5", "#d9c7b2", "#264653"].map((hex) => (
                          <button
                            key={hex}
                            type="button"
                            className={`bg-swatch ${options.bg_color.toLowerCase() === hex ? "active" : ""}`}
                            style={{ background: hex }}
                            aria-label={`${t(lang, "bgColor")} ${hex}`}
                            onClick={() => updateOpt("bg_color", hex)}
                          />
                        ))}
                        <input
                          type="color"
                          aria-label={t(lang, "bgColor")}
                          value={options.bg_color}
                          onChange={(e) => updateOpt("bg_color", e.target.value)}
                          style={{ width: 28, height: 24, border: 0, background: "transparent", cursor: "pointer" }}
                        />
                      </div>
                    )}
                  </div>
                </>
              )}
            </section>

            </>
            )}

            {studioTab === "color" && (
            <>
            {/* Polish & Color */}
            <section className="section">
              <div className="section-header" style={{ cursor: "pointer" }} onClick={() => setShowPolish((v) => !v)}>
                <h2 className="section-title">{t(lang, "colorPolish")}</h2>
                <div style={{ display: "flex", alignItems: "center", gap: 6 }}>
                  {activeItem && (
                    <button
                      type="button"
                      className="link-btn"
                      onClick={(e) => {
                        e.stopPropagation();
                        void handleAutoTone();
                      }}
                    >
                      <Sparkles size={12} /> {t(lang, "autoTone")}
                    </button>
                  )}
                  <button
                    type="button"
                    className="link-btn"
                    title={t(lang, "resetSection")}
                    aria-label={t(lang, "resetSection")}
                    onClick={(e) => {
                      e.stopPropagation();
                      commitOptions((prev) => ({
                        ...prev,
                        temperature: 0,
                        tint: 0,
                        dehaze: 0,
                        defringe: 0,
                        exposure: 0,
                        contrast: 0,
                        shadows: 0,
                        highlights: 0,
                        vibrance: 0,
                        vignette: 0,
                        film_grain: 0,
                        split_shadow_hue: 215,
                        split_shadow_sat: 0,
                        split_highlight_hue: 38,
                        split_highlight_sat: 0,
                        tone_curve: null,
                      }));
                    }}
                  >
                    <RotateCcw size={12} />
                  </button>
                  {showPolish ? <ChevronUp size={15} color="var(--ink-secondary)" /> : <ChevronDown size={15} color="var(--ink-secondary)" />}
                </div>
              </div>
              {showPolish && (
                <>
                  <InspectorAccordion
                    title={t(lang, "accLight")}
                    open={openColorAcc.light}
                    onToggle={() => setOpenColorAcc((p) => ({ ...p, light: !p.light }))}
                    modified={
                      Math.abs(options.temperature ?? 0) > 0.005 ||
                      Math.abs(options.tint ?? 0) > 0.005 ||
                      Math.abs(options.exposure) > 0.005 ||
                      Math.abs(options.contrast) > 0.005 ||
                      Math.abs(options.shadows) > 0.005 ||
                      Math.abs(options.highlights) > 0.005 ||
                      Math.abs(options.vibrance) > 0.005 ||
                      (options.halation ?? 0) > 0.005 ||
                      (options.bloom ?? 0) > 0.005 ||
                      (options.film_grain ?? 0) > 0.005
                    }
                    resetTitle={t(lang, "resetSection")}
                    onReset={() =>
                      commitOptions((prev) => ({
                        ...prev,
                        temperature: 0, tint: 0, dehaze: 0, defringe: 0,
                        exposure: 0, contrast: 0, shadows: 0, highlights: 0,
                        vibrance: 0, vignette: 0, halation: 0, bloom: 0, film_grain: 0,
                      }))
                    }
                  >
                  <div className="field-label" style={{ marginBottom: 4 }}>
                    <span>{t(lang, "filmLooks")}</span>
                  </div>
                  <div className="film-looks-grid">
                    {(
                      [
                        {
                          label: t(lang, "lookNatural"),
                          patch: { temperature: 0, tint: 0, contrast: 0, shadows: 0, highlights: 0, vibrance: 0, vignette: 0, film_grain: 0, split_shadow_sat: 0, split_highlight_sat: 0, tone_curve: null },
                        },
                        {
                          label: t(lang, "lookPortra"),
                          patch: { temperature: 0.14, tint: -0.04, exposure: 0.05, contrast: -0.06, shadows: 0.18, highlights: -0.14, vibrance: 0.12, vignette: -0.12, film_grain: 0.14, halation: 0.08, bloom: 0.22, split_shadow_hue: 34, split_shadow_sat: 0.12, split_highlight_hue: 42, split_highlight_sat: 0.24, tone_curve: [[0, 0.04], [0.25, 0.24], [0.75, 0.78], [1, 0.96]] as [number, number][] },
                        },
                        {
                          label: t(lang, "lookKodak"),
                          patch: { temperature: 0.08, tint: 0, contrast: 0.14, shadows: 0.08, highlights: -0.12, vibrance: 0.16, vignette: -0.22, film_grain: 0.18, halation: 0.35, bloom: 0.16, split_shadow_hue: 196, split_shadow_sat: 0.36, split_highlight_hue: 36, split_highlight_sat: 0.32, tone_curve: [[0, 0.02], [0.25, 0.2], [0.5, 0.5], [0.75, 0.82], [1, 0.98]] as [number, number][] },
                        },
                        {
                          label: t(lang, "lookFuji"),
                          patch: { temperature: -0.08, tint: 0.06, contrast: 0.1, shadows: 0.14, highlights: -0.08, vibrance: 0.22, vignette: -0.08, film_grain: 0.06, split_shadow_hue: 175, split_shadow_sat: 0.18, split_highlight_hue: 52, split_highlight_sat: 0.1, tone_curve: null },
                        },
                        {
                          label: t(lang, "lookNoir"),
                          patch: { temperature: 0, tint: 0, contrast: 0.28, shadows: -0.12, highlights: 0.1, vibrance: -1, vignette: -0.35, film_grain: 0.22, split_shadow_sat: 0, split_highlight_sat: 0, tone_curve: [[0, 0], [0.22, 0.14], [0.5, 0.5], [0.78, 0.86], [1, 1]] as [number, number][] },
                        },
                        {
                          label: t(lang, "lookMatte"),
                          patch: { contrast: -0.08, shadows: 0.22, highlights: -0.18, vibrance: -0.12, vignette: -0.16, film_grain: 0.16, split_shadow_hue: 225, split_shadow_sat: 0.16, split_highlight_hue: 40, split_highlight_sat: 0.12, tone_curve: [[0, 0.09], [0.28, 0.26], [0.74, 0.74], [1, 0.93]] as [number, number][] },
                        },
                      ] as { label: string; patch: Partial<PipelineOptions> }[]
                    ).map((look) => (
                      <button
                        key={look.label}
                        type="button"
                        className="film-look-chip"
                        onClick={() => commitOptions((prev) => ({ ...prev, ...look.patch }))}
                      >
                        {look.label}
                      </button>
                    ))}
                  </div>
                  <ResettableSlider
                    label={t(lang, "temperature")}
                    value={options.temperature ?? 0}
                    min={-1}
                    max={1}
                    step={0.02}
                    bipolar
                    formatValue={(v) => `${Math.round(v * 100)}%`}
                    onChange={(v) => updateOpt("temperature", v)}
                    resetTitle={t(lang, "dblClickReset")}
                  />
                  <ResettableSlider
                    label={t(lang, "tint")}
                    value={options.tint ?? 0}
                    min={-1}
                    max={1}
                    step={0.02}
                    bipolar
                    formatValue={(v) => `${Math.round(v * 100)}%`}
                    onChange={(v) => updateOpt("tint", v)}
                    resetTitle={t(lang, "dblClickReset")}
                  />
                  <ResettableSlider
                    label={t(lang, "dehaze")}
                    value={options.dehaze ?? 0}
                    min={0}
                    max={1}
                    step={0.02}
                    formatValue={(v) => `${Math.round(v * 100)}%`}
                    onChange={(v) => updateOpt("dehaze", v)}
                    resetTitle={t(lang, "dblClickReset")}
                  />
                  <ResettableSlider
                    label={t(lang, "defringe")}
                    value={options.defringe ?? 0}
                    min={0}
                    max={1}
                    step={0.02}
                    formatValue={(v) => `${Math.round(v * 100)}%`}
                    onChange={(v) => updateOpt("defringe", v)}
                    resetTitle={t(lang, "dblClickReset")}
                  />
                  <ResettableSlider
                    label={t(lang, "colorLock")}
                    value={options.color_lock}
                    defaultValue={0.4}
                    min={0}
                    max={1}
                    step={0.05}
                    formatValue={(v) => `${Math.round(v * 100)}%`}
                    onChange={(v) => updateOpt("color_lock", v)}
                    resetTitle={t(lang, "dblClickReset")}
                  />
                  <ResettableSlider
                    label={t(lang, "filmGrain")}
                    value={options.film_grain}
                    min={0}
                    max={1}
                    step={0.02}
                    formatValue={(v) => `${Math.round(v * 100)}%`}
                    onChange={(v) => updateOpt("film_grain", v)}
                    resetTitle={t(lang, "dblClickReset")}
                  />
                  <ResettableSlider
                    label={t(lang, "exposure")}
                    value={options.exposure}
                    min={-1}
                    max={1}
                    step={0.05}
                    bipolar
                    formatValue={(v) => `${v >= 0 ? "+" : ""}${v.toFixed(2)} EV`}
                    onChange={(v) => updateOpt("exposure", v)}
                    resetTitle={t(lang, "dblClickReset")}
                  />
                  <ResettableSlider
                    label={t(lang, "contrast")}
                    value={options.contrast}
                    min={-0.6}
                    max={0.6}
                    step={0.02}
                    bipolar
                    formatValue={(v) => `${Math.round(v * 100)}%`}
                    onChange={(v) => updateOpt("contrast", v)}
                    resetTitle={t(lang, "dblClickReset")}
                  />
                  <ResettableSlider
                    label={t(lang, "shadows")}
                    value={options.shadows}
                    min={-1}
                    max={1}
                    step={0.02}
                    bipolar
                    formatValue={(v) => `${Math.round(v * 100)}%`}
                    onChange={(v) => updateOpt("shadows", v)}
                    resetTitle={t(lang, "dblClickReset")}
                  />
                  <ResettableSlider
                    label={t(lang, "highlights")}
                    value={options.highlights}
                    min={-1}
                    max={1}
                    step={0.02}
                    bipolar
                    formatValue={(v) => `${Math.round(v * 100)}%`}
                    onChange={(v) => updateOpt("highlights", v)}
                    resetTitle={t(lang, "dblClickReset")}
                  />
                  <ResettableSlider
                    label={t(lang, "vibrance")}
                    value={options.vibrance}
                    min={-1}
                    max={1}
                    step={0.02}
                    bipolar
                    formatValue={(v) => `${Math.round(v * 100)}%`}
                    onChange={(v) => updateOpt("vibrance", v)}
                    resetTitle={t(lang, "dblClickReset")}
                  />
                  <ResettableSlider
                    label={t(lang, "vignette")}
                    value={options.vignette ?? 0}
                    min={-1}
                    max={1}
                    step={0.02}
                    bipolar
                    formatValue={(v) => `${Math.round(v * 100)}%`}
                    onChange={(v) => updateOpt("vignette", v)}
                    resetTitle={t(lang, "dblClickReset")}
                  />
                  <ResettableSlider
                    label={t(lang, "halation")}
                    value={options.halation ?? 0}
                    min={0}
                    max={1}
                    step={0.02}
                    formatValue={(v) => `${Math.round(v * 100)}%`}
                    onChange={(v) => updateOpt("halation", v)}
                    resetTitle={t(lang, "dblClickReset")}
                  />
                  <ResettableSlider
                    label={t(lang, "bloom")}
                    value={options.bloom ?? 0}
                    min={0}
                    max={1}
                    step={0.02}
                    formatValue={(v) => `${Math.round(v * 100)}%`}
                    onChange={(v) => updateOpt("bloom", v)}
                    resetTitle={t(lang, "dblClickReset")}
                  />
                  </InspectorAccordion>
                  <InspectorAccordion
                    title={t(lang, "accWheels")}
                    open={openColorAcc.wheels}
                    onToggle={() => setOpenColorAcc((p) => ({ ...p, wheels: !p.wheels }))}
                    modified={[options.wheel_lift, options.wheel_gamma, options.wheel_gain].some((wh) => wh && (Math.abs(wh[1] ?? 0) > 0.004 || Math.abs(wh[2] ?? 0) > 0.004))}
                    resetTitle={t(lang, "resetWheels")}
                    onReset={() => commitOptions((prev) => ({ ...prev, wheel_lift: [0, 0, 0], wheel_gamma: [0, 0, 0], wheel_gain: [0, 0, 0] }))}
                  >
                  <ColorWheelsPanel
                    lang={lang}
                    lift={options.wheel_lift ?? [0, 0, 0]}
                    gamma={options.wheel_gamma ?? [0, 0, 0]}
                    gain={options.wheel_gain ?? [0, 0, 0]}
                    onChange={(which, next) =>
                      updateOpt(
                        which === "lift" ? "wheel_lift" : which === "gamma" ? "wheel_gamma" : "wheel_gain",
                        next
                      )
                    }
                    onResetAll={() =>
                      commitOptions((prev) => ({
                        ...prev,
                        wheel_lift: [0, 0, 0],
                        wheel_gamma: [0, 0, 0],
                        wheel_gain: [0, 0, 0],
                      }))
                    }
                  />
                  </InspectorAccordion>
                  <InspectorAccordion
                    title={t(lang, "accLocalMasks")}
                    open={openColorAcc.localMasks}
                    onToggle={() => setOpenColorAcc((p) => ({ ...p, localMasks: !p.localMasks }))}
                    modified={Boolean(options.local_masks?.some((m) => m.enabled))}
                    resetTitle={t(lang, "resetSection")}
                    onReset={() => {
                      updateOpt("local_masks", []);
                      setActiveMaskId(null);
                      if (toolMode === "local_mask") setToolMode("inspect");
                    }}
                  >
                  <div className="colormatch-box" style={{ marginBottom: 0 }}>
                    <div className="field-label" style={{ marginBottom: 4 }}>
                      <span>{t(lang, "localMasksTitle")}</span>
                      <div style={{ display: "flex", gap: 6 }}>
                        <button
                          type="button"
                          className="link-btn"
                          style={{ fontSize: 11 }}
                          onClick={() => {
                            const id = `lm_${Date.now().toString(36)}`;
                            const created: LocalMask = {
                              id,
                              kind: "radial",
                              enabled: true,
                              invert: false,
                              x: 0.5,
                              y: 0.5,
                              rx: 0.28,
                              ry: 0.28,
                              angle: 0,
                              feather: 0.55,
                              exposure: 0.45,
                              contrast: 0,
                              highlights: 0,
                              shadows: 0,
                              temperature: 0,
                              saturation: 0,
                            };
                            commitOptions((prev) => ({ ...prev, local_masks: [...(prev.local_masks ?? []).slice(-3), created] }));
                            setActiveMaskId(id);
                            setToolMode("local_mask");
                          }}
                        >
                          {t(lang, "addRadialMask")}
                        </button>
                        <button
                          type="button"
                          className="link-btn"
                          style={{ fontSize: 11 }}
                          onClick={() => {
                            const id = `lm_${Date.now().toString(36)}`;
                            const created: LocalMask = {
                              id,
                              kind: "linear",
                              enabled: true,
                              invert: false,
                              x: 0.5,
                              y: 0.05,
                              rx: 0.5,
                              ry: 0.55,
                              angle: 0,
                              feather: 0.6,
                              exposure: -0.65,
                              contrast: 0,
                              highlights: 0,
                              shadows: 0,
                              temperature: 0,
                              saturation: 0,
                            };
                            commitOptions((prev) => ({ ...prev, local_masks: [...(prev.local_masks ?? []).slice(-3), created] }));
                            setActiveMaskId(id);
                            setToolMode("local_mask");
                          }}
                        >
                          {t(lang, "addLinearMask")}
                        </button>
                      </div>
                    </div>
                    {(options.local_masks ?? []).length > 0 && (() => {
                      const list = options.local_masks ?? [];
                      const sel = list.find((m) => m.id === activeMaskId) ?? list[0];
                      const patchMask = (patch: Partial<LocalMask>) =>
                        updateOpt(
                          "local_masks",
                          list.map((m) => (m.id === sel.id ? { ...m, ...patch } : m))
                        );
                      return (
                        <>
                          <div className="local-mask-chip-row">
                            {list.map((m, idx) => (
                              <button
                                key={m.id}
                                type="button"
                                className={`lut-chip ${sel.id === m.id ? "active" : ""}`}
                                onClick={() => {
                                  setActiveMaskId(m.id);
                                  setToolMode("local_mask");
                                }}
                              >
                                {m.kind === "radial" ? "○" : "▤"} {idx + 1}
                              </button>
                            ))}
                            <button
                              type="button"
                              className="lut-chip"
                              onClick={() => patchMask({ invert: !sel.invert })}
                            >
                              {t(lang, "maskInvert")} {sel.invert ? "✓" : ""}
                            </button>
                            <button
                              type="button"
                              className="lut-chip"
                              style={{ color: "var(--danger)" }}
                              onClick={() => {
                                const rest = list.filter((m) => m.id !== sel.id);
                                updateOpt("local_masks", rest);
                                setActiveMaskId(rest[0]?.id ?? null);
                                if (!rest.length && toolMode === "local_mask") setToolMode("inspect");
                              }}
                            >
                              ×
                            </button>
                          </div>
                          <ResettableSlider
                            label={t(lang, "exposure")}
                            value={sel.exposure}
                            min={-1.5}
                            max={1.5}
                            step={0.05}
                            bipolar
                            formatValue={(v) => `${v >= 0 ? "+" : ""}${v.toFixed(2)}`}
                            onChange={(v) => patchMask({ exposure: v })}
                            resetTitle={t(lang, "dblClickReset")}
                          />
                          <ResettableSlider
                            label={t(lang, "maskTemp")}
                            value={sel.temperature}
                            min={-1}
                            max={1}
                            step={0.05}
                            bipolar
                            formatValue={(v) => `${Math.round(v * 100)}`}
                            onChange={(v) => patchMask({ temperature: v })}
                            resetTitle={t(lang, "dblClickReset")}
                          />
                          <ResettableSlider
                            label={t(lang, "maskFeather")}
                            value={sel.feather}
                            min={0.05}
                            max={1}
                            step={0.05}
                            formatValue={(v) => `${Math.round(v * 100)}%`}
                            onChange={(v) => patchMask({ feather: v })}
                            resetTitle={t(lang, "dblClickReset")}
                          />
                          <ResettableSlider
                            label={t(lang, "maskSat")}
                            value={sel.saturation}
                            min={-1}
                            max={1}
                            step={0.05}
                            bipolar
                            formatValue={(v) => `${Math.round(v * 100)}%`}
                            onChange={(v) => patchMask({ saturation: v })}
                            resetTitle={t(lang, "dblClickReset")}
                          />
                        </>
                      );
                    })()}
                  </div>
                  </InspectorAccordion>
                  <InspectorAccordion
                    title={t(lang, "splitToning")}
                    open={openColorAcc.splitTone}
                    onToggle={() => setOpenColorAcc((p) => ({ ...p, splitTone: !p.splitTone }))}
                    modified={(options.split_shadow_sat ?? 0) > 0.005 || (options.split_highlight_sat ?? 0) > 0.005}
                    resetTitle={t(lang, "resetSection")}
                    onReset={() => commitOptions((prev) => ({ ...prev, split_shadow_sat: 0, split_highlight_sat: 0 }))}
                  >
                  <div className="split-tone-box">
                    <div className="field-label" style={{ marginBottom: 2 }}>
                      <span>{t(lang, "splitToning")}</span>
                    </div>
                    <div className="split-tone-row">
                      <div className="split-tone-head">
                        <span>
                          <span className="split-hue-dot" style={{ background: `hsl(${options.split_shadow_hue ?? 215}, 90%, 58%)` }} />
                          {t(lang, "splitShadow")}
                        </span>
                        <span className="tabular">{Math.round(options.split_shadow_hue ?? 215)}° · {Math.round((options.split_shadow_sat ?? 0) * 100)}%</span>
                      </div>
                      <input
                        type="range"
                        className="hue-slider"
                        aria-label={`${t(lang, "splitShadow")} ${t(lang, "hueLabel")}`}
                        min={0}
                        max={360}
                        step={1}
                        value={options.split_shadow_hue ?? 215}
                        onChange={(e) => updateOpt("split_shadow_hue", Number(e.target.value))}
                      />
                      <input
                        type="range"
                        className="slider"
                        aria-label={t(lang, "splitShadow")}
                        min={0}
                        max={1}
                        step={0.02}
                        value={options.split_shadow_sat ?? 0}
                        onChange={(e) => updateOpt("split_shadow_sat", Number(e.target.value))}
                      />
                    </div>
                    <div className="split-tone-row">
                      <div className="split-tone-head">
                        <span>
                          <span className="split-hue-dot" style={{ background: `hsl(${options.split_highlight_hue ?? 38}, 92%, 60%)` }} />
                          {t(lang, "splitHighlight")}
                        </span>
                        <span className="tabular">{Math.round(options.split_highlight_hue ?? 38)}° · {Math.round((options.split_highlight_sat ?? 0) * 100)}%</span>
                      </div>
                      <input
                        type="range"
                        className="hue-slider"
                        aria-label={`${t(lang, "splitHighlight")} ${t(lang, "hueLabel")}`}
                        min={0}
                        max={360}
                        step={1}
                        value={options.split_highlight_hue ?? 38}
                        onChange={(e) => updateOpt("split_highlight_hue", Number(e.target.value))}
                      />
                      <input
                        type="range"
                        className="slider"
                        aria-label={t(lang, "splitHighlight")}
                        min={0}
                        max={1}
                        step={0.02}
                        value={options.split_highlight_sat ?? 0}
                        onChange={(e) => updateOpt("split_highlight_sat", Number(e.target.value))}
                      />
                    </div>
                  </div>
                  </InspectorAccordion>
                  <InspectorAccordion
                    title={t(lang, "accCurvesLut")}
                    open={openColorAcc.curvesLut}
                    onToggle={() => setOpenColorAcc((p) => ({ ...p, curvesLut: !p.curvesLut }))}
                    modified={
                      Boolean((options.tone_curve && options.tone_curve.length >= 2) ||
                        (options.tone_curve_r && options.tone_curve_r.length >= 2) ||
                        (options.tone_curve_g && options.tone_curve_g.length >= 2) ||
                        (options.tone_curve_b && options.tone_curve_b.length >= 2)) ||
                      Boolean(options.lut3d)
                    }
                  >
                  <ToneCurvePanel
                    lang={lang}
                    points={options.tone_curve}
                    pointsR={options.tone_curve_r}
                    pointsG={options.tone_curve_g}
                    pointsB={options.tone_curve_b}
                    onChange={(pts) => updateOpt("tone_curve", pts)}
                    onChangeChannel={(ch, pts) => {
                      const key = ch === "r" ? "tone_curve_r" : ch === "g" ? "tone_curve_g" : ch === "b" ? "tone_curve_b" : "tone_curve";
                      updateOpt(key, pts);
                    }}
                  />
                  <div className="colormatch-box" style={{ marginTop: 8, marginBottom: 8 }}>
                    <div className="field-label" style={{ marginBottom: options.lut3d ? 4 : 0 }}>
                      <span>{t(lang, "lut3dTitle")}</span>
                      <div style={{ display: "flex", gap: 6 }}>
                        <button
                          type="button"
                          className="link-btn"
                          style={{ fontSize: 11 }}
                          onClick={() => lutInputRef.current?.click()}
                        >
                          {t(lang, "loadCubeLut")}
                        </button>
                        {options.lut3d && (
                          <button
                            type="button"
                            className="link-btn"
                            style={{ fontSize: 11, color: "var(--ink-muted)" }}
                            onClick={() => commitOptions((prev) => ({ ...prev, lut3d: null, lut_strength: 0 }))}
                          >
                            {t(lang, "colorMatchClear")}
                          </button>
                        )}
                      </div>
                    </div>
                    <div className="field-label" style={{ marginTop: 4, marginBottom: 2, fontSize: 10.5, color: "var(--ink-muted)" }}>
                      <span>{t(lang, "studioLutsLabel")}</span>
                    </div>
                    <div className="lut-chip-row">
                      {BUILTIN_STUDIO_LUTS.map((spec) => {
                        const isAct = options.lut3d?.name === spec.name;
                        return (
                          <button
                            key={spec.id}
                            type="button"
                            className={`lut-chip ${isAct ? "active" : ""}`}
                            onClick={() => {
                              const built = getBuiltinStudioLut(spec.id);
                              if (!built) return;
                              commitOptions((prev) => ({
                                ...prev,
                                lut3d: built,
                                lut_strength: prev.lut_strength > 0.05 ? prev.lut_strength : 0.78,
                              }));
                            }}
                          >
                            {lang === "zh" ? spec.nameZh : spec.name}
                          </button>
                        );
                      })}
                    </div>
                    {options.lut3d && (
                      <>
                        <div style={{ fontSize: 11, color: "var(--accent)", marginBottom: 4 }}>
                          {(lang === "zh" ? BUILTIN_STUDIO_LUTS.find((s) => s.name === options.lut3d?.name)?.nameZh : options.lut3d.name) || options.lut3d.name} ({options.lut3d.size}³)
                        </div>
                        <ResettableSlider
                          label={t(lang, "lutStrength")}
                          value={options.lut_strength ?? 0}
                          min={0}
                          max={1}
                          step={0.02}
                          formatValue={(v) => `${Math.round(v * 100)}%`}
                          onChange={(v) => updateOpt("lut_strength", v)}
                          resetTitle={t(lang, "dblClickReset")}
                        />
                      </>
                    )}
                  </div>
                  </InspectorAccordion>
                  <InspectorAccordion
                    title={t(lang, "accAdvancedColor")}
                    open={openColorAcc.advanced}
                    onToggle={() => setOpenColorAcc((p) => ({ ...p, advanced: !p.advanced }))}
                    modified={Boolean(options.hsl_adjust?.some((v) => Math.abs(v) > 0.005)) || (options.relight_strength ?? 0) > 0.005 || Boolean(options.color_match_profile)}
                  >
                  <HslMixerPanel
                    lang={lang}
                    values={options.hsl_adjust ?? null}
                    onChange={(next) => updateOpt("hsl_adjust", next)}
                  />
                  <RelightOrb
                    lang={lang}
                    strength={options.relight_strength ?? 0}
                    lx={options.relight_x ?? 0.45}
                    ly={options.relight_y ?? -0.45}
                    warmth={options.relight_warmth ?? 0.25}
                    mode={options.relight_mode ?? "studio"}
                    edgeMode={edgeReady}
                    onChange={(patch) => commitOptions((prev) => ({ ...prev, ...patch }))}
                  />
                  <div className="colormatch-box">
                    <div className="field-label" style={{ marginBottom: 6 }}>
                      <span>{t(lang, "colorMatch")}</span>
                      <div style={{ display: "flex", gap: 6 }}>
                        <button
                          type="button"
                          className="link-btn"
                          style={{ fontSize: 11 }}
                          onClick={() => colorMatchInputRef.current?.click()}
                        >
                          {t(lang, "colorMatchPick")}
                        </button>
                        {options.color_match_profile && (
                          <button
                            type="button"
                            className="link-btn"
                            style={{ fontSize: 11, color: "var(--ink-muted)" }}
                            onClick={() => commitOptions((prev) => ({ ...prev, color_match_profile: null, color_match_strength: 0 }))}
                          >
                            {t(lang, "colorMatchClear")}
                          </button>
                        )}
                      </div>
                    </div>
                    {options.color_match_profile && (
                      <>
                        <div style={{ fontSize: 11, color: "var(--accent)", marginBottom: 4 }}>
                          {options.color_match_profile.name}
                        </div>
                        <ResettableSlider
                          label={t(lang, "colorMatchStrength")}
                          value={options.color_match_strength ?? 0}
                          min={0}
                          max={1}
                          step={0.02}
                          formatValue={(v) => `${Math.round(v * 100)}%`}
                          onChange={(v) => updateOpt("color_match_strength", v)}
                          resetTitle={t(lang, "dblClickReset")}
                        />
                      </>
                    )}
                    {items.length >= 2 && (
                      <div style={{ display: "flex", flexWrap: "wrap", gap: 4, marginTop: 4 }}>
                        {items
                          .filter((it) => it.record.id !== activeId)
                          .slice(0, 4)
                          .map((it) => (
                            <button
                              key={it.record.id}
                              type="button"
                              className="curve-chip"
                              onClick={() => {
                                const im = new Image();
                                im.crossOrigin = "anonymous";
                                im.onload = () => {
                                  const prof = computeCanvasLabProfile(im, it.record.name.replace(/\.[^.]+$/, ""));
                                  commitOptions((prev) => ({ ...prev, color_match_profile: prof, color_match_strength: 0.7 }));
                                };
                                im.src = getImageSrc(it.record);
                              }}
                            >
                              {it.record.name.slice(0, 12)}
                            </button>
                          ))}
                      </div>
                    )}
                  </div>
                  </InspectorAccordion>
                </>
              )}
            </section>
            </>
            )}

            {studioTab === "export" && (
              <section className="section export-tab-card">
                <div className="section-header">
                  <h2 className="section-title">{t(lang, "exportLabel")}</h2>
                  {res && (
                    <span className="field-value tabular">
                      {estimateExportSizeLabel(res.output_size[0], res.output_size[1], exportFmt, exportQuality)}
                    </span>
                  )}
                </div>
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
                    <option value="psd">PSD (Layered)</option>
                    <option value="tiff">TIFF (LZW)</option>
                    <option value="tiff16">TIFF (16-bit)</option>
                  </select>
                  <input
                    type="number"
                    className="num-input tabular"
                    min={50}
                    max={100}
                    value={exportQuality}
                    onChange={(e) => setExportQuality(Number(e.target.value))}
                    disabled={exportFmt === "png" || exportFmt === "png16" || exportFmt === "tiff" || exportFmt === "tiff16" || exportFmt === "psd"}
                  />
                </div>
                <Toggle title={t(lang, "keepExif")} checked={preserveExif} onChange={setPreserveExif} />
                {!preserveExif && (
                  <div className="privacy-badge">✓ {t(lang, "privacyScrubOn")}</div>
                )}
                <Toggle title={t(lang, "keepMtime")} checked={preserveMtime} onChange={setPreserveMtime} />
                <Toggle title={t(lang, "cmykSoftProof")} checked={softProofCmyk} onChange={setSoftProofCmyk} />

                <div className="colormatch-box">
                  <div className="field-label" style={{ marginBottom: 4 }}>
                    <span>{t(lang, "watermarkTitle")}</span>
                  </div>
                  <div className="two-col field" style={{ marginBottom: wmText.trim() ? 6 : 0 }}>
                    <input
                      type="text"
                      className="num-input"
                      placeholder={t(lang, "watermarkText")}
                      value={wmText}
                      onChange={(e) => setWmText(e.target.value)}
                    />
                    <select
                      className="select-input"
                      aria-label={t(lang, "watermarkPos")}
                      value={wmPosition}
                      onChange={(e) => setWmPosition(e.target.value as WatermarkOptions["position"])}
                    >
                      <option value="bottom-right">↘</option>
                      <option value="bottom-left">↙</option>
                      <option value="center">◎</option>
                      <option value="tiled">⊞</option>
                    </select>
                  </div>
                  {wmText.trim() && (
                    <ResettableSlider
                      label={t(lang, "watermarkOpacity")}
                      value={wmOpacity}
                      min={0.05}
                      max={1}
                      step={0.05}
                      formatValue={(v) => `${Math.round(v * 100)}%`}
                      onChange={setWmOpacity}
                      resetTitle={t(lang, "dblClickReset")}
                    />
                  )}
                  <div className="field-label" style={{ marginTop: 6, marginBottom: 2 }}>
                    <span>{t(lang, "targetKbLabel")}</span>
                  </div>
                  <input
                    type="number"
                    className="num-input tabular"
                    min={0}
                    max={25000}
                    step={10}
                    value={targetKb}
                    disabled={exportFmt !== "jpg" && exportFmt !== "webp"}
                    onChange={(e) => setTargetKb(Math.max(0, Number(e.target.value) || 0))}
                  />
                </div>

                <div className="colormatch-box">
                  <div className="field-label" style={{ marginBottom: 6 }}>
                    <span>{t(lang, "galleryFrame")}</span>
                  </div>
                  <div className="segmented" style={{ width: "100%", marginBottom: exportFrame !== "none" ? 8 : 0 }}>
                    {(
                      [
                        { id: "none", label: t(lang, "frameNone") },
                        { id: "white", label: t(lang, "frameWhite") },
                        { id: "dark", label: t(lang, "frameDark") },
                        { id: "polaroid", label: t(lang, "framePolaroid") },
                      ] as const
                    ).map((fr) => (
                      <button
                        key={fr.id}
                        type="button"
                        className={`segmented-btn ${exportFrame === fr.id ? "active" : ""}`}
                        style={{ flex: 1, fontSize: 11, padding: "4px 2px" }}
                        onClick={() => setExportFrame(fr.id)}
                      >
                        {fr.label}
                      </button>
                    ))}
                  </div>
                  {exportFrame !== "none" && (
                    <div className="field" style={{ marginBottom: 0 }}>
                      {activeItem && (
                        <div
                          className={`frame-live-preview frame-${exportFrame}`}
                        >
                          <img
                            src={livePreviewUrl || res?.result_url || getImageSrc(activeItem.record)}
                            alt="Framed preview"
                          />
                          {exportCaption.trim() && (
                            <span className="frame-live-caption">{exportCaption.trim()}</span>
                          )}
                        </div>
                      )}
                      <div className="field-label"><span>{t(lang, "frameCaption")}</span></div>
                      <input
                        type="text"
                        className="num-input"
                        placeholder={t(lang, "frameCaptionPlaceholder")}
                        value={exportCaption}
                        onChange={(e) => setExportCaption(e.target.value)}
                      />
                    </div>
                  )}
                </div>

                <button
                  type="button"
                  className="tool-btn"
                  style={{ width: "100%", justifyContent: "center" }}
                  onClick={handleExportCubeLut}
                >
                  <Download size={14} /> {t(lang, "exportCubeLut")}
                </button>
                <button
                  type="button"
                  className="tool-btn"
                  style={{ width: "100%", justifyContent: "center" }}
                  onClick={() => {
                    setStudioToolsTab("product");
                    setShowStudioTools(true);
                  }}
                >
                  <Sparkles size={14} color="var(--accent)" /> {t(lang, "studioToolsTitle")}
                </button>
                {items.length >= 1 && (
                  <button
                    type="button"
                    className="tool-btn"
                    style={{ width: "100%", justifyContent: "center" }}
                    onClick={() => {
                      void buildContactSheetCanvas(
                        items.map((it) => ({
                          name: it.record.name,
                          width: it.record.width,
                          height: it.record.height,
                          src: it.result?.result_url || getImageSrc(it.record),
                        }))
                      ).then((cv) => {
                        cv.toBlob((blob) => {
                          if (!blob) return;
                          const url = URL.createObjectURL(blob);
                          const a = document.createElement("a");
                          a.href = url;
                          a.download = `fovara_contact_sheet_${items.length}.png`;
                          document.body.appendChild(a);
                          a.click();
                          a.remove();
                          URL.revokeObjectURL(url);
                        }, "image/png");
                      });
                    }}
                  >
                    <LayoutGrid size={14} /> {t(lang, "exportContactSheet")}
                  </button>
                )}

                {res && (
                  <button
                    type="button"
                    className="tool-btn"
                    style={{ width: "100%", justifyContent: "center" }}
                    onClick={handleExportSplitCard}
                  >
                    <ImageIcon size={14} /> {t(lang, "exportSplitCard")}
                  </button>
                )}
                {items.length >= 1 && (
                  <button
                    type="button"
                    className="tool-btn"
                    style={{ width: "100%", justifyContent: "center" }}
                    disabled={isRunning}
                    onClick={handleBatchAll}
                  >
                    <Download size={14} /> {edgeReady ? t(lang, "exportZip") : t(lang, "exportAll")} ({items.length})
                  </button>
                )}
                <div className="recipe-io-row">
                  <button
                    type="button"
                    className="tool-btn"
                    style={{ justifyContent: "center", fontSize: 11 }}
                    onClick={() => {
                      void navigator.clipboard?.writeText(JSON.stringify(options, null, 2));
                      showToast(t(lang, "recipeCopied"));
                    }}
                  >
                    {t(lang, "copyRecipe")}
                  </button>
                  <button
                    type="button"
                    className="tool-btn"
                    style={{ justifyContent: "center", fontSize: 11 }}
                    onClick={() => {
                      const raw = window.prompt(t(lang, "pasteRecipe"));
                      if (!raw) return;
                      try {
                        const parsed = JSON.parse(raw);
                        if (parsed && typeof parsed === "object" && !Array.isArray(parsed)) {
                          commitOptions((prev) => ({ ...prev, ...parsed }));
                          showToast(t(lang, "recipeImported"));
                        } else {
                          showToast(t(lang, "recipeInvalid"));
                        }
                      } catch {
                        showToast(t(lang, "recipeInvalid"));
                      }
                    }}
                  >
                    {t(lang, "pasteRecipe")}
                  </button>
                </div>
              </section>
            )}
          </div>

          <div className="inspector-footer">
            {bridgeNoteKey && (
              <div style={{ fontSize: 11.5, color: "var(--success)", padding: "4px 6px", borderRadius: 5, background: "rgba(70,181,124,0.1)" }}>
                {t(lang, bridgeNoteKey.key)}
                {bridgeNoteKey.count ? ` (${bridgeNoteKey.count})` : ""}
              </div>
            )}
            {errorMsg && <div className="error-banner">{errorMsg}</div>}
            {isRunning ? (
              <button
                className="primary-btn danger-btn"
                onClick={() => {
                  if (activeJob) void api.cancelJob(activeJob.id).catch(() => {});
                  setActiveJob(null);
                }}
              >
                {t(lang, "cancelProcessing")}
              </button>
            ) : (() => {
              const curSig = JSON.stringify(options);
              const upToDate = Boolean(res) && Boolean(lastRenderedSig) && curSig === lastRenderedSig;
              if (upToDate) {
                return (
                  <>
                    <button className="primary-btn" onClick={handleExport}>
                      <Download size={15} /> {t(lang, "exportLabel")} {exportFmt.toUpperCase()}
                    </button>
                    <div style={{ display: "flex", gap: 6 }}>
                      <button className="tool-btn" style={{ flex: 1, justifyContent: "center" }} onClick={() => void handleEnhance()}>
                        <Play size={13} /> {t(lang, "reEnhance")}
                      </button>
                      <button className="tool-btn" onClick={handleCopyPng} title={`${t(lang, "copyPng")} PNG (Ctrl+Shift+C)`}>
                        {copiedPng ? <Check size={14} color="var(--success)" /> : <Copy size={14} />}
                        {copiedPng ? t(lang, "copiedPng") : t(lang, "copyPng")}
                      </button>
                      <button className="tool-btn" onClick={() => setStudioTab("export")} title={t(lang, "tipExportOptions")}>
                        {t(lang, "options")}
                      </button>
                    </div>
                  </>
                );
              }
              return (
                <>
                  <button
                    className="primary-btn"
                    disabled={!activeItem}
                    onClick={() => void handleEnhance()}
                  >
                    <Play size={15} /> {options.model_id === "none" ? t(lang, "applyOpticalGrade") : t(lang, "enhanceImage")}
                  </button>
                  {res && (
                    <div style={{ display: "flex", gap: 6 }}>
                      <button className="tool-btn" style={{ flex: 1, justifyContent: "center" }} onClick={handleExport}>
                        <Download size={14} /> {t(lang, "exportLabel")} {exportFmt.toUpperCase()}
                      </button>
                      <button
                        className="tool-btn"
                        onClick={handleCopyPng}
                        title={`${t(lang, "copyPng")} PNG (Ctrl+Shift+C)`}
                      >
                        {copiedPng ? <Check size={14} color="var(--success)" /> : <Copy size={14} />}
                        {copiedPng ? t(lang, "copiedPng") : t(lang, "copyPng")}
                      </button>
                      <button
                        className="tool-btn"
                        onClick={() => setStudioTab("export")}
                        title={t(lang, "tipExportOptions")}
                      >
                        {t(lang, "options")}
                      </button>
                    </div>
                  )}
                </>
              );
            })()}
          </div>
        </aside>
        )}
      </main>

      {/* Bottom Batch Filmstrip (auto-compact when 1 image) */}
      {items.length > 0 && (
        <footer className={`filmstrip ${items.length === 1 ? "compact" : ""}`}>
          <div className="filmstrip-controls">
            <span className="tabular" style={{ fontSize: 11.5, color: "var(--ink-secondary)" }}>
              {t(lang, "queue")} ({items.length})
            </span>
            <div style={{ display: "flex", gap: 8, alignItems: "center" }}>
              <button
                className="link-btn"
                disabled={isRunning || items.length < 1}
                style={{ opacity: items.length < 1 ? 0.4 : 1 }}
                onClick={handleBatchAll}
              >
                {edgeReady ? t(lang, "exportZip") : t(lang, "exportAll")}
              </button>
              {items.length >= 2 && (
                <>
                  <button
                    className="link-btn"
                    style={{ color: "var(--success)" }}
                    disabled={cullBusy}
                    onClick={() => {
                      setCullBusy(true);
                      void cullQueueEntries(items.map((it) => ({ id: it.record.id, url: getImageSrc(it.record) })))
                        .then((scores) => {
                          setCullMap(scores);
                          const picks = Object.values(scores).filter((s) => s.verdict === "pick").length;
                          showToast(`${t(lang, "autoCullDone")}: ${picks}/${items.length}`);
                        })
                        .finally(() => setCullBusy(false));
                    }}
                  >
                    {cullBusy ? "..." : t(lang, "autoCullBtn")}
                  </button>
                  {Object.keys(cullMap).length > 0 && (
                    <button
                      className="link-btn"
                      style={{ color: "var(--accent)" }}
                      onClick={() => {
                        const keeperIds = items.filter((it) => cullMap[it.record.id]?.verdict === "pick").map((it) => it.record.id);
                        if (!keeperIds.length) return;
                        void api.runEdgeBatchZip(keeperIds, options, exportFmt, exportQuality).then(({ blob, filename }) => {
                          const url = URL.createObjectURL(blob);
                          const a = document.createElement("a");
                          a.href = url;
                          a.download = filename;
                          document.body.appendChild(a);
                          a.click();
                          a.remove();
                          URL.revokeObjectURL(url);
                        });
                      }}
                    >
                      {t(lang, "exportKeepers")}
                    </button>
                  )}
                  <button className="link-btn" style={{ color: "var(--accent)" }} onClick={handleMatchAllToHero}>
                    {t(lang, "matchAllHero")}
                  </button>
                  <button className="link-btn" style={{ color: "var(--ink-secondary)" }} onClick={handleSyncAll}>
                    {t(lang, "syncAll")}
                  </button>
                </>
              )}
            </div>
          </div>
          {items.map((it) => {
            const cull = cullMap[it.record.id];
            return (
            <div key={it.record.id} className="film-item-wrap">
              <button
                className={`film-item ${it.record.id === activeId ? "active" : ""}`}
                onClick={() => handleSelectQueueItem(it.record.id)}
                title={it.record.name}
              >
                <img src={getThumbSrc(it.record)} alt={it.record.name} />
                {it.status !== "idle" && <span className={`film-dot ${it.status}`} />}
                {cull && (
                  <span className={`cull-badge ${cull.verdict}`}>
                    {cull.verdict === "pick" ? `★${Math.round(cull.sharpnessScore)}` : cull.verdict === "dup" ? "Dup" : "Soft"}
                  </span>
                )}
              </button>
              <button
                type="button"
                className="film-remove"
                aria-label={t(lang, "removeItem")}
                onClick={(e) => {
                  e.stopPropagation();
                  handleRemoveItem(it.record.id);
                }}
              >
                ×
              </button>
            </div>
            );
          })}
          {samples.length > 0 && (
            <button
              type="button"
              className="film-add-btn"
              onClick={() => setShowSamplesMenu((v) => !v)}
              title={t(lang, "samplesTitle")}
              aria-label={t(lang, "samplesTitle")}
            >
              <Plus size={16} />
            </button>
          )}
        </footer>
      )}

      {/* Lazy-Loaded Modals */}
      <Suspense fallback={null}>
        {showArena && activeItem && (
          <ArenaModal
            lang={lang}
            imageId={activeItem.record.id}
            models={models}
            recommendedModelId={String(activeItem.diagnostics?.recommended_pipeline?.model_id || "")}
            scaleFactor={options.scale_factor}
            crop={options.crop}
            dejpeg={options.dejpeg}
            colorLock={options.color_lock}
            onUseWinner={(mid) => updateOpt("model_id", mid)}
            onClose={() => setShowArena(false)}
          />
        )}

      {/* Command Palette (Ctrl+K) */}
      {showCmdPalette && (
        <CommandPalette
          lang={lang}
          onClose={() => setShowCmdPalette(false)}
          commands={(() => {
            const list: CommandItem[] = [];
            if (activeItem) {
              list.push({ id: "enhance", group: t(lang, "enhanceImage"), label: t(lang, "enhanceImage"), run: () => void handleEnhance() });
              list.push({ id: "auto-tone", group: t(lang, "colorPolish"), label: t(lang, "autoTone"), run: () => void handleAutoTone() });
              list.push({ id: "bg-rm", group: t(lang, "bgStudio"), label: t(lang, "bgRemove"), run: () => updateOpt("bg_mode", "remove") });
              list.push({ id: "bg-blur", group: t(lang, "bgStudio"), label: t(lang, "bgBlur"), run: () => updateOpt("bg_mode", "blur") });
              list.push({ id: "snap", group: t(lang, "snapshots"), label: t(lang, "saveSnapshot"), run: handleSaveSnapshot });
              if (edgeReady) {
                list.push({ id: "auto-level", group: t(lang, "crop"), label: t(lang, "autoLevel"), run: () => void handleAutoLevel() });
              }
              if (items.length >= 2) {
                list.push({ id: "match-all-hero", group: t(lang, "queue"), label: t(lang, "matchAllHero"), run: handleMatchAllToHero });
                list.push({ id: "sync-all", group: t(lang, "queue"), label: t(lang, "syncAll"), run: handleSyncAll });
              }
              list.push({ id: "clip", group: t(lang, "histogram"), label: t(lang, "clippingOverlay"), shortcut: "J", run: () => setShowClipping((v) => !v) });
              list.push({ id: "focus", group: t(lang, "focusMode"), label: t(lang, "focusMode"), shortcut: "Tab", run: () => setFocusMode((v) => !v) });
              list.push({ id: "st-prod", group: t(lang, "studioToolsTitle"), label: t(lang, "stTabProduct"), run: () => { setStudioToolsTab("product"); setShowStudioTools(true); } });
              list.push({ id: "st-pass", group: t(lang, "studioToolsTitle"), label: t(lang, "stTabPassport"), run: () => { setStudioToolsTab("passport"); setShowStudioTools(true); } });
              list.push({ id: "st-scan", group: t(lang, "studioToolsTitle"), label: t(lang, "stTabScanner"), run: () => { setStudioToolsTab("scanner"); setShowStudioTools(true); } });
              list.push({ id: "st-hdr", group: t(lang, "studioToolsTitle"), label: t(lang, "stTabHdr"), run: () => { setStudioToolsTab("hdr"); setShowStudioTools(true); } });
              list.push({ id: "st-sky", group: t(lang, "studioToolsTitle"), label: t(lang, "stTabSky"), run: () => { setStudioToolsTab("sky"); setShowStudioTools(true); } });
              list.push({ id: "st-uncrop", group: t(lang, "studioToolsTitle"), label: t(lang, "stTabUncrop"), run: () => { setStudioToolsTab("uncrop"); setShowStudioTools(true); } });
              list.push({ id: "cmyk", group: t(lang, "histogram"), label: t(lang, "cmykSoftProof"), run: () => setSoftProofCmyk((v) => !v) });
              list.push({
                id: "guides",
                group: t(lang, "guidesLabel"),
                label: t(lang, "guidesLabel"),
                shortcut: "G",
                run: () => {
                  const seq: GuideMode[] = ["off", "thirds", "golden", "spiral", "cinema"];
                  setGuideMode((prev) => seq[(seq.indexOf(prev) + 1) % seq.length]);
                },
              });
              list.push({ id: "arena", group: t(lang, "arena"), label: t(lang, "multiModelArena"), run: () => setShowArena(true) });
            }
            if (res) {
              list.push({ id: "copy", group: t(lang, "exportLabel"), label: `${t(lang, "copyPng")} PNG`, shortcut: "Ctrl+Shift+C", run: () => void handleCopyPng() });
              list.push({ id: "card", group: t(lang, "exportLabel"), label: t(lang, "exportSplitCard"), run: () => void handleExportSplitCard() });
            }
            list.push({ id: "models", group: t(lang, "models"), label: t(lang, "modelManager"), run: () => setShowModels(true) });
            list.push({ id: "undo", group: t(lang, "preset"), label: t(lang, "undo"), shortcut: "Ctrl+Z", run: handleUndo });
            list.push({ id: "redo", group: t(lang, "preset"), label: t(lang, "redo"), shortcut: "Ctrl+Y", run: handleRedo });
            list.push({
              id: "reset",
              group: t(lang, "preset"),
              label: t(lang, "resetSettings"),
              run: () => {
                setSelectedPreset("");
                commitOptions(() => ({ ...DEFAULT_OPTIONS }));
              },
            });
            list.push({
              id: "copy-recipe",
              group: t(lang, "preset"),
              label: t(lang, "copyRecipe"),
              run: () => {
                void navigator.clipboard?.writeText(JSON.stringify(options, null, 2));
                showToast(t(lang, "recipeCopied"));
              },
            });
            list.push({
              id: "paste-recipe",
              group: t(lang, "preset"),
              label: t(lang, "pasteRecipe"),
              run: () => {
                const raw = window.prompt(t(lang, "pasteRecipe"));
                if (!raw) return;
                try {
                  const parsed = JSON.parse(raw);
                  if (parsed && typeof parsed === "object" && !Array.isArray(parsed)) {
                    commitOptions((prev) => ({ ...prev, ...parsed }));
                    showToast(t(lang, "recipeImported"));
                  } else {
                    showToast(t(lang, "recipeInvalid"));
                  }
                } catch {
                  showToast(t(lang, "recipeInvalid"));
                }
              },
            });
            list.push({
              id: "shortcuts",
              group: lang === "en" ? "UI" : "界面",
              label: t(lang, "shortcutsTitle"),
              shortcut: "?",
              run: () => setShowShortcuts(true),
            });
            list.push({
              id: "lang",
              group: lang === "en" ? "UI" : "界面",
              label: lang === "en" ? "切换至中文 (Chinese)" : "切换至英文 (EN)",
              run: () => setLang((l) => (l === "en" ? "zh" : "en")),
            });
            if (bridgeState.hostedOnEdge) {
              list.push({
                id: "eng-browser",
                group: t(lang, "engineBrowser"),
                label: t(lang, "browserWebGpu"),
                run: () => void handleSwitchEngine("edge"),
              });
              list.push({
                id: "eng-local",
                group: t(lang, "engineLocal"),
                label: t(lang, "localBridgeOnline"),
                run: () => void handleSwitchEngine("local"),
              });
            }
            viewModes.forEach((vm, idx) => {
              list.push({
                id: `view-${vm.id}`,
                group: t(lang, "inspect"),
                label: vm.label,
                shortcut: String(idx + 1),
                run: () => setViewMode(vm.id),
              });
            });
            presets.forEach((p) => {
              list.push({
                id: `preset-${p.name}`,
                group: t(lang, "preset"),
                label: translatePresetName(lang, p.name),
                run: () => applyPreset(p.name),
              });
            });
            return list;
          })()}
        />
      )}

      {/* Model Manager Modal */}
      {showModels && (
        <ModelManagerModal
          lang={lang}
          models={models}
          diskFreeGb={hardware?.disk_free_gb}
          onRefresh={refreshModels}
          onClose={() => setShowModels(false)}
          activeDownloads={activeDownloads}
        />
      )}

      {/* Keyboard Shortcuts Cheat-Sheet Modal (?) */}
      {showShortcuts && <ShortcutsModal lang={lang} onClose={() => setShowShortcuts(false)} />}

      {/* Wave A + Wave B Studio Tools Modal */}
      {showStudioTools && (
        <StudioToolsModal
          lang={lang}
          open={showStudioTools}
          initialTab={studioToolsTab}
          activeImage={activeItem?.record ?? null}
          activeSrc={activeItem ? (livePreviewUrl || res?.result_url || getImageSrc(activeItem.record)) : null}
          queueImages={items.map((it) => ({ id: it.record.id, name: it.record.name, url: getImageSrc(it.record) }))}
          onClose={() => setShowStudioTools(false)}
          onComputeSubjectMask={async (imageId) => {
            if (isEdgeMode()) return computeEdgeSubjectMaskById(imageId, options.cutout_model);
            return null;
          }}
          onRunOutpaint={async (paddedCanvas, maskDataUrl, onProgress) => {
            const out = await runEdgeLamaInpaint(paddedCanvas, maskDataUrl, onProgress);
            return out.canvas;
          }}
          onAddCanvasToQueue={async (canvas, filename) => {
            await new Promise<void>((resolve) => {
              canvas.toBlob((blob) => {
                if (blob) {
                  const file = new File([blob], filename, { type: "image/png" });
                  void handleFiles([file]);
                }
                resolve();
              }, "image/png");
            });
          }}
        />
      )}
      </Suspense>

      {/* Transient Toast Banner */}
      {toastMsg && (
        <div className="toast-banner" role="status" aria-live="polite">
          {toastMsg}
        </div>
      )}
    </div>
  );
}

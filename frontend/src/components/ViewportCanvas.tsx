import React, { useCallback, useEffect, useRef, useState } from "react";
import {
  MoveHorizontal,
  Upload,
  Eraser,
  Trash2,
  Wand2,
  RotateCw,
  FlipHorizontal,
  FlipVertical,
  Crop,
  Brush,
  Shield,
  MousePointer2,
  Pipette,
  X,
} from "lucide-react";
import { getImageSrc, getThumbSrc, resolveApiUrl } from "../api";
import { t, translateRuntimeStatus, translateSampleName, type Lang } from "../i18n";
import type { CropRect, EnhanceResult, ImageRecord, JobRecord, ToolMode, ViewMode } from "../types";

interface ViewportCanvasProps {
  lang?: Lang;
  image: ImageRecord | null;
  result: EnhanceResult | null;
  livePreviewUrl?: string | null;
  samples: ImageRecord[];
  viewMode: ViewMode;
  toolMode: ToolMode;
  onToolModeChange: (m: ToolMode) => void;
  zoom: number;
  onZoomChange: (z: number) => void;
  onDisplayScaleChange?: (pct: number) => void;
  heatmapOpacity: number;
  onHeatmapOpacityChange: (v: number) => void;
  loupePower: number;
  onLoupePowerChange: (v: number) => void;
  showClipping?: boolean;
  activeJob: JobRecord | null;
  onCancelJob: () => void;
  onFilesDropped: (files: FileList | File[]) => void;
  onPickSample: (sample: ImageRecord) => void;
  onOpenFileDialog: () => void;
  crop: CropRect | null;
  onCropChange: (c: CropRect | null) => void;
  rotateDeg: number;
  onRotate: () => void;
  flipH: boolean;
  onFlipH: () => void;
  flipV: boolean;
  onFlipV: () => void;
  straightenDeg: number;
  onStraightenChange: (d: number) => void;
  onAutoLevel?: () => void;
  onAutoScratchMask: () => Promise<string | null>;
  onSamClick?: (rx: number, ry: number) => Promise<{ maskCanvas: HTMLCanvasElement; iou: number } | null>;
  onEraseMaskNow?: () => void;
  hasInpaintMask?: boolean;
  onPickWhiteBalance?: (temperature: number, tint: number) => void;
  onPickFocusPoint?: (rx: number, ry: number) => void;
  edgeMode?: boolean;
  inpaintCanvasRef: React.RefObject<HTMLCanvasElement | null>;
  protectCanvasRef: React.RefObject<HTMLCanvasElement | null>;
  maskTick: number;
  onMaskChanged: () => void;
}

type CropHandle = "move" | "nw" | "n" | "ne" | "e" | "se" | "s" | "sw" | "w";

export const ViewportCanvas: React.FC<ViewportCanvasProps> = ({
  lang = "en",
  image,
  result,
  livePreviewUrl,
  samples,
  viewMode,
  toolMode,
  onToolModeChange,
  zoom,
  onZoomChange,
  onDisplayScaleChange,
  heatmapOpacity,
  onHeatmapOpacityChange,
  loupePower,
  onLoupePowerChange,
  showClipping = false,
  activeJob,
  onCancelJob,
  onFilesDropped,
  onPickSample,
  onOpenFileDialog,
  crop,
  onCropChange,
  rotateDeg,
  onRotate,
  flipH,
  onFlipH,
  flipV,
  onFlipV,
  straightenDeg,
  onStraightenChange,
  onAutoLevel,
  onAutoScratchMask,
  onSamClick,
  onEraseMaskNow,
  hasInpaintMask = false,
  onPickWhiteBalance,
  onPickFocusPoint,
  edgeMode,
  inpaintCanvasRef,
  protectCanvasRef,
  onMaskChanged,
}) => {
  const stageRef = useRef<HTMLDivElement>(null);
  const [pan, setPan] = useState({ x: 0, y: 0 });
  const [splitPos, setSplitPos] = useState(0.5);
  const [isDraggingPan, setIsDraggingPan] = useState(false);
  const [isDraggingSplit, setIsDraggingSplit] = useState(false);
  const [dragOver, setDragOver] = useState(false);
  const [spacePeek, setSpacePeek] = useState(false);
  const [brushSize, setBrushSize] = useState(28);
  const [eraser, setEraser] = useState(false);
  const [maskTool, setMaskTool] = useState<"brush" | "magic" | "sam">("brush");
  const [magicTolerance, setMagicTolerance] = useState(28);
  const [samBusy, setSamBusy] = useState(false);
  const [focusReticle, setFocusReticle] = useState<{ rx: number; ry: number } | null>(null);
  const [cursorStage, setCursorStage] = useState<{ x: number; y: number; rx: number; ry: number } | null>(null);
  const [pixelInfo, setPixelInfo] = useState<{ x: number; y: number; r: number; g: number; b: number; hex: string; lstar: number } | null>(null);
  const [planeSize, setPlaneSize] = useState({ w: 800, h: 600 });
  const [busyScratch, setBusyScratch] = useState(false);
  const [cropAspect, setCropAspect] = useState<string>("free");
  const [sampleSplits, setSampleSplits] = useState<Record<string, number>>({});

  const lastMouse = useRef({ x: 0, y: 0 });
  const isDrawing = useRef(false);
  const cropDrag = useRef<{ handle: CropHandle; startX: number; startY: number; orig: CropRect } | null>(null);
  const clipCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const sampleCanvasRef = useRef<{ src: string; canvas: HTMLCanvasElement } | null>(null);

  // Recompute fitted display plane when image or container changes
  const computeFitSize = useCallback(() => {
    if (!image || !stageRef.current) return;
    const rect = stageRef.current.getBoundingClientRect();
    const pad = 36;
    const aw = Math.max(120, rect.width - pad);
    const ah = Math.max(120, rect.height - pad);
    const aspect = image.width / Math.max(1, image.height);
    let w = aw;
    let h = w / aspect;
    if (h > ah) {
      h = ah;
      w = h * aspect;
    }
    setPlaneSize({ w: Math.round(w), h: Math.round(h) });
    if (onDisplayScaleChange) {
      onDisplayScaleChange(Math.max(1, Math.round((w / Math.max(1, image.width)) * zoom * 100)));
    }
  }, [image, zoom, onDisplayScaleChange]);

  useEffect(() => {
    computeFitSize();
    const raf = requestAnimationFrame(computeFitSize);
    if (zoom <= 1.01) setPan({ x: 0, y: 0 });
    const ro = new ResizeObserver(computeFitSize);
    if (stageRef.current) ro.observe(stageRef.current);
    return () => {
      cancelAnimationFrame(raf);
      ro.disconnect();
    };
  }, [computeFitSize, zoom]);

  // Space to peek original & [ / ] for brush size
  useEffect(() => {
    const down = (e: KeyboardEvent) => {
      if (e.target instanceof HTMLInputElement || e.target instanceof HTMLTextAreaElement || e.target instanceof HTMLSelectElement) {
        return;
      }
      if (e.code === "Space" && !e.repeat) {
        e.preventDefault();
        setSpacePeek(true);
      } else if (e.key === "[") {
        setBrushSize((s) => Math.max(4, s - 6));
      } else if (e.key === "]") {
        setBrushSize((s) => Math.min(140, s + 6));
      }
    };
    const up = (e: KeyboardEvent) => {
      if (e.code === "Space") setSpacePeek(false);
    };
    window.addEventListener("keydown", down);
    window.addEventListener("keyup", up);
    return () => {
      window.removeEventListener("keydown", down);
      window.removeEventListener("keyup", up);
    };
  }, []);

  // Ensure mask canvases match natural image resolution
  useEffect(() => {
    if (!image) return;
    [inpaintCanvasRef.current, protectCanvasRef.current].forEach((cv) => {
      if (cv && (cv.width !== image.width || cv.height !== image.height)) {
        cv.width = image.width;
        cv.height = image.height;
      }
    });
  }, [image, inpaintCanvasRef, protectCanvasRef]);

  const origSrc = image ? getImageSrc(image) : "";
  const isRunning = activeJob?.status === "queued" || activeJob?.status === "running";
  const enhancedSrc = livePreviewUrl ? livePreviewUrl : result ? result.result_url : origSrc;
  const baselineSrc = result ? result.baseline_url : origSrc;
  const hasCompare = Boolean(result || livePreviewUrl);
  const effectiveView: ViewMode = spacePeek ? "original" : isRunning && livePreviewUrl ? "enhanced" : hasCompare ? viewMode : "original";
  const inspectSrc = effectiveView === "original" ? origSrc : enhancedSrc;

  // Cache lightweight sample canvas of active displayed image for live Pixel Inspector + Eyedropper WB
  useEffect(() => {
    if (!image || !inspectSrc) {
      sampleCanvasRef.current = null;
      return;
    }
    let alive = true;
    const img = new Image();
    img.crossOrigin = "anonymous";
    img.onload = () => {
      if (!alive) return;
      const maxS = 1024;
      const sc = Math.min(1, maxS / Math.max(1, Math.max(img.naturalWidth, img.naturalHeight)));
      const cw = Math.max(1, Math.round(img.naturalWidth * sc));
      const ch = Math.max(1, Math.round(img.naturalHeight * sc));
      const cv = document.createElement("canvas");
      cv.width = cw;
      cv.height = ch;
      cv.getContext("2d")?.drawImage(img, 0, 0, cw, ch);
      sampleCanvasRef.current = { src: inspectSrc, canvas: cv };
    };
    img.src = inspectSrc;
    return () => {
      alive = false;
    };
  }, [image, inspectSrc]);

  const sampleAtNormalized = (rx: number, ry: number) => {
    const sc = sampleCanvasRef.current;
    if (!sc || !image) return null;
    const cv = sc.canvas;
    const ctx = cv.getContext("2d");
    if (!ctx) return null;
    const sx = Math.max(0, Math.min(cv.width - 1, Math.floor(rx * cv.width)));
    const sy = Math.max(0, Math.min(cv.height - 1, Math.floor(ry * cv.height)));
    const px = ctx.getImageData(sx, sy, 1, 1).data;
    const r = px[0], g = px[1], b = px[2];
    const hex = `#${r.toString(16).padStart(2, "0")}${g.toString(16).padStart(2, "0")}${b.toString(16).padStart(2, "0")}`.toUpperCase();
    const toLin = (c: number) => {
      const s = c / 255;
      return s <= 0.04045 ? s / 12.92 : Math.pow((s + 0.055) / 1.055, 2.4);
    };
    const yLin = 0.2126 * toLin(r) + 0.7152 * toLin(g) + 0.0722 * toLin(b);
    const lstar = Math.round(yLin > 0.008856 ? 116 * Math.cbrt(yLin) - 16 : 903.3 * yLin);
    return {
      x: Math.max(0, Math.min(image.width - 1, Math.round(rx * image.width))),
      y: Math.max(0, Math.min(image.height - 1, Math.round(ry * image.height))),
      r, g, b, hex, lstar,
    };
  };

  const handleEyedropperClick = (e: React.MouseEvent) => {
    if (toolMode !== "eyedropper" || !onPickWhiteBalance || !stageRef.current) return;
    const sc = sampleCanvasRef.current;
    const planeEl = stageRef.current.querySelector(".stage-plane") as HTMLElement | null;
    if (!sc || !planeEl) return;
    const r = planeEl.getBoundingClientRect();
    if (e.clientX < r.left || e.clientX > r.right || e.clientY < r.top || e.clientY > r.bottom) return;
    const rx = (e.clientX - r.left) / Math.max(1, r.width);
    const ry = (e.clientY - r.top) / Math.max(1, r.height);
    const cv = sc.canvas;
    const ctx = cv.getContext("2d");
    if (!ctx) return;
    const cx = Math.max(2, Math.min(cv.width - 3, Math.floor(rx * cv.width)));
    const cy = Math.max(2, Math.min(cv.height - 3, Math.floor(ry * cv.height)));
    const patch = ctx.getImageData(cx - 2, cy - 2, 5, 5).data;
    let sr = 0, sg = 0, sb = 0, cnt = 0;
    for (let i = 0; i < patch.length; i += 4) {
      if (patch[i + 3] < 200) continue;
      sr += patch[i]; sg += patch[i + 1]; sb += patch[i + 2]; cnt++;
    }
    if (cnt === 0) return;
    const mr = sr / cnt / 255, mg = sg / cnt / 255, mb = sb / cnt / 255;
    const avg = Math.max(0.05, (mr + mg + mb) / 3);
    const temp = Math.round(Math.max(-1, Math.min(1, ((mb - mr) / avg) * 1.6)) * 50) / 50;
    const tint = Math.round(Math.max(-1, Math.min(1, ((mg - 0.5 * (mr + mb)) / avg) * 1.6)) * 50) / 50;
    onPickWhiteBalance(temp, tint);
    onToolModeChange("inspect");
  };

  // Draw highlight/shadow clipping overlay (J) on lightweight canvas
  useEffect(() => {
    if (!showClipping || !image || !clipCanvasRef.current) return;
    let alive = true;
    const targetSrc = effectiveView === "original" ? origSrc : enhancedSrc;
    const img = new Image();
    img.crossOrigin = "anonymous";
    img.onload = () => {
      if (!alive || !clipCanvasRef.current) return;
      const cw = Math.min(512, img.naturalWidth);
      const ch = Math.max(1, Math.round((img.naturalHeight / Math.max(1, img.naturalWidth)) * cw));
      const cv = clipCanvasRef.current;
      cv.width = cw;
      cv.height = ch;
      const ctx = cv.getContext("2d");
      if (!ctx) return;
      ctx.drawImage(img, 0, 0, cw, ch);
      const id = ctx.getImageData(0, 0, cw, ch);
      const d = id.data;
      for (let i = 0; i < d.length; i += 4) {
        if (d[i + 3] < 200) {
          d[i + 3] = 0;
          continue;
        }
        const r = d[i], g = d[i + 1], b = d[i + 2];
        if (r >= 253 || g >= 253 || b >= 253) {
          d[i] = 239; d[i + 1] = 68; d[i + 2] = 68; d[i + 3] = 195;
        } else if (r <= 2 && g <= 2 && b <= 2) {
          d[i] = 59; d[i + 1] = 130; d[i + 2] = 246; d[i + 3] = 195;
        } else {
          d[i + 3] = 0;
        }
      }
      ctx.putImageData(id, 0, 0);
    };
    img.src = targetSrc;
    return () => {
      alive = false;
    };
  }, [showClipping, image, enhancedSrc, origSrc, effectiveView]);

  const handleWheel = (e: React.WheelEvent) => {
    if (!image) return;
    e.preventDefault();
    const factor = e.deltaY < 0 ? 1.15 : 1 / 1.15;
    const next = Math.max(0.25, Math.min(12, zoom * factor));
    onZoomChange(next);
  };

  const handleStageMouseDown = (e: React.MouseEvent) => {
    if (!image || e.button !== 0) return;
    if (toolMode === "eyedropper") {
      e.preventDefault();
      handleEyedropperClick(e);
      return;
    }
    if (toolMode === "refocus" && onPickFocusPoint && stageRef.current) {
      const planeEl = stageRef.current.querySelector(".stage-plane") as HTMLElement | null;
      if (planeEl) {
        const r = planeEl.getBoundingClientRect();
        const rx = Math.max(0, Math.min(1, (e.clientX - r.left) / Math.max(1, r.width)));
        const ry = Math.max(0, Math.min(1, (e.clientY - r.top) / Math.max(1, r.height)));
        setFocusReticle({ rx, ry });
        onPickFocusPoint(rx, ry);
        onToolModeChange("inspect");
      }
      return;
    }
    if (toolMode !== "inspect") return;
    setIsDraggingPan(true);
    lastMouse.current = { x: e.clientX, y: e.clientY };
  };

  const handleStageMouseMove = (e: React.MouseEvent) => {
    if (cropDrag.current && image) {
      const { handle, startX, startY, orig } = cropDrag.current;
      const dx = (e.clientX - startX) / Math.max(1, planeSize.w * zoom);
      const dy = (e.clientY - startY) / Math.max(1, planeSize.h * zoom);
      const minSize = 0.06;
      if (handle === "move") {
        onCropChange({
          x: Math.max(0, Math.min(1 - orig.w, orig.x + dx)),
          y: Math.max(0, Math.min(1 - orig.h, orig.y + dy)),
          w: orig.w,
          h: orig.h,
        });
      } else {
        let x0 = orig.x;
        let y0 = orig.y;
        let x1 = orig.x + orig.w;
        let y1 = orig.y + orig.h;
        if (handle.includes("w")) x0 = Math.max(0, Math.min(x1 - minSize, orig.x + dx));
        if (handle.includes("e")) x1 = Math.min(1, Math.max(x0 + minSize, orig.x + orig.w + dx));
        if (handle.includes("n")) y0 = Math.max(0, Math.min(y1 - minSize, orig.y + dy));
        if (handle.includes("s")) y1 = Math.min(1, Math.max(y0 + minSize, orig.y + orig.h + dy));
        onCropChange({ x: x0, y: y0, w: x1 - x0, h: y1 - y0 });
      }
      return;
    }
    if (isDraggingSplit && stageRef.current) {
      const planeEl = stageRef.current.querySelector(".stage-plane") as HTMLElement | null;
      if (planeEl) {
        const r = planeEl.getBoundingClientRect();
        const frac = (e.clientX - r.left) / Math.max(1, r.width);
        setSplitPos(Math.max(0.02, Math.min(0.98, frac)));
      }
      return;
    }
    if (isDraggingPan) {
      const dx = e.clientX - lastMouse.current.x;
      const dy = e.clientY - lastMouse.current.y;
      lastMouse.current = { x: e.clientX, y: e.clientY };
      setPan((p) => ({ x: p.x + dx, y: p.y + dy }));
    }
    if ((effectiveView === "loupe" || toolMode === "inspect" || toolMode === "eyedropper") && stageRef.current) {
      const stageRect = stageRef.current.getBoundingClientRect();
      const planeEl = stageRef.current.querySelector(".stage-plane") as HTMLElement | null;
      if (planeEl) {
        const r = planeEl.getBoundingClientRect();
        const inside = e.clientX >= r.left && e.clientX <= r.right && e.clientY >= r.top && e.clientY <= r.bottom;
        const rx = Math.max(0, Math.min(1, (e.clientX - r.left) / Math.max(1, r.width)));
        const ry = Math.max(0, Math.min(1, (e.clientY - r.top) / Math.max(1, r.height)));
        if (effectiveView === "loupe") {
          setCursorStage({
            x: e.clientX - stageRect.left,
            y: e.clientY - stageRect.top,
            rx,
            ry,
          });
        }
        if (inside && (toolMode === "inspect" || toolMode === "eyedropper")) {
          setPixelInfo(sampleAtNormalized(rx, ry));
        } else {
          setPixelInfo(null);
        }
      }
    }
  };

  const handleStageMouseUp = () => {
    setIsDraggingPan(false);
    setIsDraggingSplit(false);
    isDrawing.current = false;
    cropDrag.current = null;
  };

  const paintAtEvent = (e: React.MouseEvent<HTMLCanvasElement>) => {
    const cv = toolMode === "paint_inpaint" ? inpaintCanvasRef.current : protectCanvasRef.current;
    if (!cv || !image) return;
    const rect = cv.getBoundingClientRect();
    const x = ((e.clientX - rect.left) / Math.max(1, rect.width)) * cv.width;
    const y = ((e.clientY - rect.top) / Math.max(1, rect.height)) * cv.height;
    const ctx = cv.getContext("2d");
    if (!ctx) return;
    ctx.save();
    ctx.globalCompositeOperation = eraser ? "destination-out" : "source-over";
    ctx.fillStyle = toolMode === "paint_inpaint" ? "rgba(235, 92, 92, 1)" : "rgba(74, 168, 232, 1)";
    const scaleRatio = cv.width / Math.max(1, rect.width);
    ctx.beginPath();
    ctx.arc(x, y, (brushSize * 0.5) * scaleRatio, 0, Math.PI * 2);
    ctx.fill();
    ctx.restore();
    onMaskChanged();
  };

  const magicSelectAtEvent = (e: React.MouseEvent<HTMLCanvasElement>) => {
    const cv = toolMode === "paint_inpaint" ? inpaintCanvasRef.current : protectCanvasRef.current;
    const sc = sampleCanvasRef.current;
    if (!cv || !sc || !image) return;
    const rect = cv.getBoundingClientRect();
    const rx = Math.max(0, Math.min(1, (e.clientX - rect.left) / Math.max(1, rect.width)));
    const ry = Math.max(0, Math.min(1, (e.clientY - rect.top) / Math.max(1, rect.height)));
    const sw = sc.canvas.width;
    const sh = sc.canvas.height;
    const sCtx = sc.canvas.getContext("2d");
    if (!sCtx) return;
    const rgba = sCtx.getImageData(0, 0, sw, sh).data;
    const sx = Math.max(0, Math.min(sw - 1, Math.floor(rx * sw)));
    const sy = Math.max(0, Math.min(sh - 1, Math.floor(ry * sh)));
    const seed = (sy * sw + sx) * 4;
    const tr = rgba[seed], tg = rgba[seed + 1], tb = rgba[seed + 2];
    const tolSq = magicTolerance * magicTolerance * 3;
    const visited = new Uint8Array(sw * sh);
    const maskCv = document.createElement("canvas");
    maskCv.width = sw; maskCv.height = sh;
    const mCtx = maskCv.getContext("2d")!;
    const mImg = mCtx.createImageData(sw, sh);
    const col: [number, number, number] = toolMode === "paint_inpaint" ? [235, 92, 92] : [74, 168, 232];
    const stack: number[] = [sy * sw + sx];
    visited[sy * sw + sx] = 1;
    let filled = 0;
    while (stack.length > 0 && filled < sw * sh) {
      const p = stack.pop()!;
      const pi = p * 4;
      const dr = rgba[pi] - tr, dg = rgba[pi + 1] - tg, db = rgba[pi + 2] - tb;
      if (dr * dr + dg * dg + db * db > tolSq) continue;
      mImg.data[pi] = col[0];
      mImg.data[pi + 1] = col[1];
      mImg.data[pi + 2] = col[2];
      mImg.data[pi + 3] = 255;
      filled++;
      const px = p % sw;
      const py = (p - px) / sw;
      if (px > 0 && !visited[p - 1]) { visited[p - 1] = 1; stack.push(p - 1); }
      if (px < sw - 1 && !visited[p + 1]) { visited[p + 1] = 1; stack.push(p + 1); }
      if (py > 0 && !visited[p - sw]) { visited[p - sw] = 1; stack.push(p - sw); }
      if (py < sh - 1 && !visited[p + sw]) { visited[p + sw] = 1; stack.push(p + sw); }
    }
    if (filled > 0) {
      mCtx.putImageData(mImg, 0, 0);
      const ctx = cv.getContext("2d");
      if (ctx) {
        ctx.save();
        ctx.globalCompositeOperation = eraser ? "destination-out" : "source-over";
        ctx.drawImage(maskCv, 0, 0, cv.width, cv.height);
        ctx.restore();
        onMaskChanged();
      }
    }
  };

  const samSelectAtEvent = async (e: React.MouseEvent<HTMLCanvasElement>) => {
    const cv = toolMode === "paint_inpaint" ? inpaintCanvasRef.current : protectCanvasRef.current;
    if (!cv || !onSamClick || samBusy) return;
    const rect = cv.getBoundingClientRect();
    const rx = Math.max(0, Math.min(1, (e.clientX - rect.left) / Math.max(1, rect.width)));
    const ry = Math.max(0, Math.min(1, (e.clientY - rect.top) / Math.max(1, rect.height)));
    setSamBusy(true);
    try {
      const res = await onSamClick(rx, ry);
      if (!res) return;
      const mc = res.maskCanvas;
      const mCtx = mc.getContext("2d");
      if (!mCtx) return;
      const id = mCtx.getImageData(0, 0, mc.width, mc.height);
      const col: [number, number, number] = toolMode === "paint_inpaint" ? [235, 92, 92] : [74, 168, 232];
      for (let i = 0; i < id.data.length; i += 4) {
        if (id.data[i] > 127 || id.data[i + 3] > 127) {
          id.data[i] = col[0];
          id.data[i + 1] = col[1];
          id.data[i + 2] = col[2];
          id.data[i + 3] = 255;
        } else {
          id.data[i + 3] = 0;
        }
      }
      mCtx.putImageData(id, 0, 0);
      const ctx = cv.getContext("2d");
      if (ctx) {
        ctx.save();
        ctx.globalCompositeOperation = eraser ? "destination-out" : "source-over";
        ctx.drawImage(mc, 0, 0, cv.width, cv.height);
        ctx.restore();
        onMaskChanged();
      }
    } finally {
      setSamBusy(false);
    }
  };

  const clearActiveMask = () => {
    const cv = toolMode === "paint_inpaint" ? inpaintCanvasRef.current : protectCanvasRef.current;
    if (!cv) return;
    const ctx = cv.getContext("2d");
    ctx?.clearRect(0, 0, cv.width, cv.height);
    onMaskChanged();
  };

  const runAutoScratch = async () => {
    setBusyScratch(true);
    try {
      const dataUrl = await onAutoScratchMask();
      if (!dataUrl || !inpaintCanvasRef.current) return;
      const img = new Image();
      img.onload = () => {
        const cv = inpaintCanvasRef.current!;
        const ctx = cv.getContext("2d");
        if (!ctx) return;
        // Draw grayscale mask tinted red onto canvas
        const off = document.createElement("canvas");
        off.width = img.width;
        off.height = img.height;
        const octx = off.getContext("2d")!;
        octx.drawImage(img, 0, 0);
        const idata = octx.getImageData(0, 0, off.width, off.height);
        for (let i = 0; i < idata.data.length; i += 4) {
          const v = idata.data[i];
          if (v > 127) {
            idata.data[i] = 235;
            idata.data[i + 1] = 92;
            idata.data[i + 2] = 92;
            idata.data[i + 3] = 255;
          } else {
            idata.data[i + 3] = 0;
          }
        }
        octx.putImageData(idata, 0, 0);
        ctx.clearRect(0, 0, cv.width, cv.height);
        ctx.drawImage(off, 0, 0, cv.width, cv.height);
        onMaskChanged();
      };
      img.src = dataUrl;
    } finally {
      setBusyScratch(false);
    }
  };

  const preEditTransform = `rotate(${rotateDeg + straightenDeg}deg) scaleX(${flipH ? -1 : 1}) scaleY(${flipV ? -1 : 1})`;
  const stageTransform = `translate(${pan.x}px, ${pan.y}px) scale(${zoom})`;

  const handleDrop = (e: React.DragEvent) => {
    e.preventDefault();
    setDragOver(false);
    if (e.dataTransfer.files && e.dataTransfer.files.length > 0) {
      onFilesDropped(e.dataTransfer.files);
    }
  };

  const applyAspectPreset = (aspect: string) => {
    setCropAspect(aspect);
    if (!image || aspect === "free") return;
    const imgRatio = image.width / Math.max(1, image.height);
    const targetRatio =
      aspect === "orig"
        ? imgRatio
        : aspect === "1:1"
        ? 1
        : aspect === "4:3"
        ? 4 / 3
        : aspect === "3:2"
        ? 3 / 2
        : 16 / 9;
    let w = 0.84;
    let h = (w * imgRatio) / targetRatio;
    if (h > 0.88) {
      h = 0.88;
      w = (h * targetRatio) / imgRatio;
    }
    w = Math.max(0.1, Math.min(1, w));
    h = Math.max(0.1, Math.min(1, h));
    onCropChange({ x: (1 - w) / 2, y: (1 - h) / 2, w, h });
  };

  return (
    <div className="viewport-column">
      {image && (
        <div className="canvas-toolbar">
          <div className="canvas-toolbar-group">
            <button
              className={`tool-btn ${toolMode === "inspect" ? "active" : ""}`}
              onClick={() => onToolModeChange("inspect")}
              title={t(lang, "tipInspect")}
            >
              <MousePointer2 size={14} /> {t(lang, "inspect")}
            </button>
            <button
              className={`tool-btn ${toolMode === "crop" ? "active" : ""}`}
              onClick={() => {
                if (toolMode === "crop") {
                  onToolModeChange("inspect");
                } else {
                  if (!crop) onCropChange({ x: 0, y: 0, w: 1, h: 1 });
                  onToolModeChange("crop");
                }
              }}
              title={t(lang, "tipCrop")}
            >
              <Crop size={14} /> {t(lang, "crop")}
            </button>
            <button
              className={`tool-btn ${toolMode === "paint_inpaint" ? "active" : ""}`}
              onClick={() => onToolModeChange(toolMode === "paint_inpaint" ? "inspect" : "paint_inpaint")}
              title={t(lang, "tipScratchMask")}
            >
              <Brush size={14} /> {t(lang, "scratchMask")}
            </button>
            <button
              className={`tool-btn ${toolMode === "paint_protect" ? "active" : ""}`}
              onClick={() => onToolModeChange(toolMode === "paint_protect" ? "inspect" : "paint_protect")}
              title={t(lang, "tipProtectMask")}
            >
              <Shield size={14} /> {t(lang, "protectMask")}
            </button>
            {onPickWhiteBalance && (
              <button
                className={`tool-btn ${toolMode === "eyedropper" ? "active" : ""}`}
                onClick={() => onToolModeChange(toolMode === "eyedropper" ? "inspect" : "eyedropper")}
                title={t(lang, "tipEyedropper")}
                aria-label={t(lang, "eyedropper")}
              >
                <Pipette size={14} /> {t(lang, "eyedropper")}
              </button>
            )}
          </div>

          <div className="canvas-toolbar-group">
            {(toolMode === "paint_inpaint" || toolMode === "paint_protect") && (
              <>
                <div className="segmented" style={{ height: 26 }}>
                  <button
                    type="button"
                    className={`segmented-btn ${maskTool === "brush" ? "active" : ""}`}
                    style={{ fontSize: 11, padding: "0 7px", height: "100%" }}
                    onClick={() => setMaskTool("brush")}
                  >
                    {t(lang, "maskBrush")}
                  </button>
                  <button
                    type="button"
                    className={`segmented-btn ${maskTool === "magic" ? "active" : ""}`}
                    style={{ fontSize: 11, padding: "0 7px", height: "100%" }}
                    onClick={() => setMaskTool("magic")}
                    title={t(lang, "tipMagicSelect")}
                  >
                    {t(lang, "magicSelect")}
                  </button>
                  {onSamClick && (
                    <button
                      type="button"
                      className={`segmented-btn ${maskTool === "sam" ? "active" : ""}`}
                      style={{ fontSize: 11, padding: "0 7px", height: "100%" }}
                      onClick={() => setMaskTool("sam")}
                      title={t(lang, "tipSamSelect")}
                    >
                      {samBusy ? t(lang, "samBusy") : t(lang, "maskSam")}
                    </button>
                  )}
                </div>
                {maskTool === "magic" && (
                  <>
                    <span style={{ fontSize: 11.5, color: "var(--ink-secondary)" }}>{t(lang, "tolerance")}</span>
                    <input
                      type="range"
                      className="slider"
                      style={{ width: 64 }}
                      min={8}
                      max={64}
                      value={magicTolerance}
                      onChange={(e) => setMagicTolerance(Number(e.target.value))}
                    />
                  </>
                )}
                {maskTool === "brush" && (
                  <>
                    <span style={{ fontSize: 12, color: "var(--ink-secondary)" }}>{t(lang, "brushSize")}</span>
                    <input
                      type="range"
                      className="slider"
                      style={{ width: 72 }}
                      min={4}
                      max={140}
                      value={brushSize}
                      onChange={(e) => setBrushSize(Number(e.target.value))}
                    />
                  </>
                )}
                <button
                  className={`tool-btn ${eraser ? "active" : ""}`}
                  onClick={() => setEraser((v) => !v)}
                  title={t(lang, "tipEraser")}
                >
                  <Eraser size={14} />
                </button>
                {toolMode === "paint_inpaint" && !edgeMode && (
                  <button
                    className="tool-btn"
                    onClick={runAutoScratch}
                    disabled={busyScratch}
                    title={t(lang, "tipAutoScratch")}
                  >
                    <Wand2 size={14} /> {busyScratch ? t(lang, "scanning") : t(lang, "autoDetect")}
                  </button>
                )}
                <button className="tool-btn" onClick={clearActiveMask} title={t(lang, "tipClearMask")}>
                  <Trash2 size={14} />
                </button>
                {toolMode === "paint_inpaint" && hasInpaintMask && onEraseMaskNow && (
                  <button
                    type="button"
                    className="tool-btn erase-now-btn"
                    onClick={onEraseMaskNow}
                    title={t(lang, "tipEraseNow")}
                  >
                    <Wand2 size={13} /> {t(lang, "eraseNow")}
                  </button>
                )}
              </>
            )}

            {toolMode === "crop" && (
              <>
                <select
                  aria-label={t(lang, "aspect")}
                  className="select-input"
                  style={{ width: 78, height: 28, fontSize: 12, padding: "0 6px" }}
                  value={cropAspect}
                  onChange={(e) => applyAspectPreset(e.target.value)}
                >
                  <option value="free">{t(lang, "free")}</option>
                  <option value="orig">{t(lang, "original")}</option>
                  <option value="1:1">1:1</option>
                  <option value="4:3">4:3</option>
                  <option value="3:2">3:2</option>
                  <option value="16:9">16:9</option>
                </select>
                {onAutoLevel && (
                  <button className="tool-btn" style={{ padding: "0 8px", height: 28 }} onClick={onAutoLevel} title={t(lang, "tipAutoLevel")}>
                    <Wand2 size={13} /> {t(lang, "autoLevel")}
                  </button>
                )}
                <input
                  type="range"
                  className="slider"
                  aria-label={t(lang, "straighten")}
                  style={{ width: 62 }}
                  min={-20}
                  max={20}
                  step={0.5}
                  value={straightenDeg}
                  onChange={(e) => onStraightenChange(Number(e.target.value))}
                />
                <span className="tabular" style={{ fontSize: 12, minWidth: 34 }}>
                  {straightenDeg.toFixed(1)}°
                </span>
                <button className="tool-btn" style={{ padding: "0 7px", height: 28 }} onClick={onRotate} title={t(lang, "tipRotate90")}>
                  <RotateCw size={13} />
                </button>
                <button className={`tool-btn ${flipH ? "active" : ""}`} style={{ padding: "0 7px", height: 28 }} onClick={onFlipH} title={t(lang, "tipFlipH")}>
                  <FlipHorizontal size={13} />
                </button>
                <button className={`tool-btn ${flipV ? "active" : ""}`} style={{ padding: "0 7px", height: 28 }} onClick={onFlipV} title={t(lang, "tipFlipV")}>
                  <FlipVertical size={13} />
                </button>
                <button className="tool-btn" style={{ padding: "0 8px", height: 28 }} onClick={() => onCropChange(null)} title={t(lang, "tipResetCrop")}>
                  <X size={13} /> {t(lang, "reset")}
                </button>
              </>
            )}

            {toolMode === "inspect" && effectiveView === "heatmap" && (
              <>
                <span style={{ fontSize: 12, color: "var(--ink-secondary)" }}>{t(lang, "heatmap")}</span>
                <input
                  type="range"
                  className="slider"
                  style={{ width: 88 }}
                  min={0.15}
                  max={1}
                  step={0.05}
                  value={heatmapOpacity}
                  onChange={(e) => onHeatmapOpacityChange(Number(e.target.value))}
                />
              </>
            )}

            {toolMode === "inspect" && effectiveView === "loupe" && (
              <>
                <span style={{ fontSize: 12, color: "var(--ink-secondary)" }}>{t(lang, "loupe")}</span>
                <input
                  type="range"
                  className="slider"
                  style={{ width: 80 }}
                  min={2}
                  max={12}
                  step={1}
                  value={loupePower}
                  onChange={(e) => onLoupePowerChange(Number(e.target.value))}
                />
                <span className="tabular" style={{ fontSize: 12 }}>
                  {loupePower}×
                </span>
              </>
            )}
          </div>
        </div>
      )}

      <div
        ref={stageRef}
        className={`viewport-stage ${dragOver ? "drag-over" : ""}`}
        onWheel={handleWheel}
        onMouseDown={handleStageMouseDown}
        onMouseMove={handleStageMouseMove}
        onMouseUp={handleStageMouseUp}
        onMouseLeave={() => {
          handleStageMouseUp();
          setCursorStage(null);
          setPixelInfo(null);
        }}
        onDragOver={(e) => {
          e.preventDefault();
          setDragOver(true);
        }}
        onDragLeave={() => setDragOver(false)}
        onDrop={handleDrop}
      >
        {!image && (
          <div className="empty-stage">
            <div className="empty-dropzone">
              <Upload size={28} color="var(--accent)" />
              <h1>{t(lang, "dropTitle")}</h1>
              <p>
                {edgeMode ? t(lang, "dropSubtitleEdge") : t(lang, "dropSubtitle")}
              </p>
              <button className="primary-btn" style={{ maxWidth: 220, margin: "0 auto" }} onClick={onOpenFileDialog}>
                {t(lang, "openImage")}
              </button>
              <div className="paste-hint-pill">
                <kbd className="shortcut-kbd">Ctrl+V</kbd>
                <span>{t(lang, "pasteHint")}</span>
              </div>
              {samples.length > 0 && (
                <>
                  <div style={{ marginTop: 22, fontSize: 12, color: "var(--ink-muted)" }}>
                    {t(lang, "orSample")}
                  </div>
                  <div className="sample-strip">
                    {samples.map((s) => {
                      const splitPct = sampleSplits[s.id] ?? 0.5;
                      const afterUrl = s.showcase ? resolveApiUrl(s.showcase.after_url) : "";
                      const methodLabel = s.showcase ? (lang === "zh" ? s.showcase.method_zh : s.showcase.method_en) : "";
                      return (
                        <button
                          key={s.id}
                          className="sample-tile"
                          onClick={() => onPickSample(s)}
                          onMouseMove={(e) => {
                            if (!s.showcase) return;
                            const wipe = e.currentTarget.querySelector(".sample-wipe") as HTMLElement | null;
                            if (!wipe) return;
                            const r = wipe.getBoundingClientRect();
                            const frac = Math.max(0.08, Math.min(0.92, (e.clientX - r.left) / Math.max(1, r.width)));
                            setSampleSplits((prev) => ({ ...prev, [s.id]: frac }));
                          }}
                          onMouseLeave={() => setSampleSplits((prev) => ({ ...prev, [s.id]: 0.5 }))}
                          title={methodLabel ? `${translateSampleName(lang, s.name)} — ${methodLabel}` : s.name}
                        >
                          <div className="sample-wipe">
                            {s.showcase ? (
                              <>
                                <img src={afterUrl} alt={`${translateSampleName(lang, s.name)} ${t(lang, "after")}`} />
                                <img
                                  src={getThumbSrc(s)}
                                  alt={`${translateSampleName(lang, s.name)} ${t(lang, "before")}`}
                                  style={{ clipPath: `inset(0 ${(1 - splitPct) * 100}% 0 0)` }}
                                />
                                <div className="sample-wipe-divider" style={{ left: `${splitPct * 100}%` }} />
                                <span className="sample-wipe-tag l">{t(lang, "before")}</span>
                                <span className="sample-wipe-tag r">{t(lang, "after")}</span>
                              </>
                            ) : (
                              <img src={getThumbSrc(s)} alt={translateSampleName(lang, s.name)} />
                            )}
                          </div>
                          <span className="sample-tile-title">{translateSampleName(lang, s.name)}</span>
                          {methodLabel && <span className="sample-tile-method">{methodLabel}</span>}
                        </button>
                      );
                    })}
                  </div>
                </>
              )}
            </div>
          </div>
        )}

        {image && effectiveView === "side_by_side" && (
          <div className="side-by-side">
            <div className="sbs-pane">
              <span className="pane-label">{t(lang, "original")}</span>
              <div className="stage-plane" style={{ width: planeSize.w, height: planeSize.h, transform: stageTransform }}>
                <img
                  src={baselineSrc}
                  alt="Original"
                  className="stage-img"
                  style={{ width: "100%", height: "100%", objectFit: "contain", transform: result ? undefined : preEditTransform }}
                />
              </div>
            </div>
            <div className="sbs-pane">
              <span className="pane-label right">{t(lang, "enhanced")}</span>
              <div className="stage-plane" style={{ width: planeSize.w, height: planeSize.h, transform: stageTransform }}>
                <img
                  src={enhancedSrc}
                  alt="Enhanced"
                  className="stage-img"
                  style={{ width: "100%", height: "100%", objectFit: "contain" }}
                />
              </div>
            </div>
          </div>
        )}

        {image && effectiveView !== "side_by_side" && (
          <div className="stage-content" style={{ cursor: toolMode === "inspect" ? (isDraggingPan ? "grabbing" : "grab") : "crosshair" }}>
            <div className="stage-plane" style={{ width: planeSize.w, height: planeSize.h, transform: stageTransform }}>
              {/* Base layer */}
              <img
                src={effectiveView === "original" ? origSrc : enhancedSrc}
                alt={t(lang, "altPreview")}
                className="stage-img"
                style={{
                  width: planeSize.w,
                  height: planeSize.h,
                  objectFit: "contain",
                  transform: effectiveView === "original" ? preEditTransform : undefined,
                }}
              />

              {/* Split wipe layer */}
              {effectiveView === "split" && hasCompare && (
                <>
                  <img
                    src={baselineSrc}
                    alt={t(lang, "altOrigBaseline")}
                    className="stage-img"
                    style={{
                      position: "absolute",
                      inset: 0,
                      width: planeSize.w,
                      height: planeSize.h,
                      objectFit: "contain",
                      clipPath: `inset(0 ${(1 - splitPos) * 100}% 0 0)`,
                    }}
                  />
                  <div
                    className="split-handle"
                    style={{ left: `${splitPos * 100}%` }}
                    onMouseDown={(e) => {
                      e.stopPropagation();
                      setIsDraggingSplit(true);
                    }}
                  >
                    <div className="split-knob">
                      <MoveHorizontal size={14} />
                    </div>
                  </div>
                  <span className="pane-label">{t(lang, "before")}</span>
                  <span className="pane-label right" style={{ color: "var(--accent)", borderColor: "rgba(229,169,60,0.4)" }}>
                    {t(lang, "after")}
                  </span>
                </>
              )}

              {/* Heatmap overlay */}
              {effectiveView === "heatmap" && result && (
                <img
                  src={result.heatmap_url}
                  alt={t(lang, "altDiffHeatmap")}
                  className="stage-img"
                  style={{
                    position: "absolute",
                    inset: 0,
                    width: planeSize.w,
                    height: planeSize.h,
                    objectFit: "contain",
                    opacity: heatmapOpacity,
                    mixBlendMode: "screen",
                  }}
                />
              )}

              {/* Highlight/shadow clipping warning overlay (J) */}
              {showClipping && (
                <canvas
                  ref={clipCanvasRef}
                  style={{
                    position: "absolute",
                    inset: 0,
                    width: planeSize.w,
                    height: planeSize.h,
                    pointerEvents: "none",
                    zIndex: 8,
                    imageRendering: "pixelated",
                  }}
                />
              )}

              {/* Inpaint mask overlay canvas */}
              <canvas
                ref={inpaintCanvasRef}
                className="mask-overlay-canvas"
                style={{
                  opacity: toolMode === "paint_inpaint" ? 0.62 : 0.28,
                  pointerEvents: toolMode === "paint_inpaint" ? "auto" : "none",
                }}
                onMouseDown={(e) => {
                  if (toolMode !== "paint_inpaint") return;
                  e.stopPropagation();
                  if (maskTool === "sam") {
                    void samSelectAtEvent(e);
                  } else if (maskTool === "magic") {
                    magicSelectAtEvent(e);
                  } else {
                    isDrawing.current = true;
                    paintAtEvent(e);
                  }
                }}
                onMouseMove={(e) => {
                  if (toolMode === "paint_inpaint" && maskTool === "brush" && isDrawing.current) {
                    e.stopPropagation();
                    paintAtEvent(e);
                  }
                }}
              />

              {/* Protect mask overlay canvas */}
              <canvas
                ref={protectCanvasRef}
                className="mask-overlay-canvas"
                style={{
                  opacity: toolMode === "paint_protect" ? 0.62 : 0.24,
                  pointerEvents: toolMode === "paint_protect" ? "auto" : "none",
                }}
                onMouseDown={(e) => {
                  if (toolMode !== "paint_protect") return;
                  e.stopPropagation();
                  if (maskTool === "sam") {
                    void samSelectAtEvent(e);
                  } else if (maskTool === "magic") {
                    magicSelectAtEvent(e);
                  } else {
                    isDrawing.current = true;
                    paintAtEvent(e);
                  }
                }}
                onMouseMove={(e) => {
                  if (toolMode === "paint_protect" && maskTool === "brush" && isDrawing.current) {
                    e.stopPropagation();
                    paintAtEvent(e);
                  }
                }}
              />

              {/* Refocus reticle when Depth Bokeh focus point is selected */}
              {focusReticle && (
                <div
                  className="focus-reticle"
                  style={{ left: `${focusReticle.rx * 100}%`, top: `${focusReticle.ry * 100}%` }}
                />
              )}

              {/* Crop overlay with 8 resize handles */}
              {toolMode === "crop" && crop && (
                <div
                  className="crop-box"
                  style={{
                    left: `${crop.x * 100}%`,
                    top: `${crop.y * 100}%`,
                    width: `${crop.w * 100}%`,
                    height: `${crop.h * 100}%`,
                  }}
                  onMouseDown={(e) => {
                    e.stopPropagation();
                    cropDrag.current = { handle: "move", startX: e.clientX, startY: e.clientY, orig: { ...crop } };
                  }}
                >
                  <div className="crop-thirds" />
                  {(["nw", "n", "ne", "e", "se", "s", "sw", "w"] as CropHandle[]).map((h) => (
                    <div
                      key={h}
                      className={`crop-handle crop-handle-${h}`}
                      onMouseDown={(e) => {
                        e.stopPropagation();
                        cropDrag.current = { handle: h, startX: e.clientX, startY: e.clientY, orig: { ...crop } };
                      }}
                    />
                  ))}
                </div>
              )}
            </div>

            {/* Dual Magnifier Loupe */}
            {effectiveView === "loupe" && result && cursorStage && (
              <div className="loupe-ring" style={{ left: cursorStage.x, top: cursorStage.y }}>
                <div
                  style={{
                    position: "absolute",
                    inset: 0,
                    overflow: "hidden",
                    clipPath: "inset(0 50% 0 0)",
                    backgroundImage: `url(${baselineSrc})`,
                    backgroundSize: `${planeSize.w * loupePower}px ${planeSize.h * loupePower}px`,
                    backgroundPosition: `${110 - cursorStage.rx * planeSize.w * loupePower}px ${
                      110 - cursorStage.ry * planeSize.h * loupePower
                    }px`,
                    backgroundRepeat: "no-repeat",
                  }}
                />
                <div
                  style={{
                    position: "absolute",
                    inset: 0,
                    overflow: "hidden",
                    clipPath: "inset(0 0 0 50%)",
                    backgroundImage: `url(${enhancedSrc})`,
                    backgroundSize: `${planeSize.w * loupePower}px ${planeSize.h * loupePower}px`,
                    backgroundPosition: `${110 - cursorStage.rx * planeSize.w * loupePower}px ${
                      110 - cursorStage.ry * planeSize.h * loupePower
                    }px`,
                    backgroundRepeat: "no-repeat",
                  }}
                />
                <div className="loupe-divider" />
                <span className="loupe-tag l">{t(lang, "before")}</span>
                <span className="loupe-tag r">{t(lang, "after")}</span>
              </div>
            )}

            {/* Peek label */}
            {spacePeek && <span className="pane-label">{t(lang, "peekHoldSpace")}</span>}
          </div>
        )}

        {/* Live Pixel Inspector HUD pill */}
        {image && pixelInfo && (toolMode === "inspect" || toolMode === "eyedropper") && (
          <div className="pixel-hud tabular" aria-live="off">
            <span className="pixel-swatch" style={{ background: pixelInfo.hex }} />
            <span>{pixelInfo.x},{pixelInfo.y}</span>
            <span className="pixel-sep">·</span>
            <span>RGB {pixelInfo.r},{pixelInfo.g},{pixelInfo.b}</span>
            <span className="pixel-sep">·</span>
            <span>{pixelInfo.hex}</span>
            <span className="pixel-sep">·</span>
            <span>L* {pixelInfo.lstar}</span>
          </div>
        )}

        {/* Active job progress HUD */}
        {activeJob && (activeJob.status === "queued" || activeJob.status === "running") && (
          <div className="progress-hud">
            <div className="progress-hud-row">
              <span>{translateRuntimeStatus(lang, activeJob.message)}</span>
              <span className="tabular">{Math.round(activeJob.progress * 100)}%</span>
              <button className="link-btn" style={{ color: "var(--danger)" }} onClick={onCancelJob}>
                {t(lang, "cancel")}
              </button>
            </div>
            <div className="progress-track">
              <div className="progress-fill" style={{ width: `${Math.max(4, activeJob.progress * 100)}%` }} />
            </div>
          </div>
        )}
      </div>
    </div>
  );
};

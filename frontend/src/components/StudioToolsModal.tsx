import React, { useEffect, useRef, useState } from "react";
import { X, Download, Plus, Sparkles, CheckCircle2, AlertCircle, RotateCcw } from "lucide-react";
import {
  PASSPORT_TEMPLATES,
  PRODUCT_PRESETS,
  renderPassport4x6Sheet,
  renderPassportPhoto,
  renderProductStudioCanvas,
  unwarpDocumentQuad,
  type PassportCompliance,
  type PassportTemplateSpec,
  type ProductPresetSpec,
  type QuadPoint,
} from "../edge/commercialTools";
import {
  SKY_PRESETS,
  buildOutpaintPadAndMask,
  mergeExposureBracketsMertens,
  replaceSkyCanvas,
  type SkyPresetSpec,
} from "../edge/proPhotoTools";
import { t, type Lang } from "../i18n";
import type { ImageRecord } from "../types";

export type StudioToolTab = "product" | "passport" | "scanner" | "hdr" | "sky" | "uncrop";

interface StudioToolsModalProps {
  lang: Lang;
  open: boolean;
  initialTab?: StudioToolTab;
  activeImage: ImageRecord | null;
  activeSrc: string | null;
  queueImages?: Array<{ id: string; name: string; url: string }>;
  onClose: () => void;
  onComputeSubjectMask: (imageId: string) => Promise<Float32Array | null>;
  onRunOutpaint?: (paddedCanvas: HTMLCanvasElement, maskDataUrl: string, onProgress?: (frac: number, msg: string) => void) => Promise<HTMLCanvasElement>;
  onAddCanvasToQueue: (canvas: HTMLCanvasElement, name: string) => Promise<void>;
}

const DEFAULT_QUAD: [QuadPoint, QuadPoint, QuadPoint, QuadPoint] = [
  { x: 0.12, y: 0.12 },
  { x: 0.88, y: 0.12 },
  { x: 0.88, y: 0.88 },
  { x: 0.12, y: 0.88 },
];

export const StudioToolsModal: React.FC<StudioToolsModalProps> = ({
  lang,
  open,
  initialTab = "product",
  activeImage,
  activeSrc,
  queueImages = [],
  onClose,
  onComputeSubjectMask,
  onRunOutpaint,
  onAddCanvasToQueue,
}) => {
  const [tab, setTab] = useState<StudioToolTab>(initialTab);
  const [srcImg, setSrcImg] = useState<HTMLImageElement | null>(null);
  const [mask, setMask] = useState<Float32Array | null>(null);
  const [busyMask, setBusyMask] = useState(false);

  // Wave B state (HDR Merge, Sky Replace, Smart Uncrop)
  const [hdrSelected, setHdrSelected] = useState<string[]>([]);
  const [hdrResult, setHdrResult] = useState<HTMLCanvasElement | null>(null);
  const [hdrBusy, setHdrBusy] = useState(false);
  const [skyPreset, setSkyPreset] = useState<SkyPresetSpec["id"]>("golden_hour");
  const [skyBlend, setSkyBlend] = useState(0.85);
  const [skyRelight, setSkyRelight] = useState(0.28);
  const [uncropAspect, setUncropAspect] = useState<"16:9" | "9:16" | "4:5" | "1:1" | "3:2">("16:9");
  const [uncropResult, setUncropResult] = useState<HTMLCanvasElement | null>(null);
  const [uncropBusy, setUncropBusy] = useState(false);
  const [uncropMsg, setUncropMsg] = useState<string>("");

  // Product Studio state
  const [prodPreset, setProdPreset] = useState<ProductPresetSpec["id"]>("amazon");
  const [prodBg, setProdBg] = useState("#ffffff");
  const [prodGrad, setProdGrad] = useState(true);
  const [contactShadow, setContactShadow] = useState(0.55);
  const [dropShadow, setDropShadow] = useState(0.32);
  const [reflection, setReflection] = useState(0.22);

  // Passport state
  const [passTpl, setPassTpl] = useState<PassportTemplateSpec["id"]>("us_2x2");
  const [passShowSheet, setPassShowSheet] = useState(true);
  const [compliance, setCompliance] = useState<PassportCompliance | null>(null);

  // Doc Scanner state
  const [quad, setQuad] = useState<[QuadPoint, QuadPoint, QuadPoint, QuadPoint]>(DEFAULT_QUAD);
  const [cleanShadows, setCleanShadows] = useState(true);
  const [whiteboardMode, setWhiteboardMode] = useState(false);
  const [deglare, setDeglare] = useState(true);
  const [scannerWarpedUrl, setScannerWarpedUrl] = useState<string | null>(null);
  const dragCornerRef = useRef<number | null>(null);
  const quadStageRef = useRef<HTMLDivElement>(null);

  const previewCanvasRef = useRef<HTMLCanvasElement>(null);
  const fullCanvasRef = useRef<HTMLCanvasElement | null>(null);

  useEffect(() => {
    if (open) {
      setTab(initialTab);
      if (hdrSelected.length === 0 && queueImages.length >= 2) {
        setHdrSelected(queueImages.slice(0, 3).map((q) => q.id));
      }
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [open, initialTab]);

  useEffect(() => {
    if (!open || !activeSrc) {
      setSrcImg(null);
      setMask(null);
      setScannerWarpedUrl(null);
      return;
    }
    let alive = true;
    const im = new Image();
    im.crossOrigin = "anonymous";
    im.onload = () => {
      if (alive) setSrcImg(im);
    };
    im.src = activeSrc;
    return () => {
      alive = false;
    };
  }, [open, activeSrc]);

  // Render Product Studio live preview
  useEffect(() => {
    if (!open || tab !== "product" || !srcImg || !previewCanvasRef.current) return;
    const { canvas } = renderProductStudioCanvas(srcImg, mask, {
      presetId: prodPreset,
      bgColor: prodBg,
      studioGradient: prodGrad,
      contactShadow,
      dropShadow,
      reflection,
      previewMaxDim: 680,
    });
    const pv = previewCanvasRef.current;
    pv.width = canvas.width;
    pv.height = canvas.height;
    pv.getContext("2d")!.drawImage(canvas, 0, 0);
  }, [open, tab, srcImg, mask, prodPreset, prodBg, prodGrad, contactShadow, dropShadow, reflection]);

  // Render Passport single or 4x6" print sheet preview
  useEffect(() => {
    if (!open || tab !== "passport" || !srcImg || !previewCanvasRef.current) return;
    const { canvas: single, compliance: comp } = renderPassportPhoto(srcImg, mask, passTpl, "#ffffff");
    setCompliance(comp);
    const displayCv = passShowSheet ? renderPassport4x6Sheet(single, passTpl) : single;
    fullCanvasRef.current = displayCv;
    const pv = previewCanvasRef.current;
    const sc = Math.min(1, 680 / Math.max(displayCv.width, displayCv.height));
    pv.width = Math.max(1, Math.round(displayCv.width * sc));
    pv.height = Math.max(1, Math.round(displayCv.height * sc));
    pv.getContext("2d")!.drawImage(displayCv, 0, 0, pv.width, pv.height);
  }, [open, tab, srcImg, mask, passTpl, passShowSheet]);

  // Render Sky Replace live preview
  useEffect(() => {
    if (!open || tab !== "sky" || !srcImg || !previewCanvasRef.current) return;
    const out = replaceSkyCanvas(srcImg, skyPreset, skyBlend, skyRelight, null);
    fullCanvasRef.current = out;
    const pv = previewCanvasRef.current;
    const sc = Math.min(1, 680 / Math.max(out.width, out.height));
    pv.width = Math.max(1, Math.round(out.width * sc));
    pv.height = Math.max(1, Math.round(out.height * sc));
    pv.getContext("2d")!.drawImage(out, 0, 0, pv.width, pv.height);
  }, [open, tab, srcImg, skyPreset, skyBlend, skyRelight]);

  // Render HDR Merge or Uncrop preview onto canvas
  useEffect(() => {
    if (!open || !previewCanvasRef.current) return;
    const cv = tab === "hdr" ? hdrResult : tab === "uncrop" ? uncropResult : null;
    if (!cv) return;
    fullCanvasRef.current = cv;
    const pv = previewCanvasRef.current;
    const sc = Math.min(1, 680 / Math.max(cv.width, cv.height));
    pv.width = Math.max(1, Math.round(cv.width * sc));
    pv.height = Math.max(1, Math.round(cv.height * sc));
    pv.getContext("2d")!.drawImage(cv, 0, 0, pv.width, pv.height);
  }, [open, tab, hdrResult, uncropResult]);

  if (!open) return null;

  const handleRunHdrMerge = async () => {
    const urls = queueImages.filter((q) => hdrSelected.includes(q.id)).map((q) => q.url);
    if (urls.length < 2 || hdrBusy) return;
    setHdrBusy(true);
    try {
      const merged = await mergeExposureBracketsMertens(urls);
      setHdrResult(merged);
    } finally {
      setHdrBusy(false);
    }
  };

  const handleRunUncrop = async () => {
    if (!srcImg || uncropBusy) return;
    setUncropBusy(true);
    setUncropMsg(t(lang, "stUncropRunning"));
    try {
      const { paddedCanvas, maskDataUrl } = buildOutpaintPadAndMask(srcImg, uncropAspect);
      if (onRunOutpaint) {
        const resCv = await onRunOutpaint(paddedCanvas, maskDataUrl, (_f, msg) => setUncropMsg(msg));
        setUncropResult(resCv);
        setUncropMsg("");
      } else {
        setUncropResult(paddedCanvas);
        setUncropMsg("");
      }
    } catch (err) {
      setUncropMsg(err instanceof Error ? err.message : String(err));
    } finally {
      setUncropBusy(false);
    }
  };

  const handleRunCutout = async () => {
    if (!activeImage || busyMask) return;
    setBusyMask(true);
    try {
      const m = await onComputeSubjectMask(activeImage.id);
      if (m) setMask(m);
    } finally {
      setBusyMask(false);
    }
  };

  const downloadCanvas = (cv: HTMLCanvasElement, filename: string) => {
    cv.toBlob((b) => {
      if (!b) return;
      const url = URL.createObjectURL(b);
      const a = document.createElement("a");
      a.href = url;
      a.download = filename;
      document.body.appendChild(a);
      a.click();
      a.remove();
      URL.revokeObjectURL(url);
    }, "image/png");
  };

  const handleExportCurrent = async (addToQueue: boolean) => {
    if (!srcImg || !activeImage) return;
    const stem = activeImage.name.replace(/\.[^.]+$/, "");
    let outCv: HTMLCanvasElement;
    let outName: string;
    if (tab === "product") {
      outCv = renderProductStudioCanvas(srcImg, mask, {
        presetId: prodPreset,
        bgColor: prodBg,
        studioGradient: prodGrad,
        contactShadow,
        dropShadow,
        reflection,
      }).canvas;
      outName = `${stem}_${prodPreset}.png`;
    } else if (tab === "passport") {
      const { canvas: single } = renderPassportPhoto(srcImg, mask, passTpl, "#ffffff");
      outCv = passShowSheet ? renderPassport4x6Sheet(single, passTpl) : single;
      outName = passShowSheet ? `${stem}_${passTpl}_4x6_sheet.png` : `${stem}_${passTpl}.png`;
    } else if (tab === "hdr" && hdrResult) {
      outCv = hdrResult;
      outName = `${stem}_hdr_mertens.png`;
    } else if (tab === "sky") {
      outCv = replaceSkyCanvas(srcImg, skyPreset, skyBlend, skyRelight, null);
      outName = `${stem}_sky_${skyPreset}.png`;
    } else if (tab === "uncrop" && uncropResult) {
      outCv = uncropResult;
      outName = `${stem}_uncrop_${uncropAspect.replace(":", "x")}.png`;
    } else {
      outCv = unwarpDocumentQuad(srcImg, quad, { cleanShadows, whiteboardMode, deglare });
      outName = `${stem}_scanned.png`;
    }
    if (addToQueue) {
      await onAddCanvasToQueue(outCv, outName);
      onClose();
    } else {
      downloadCanvas(outCv, outName);
    }
  };

  const handleQuadPointerMove = (e: React.PointerEvent) => {
    if (dragCornerRef.current === null || !quadStageRef.current) return;
    const rect = quadStageRef.current.getBoundingClientRect();
    const rx = Math.max(0.01, Math.min(0.99, (e.clientX - rect.left) / Math.max(1, rect.width)));
    const ry = Math.max(0.01, Math.min(0.99, (e.clientY - rect.top) / Math.max(1, rect.height)));
    const idx = dragCornerRef.current;
    setQuad((prev) => {
      const next = [...prev] as [QuadPoint, QuadPoint, QuadPoint, QuadPoint];
      next[idx] = { x: rx, y: ry };
      return next;
    });
  };

  const handlePreviewUnwarp = () => {
    if (!srcImg) return;
    const warped = unwarpDocumentQuad(srcImg, quad, { cleanShadows, whiteboardMode, deglare });
    setScannerWarpedUrl(warped.toDataURL("image/png"));
  };

  return (
    <div className="modal-backdrop" onClick={onClose}>
      <div className="modal-card studio-tools-modal" onClick={(e) => e.stopPropagation()}>
        <div className="modal-header">
          <div style={{ display: "flex", alignItems: "center", gap: 12 }}>
            <h2 style={{ margin: 0, fontSize: 15, fontWeight: 700 }}>{t(lang, "studioToolsTitle")}</h2>
            <div className="segmented" style={{ flexWrap: "wrap" }}>
              <button type="button" className={`segmented-btn ${tab === "product" ? "active" : ""}`} onClick={() => setTab("product")}>
                {t(lang, "stTabProduct")}
              </button>
              <button type="button" className={`segmented-btn ${tab === "passport" ? "active" : ""}`} onClick={() => setTab("passport")}>
                {t(lang, "stTabPassport")}
              </button>
              <button type="button" className={`segmented-btn ${tab === "scanner" ? "active" : ""}`} onClick={() => setTab("scanner")}>
                {t(lang, "stTabScanner")}
              </button>
              <button type="button" className={`segmented-btn ${tab === "hdr" ? "active" : ""}`} onClick={() => setTab("hdr")}>
                {t(lang, "stTabHdr")}
              </button>
              <button type="button" className={`segmented-btn ${tab === "sky" ? "active" : ""}`} onClick={() => setTab("sky")}>
                {t(lang, "stTabSky")}
              </button>
              <button type="button" className={`segmented-btn ${tab === "uncrop" ? "active" : ""}`} onClick={() => setTab("uncrop")}>
                {t(lang, "stTabUncrop")}
              </button>
            </div>
          </div>
          <button type="button" className="tool-btn tool-btn-quiet" onClick={onClose} aria-label="Close">
            <X size={16} />
          </button>
        </div>

        <div className="studio-tools-body">
          <div className="studio-tools-preview">
            {!srcImg && <div style={{ color: "var(--ink-muted)", fontSize: 13 }}>{t(lang, "stNeedImage")}</div>}

            {srcImg && (tab === "product" || tab === "passport" || tab === "sky" || (tab === "hdr" && hdrResult) || (tab === "uncrop" && uncropResult)) && (
              <canvas ref={previewCanvasRef} className="studio-tools-canvas" />
            )}

            {tab === "hdr" && !hdrResult && (
              <div style={{ color: "var(--ink-muted)", fontSize: 13, textAlign: "center", maxWidth: 340 }}>
                {t(lang, "stHdrHint")}
              </div>
            )}

            {tab === "uncrop" && !uncropResult && srcImg && (
              <img src={activeSrc || ""} alt="Uncrop source" className="studio-tools-canvas" style={{ opacity: uncropBusy ? 0.45 : 0.9 }} />
            )}

            {srcImg && tab === "scanner" && (
              scannerWarpedUrl ? (
                <div style={{ display: "flex", flexDirection: "column", alignItems: "center", gap: 8, width: "100%", height: "100%", justifyContent: "center" }}>
                  <img src={scannerWarpedUrl} alt="Unwarped document" className="studio-tools-canvas" />
                  <button type="button" className="tool-btn" onClick={() => setScannerWarpedUrl(null)}>
                    <RotateCcw size={13} /> {t(lang, "stEditCorners")}
                  </button>
                </div>
              ) : (
                <div
                  ref={quadStageRef}
                  className="quad-stage"
                  onPointerMove={handleQuadPointerMove}
                  onPointerUp={() => { dragCornerRef.current = null; }}
                  onPointerLeave={() => { dragCornerRef.current = null; }}
                >
                  <img src={activeSrc || ""} alt="Source document" draggable={false} />
                  <svg className="quad-svg" viewBox="0 0 100 100" preserveAspectRatio="none">
                    <polygon
                      points={quad.map((p) => `${p.x * 100},${p.y * 100}`).join(" ")}
                      fill="rgba(229,169,60,0.12)"
                      stroke="#e5a93c"
                      strokeWidth="0.6"
                      vectorEffect="non-scaling-stroke"
                    />
                  </svg>
                  {quad.map((p, idx) => (
                    <button
                      key={idx}
                      type="button"
                      className="quad-handle"
                      style={{ left: `${p.x * 100}%`, top: `${p.y * 100}%` }}
                      onPointerDown={(e) => {
                        e.stopPropagation();
                        dragCornerRef.current = idx;
                        e.currentTarget.setPointerCapture(e.pointerId);
                      }}
                      aria-label={`Corner ${idx + 1}`}
                    />
                  ))}
                </div>
              )
            )}
          </div>

          <div className="studio-tools-side">
            {tab === "product" && (
              <>
                <div className="field-label"><span>{t(lang, "stMarketplacePreset")}</span></div>
                <div className="lut-chip-row">
                  {PRODUCT_PRESETS.map((p) => (
                    <button
                      key={p.id}
                      type="button"
                      className={`lut-chip ${prodPreset === p.id ? "active" : ""}`}
                      onClick={() => {
                        setProdPreset(p.id);
                        setProdBg(p.bgHex);
                      }}
                    >
                      {lang === "zh" ? p.labelZh : p.label}
                    </button>
                  ))}
                </div>
                <button type="button" className="tool-btn" style={{ width: "100%", justifyContent: "center", margin: "6px 0" }} onClick={() => void handleRunCutout()} disabled={busyMask || !activeImage}>
                  <Sparkles size={13} color="var(--accent)" /> {busyMask ? t(lang, "scanning") : mask ? t(lang, "stCutoutApplied") : t(lang, "stAutoCutout")}
                </button>
                <div className="field-label" style={{ marginTop: 8 }}><span>{t(lang, "bgColor")}</span></div>
                <div style={{ display: "flex", gap: 6, marginBottom: 10 }}>
                  {["#ffffff", "#f7f8fa", "#f2eee8", "#1c1f26"].map((c) => (
                    <button
                      key={c}
                      type="button"
                      className={`bg-swatch ${prodBg === c ? "active" : ""}`}
                      style={{ background: c }}
                      onClick={() => setProdBg(c)}
                    />
                  ))}
                  <label style={{ display: "inline-flex", alignItems: "center", gap: 5, fontSize: 11.5, color: "var(--ink-secondary)", marginLeft: "auto" }}>
                    <input type="checkbox" checked={prodGrad} onChange={(e) => setProdGrad(e.target.checked)} />
                    {t(lang, "stGradient")}
                  </label>
                </div>
                <label className="st-slider-label">
                  <span>{t(lang, "stContactShadow")}</span><span className="tabular">{Math.round(contactShadow * 100)}%</span>
                </label>
                <input type="range" className="slider" min={0} max={1} step={0.05} value={contactShadow} onChange={(e) => setContactShadow(Number(e.target.value))} />
                <label className="st-slider-label">
                  <span>{t(lang, "stDropShadow")}</span><span className="tabular">{Math.round(dropShadow * 100)}%</span>
                </label>
                <input type="range" className="slider" min={0} max={1} step={0.05} value={dropShadow} onChange={(e) => setDropShadow(Number(e.target.value))} />
                <label className="st-slider-label">
                  <span>{t(lang, "stReflection")}</span><span className="tabular">{Math.round(reflection * 100)}%</span>
                </label>
                <input type="range" className="slider" min={0} max={1} step={0.05} value={reflection} onChange={(e) => setReflection(Number(e.target.value))} />
              </>
            )}

            {tab === "passport" && (
              <>
                <div className="field-label"><span>{t(lang, "stCountryTemplate")}</span></div>
                <div className="lut-chip-row">
                  {PASSPORT_TEMPLATES.map((tpl) => (
                    <button
                      key={tpl.id}
                      type="button"
                      className={`lut-chip ${passTpl === tpl.id ? "active" : ""}`}
                      onClick={() => setPassTpl(tpl.id)}
                    >
                      {lang === "zh" ? tpl.labelZh : tpl.label}
                    </button>
                  ))}
                </div>
                <button type="button" className="tool-btn" style={{ width: "100%", justifyContent: "center", margin: "8px 0" }} onClick={() => void handleRunCutout()} disabled={busyMask || !activeImage}>
                  <Sparkles size={13} color="var(--accent)" /> {busyMask ? t(lang, "scanning") : mask ? t(lang, "stCutoutApplied") : t(lang, "stAutoWhiteBg")}
                </button>
                <div className="segmented" style={{ width: "100%", marginBottom: 10 }}>
                  <button type="button" className={`segmented-btn ${!passShowSheet ? "active" : ""}`} style={{ flex: 1 }} onClick={() => setPassShowSheet(false)}>
                    {t(lang, "stSinglePhoto")}
                  </button>
                  <button type="button" className={`segmented-btn ${passShowSheet ? "active" : ""}`} style={{ flex: 1 }} onClick={() => setPassShowSheet(true)}>
                    {t(lang, "stPrintSheet4x6")}
                  </button>
                </div>
                {compliance && (
                  <div className="st-compliance-box">
                    <div className="st-comp-row">
                      {compliance.bgUniformityPct >= 70 ? <CheckCircle2 size={13} color="var(--success)" /> : <AlertCircle size={13} color="var(--accent)" />}
                      <span>{t(lang, "stCompBg")}: <strong>{compliance.bgUniformityPct}%</strong></span>
                    </div>
                    <div className="st-comp-row">
                      {compliance.brightnessOk ? <CheckCircle2 size={13} color="var(--success)" /> : <AlertCircle size={13} color="var(--accent)" />}
                      <span>{t(lang, "stCompExposure")}: <strong>{compliance.brightnessOk ? "OK" : "Check"}</strong></span>
                    </div>
                    <div className="st-comp-row">
                      {compliance.clippingOk ? <CheckCircle2 size={13} color="var(--success)" /> : <AlertCircle size={13} color="var(--accent)" />}
                      <span>{t(lang, "stCompFraming")}: <strong>{compliance.subjectCoveragePct}%</strong></span>
                    </div>
                  </div>
                )}
              </>
            )}

            {tab === "scanner" && (
              <>
                <p style={{ fontSize: 12, color: "var(--ink-secondary)", margin: "0 0 10px" }}>
                  {t(lang, "stScannerHint")}
                </p>
                <label className="st-check-row">
                  <input type="checkbox" checked={cleanShadows} onChange={(e) => setCleanShadows(e.target.checked)} />
                  <span>{t(lang, "stCleanShadows")}</span>
                </label>
                <label className="st-check-row">
                  <input type="checkbox" checked={whiteboardMode} onChange={(e) => setWhiteboardMode(e.target.checked)} />
                  <span>{t(lang, "stWhiteboard")}</span>
                </label>
                <label className="st-check-row">
                  <input type="checkbox" checked={deglare} onChange={(e) => setDeglare(e.target.checked)} />
                  <span>{t(lang, "stDeglare")}</span>
                </label>
                <button type="button" className="tool-btn" style={{ width: "100%", justifyContent: "center", marginTop: 10 }} onClick={handlePreviewUnwarp} disabled={!srcImg}>
                  <Sparkles size={13} color="var(--accent)" /> {t(lang, "stUnwarpPreview")}
                </button>
              </>
            )}

            {tab === "hdr" && (
              <>
                <div className="field-label"><span>{t(lang, "stHdrSelectLabel")}</span></div>
                <div style={{ display: "flex", flexDirection: "column", gap: 4, maxHeight: 200, overflowY: "auto" }}>
                  {queueImages.map((q) => {
                    const checked = hdrSelected.includes(q.id);
                    return (
                      <label key={q.id} className="st-check-row" style={{ padding: "3px 4px" }}>
                        <input
                          type="checkbox"
                          checked={checked}
                          onChange={() =>
                            setHdrSelected((prev) =>
                              checked ? prev.filter((x) => x !== q.id) : [...prev.slice(-4), q.id]
                            )
                          }
                        />
                        <span style={{ fontSize: 11.5, overflow: "hidden", textOverflow: "ellipsis", whiteSpace: "nowrap" }}>{q.name}</span>
                      </label>
                    );
                  })}
                </div>
                <button
                  type="button"
                  className="tool-btn"
                  style={{ width: "100%", justifyContent: "center", marginTop: 8 }}
                  disabled={hdrSelected.length < 2 || hdrBusy}
                  onClick={() => void handleRunHdrMerge()}
                >
                  <Sparkles size={13} color="var(--accent)" /> {hdrBusy ? t(lang, "scanning") : t(lang, "stMergeHdrBtn")}
                </button>
              </>
            )}

            {tab === "sky" && (
              <>
                <div className="field-label"><span>{t(lang, "stSkyPresetLabel")}</span></div>
                <div className="lut-chip-row">
                  {SKY_PRESETS.map((s) => (
                    <button
                      key={s.id}
                      type="button"
                      className={`lut-chip ${skyPreset === s.id ? "active" : ""}`}
                      onClick={() => setSkyPreset(s.id)}
                    >
                      {lang === "zh" ? s.labelZh : s.label}
                    </button>
                  ))}
                </div>
                <label className="st-slider-label">
                  <span>{t(lang, "stSkyBlend")}</span><span className="tabular">{Math.round(skyBlend * 100)}%</span>
                </label>
                <input type="range" className="slider" min={0} max={1} step={0.05} value={skyBlend} onChange={(e) => setSkyBlend(Number(e.target.value))} />
                <label className="st-slider-label">
                  <span>{t(lang, "stSkyRelight")}</span><span className="tabular">{Math.round(skyRelight * 100)}%</span>
                </label>
                <input type="range" className="slider" min={0} max={1} step={0.05} value={skyRelight} onChange={(e) => setSkyRelight(Number(e.target.value))} />
              </>
            )}

            {tab === "uncrop" && (
              <>
                <div className="field-label"><span>{t(lang, "stUncropAspect")}</span></div>
                <div className="lut-chip-row">
                  {(["16:9", "9:16", "4:5", "1:1", "3:2"] as const).map((ar) => (
                    <button
                      key={ar}
                      type="button"
                      className={`lut-chip ${uncropAspect === ar ? "active" : ""}`}
                      onClick={() => { setUncropAspect(ar); setUncropResult(null); }}
                    >
                      {ar}
                    </button>
                  ))}
                </div>
                <button
                  type="button"
                  className="tool-btn"
                  style={{ width: "100%", justifyContent: "center", marginTop: 8 }}
                  disabled={!srcImg || uncropBusy}
                  onClick={() => void handleRunUncrop()}
                >
                  <Sparkles size={13} color="var(--accent)" /> {uncropBusy ? t(lang, "stUncropRunning") : t(lang, "stUncropRunBtn")}
                </button>
                {uncropMsg && <div style={{ fontSize: 11, color: "var(--ink-secondary)", marginTop: 6 }}>{uncropMsg}</div>}
              </>
            )}

            <div className="studio-tools-actions">
              <button
                type="button"
                className="primary-btn"
                disabled={!srcImg || (tab === "hdr" && !hdrResult) || (tab === "uncrop" && !uncropResult)}
                onClick={() => void handleExportCurrent(false)}
              >
                <Download size={14} /> {t(lang, "stDownloadPng")}
              </button>
              <button
                type="button"
                className="tool-btn"
                style={{ width: "100%", justifyContent: "center" }}
                disabled={!srcImg || (tab === "hdr" && !hdrResult) || (tab === "uncrop" && !uncropResult)}
                onClick={() => void handleExportCurrent(true)}
              >
                <Plus size={14} /> {t(lang, "stAddToQueue")}
              </button>
            </div>
          </div>
        </div>
      </div>
    </div>
  );
};

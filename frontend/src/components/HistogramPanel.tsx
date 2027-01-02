import React, { useEffect, useRef, useState } from "react";
import { t, type Lang } from "../i18n";
import type { EnhanceResult } from "../types";

interface HistogramPanelProps {
  lang: Lang;
  sourceUrl: string | null;
  result: EnhanceResult | null;
  showClipping: boolean;
  onToggleClipping: () => void;
  haloGuard: number;
}

interface HistStats {
  shadowClipPct: number;
  highlightClipPct: number;
  dynamicRangePct: number;
}

export const HistogramPanel: React.FC<HistogramPanelProps> = ({
  lang,
  sourceUrl,
  result,
  showClipping,
  onToggleClipping,
  haloGuard,
}) => {
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const [stats, setStats] = useState<HistStats | null>(null);

  useEffect(() => {
    if (!sourceUrl || !canvasRef.current) {
      setStats(null);
      return;
    }
    let alive = true;
    const img = new Image();
    img.crossOrigin = "anonymous";
    img.onload = () => {
      if (!alive || !canvasRef.current) return;
      const sampleW = 224;
      const sampleH = Math.max(24, Math.round((img.naturalHeight / Math.max(1, img.naturalWidth)) * sampleW));
      const off = document.createElement("canvas");
      off.width = sampleW;
      off.height = sampleH;
      const oCtx = off.getContext("2d");
      if (!oCtx) return;
      oCtx.drawImage(img, 0, 0, sampleW, sampleH);
      const data = oCtx.getImageData(0, 0, sampleW, sampleH).data;

      const rBins = new Uint32Array(256);
      const gBins = new Uint32Array(256);
      const bBins = new Uint32Array(256);
      const lBins = new Uint32Array(256);
      let opaque = 0;
      let shClip = 0;
      let hiClip = 0;

      for (let i = 0; i < data.length; i += 4) {
        if (data[i + 3] < 200) continue;
        const r = data[i];
        const g = data[i + 1];
        const b = data[i + 2];
        const l = Math.min(255, Math.round(0.2126 * r + 0.7152 * g + 0.0722 * b));
        rBins[r]++;
        gBins[g]++;
        bBins[b]++;
        lBins[l]++;
        opaque++;
        if (r <= 2 && g <= 2 && b <= 2) shClip++;
        if (r >= 253 || g >= 253 || b >= 253) hiClip++;
      }

      if (opaque === 0) {
        setStats(null);
        return;
      }

      // Dynamic range from p02..p98 of luminance
      let acc = 0, p02 = 0, p98 = 255;
      const t02 = opaque * 0.02;
      const t98 = opaque * 0.98;
      for (let i = 0; i < 256; i++) {
        acc += lBins[i];
        if (acc >= t02 && p02 === 0) p02 = i;
        if (acc >= t98) { p98 = i; break; }
      }

      setStats({
        shadowClipPct: Math.round((shClip / opaque) * 1000) / 10,
        highlightClipPct: Math.round((hiClip / opaque) * 1000) / 10,
        dynamicRangePct: Math.round(((p98 - p02) / 255) * 100),
      });

      const cv = canvasRef.current;
      const ctx = cv.getContext("2d");
      if (!ctx) return;
      const W = cv.width;
      const H = cv.height;
      ctx.clearRect(0, 0, W, H);
      ctx.fillStyle = "#0b0c0f";
      ctx.fillRect(0, 0, W, H);

      // Subtle quartile gridlines
      ctx.strokeStyle = "rgba(255,255,255,0.06)";
      ctx.lineWidth = 1;
      for (const q of [0.25, 0.5, 0.75]) {
        const x = Math.round(W * q) + 0.5;
        ctx.beginPath();
        ctx.moveTo(x, 0);
        ctx.lineTo(x, H);
        ctx.stroke();
      }

      // Soft max ignores pure 0/255 spikes so midtones stay readable
      let maxVal = 1;
      for (let i = 3; i < 253; i++) {
        if (rBins[i] > maxVal) maxVal = rBins[i];
        if (gBins[i] > maxVal) maxVal = gBins[i];
        if (bBins[i] > maxVal) maxVal = bBins[i];
      }

      const drawChannel = (bins: Uint32Array, fill: string, stroke: string) => {
        ctx.beginPath();
        ctx.moveTo(0, H);
        for (let i = 0; i < 256; i++) {
          const x = (i / 255) * W;
          const v = Math.min(1, bins[i] / maxVal);
          const y = H - v * (H - 4);
          ctx.lineTo(x, y);
        }
        ctx.lineTo(W, H);
        ctx.closePath();
        ctx.fillStyle = fill;
        ctx.fill();
        ctx.strokeStyle = stroke;
        ctx.lineWidth = 1;
        ctx.stroke();
      };

      ctx.globalCompositeOperation = "screen";
      drawChannel(rBins, "rgba(239, 68, 68, 0.28)", "rgba(239, 68, 68, 0.78)");
      drawChannel(gBins, "rgba(34, 197, 94, 0.25)", "rgba(34, 197, 94, 0.78)");
      drawChannel(bBins, "rgba(59, 130, 246, 0.28)", "rgba(59, 130, 246, 0.82)");
      ctx.globalCompositeOperation = "source-over";
      drawChannel(lBins, "rgba(244, 245, 247, 0.14)", "rgba(244, 245, 247, 0.52)");
    };
    img.src = sourceUrl;
    return () => {
      alive = false;
    };
  }, [sourceUrl]);

  if (!sourceUrl) return null;

  const mp = result
    ? ((result.output_size[0] * result.output_size[1]) / 1_000_000).toFixed(1)
    : null;

  return (
    <section className="section histogram-section">
      <div className="section-header">
        <h2 className="section-title">{t(lang, "histogram")}</h2>
        <div className="hist-badges tabular">
          <button
            type="button"
            className={`hist-clip-btn ${showClipping ? "active" : ""}`}
            onClick={onToggleClipping}
            title={`${t(lang, "clippingOverlay")} (J)`}
            aria-pressed={showClipping}
          >
            <span className="clip-dot blue" />
            <span>{stats ? `${stats.shadowClipPct}%` : "0%"}</span>
            <span className="clip-sep">/</span>
            <span className="clip-dot red" />
            <span>{stats ? `${stats.highlightClipPct}%` : "0%"}</span>
          </button>
        </div>
      </div>
      <canvas ref={canvasRef} width={300} height={64} className="hist-canvas" />
      {result && stats && (
        <div className="scorecard-strip tabular">
          <span className="score-pill gain">
            {result.metrics.sharpness_gain_pct >= 0 ? "+" : ""}
            {result.metrics.sharpness_gain_pct.toFixed(1)}%
          </span>
          <span className="score-pill">
            {t(lang, "dynamicRange")} {stats.dynamicRangePct}%
          </span>
          {mp && <span className="score-pill">{mp} MP</span>}
          <span className="score-pill safe">
            {haloGuard >= 0.75 ? t(lang, "haloSafe") : t(lang, "haloGuard")}
          </span>
        </div>
      )}
    </section>
  );
};

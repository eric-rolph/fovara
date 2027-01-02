import React, { useEffect, useRef, useState } from "react";
import { ChevronDown, ChevronUp } from "lucide-react";
import { t, type Lang } from "../i18n";
import type { EnhanceResult } from "../types";

export type ScopeMode = "hist" | "parade" | "wave" | "vec";

interface HistogramPanelProps {
  lang: Lang;
  sourceUrl: string | null;
  result: EnhanceResult | null;
  showClipping: boolean;
  onToggleClipping: () => void;
  softProofCmyk?: boolean;
  onToggleSoftProofCmyk?: () => void;
  collapsed?: boolean;
  onToggleCollapse?: () => void;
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
  softProofCmyk = false,
  onToggleSoftProofCmyk,
  collapsed = false,
  onToggleCollapse,
  haloGuard,
}) => {
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const [stats, setStats] = useState<HistStats | null>(null);
  const [scope, setScope] = useState<ScopeMode>("hist");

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
      const sampleW = 240;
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

      if (scope === "hist") {
        ctx.strokeStyle = "rgba(255,255,255,0.06)";
        ctx.lineWidth = 1;
        for (const q of [0.25, 0.5, 0.75]) {
          const x = Math.round(W * q) + 0.5;
          ctx.beginPath();
          ctx.moveTo(x, 0);
          ctx.lineTo(x, H);
          ctx.stroke();
        }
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
            ctx.lineTo(x, H - v * (H - 4));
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
        return;
      }

      // Broadcast IRE graticule lines (25/50/75%) for Parade & Waveform
      ctx.strokeStyle = "rgba(255,255,255,0.08)";
      ctx.lineWidth = 1;
      for (const q of [0.25, 0.5, 0.75]) {
        const y = Math.round(H * q) + 0.5;
        ctx.beginPath();
        ctx.moveTo(0, y);
        ctx.lineTo(W, y);
        ctx.stroke();
      }

      const outImg = ctx.getImageData(0, 0, W, H);
      const outD = outImg.data;
      const gain = Math.max(8, Math.round(620 / Math.max(24, sampleH)));

      if (scope === "parade") {
        const colW = Math.floor(W / 3);
        const addDot = (x: number, y: number, ch: 0 | 1 | 2) => {
          if (x < 0 || x >= W || y < 0 || y >= H) return;
          const idx = (y * W + x) * 4;
          outD[idx + ch] = Math.min(255, outD[idx + ch] + gain);
          // Slight desaturation tint so bright trace hits read vividly
          const other = Math.round(gain * 0.22);
          outD[idx + ((ch + 1) % 3)] = Math.min(255, outD[idx + ((ch + 1) % 3)] + other);
          outD[idx + ((ch + 2) % 3)] = Math.min(255, outD[idx + ((ch + 2) % 3)] + other);
          outD[idx + 3] = 255;
        };
        for (let sx = 0; sx < sampleW; sx++) {
          const bx = Math.min(colW - 1, Math.floor((sx / sampleW) * colW));
          for (let sy = 0; sy < sampleH; sy++) {
            const p = (sy * sampleW + sx) * 4;
            if (data[p + 3] < 200) continue;
            addDot(bx, H - 1 - Math.floor((data[p] / 255) * (H - 1)), 0);
            addDot(colW + bx, H - 1 - Math.floor((data[p + 1] / 255) * (H - 1)), 1);
            addDot(colW * 2 + bx, H - 1 - Math.floor((data[p + 2] / 255) * (H - 1)), 2);
          }
        }
        ctx.putImageData(outImg, 0, 0);
        // Thin divider lines between R | G | B parade columns
        ctx.strokeStyle = "rgba(255,255,255,0.12)";
        ctx.beginPath();
        ctx.moveTo(colW + 0.5, 0); ctx.lineTo(colW + 0.5, H);
        ctx.moveTo(colW * 2 + 0.5, 0); ctx.lineTo(colW * 2 + 0.5, H);
        ctx.stroke();
      } else if (scope === "wave") {
        // Broadcast Luma Waveform
        for (let sx = 0; sx < sampleW; sx++) {
          const bx = Math.min(W - 1, Math.floor((sx / sampleW) * W));
          for (let sy = 0; sy < sampleH; sy++) {
            const p = (sy * sampleW + sx) * 4;
            if (data[p + 3] < 200) continue;
            const l = 0.2126 * data[p] + 0.7152 * data[p + 1] + 0.0722 * data[p + 2];
            const y = H - 1 - Math.floor((l / 255) * (H - 1));
            const idx = (y * W + bx) * 4;
            outD[idx] = Math.min(255, outD[idx] + Math.round(gain * 0.85));
            outD[idx + 1] = Math.min(255, outD[idx + 1] + gain);
            outD[idx + 2] = Math.min(255, outD[idx + 2] + Math.round(gain * 0.72));
            outD[idx + 3] = 255;
          }
        }
        ctx.putImageData(outImg, 0, 0);
      } else {
        // Broadcast BT.709 Color Vectorscope with Skin-Tone I-line & primary target dots
        ctx.fillStyle = "#0b0c0f";
        ctx.fillRect(0, 0, W, H);
        const cx = W * 0.5;
        const cy = H * 0.5;
        const R = Math.min(W, H) * 0.44;
        const vImg = ctx.getImageData(0, 0, W, H);
        const vd = vImg.data;
        const vGain = Math.max(10, Math.round(520 / Math.max(24, sampleH)));
        for (let p = 0; p < data.length; p += 4) {
          if (data[p + 3] < 200) continue;
          const r = data[p] / 255;
          const g = data[p + 1] / 255;
          const b = data[p + 2] / 255;
          const y = 0.299 * r + 0.587 * g + 0.114 * b;
          const cb = (b - y) / 1.772; // [-0.5, 0.5]
          const cr = (r - y) / 1.402; // [-0.5, 0.5]
          const px = Math.round(cx + cb * 2.0 * R);
          const py = Math.round(cy - cr * 2.0 * R);
          if (px < 0 || px >= W || py < 0 || py >= H) continue;
          const idx = (py * W + px) * 4;
          vd[idx] = Math.min(255, vd[idx] + Math.round(vGain * (0.4 + r * 0.9)));
          vd[idx + 1] = Math.min(255, vd[idx + 1] + Math.round(vGain * (0.4 + g * 0.9)));
          vd[idx + 2] = Math.min(255, vd[idx + 2] + Math.round(vGain * (0.4 + b * 0.9)));
          vd[idx + 3] = 255;
        }
        ctx.putImageData(vImg, 0, 0);

        // Crisp circular graticule & 50% ring
        ctx.strokeStyle = "rgba(255,255,255,0.16)";
        ctx.lineWidth = 1;
        ctx.beginPath();
        ctx.arc(cx, cy, R, 0, Math.PI * 2);
        ctx.stroke();
        ctx.strokeStyle = "rgba(255,255,255,0.08)";
        ctx.beginPath();
        ctx.arc(cx, cy, R * 0.5, 0, Math.PI * 2);
        ctx.moveTo(cx - R, cy); ctx.lineTo(cx + R, cy);
        ctx.moveTo(cx, cy - R); ctx.lineTo(cx, cy + R);
        ctx.stroke();

        // Skin-Tone I-line (123 deg in Cb/Cr plane)
        const skinAng = (123 * Math.PI) / 180;
        ctx.save();
        ctx.strokeStyle = "rgba(229, 169, 60, 0.55)";
        ctx.setLineDash([2, 2]);
        ctx.beginPath();
        ctx.moveTo(cx, cy);
        ctx.lineTo(cx + Math.cos(skinAng) * R, cy - Math.sin(skinAng) * R);
        ctx.stroke();
        ctx.restore();

        // 75% Primary & Secondary target dots
        const targets: { r: number; g: number; b: number; col: string }[] = [
          { r: 1, g: 0, b: 0, col: "#ef4444" },
          { r: 1, g: 0, b: 1, col: "#e879f9" },
          { r: 0, g: 0, b: 1, col: "#3b82f6" },
          { r: 0, g: 1, b: 1, col: "#06b6d4" },
          { r: 0, g: 1, b: 0, col: "#22c55e" },
          { r: 1, g: 1, b: 0, col: "#facc15" },
        ];
        for (const tg of targets) {
          const y = 0.299 * tg.r + 0.587 * tg.g + 0.114 * tg.b;
          const tx = cx + ((tg.b - y) / 1.772) * 1.5 * R;
          const ty = cy - ((tg.r - y) / 1.402) * 1.5 * R;
          ctx.fillStyle = tg.col;
          ctx.beginPath();
          ctx.arc(tx, ty, 2.3, 0, Math.PI * 2);
          ctx.fill();
        }
      }
    };
    img.src = sourceUrl;
    return () => {
      alive = false;
    };
  }, [sourceUrl, scope, collapsed]);

  if (!sourceUrl) return null;

  const mp = result
    ? ((result.output_size[0] * result.output_size[1]) / 1_000_000).toFixed(1)
    : null;

  return (
    <section className="section histogram-section">
      <div className="section-header" style={{ gap: 6 }}>
        <div className="scope-tabs" role="tablist" aria-label={t(lang, "histogram")}>
          {(
            [
              { id: "hist", label: t(lang, "scopeHist") },
              { id: "parade", label: t(lang, "scopeParade") },
              { id: "wave", label: t(lang, "scopeWave") },
              { id: "vec", label: t(lang, "scopeVec") },
            ] as const
          ).map((s) => (
            <button
              key={s.id}
              type="button"
              role="tab"
              aria-selected={scope === s.id}
              className={`scope-tab-btn ${scope === s.id ? "active" : ""}`}
              onClick={() => setScope(s.id)}
            >
              {s.label}
            </button>
          ))}
        </div>
        <div className="hist-badges tabular">
          {onToggleSoftProofCmyk && (
            <button
              type="button"
              className={`hist-clip-btn ${softProofCmyk ? "cmyk-active" : ""}`}
              onClick={onToggleSoftProofCmyk}
              title={t(lang, "tipCmykProof")}
              aria-pressed={softProofCmyk}
            >
              CMYK
            </button>
          )}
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
          {onToggleCollapse && (
            <button
              type="button"
              className="hist-clip-btn"
              onClick={onToggleCollapse}
              title={collapsed ? t(lang, "expandScopes") : t(lang, "collapseScopes")}
              aria-expanded={!collapsed}
              style={{ padding: "1px 4px" }}
            >
              {collapsed ? <ChevronDown size={11} /> : <ChevronUp size={11} />}
            </button>
          )}
        </div>
      </div>
      {!collapsed && <canvas ref={canvasRef} width={300} height={74} className="hist-canvas" />}
      {!collapsed && result && stats && (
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

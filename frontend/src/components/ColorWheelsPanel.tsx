import React, { useEffect, useRef } from "react";
import { t, type Lang } from "../i18n";

interface WheelProps {
  label: string;
  value: [number, number, number];
  onChange: (next: [number, number, number]) => void;
  resetTitle: string;
}

const SingleWheel: React.FC<WheelProps> = ({ label, value, onChange, resetTitle }) => {
  const cvRef = useRef<HTMLCanvasElement>(null);
  const draggingRef = useRef(false);
  const [hue, sat, luma] = value;

  useEffect(() => {
    const cv = cvRef.current;
    if (!cv) return;
    const ctx = cv.getContext("2d");
    if (!ctx) return;
    const size = cv.width;
    const r = size / 2;
    const img = ctx.createImageData(size, size);
    const d = img.data;
    for (let y = 0; y < size; y++) {
      for (let x = 0; x < size; x++) {
        const dx = (x - r + 0.5) / (r - 2);
        const dy = (y - r + 0.5) / (r - 2);
        const dist = Math.hypot(dx, dy);
        if (dist > 1) continue;
        const angle = (Math.atan2(dy, dx) * 180) / Math.PI;
        const hDeg = (angle + 360) % 360;
        // Exact same cosine chroma basis as wheelToRgbDelta so puck matches tint direction
        const hr = (hDeg * Math.PI) / 180;
        const cr = Math.cos(hr);
        const cg = Math.cos(hr - (2 * Math.PI) / 3);
        const cb = Math.cos(hr - (4 * Math.PI) / 3);
        const base = 28 + Math.min(1, dist) * 145;
        const i = (y * size + x) * 4;
        const edge = dist > 0.94 ? Math.max(0, 1 - (dist - 0.94) / 0.06) : 1;
        d[i] = Math.round(Math.max(0, Math.min(255, 34 + (cr * 0.5 + 0.5) * base)));
        d[i + 1] = Math.round(Math.max(0, Math.min(255, 34 + (cg * 0.5 + 0.5) * base)));
        d[i + 2] = Math.round(Math.max(0, Math.min(255, 34 + (cb * 0.5 + 0.5) * base)));
        d[i + 3] = Math.round(edge * 255);
      }
    }
    ctx.putImageData(img, 0, 0);

    // Subtle concentric ring & crosshairs
    ctx.strokeStyle = "rgba(255,255,255,0.16)";
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.arc(r, r, r * 0.5, 0, Math.PI * 2);
    ctx.stroke();
    ctx.beginPath();
    ctx.moveTo(r, 4);
    ctx.lineTo(r, size - 4);
    ctx.moveTo(4, r);
    ctx.lineTo(size - 4, r);
    ctx.stroke();
    ctx.strokeStyle = "rgba(255,255,255,0.22)";
    ctx.beginPath();
    ctx.arc(r, r, r - 2.5, 0, Math.PI * 2);
    ctx.stroke();

    // Active puck
    const rad = (hue * Math.PI) / 180;
    const px = r + Math.cos(rad) * Math.min(1, sat) * (r - 6);
    const py = r + Math.sin(rad) * Math.min(1, sat) * (r - 6);
    ctx.beginPath();
    ctx.arc(px, py, 5.5, 0, Math.PI * 2);
    ctx.fillStyle = sat > 0.01 ? "#e5a93c" : "#f4f5f7";
    ctx.fill();
    ctx.lineWidth = 2;
    ctx.strokeStyle = "#0d0e11";
    ctx.stroke();
  }, [hue, sat]);

  const updateFromClient = (clientX: number, clientY: number) => {
    const cv = cvRef.current;
    if (!cv) return;
    const rect = cv.getBoundingClientRect();
    const cx = rect.left + rect.width / 2;
    const cy = rect.top + rect.height / 2;
    const maxR = Math.max(1, rect.width / 2 - 4);
    const dx = clientX - cx;
    const dy = clientY - cy;
    const dist = Math.min(1, Math.hypot(dx, dy) / maxR);
    const angle = ((Math.atan2(dy, dx) * 180) / Math.PI + 360) % 360;
    onChange([Math.round(angle), Math.round(dist * 100) / 100, luma]);
  };

  return (
    <div className="cw-item">
      <div className="cw-label-row">
        <span>{label}</span>
        <span className="tabular">{luma >= 0 ? "+" : ""}{Math.round(luma * 100)}</span>
      </div>
      <canvas
        ref={cvRef}
        width={136}
        height={136}
        className="cw-canvas"
        title={resetTitle}
        aria-label={label}
        onPointerDown={(e) => {
          draggingRef.current = true;
          e.currentTarget.setPointerCapture(e.pointerId);
          updateFromClient(e.clientX, e.clientY);
        }}
        onPointerMove={(e) => {
          if (!draggingRef.current) return;
          updateFromClient(e.clientX, e.clientY);
        }}
        onPointerUp={() => {
          draggingRef.current = false;
        }}
        onDoubleClick={() => onChange([0, 0, 0])}
      />
      <input
        type="range"
        className="slider cw-luma"
        aria-label={`${label} luma`}
        min={-1}
        max={1}
        step={0.02}
        value={luma}
        onChange={(e) => onChange([hue, sat, Number(e.target.value)])}
        onDoubleClick={() => onChange([hue, sat, 0])}
      />
    </div>
  );
};

interface ColorWheelsPanelProps {
  lang: Lang;
  lift: [number, number, number];
  gamma: [number, number, number];
  gain: [number, number, number];
  onChange: (which: "lift" | "gamma" | "gain", next: [number, number, number]) => void;
  onResetAll: () => void;
}

export const ColorWheelsPanel: React.FC<ColorWheelsPanelProps> = ({
  lang,
  lift,
  gamma,
  gain,
  onChange,
  onResetAll,
}) => {
  const dirty = [lift, gamma, gain].some((w) => Math.abs(w[1]) > 0.004 || Math.abs(w[2]) > 0.004);
  return (
    <div className="cw-box">
      <div className="field-label" style={{ marginBottom: 6 }}>
        <span>{t(lang, "colorWheelsTitle")}</span>
        {dirty && (
          <button
            type="button"
            className="link-btn"
            style={{ fontSize: 11, color: "var(--ink-muted)" }}
            onClick={onResetAll}
          >
            {t(lang, "resetWheels")}
          </button>
        )}
      </div>
      <div className="cw-grid">
        <SingleWheel
          label={t(lang, "wheelLift")}
          value={lift}
          onChange={(v) => onChange("lift", v)}
          resetTitle={t(lang, "dblClickReset")}
        />
        <SingleWheel
          label={t(lang, "wheelGamma")}
          value={gamma}
          onChange={(v) => onChange("gamma", v)}
          resetTitle={t(lang, "dblClickReset")}
        />
        <SingleWheel
          label={t(lang, "wheelGain")}
          value={gain}
          onChange={(v) => onChange("gain", v)}
          resetTitle={t(lang, "dblClickReset")}
        />
      </div>
    </div>
  );
};

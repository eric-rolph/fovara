import React, { useRef, useState } from "react";
import { Sun } from "lucide-react";
import { t, type Lang } from "../i18n";
import { ResettableSlider } from "./ResettableSlider";

interface RelightOrbProps {
  lang: Lang;
  strength: number;
  lx: number;
  ly: number;
  warmth: number;
  mode?: "studio" | "iclight";
  edgeMode?: boolean;
  onChange: (patch: {
    relight_strength?: number;
    relight_x?: number;
    relight_y?: number;
    relight_warmth?: number;
    relight_mode?: "studio" | "iclight";
  }) => void;
}

export const RelightOrb: React.FC<RelightOrbProps> = ({
  lang,
  strength,
  lx,
  ly,
  warmth,
  mode = "studio",
  edgeMode = false,
  onChange,
}) => {
  const orbRef = useRef<HTMLDivElement>(null);
  const [dragging, setDragging] = useState(false);

  const updateFromEvent = (clientX: number, clientY: number) => {
    if (!orbRef.current) return;
    const r = orbRef.current.getBoundingClientRect();
    const nx = ((clientX - r.left) / Math.max(1, r.width)) * 2 - 1;
    const ny = ((clientY - r.top) / Math.max(1, r.height)) * 2 - 1;
    const dist = Math.hypot(nx, ny);
    const clampedX = dist > 0.9 ? (nx / dist) * 0.9 : nx;
    const clampedY = dist > 0.9 ? (ny / dist) * 0.9 : ny;
    onChange({
      relight_x: Math.round(clampedX * 100) / 100,
      relight_y: Math.round(clampedY * 100) / 100,
      relight_strength: strength <= 0.01 ? 0.45 : strength,
    });
  };

  const aw = (Math.max(-1, Math.min(1, warmth)) + 1) * 0.5;
  const rCol = Math.round(130 + aw * 125);
  const gCol = Math.round(180 + aw * 35);
  const bCol = Math.round(255 - aw * 125);
  const px = 50 + lx * 44;
  const py = 50 + ly * 44;

  return (
    <div className="relight-box">
      <div className="field-label" style={{ marginBottom: 6 }}>
        <span style={{ display: "inline-flex", alignItems: "center", gap: 5 }}>
          <Sun size={12} color="var(--accent)" /> {t(lang, "relightStudio")}
        </span>
        <span className="field-value tabular">{Math.round(strength * 100)}%</span>
      </div>
      <div className="segmented" style={{ width: "100%", marginBottom: 8 }}>
        <button
          type="button"
          className={`segmented-btn ${mode === "studio" ? "active" : ""}`}
          style={{ flex: 1, fontSize: 10.5, padding: "3px 4px" }}
          onClick={() => onChange({ relight_mode: "studio" })}
        >
          {t(lang, "relightModeStudio")}
        </button>
        <button
          type="button"
          className={`segmented-btn ${mode === "iclight" ? "active" : ""}`}
          style={{ flex: 1, fontSize: 10.5, padding: "3px 4px" }}
          disabled={edgeMode}
          title={edgeMode ? t(lang, "iclightLocalHint") : t(lang, "relightModeIcLight")}
          onClick={() => onChange({ relight_mode: "iclight" })}
        >
          {t(lang, "relightModeIcLight")}
        </button>
      </div>
      <div className="relight-layout">
        <div
          ref={orbRef}
          className="relight-orb"
          role="slider"
          aria-label={t(lang, "relightStudio")}
          aria-valuenow={Math.round(strength * 100)}
          style={{
            background: `radial-gradient(circle at ${px}% ${py}%, rgba(${rCol},${gCol},${bCol},${0.22 + strength * 0.58}) 0%, rgba(28,31,38,0.95) 58%, #0d0e11 100%)`,
          }}
          onPointerDown={(e) => {
            e.currentTarget.setPointerCapture(e.pointerId);
            setDragging(true);
            updateFromEvent(e.clientX, e.clientY);
          }}
          onPointerMove={(e) => {
            if (dragging) updateFromEvent(e.clientX, e.clientY);
          }}
          onPointerUp={() => setDragging(false)}
          onDoubleClick={() => onChange({ relight_x: 0.45, relight_y: -0.45, relight_strength: 0 })}
          title={t(lang, "tipRelightOrb")}
        >
          <span
            className="relight-handle"
            style={{
              left: `${px}%`,
              top: `${py}%`,
              background: `rgb(${rCol},${gCol},${bCol})`,
              boxShadow: `0 0 10px rgba(${rCol},${gCol},${bCol},0.9)`,
            }}
          />
        </div>
        <div className="relight-sliders">
          <ResettableSlider
            label={t(lang, "relightPower")}
            value={strength}
            min={0}
            max={1}
            step={0.02}
            formatValue={(v) => `${Math.round(v * 100)}%`}
            onChange={(v) => onChange({ relight_strength: v })}
            resetTitle={t(lang, "dblClickReset")}
          />
          <ResettableSlider
            label={t(lang, "relightWarmth")}
            value={warmth}
            defaultValue={0.25}
            min={-1}
            max={1}
            step={0.02}
            bipolar
            formatValue={(v) => `${Math.round(v * 100)}%`}
            onChange={(v) => onChange({ relight_warmth: v })}
            resetTitle={t(lang, "dblClickReset")}
          />
        </div>
      </div>
    </div>
  );
};

import React, { useState } from "react";
import { RotateCcw } from "lucide-react";
import { t, type Lang } from "../i18n";
import { ResettableSlider } from "./ResettableSlider";

interface HslMixerPanelProps {
  lang: Lang;
  values: number[] | null;
  onChange: (next: number[] | null) => void;
}

const BANDS = [
  { id: "red", color: "#ef4444" },
  { id: "orange", color: "#f97316" },
  { id: "yellow", color: "#eab308" },
  { id: "green", color: "#22c55e" },
  { id: "aqua", color: "#06b6d4" },
  { id: "blue", color: "#3b82f6" },
  { id: "purple", color: "#8b5cf6" },
  { id: "magenta", color: "#ec4899" },
] as const;

export const HslMixerPanel: React.FC<HslMixerPanelProps> = ({ lang, values, onChange }) => {
  const [activeBand, setActiveBand] = useState<number>(5); // Default Blue (sky/water)
  const arr = values && values.length >= 24 ? values.slice(0, 24) : new Array<number>(24).fill(0);

  const hasAny = arr.some((v) => Math.abs(v) > 0.005);
  const hVal = arr[activeBand * 3];
  const sVal = arr[activeBand * 3 + 1];
  const lVal = arr[activeBand * 3 + 2];

  const updateChannel = (ch: 0 | 1 | 2, v: number) => {
    const next = arr.slice();
    next[activeBand * 3 + ch] = v;
    onChange(next.some((x) => Math.abs(x) > 0.005) ? next : null);
  };

  const resetBand = () => {
    const next = arr.slice();
    next[activeBand * 3] = 0;
    next[activeBand * 3 + 1] = 0;
    next[activeBand * 3 + 2] = 0;
    onChange(next.some((x) => Math.abs(x) > 0.005) ? next : null);
  };

  const bandLabels: Record<string, string> =
    lang === "zh"
      ? { red: "红", orange: "橙", yellow: "黄", green: "绿", aqua: "青", blue: "蓝", purple: "紫", magenta: "品红" }
      : { red: "Red", orange: "Orange", yellow: "Yellow", green: "Green", aqua: "Aqua", blue: "Blue", purple: "Purple", magenta: "Magenta" };

  return (
    <div className="hsl-box">
      <div className="field-label" style={{ marginBottom: 6 }}>
        <span>{t(lang, "hslMixer")}</span>
        <div style={{ display: "flex", gap: 6, alignItems: "center" }}>
          <span style={{ fontSize: 11, color: "var(--accent)" }}>{bandLabels[BANDS[activeBand].id]}</span>
          {hasAny && (
            <button
              type="button"
              className="link-btn"
              style={{ fontSize: 11 }}
              onClick={() => onChange(null)}
              title={t(lang, "reset")}
            >
              <RotateCcw size={11} />
            </button>
          )}
        </div>
      </div>
      <div className="hsl-swatch-row">
        {BANDS.map((b, idx) => {
          const modified =
            Math.abs(arr[idx * 3]) > 0.005 ||
            Math.abs(arr[idx * 3 + 1]) > 0.005 ||
            Math.abs(arr[idx * 3 + 2]) > 0.005;
          return (
            <button
              key={b.id}
              type="button"
              className={`hsl-swatch ${idx === activeBand ? "active" : ""}`}
              style={{ background: b.color }}
              title={bandLabels[b.id]}
              aria-label={bandLabels[b.id]}
              onClick={() => setActiveBand(idx)}
            >
              {modified && <span className="hsl-mod-dot" />}
            </button>
          );
        })}
      </div>
      <ResettableSlider
        label={t(lang, "hueLabel")}
        value={hVal}
        min={-1}
        max={1}
        step={0.02}
        bipolar
        formatValue={(v) => `${v >= 0 ? "+" : ""}${Math.round(v * 30)}°`}
        onChange={(v) => updateChannel(0, v)}
        resetTitle={t(lang, "dblClickReset")}
      />
      <ResettableSlider
        label={t(lang, "hslSat")}
        value={sVal}
        min={-1}
        max={1}
        step={0.02}
        bipolar
        formatValue={(v) => `${v >= 0 ? "+" : ""}${Math.round(v * 100)}%`}
        onChange={(v) => updateChannel(1, v)}
        resetTitle={t(lang, "dblClickReset")}
      />
      <ResettableSlider
        label={t(lang, "hslLum")}
        value={lVal}
        min={-1}
        max={1}
        step={0.02}
        bipolar
        formatValue={(v) => `${v >= 0 ? "+" : ""}${Math.round(v * 100)}%`}
        onChange={(v) => updateChannel(2, v)}
        resetTitle={t(lang, "dblClickReset")}
      />
      {(Math.abs(hVal) > 0.005 || Math.abs(sVal) > 0.005 || Math.abs(lVal) > 0.005) && (
        <div style={{ display: "flex", justifyContent: "flex-end", marginTop: 2 }}>
          <button type="button" className="link-btn" style={{ fontSize: 11 }} onClick={resetBand}>
            {t(lang, "resetBand")}
          </button>
        </div>
      )}
    </div>
  );
};

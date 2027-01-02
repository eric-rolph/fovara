import React from "react";

interface ResettableSliderProps {
  label: string;
  value: number;
  defaultValue?: number;
  min: number;
  max: number;
  step: number;
  bipolar?: boolean;
  formatValue: (v: number) => string;
  onChange: (v: number) => void;
  resetTitle?: string;
}

export const ResettableSlider: React.FC<ResettableSliderProps> = ({
  label,
  value,
  defaultValue = 0,
  min,
  max,
  step,
  bipolar = false,
  formatValue,
  onChange,
  resetTitle = "Double-click to reset",
}) => {
  const safeVal = Number.isFinite(value) ? value : defaultValue;
  const clamped = Math.max(min, Math.min(max, safeVal));
  const range = Math.max(1e-6, max - min);
  const pct = ((clamped - min) / range) * 100;
  const centerPct = ((0 - min) / range) * 100;
  const modified = Math.abs(clamped - defaultValue) > step * 0.5;

  const trackBg = bipolar
    ? clamped >= 0
      ? `linear-gradient(to right, var(--bg-elevated) 0%, var(--bg-elevated) ${centerPct}%, var(--accent) ${centerPct}%, var(--accent) ${pct}%, var(--bg-elevated) ${pct}%, var(--bg-elevated) 100%)`
      : `linear-gradient(to right, var(--bg-elevated) 0%, var(--bg-elevated) ${pct}%, var(--accent) ${pct}%, var(--accent) ${centerPct}%, var(--bg-elevated) ${centerPct}%, var(--bg-elevated) 100%)`
    : `linear-gradient(to right, var(--accent) 0%, var(--accent) ${pct}%, var(--bg-elevated) ${pct}%, var(--bg-elevated) 100%)`;

  const handleReset = () => {
    if (modified) onChange(defaultValue);
  };

  return (
    <div className="field reset-slider-field">
      <div
        className="field-label"
        onDoubleClick={handleReset}
        title={modified ? resetTitle : undefined}
        style={{ cursor: modified ? "pointer" : "default" }}
      >
        <span className="reset-slider-label">
          {label}
          {modified && <span className="modified-dot" aria-hidden="true" />}
        </span>
        <span className={`field-value tabular ${modified ? "is-modified" : ""}`}>
          {formatValue(clamped)}
        </span>
      </div>
      <div className={`slider-wrap ${bipolar ? "is-bipolar" : ""}`}>
        {bipolar && <span className="slider-detent" style={{ left: `${centerPct}%` }} aria-hidden="true" />}
        <input
          type="range"
          className="slider slider-enhanced"
          min={min}
          max={max}
          step={step}
          value={clamped}
          style={{ background: trackBg }}
          onChange={(e) => onChange(Number(e.target.value))}
          onDoubleClick={handleReset}
          title={resetTitle}
        />
      </div>
    </div>
  );
};

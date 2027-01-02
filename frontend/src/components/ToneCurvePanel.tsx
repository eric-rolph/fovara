import React, { useMemo, useRef, useState } from "react";
import { t, type Lang } from "../i18n";
import { buildToneCurveLut } from "../edge/webgpuOptical";

interface ToneCurvePanelProps {
  lang: Lang;
  points: [number, number][] | null;
  onChange: (pts: [number, number][] | null) => void;
}

const DEFAULT_PTS: [number, number][] = [
  [0, 0],
  [0.25, 0.25],
  [0.5, 0.5],
  [0.75, 0.75],
  [1, 1],
];

const CURVE_PRESETS: { key: "curveLinear" | "curveSoftS" | "curvePunchy" | "curveMatte" | "curveLift"; pts: [number, number][] | null }[] = [
  { key: "curveLinear", pts: null },
  { key: "curveSoftS", pts: [[0, 0], [0.25, 0.21], [0.5, 0.5], [0.75, 0.79], [1, 1]] },
  { key: "curvePunchy", pts: [[0, 0], [0.25, 0.16], [0.5, 0.5], [0.75, 0.85], [1, 1]] },
  { key: "curveMatte", pts: [[0, 0.08], [0.25, 0.27], [0.5, 0.52], [0.75, 0.76], [1, 0.94]] },
  { key: "curveLift", pts: [[0, 0.03], [0.25, 0.34], [0.5, 0.58], [0.75, 0.8], [1, 1]] },
];

export const ToneCurvePanel: React.FC<ToneCurvePanelProps> = ({ lang, points, onChange }) => {
  const svgRef = useRef<SVGSVGElement>(null);
  const [dragIdx, setDragIdx] = useState<number | null>(null);

  const activePts: [number, number][] = useMemo(
    () => (points && points.length >= 2 ? points.map(([x, y]) => [x, y]) : DEFAULT_PTS.map(([x, y]) => [x, y])),
    [points]
  );

  const W = 280;
  const H = 122;

  const pathD = useMemo(() => {
    const { lut } = buildToneCurveLut(points);
    const cmds: string[] = [];
    for (let i = 0; i < 256; i += 4) {
      const x = (i / 255) * W;
      const y = (1 - lut[i]) * H;
      cmds.push(`${i === 0 ? "M" : "L"}${x.toFixed(1)},${y.toFixed(1)}`);
    }
    cmds.push(`L${W},${((1 - lut[255]) * H).toFixed(1)}`);
    return cmds.join(" ");
  }, [points]);

  const updateFromPointer = (idx: number, clientX: number, clientY: number) => {
    if (!svgRef.current) return;
    const rect = svgRef.current.getBoundingClientRect();
    const nx = Math.max(0, Math.min(1, (clientX - rect.left) / Math.max(1, rect.width)));
    const ny = Math.max(0, Math.min(1, 1 - (clientY - rect.top) / Math.max(1, rect.height)));
    const next = activePts.map(([x, y]): [number, number] => [x, y]);
    if (idx === 0) {
      next[0] = [0, ny];
    } else if (idx === next.length - 1) {
      next[next.length - 1] = [1, ny];
    } else {
      const lo = next[idx - 1][0] + 0.04;
      const hi = next[idx + 1][0] - 0.04;
      next[idx] = [Math.max(lo, Math.min(hi, nx)), ny];
    }
    onChange(next);
  };

  return (
    <div className="field curve-panel">
      <div className="field-label">
        <span>{t(lang, "toneCurve")}</span>
        <div className="curve-presets">
          {CURVE_PRESETS.map((cp) => {
            const isMatch =
              (!cp.pts && (!points || points.length < 2)) ||
              (cp.pts &&
                points &&
                cp.pts.length === points.length &&
                cp.pts.every(([cx, cy], idx) => Math.abs(cx - points[idx][0]) < 0.01 && Math.abs(cy - points[idx][1]) < 0.01));
            return (
              <button
                key={cp.key}
                type="button"
                className={`curve-chip ${isMatch ? "active" : ""}`}
                onClick={() => onChange(cp.pts ? cp.pts.map(([x, y]) => [x, y]) : null)}
              >
                {t(lang, cp.key)}
              </button>
            );
          })}
        </div>
      </div>
      <svg
        ref={svgRef}
        viewBox={`0 0 ${W} ${H}`}
        className="curve-svg"
        onDoubleClick={() => onChange(null)}
        onPointerMove={(e) => {
          if (dragIdx !== null) updateFromPointer(dragIdx, e.clientX, e.clientY);
        }}
        onPointerUp={() => setDragIdx(null)}
        onPointerLeave={() => setDragIdx(null)}
      >
        {[0.25, 0.5, 0.75].map((q) => (
          <g key={q}>
            <line x1={q * W} y1={0} x2={q * W} y2={H} stroke="rgba(255,255,255,0.07)" strokeWidth={1} />
            <line x1={0} y1={q * H} x2={W} y2={q * H} stroke="rgba(255,255,255,0.07)" strokeWidth={1} />
          </g>
        ))}
        <line x1={0} y1={H} x2={W} y2={0} stroke="rgba(255,255,255,0.16)" strokeWidth={1} strokeDasharray="3 3" />
        <path d={pathD} fill="none" stroke="var(--accent)" strokeWidth={2.2} strokeLinecap="round" />
        {activePts.map(([px, py], i) => (
          <circle
            key={i}
            cx={px * W}
            cy={(1 - py) * H}
            r={dragIdx === i ? 6 : 4.5}
            fill={dragIdx === i ? "#ffffff" : "var(--accent)"}
            stroke="#0d0e11"
            strokeWidth={1.6}
            style={{ cursor: "grab" }}
            onPointerDown={(e) => {
              e.stopPropagation();
              (e.currentTarget as SVGCircleElement).setPointerCapture(e.pointerId);
              setDragIdx(i);
            }}
          />
        ))}
      </svg>
    </div>
  );
};

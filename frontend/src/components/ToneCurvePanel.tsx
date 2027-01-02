import React, { useMemo, useRef, useState } from "react";
import { t, type Lang } from "../i18n";
import { buildToneCurveLut } from "../edge/webgpuOptical";

export type CurveChannel = "rgb" | "r" | "g" | "b";

interface ToneCurvePanelProps {
  lang: Lang;
  points: [number, number][] | null;
  pointsR?: [number, number][] | null;
  pointsG?: [number, number][] | null;
  pointsB?: [number, number][] | null;
  onChange: (pts: [number, number][] | null) => void;
  onChangeChannel?: (ch: CurveChannel, pts: [number, number][] | null) => void;
}

const DEFAULT_PTS: [number, number][] = [
  [0, 0],
  [0.25, 0.25],
  [0.5, 0.5],
  [0.75, 0.75],
  [1, 1],
];

const CH_META: { id: CurveChannel; label: string; color: string }[] = [
  { id: "rgb", label: "RGB", color: "var(--accent)" },
  { id: "r", label: "R", color: "#ef5350" },
  { id: "g", label: "G", color: "#4caf50" },
  { id: "b", label: "B", color: "#42a5f5" },
];

const CURVE_PRESETS: { key: "curveLinear" | "curveSoftS" | "curvePunchy" | "curveMatte" | "curveLift"; pts: [number, number][] | null }[] = [
  { key: "curveLinear", pts: null },
  { key: "curveSoftS", pts: [[0, 0], [0.25, 0.21], [0.5, 0.5], [0.75, 0.79], [1, 1]] },
  { key: "curvePunchy", pts: [[0, 0], [0.25, 0.16], [0.5, 0.5], [0.75, 0.85], [1, 1]] },
  { key: "curveMatte", pts: [[0, 0.08], [0.25, 0.27], [0.5, 0.52], [0.75, 0.76], [1, 0.94]] },
  { key: "curveLift", pts: [[0, 0.03], [0.25, 0.34], [0.5, 0.58], [0.75, 0.8], [1, 1]] },
];

function buildPath(pts: [number, number][] | null | undefined, W: number, H: number): string {
  const { lut } = buildToneCurveLut(pts ?? null);
  const cmds: string[] = [];
  for (let i = 0; i < 256; i += 4) {
    const x = (i / 255) * W;
    const y = (1 - lut[i]) * H;
    cmds.push(`${i === 0 ? "M" : "L"}${x.toFixed(1)},${y.toFixed(1)}`);
  }
  cmds.push(`L${W},${((1 - lut[255]) * H).toFixed(1)}`);
  return cmds.join(" ");
}

export const ToneCurvePanel: React.FC<ToneCurvePanelProps> = ({
  lang,
  points,
  pointsR = null,
  pointsG = null,
  pointsB = null,
  onChange,
  onChangeChannel,
}) => {
  const svgRef = useRef<SVGSVGElement>(null);
  const [dragIdx, setDragIdx] = useState<number | null>(null);
  const [channel, setChannel] = useState<CurveChannel>("rgb");

  const ptsByCh: Record<CurveChannel, [number, number][] | null> = {
    rgb: points ?? null,
    r: pointsR ?? null,
    g: pointsG ?? null,
    b: pointsB ?? null,
  };

  const activeRaw = ptsByCh[channel];
  const activePts: [number, number][] = useMemo(
    () => (activeRaw && activeRaw.length >= 2 ? activeRaw.map(([x, y]) => [x, y]) : DEFAULT_PTS.map(([x, y]) => [x, y])),
    [activeRaw]
  );

  const emit = (pts: [number, number][] | null) => {
    if (onChangeChannel) onChangeChannel(channel, pts);
    else if (channel === "rgb") onChange(pts);
  };

  const W = 280;
  const H = 122;
  const activeMeta = CH_META.find((c) => c.id === channel) || CH_META[0];
  const activePath = useMemo(() => buildPath(activeRaw, W, H), [activeRaw]);
  const bgPaths = useMemo(
    () =>
      CH_META.filter((m) => m.id !== channel && ptsByCh[m.id] && ptsByCh[m.id]!.length >= 2).map((m) => ({
        id: m.id,
        color: m.color,
        d: buildPath(ptsByCh[m.id], W, H),
      })),
    // eslint-disable-next-line react-hooks/exhaustive-deps
    [channel, points, pointsR, pointsG, pointsB]
  );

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
    emit(next);
  };

  return (
    <div className="field curve-panel">
      <div className="field-label" style={{ gap: 6, marginBottom: 6 }}>
        <span>{t(lang, "toneCurve")}</span>
        <div className="curve-ch-tabs" role="tablist" aria-label={t(lang, "toneCurve")}>
          {CH_META.map((m) => {
            const modified = Boolean(ptsByCh[m.id] && ptsByCh[m.id]!.length >= 2);
            return (
              <button
                key={m.id}
                type="button"
                role="tab"
                aria-selected={channel === m.id}
                className={`curve-ch-btn ${channel === m.id ? "active" : ""}`}
                style={{ ["--ch-col" as string]: m.color }}
                onClick={() => setChannel(m.id)}
              >
                <span className="curve-ch-dot" style={{ background: m.color }} />
                {m.label}
                {modified && channel !== m.id && <span className="curve-mod-pip" style={{ background: m.color }} />}
              </button>
            );
          })}
        </div>
      </div>
      <div className="curve-presets" style={{ marginBottom: 6 }}>
        {CURVE_PRESETS.map((cp) => {
          const isMatch =
            (!cp.pts && (!activeRaw || activeRaw.length < 2)) ||
            (cp.pts &&
              activeRaw &&
              cp.pts.length === activeRaw.length &&
              cp.pts.every(([cx, cy], idx) => Math.abs(cx - activeRaw[idx][0]) < 0.01 && Math.abs(cy - activeRaw[idx][1]) < 0.01));
          return (
            <button
              key={cp.key}
              type="button"
              className={`curve-chip ${isMatch ? "active" : ""}`}
              onClick={() => emit(cp.pts ? cp.pts.map(([x, y]) => [x, y]) : null)}
            >
              {t(lang, cp.key)}
            </button>
          );
        })}
      </div>
      <svg
        ref={svgRef}
        viewBox={`0 0 ${W} ${H}`}
        className="curve-svg"
        onDoubleClick={() => emit(null)}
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
        {bgPaths.map((bp) => (
          <path key={bp.id} d={bp.d} fill="none" stroke={bp.color} strokeWidth={1.3} opacity={0.34} strokeLinecap="round" />
        ))}
        <path d={activePath} fill="none" stroke={activeMeta.color} strokeWidth={2.2} strokeLinecap="round" />
        {activePts.map(([px, py], i) => (
          <circle
            key={i}
            cx={px * W}
            cy={(1 - py) * H}
            r={dragIdx === i ? 6 : 4.5}
            fill={dragIdx === i ? "#ffffff" : activeMeta.color}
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

import React, { useEffect, useMemo, useState } from "react";
import { X, Play, Check } from "lucide-react";
import { api, isEdgeMode } from "../api";
import { t, translateModelName, type Lang } from "../i18n";
import type { ArenaResult, CropRect, JobRecord, ModelInfo } from "../types";

interface ArenaModalProps {
  lang?: Lang;
  imageId: string;
  models: ModelInfo[];
  recommendedModelId?: string;
  scaleFactor: number;
  crop: CropRect | null;
  dejpeg: boolean;
  colorLock: number;
  onUseWinner: (modelId: string) => void;
  onClose: () => void;
}

export const ArenaModal: React.FC<ArenaModalProps> = ({
  lang = "en",
  imageId,
  models,
  recommendedModelId,
  scaleFactor,
  crop,
  dejpeg,
  colorLock,
  onUseWinner,
  onClose,
}) => {
  const candidates = useMemo(() => {
    const ai = models.filter(
      (m) => !m.hidden_in_picker && m.installed && (m.backend === "spandrel" || m.backend === "onnx-web")
    );
    const opticalItem = {
      id: "none",
      name: t(lang, "opticalShort"),
    };
    return [opticalItem, ...ai.map((m) => ({ id: m.id, name: translateModelName(lang, m.id, m.name) }))];
  }, [models, lang]);

  const [selected, setSelected] = useState<string[]>(() => {
    const picks: string[] = [];
    if (recommendedModelId && candidates.some((c) => c.id === recommendedModelId)) {
      picks.push(recommendedModelId);
    }
    if (!picks.includes("none")) picks.push("none");
    for (const c of candidates) {
      if (picks.length >= 3) break;
      if (!picks.includes(c.id)) picks.push(c.id);
    }
    return picks;
  });
  const [running, setRunning] = useState(false);
  const [statusMsg, setStatusMsg] = useState("");
  const [error, setError] = useState<string | null>(null);
  const [result, setResult] = useState<ArenaResult | null>(null);
  const [hoverZoom, setHoverZoom] = useState<{ x: number; y: number; active: boolean }>({
    x: 50,
    y: 50,
    active: false,
  });

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") onClose();
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [onClose]);

  const toggle = (id: string) => {
    setSelected((prev) => {
      if (prev.includes(id)) return prev.filter((x) => x !== id);
      if (prev.length >= 4) return prev;
      return [...prev, id];
    });
  };

  const runArena = async () => {
    if (selected.length === 0) return;
    setRunning(true);
    setError(null);
    setResult(null);
    setStatusMsg(t(lang, "arenaStarting"));
    try {
      if (isEdgeMode()) {
        const edgeRes = await api.runEdgeArena(imageId, selected, scaleFactor, crop, (msg) => setStatusMsg(msg));
        setResult(edgeRes);
        return;
      }
      const { job } = await api.startArena({
        image_id: imageId,
        model_ids: selected,
        scale_factor: scaleFactor,
        crop,
        dejpeg,
        color_lock: colorLock,
      });
      let cur: JobRecord = job;
      while (cur.status === "queued" || cur.status === "running") {
        setStatusMsg(cur.message);
        await new Promise((r) => setTimeout(r, 350));
        cur = (await api.getJob(cur.id)).job;
      }
      if (cur.status === "done") {
        setResult(cur.result as unknown as ArenaResult);
      } else {
        setError(cur.error || cur.message);
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setRunning(false);
      setStatusMsg("");
    }
  };

  const bestId = useMemo(() => {
    if (!result?.entries?.length) return null;
    let best: { id: string; score: number } | null = null;
    for (const e of result.entries) {
      if (e.error || !e.metrics) continue;
      const sc = e.metrics.sharpness_gain_pct - (e.total_ms ? e.total_ms * 0.01 : 0);
      if (!best || sc > best.score) best = { id: e.model_id, score: sc };
    }
    return best?.id ?? null;
  }, [result]);

  return (
    <div className="modal-backdrop" onClick={onClose}>
      <div
        className="modal-card"
        role="dialog"
        aria-modal="true"
        aria-label={t(lang, "multiModelArena")}
        onClick={(e) => e.stopPropagation()}
      >
        <div className="modal-header">
          <h2>{t(lang, "multiModelArena")}</h2>
          <button className="tool-btn tool-btn-quiet" aria-label={t(lang, "ariaClose")} onClick={onClose}>
            <X size={16} />
          </button>
        </div>
        <div className="modal-body">
          <div style={{ display: "flex", flexWrap: "wrap", alignItems: "center", justifyContent: "space-between", gap: 12 }}>
            <div style={{ display: "flex", flexWrap: "wrap", gap: 6 }}>
              {candidates.map((m) => {
                const active = selected.includes(m.id);
                const isRec = m.id === recommendedModelId;
                return (
                  <button
                    key={m.id}
                    className={`tool-btn ${active ? "active" : ""}`}
                    onClick={() => toggle(m.id)}
                  >
                    {active && <Check size={13} />} {m.name}
                    {isRec && (
                      <span style={{ fontSize: 10.5, color: "var(--accent)", marginLeft: 2 }}>
                        · {t(lang, "arenaRecommended")}
                      </span>
                    )}
                  </button>
                );
              })}
            </div>
            <button
              className="primary-btn"
              style={{ width: "auto", padding: "0 18px" }}
              disabled={running || selected.length === 0}
              onClick={runArena}
            >
              <Play size={14} />{" "}
              {running
                ? statusMsg || t(lang, "arenaRunning")
                : `${t(lang, "arenaCompareBtn")} ${selected.length} ${
                    lang === "en" && selected.length === 1 ? "model" : t(lang, "arenaModelsWord")
                  }`}
            </button>
          </div>

          {candidates.length === 0 && (
            <div className="error-banner" style={{ marginTop: 12 }}>
              {t(lang, "arenaEmpty")}
            </div>
          )}

          {error && (
            <div className="error-banner" style={{ marginTop: 12 }}>
              {error}
            </div>
          )}

          {result && (
            <>
              <div style={{ marginTop: 12, fontSize: 12, color: "var(--ink-secondary)" }}>
                {t(lang, "arenaHoverHint")}
              </div>
              <div className="arena-grid">
                {result.entries.map((entry) => {
                  const isBest = entry.model_id === bestId;
                  return (
                    <div
                      key={entry.model_id}
                      className="arena-cell"
                      style={isBest ? { borderColor: "var(--accent)" } : undefined}
                    >
                      <div
                        className="arena-img-wrap"
                        onMouseEnter={() => setHoverZoom((h) => ({ ...h, active: true }))}
                        onMouseLeave={() => setHoverZoom((h) => ({ ...h, active: false }))}
                        onMouseMove={(e) => {
                          const r = e.currentTarget.getBoundingClientRect();
                          setHoverZoom({
                            x: ((e.clientX - r.left) / r.width) * 100,
                            y: ((e.clientY - r.top) / r.height) * 100,
                            active: true,
                          });
                        }}
                      >
                        {entry.image_url ? (
                          <img
                            src={entry.image_url}
                            alt={translateModelName(lang, entry.model_id, entry.name)}
                            style={{
                              transformOrigin: `${hoverZoom.x}% ${hoverZoom.y}%`,
                              transform: hoverZoom.active ? "scale(2.8)" : "scale(1)",
                            }}
                          />
                        ) : (
                          <span style={{ color: "var(--danger)", fontSize: 13 }}>{entry.error}</span>
                        )}
                      </div>
                      <div className="arena-meta">
                        <div>
                          <strong style={{ display: "block", color: "var(--ink-primary)" }}>
                            {translateModelName(lang, entry.model_id, entry.name)}
                            {isBest && (
                              <span style={{ marginLeft: 6, fontSize: 11, color: "var(--accent)" }}>
                                ({t(lang, "arenaRecommended")})
                              </span>
                            )}
                          </strong>
                          {entry.metrics && (
                            <span className="tabular" style={{ color: "var(--ink-secondary)" }}>
                              {entry.total_ms?.toFixed(0)} ms · {t(lang, "sharpnessLabel")}{" "}
                              <span style={{ color: "var(--success)" }}>
                                {entry.metrics.sharpness_gain_pct >= 0 ? "+" : ""}
                                {entry.metrics.sharpness_gain_pct.toFixed(1)}%
                              </span>
                            </span>
                          )}
                        </div>
                        {!entry.error && (
                          <button
                            className="tool-btn"
                            onClick={() => {
                              onUseWinner(entry.model_id);
                              onClose();
                            }}
                          >
                            {t(lang, "arenaUseModel")}
                          </button>
                        )}
                      </div>
                    </div>
                  );
                })}
              </div>
            </>
          )}
        </div>
      </div>
    </div>
  );
};

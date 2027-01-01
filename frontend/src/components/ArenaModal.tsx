import React, { useEffect, useState } from "react";
import { X, Play, Check } from "lucide-react";
import { api, isEdgeMode } from "../api";
import type { ArenaResult, CropRect, JobRecord, ModelInfo } from "../types";

interface ArenaModalProps {
  imageId: string;
  models: ModelInfo[];
  scaleFactor: number;
  crop: CropRect | null;
  dejpeg: boolean;
  colorLock: number;
  onUseWinner: (modelId: string) => void;
  onClose: () => void;
}

export const ArenaModal: React.FC<ArenaModalProps> = ({
  imageId,
  models,
  scaleFactor,
  crop,
  dejpeg,
  colorLock,
  onUseWinner,
  onClose,
}) => {
  const candidates = models.filter(
    (m) => !m.hidden_in_picker && m.installed && (m.backend === "spandrel" || m.backend === "onnx-web")
  );
  const [selected, setSelected] = useState<string[]>(() => candidates.slice(0, 4).map((m) => m.id));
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
    setStatusMsg("Starting Arena comparison...");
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

  return (
    <div className="modal-backdrop" onClick={onClose}>
      <div className="modal-card" role="dialog" aria-modal="true" aria-label="Multi-model arena" onClick={(e) => e.stopPropagation()}>
        <div className="modal-header">
          <h2>Multi-model arena</h2>
          <button className="tool-btn tool-btn-quiet" aria-label="Close" onClick={onClose}>
            <X size={16} />
          </button>
        </div>
        <div className="modal-body">
          <div style={{ display: "flex", flexWrap: "wrap", alignItems: "center", justifyContent: "space-between", gap: 12 }}>
            <div style={{ display: "flex", flexWrap: "wrap", gap: 6 }}>
              {candidates.map((m) => {
                const active = selected.includes(m.id);
                return (
                  <button
                    key={m.id}
                    className={`tool-btn ${active ? "active" : ""}`}
                    onClick={() => toggle(m.id)}
                  >
                    {active && <Check size={13} />} {m.name}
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
              <Play size={14} /> {running ? statusMsg || "Running..." : `Compare ${selected.length} models`}
            </button>
          </div>

          {candidates.length === 0 && (
            <div className="error-banner" style={{ marginTop: 12 }}>
              Install at least one upscaling model in Model Manager to run comparisons.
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
                Hover any panel to inspect synchronized 2.8× detail across all models simultaneously.
              </div>
              <div className="arena-grid">
                {result.entries.map((entry) => (
                  <div key={entry.model_id} className="arena-cell">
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
                          alt={entry.name}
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
                        <strong style={{ display: "block", color: "var(--ink-primary)" }}>{entry.name}</strong>
                        {entry.metrics && (
                          <span className="tabular" style={{ color: "var(--ink-secondary)" }}>
                            {entry.total_ms?.toFixed(0)} ms · sharpness{" "}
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
                          Use model
                        </button>
                      )}
                    </div>
                  </div>
                ))}
              </div>
            </>
          )}
        </div>
      </div>
    </div>
  );
};

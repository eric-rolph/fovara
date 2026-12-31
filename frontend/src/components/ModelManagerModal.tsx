import React, { useEffect, useRef, useState } from "react";
import { X, Download, Trash2, Upload } from "lucide-react";
import { api } from "../api";
import type { JobRecord, ModelInfo } from "../types";

interface ModelManagerModalProps {
  models: ModelInfo[];
  onRefresh: () => void;
  onClose: () => void;
  activeDownloads: Record<string, JobRecord>;
}

export const ModelManagerModal: React.FC<ModelManagerModalProps> = ({
  models,
  onRefresh,
  onClose,
  activeDownloads,
}) => {
  const fileRef = useRef<HTMLInputElement>(null);
  const [error, setError] = useState<string | null>(null);
  const [importing, setImporting] = useState(false);

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") onClose();
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [onClose]);

  const handleDownload = async (id: string) => {
    setError(null);
    try {
      await api.downloadModel(id);
      onRefresh();
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    }
  };

  const handleRemove = async (id: string) => {
    setError(null);
    try {
      await api.deleteModel(id);
      onRefresh();
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    }
  };

  const handleImport = async (file: File) => {
    setImporting(true);
    setError(null);
    try {
      await api.importModel(file);
      onRefresh();
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setImporting(false);
    }
  };

  return (
    <div className="modal-backdrop" onClick={onClose}>
      <div className="modal-card" onClick={(e) => e.stopPropagation()}>
        <div className="modal-header">
          <h2>Model manager</h2>
          <div style={{ display: "flex", gap: 8 }}>
            <input
              ref={fileRef}
              type="file"
              accept=".pth,.safetensors,.ckpt,.pt"
              style={{ display: "none" }}
              onChange={(e) => {
                const f = e.target.files?.[0];
                if (f) handleImport(f);
                e.target.value = "";
              }}
            />
            <button className="tool-btn" onClick={() => fileRef.current?.click()} disabled={importing}>
              <Upload size={14} /> {importing ? "Validating..." : "Import custom model"}
            </button>
            <button className="tool-btn tool-btn-quiet" aria-label="Close" onClick={onClose}>
              <X size={16} />
            </button>
          </div>
        </div>
        <div className="modal-body">
          <p style={{ margin: "0 0 12px", color: "var(--ink-secondary)", fontSize: 13 }}>
            Drop in any Spandrel-compatible <code>.pth</code> or <code>.safetensors</code> checkpoint (HAT, DAT,
            SPAN, RealPLKSR, SwinIR, ESRGAN) or manage built-in open-source weights below.
          </p>

          {error && (
            <div className="error-banner" style={{ marginBottom: 12 }}>
              {error}
            </div>
          )}

          <table className="model-table">
            <thead>
              <tr>
                <th>Model</th>
                <th>Architecture</th>
                <th>Scale</th>
                <th>Size</th>
                <th>License</th>
                <th style={{ textAlign: "right" }}>Action</th>
              </tr>
            </thead>
            <tbody>
              {models
                .filter((m) => m.id !== "general_wdn")
                .map((m) => {
                  const dl = activeDownloads[m.id];
                  const isDownloading = dl && (dl.status === "queued" || dl.status === "running");
                  return (
                    <tr key={m.id}>
                      <td>
                        <div style={{ fontWeight: 600, color: "var(--ink-primary)" }}>{m.name}</div>
                        <div style={{ color: "var(--ink-muted)", maxWidth: 360 }}>{m.description}</div>
                      </td>
                      <td>{m.arch}</td>
                      <td className="tabular">{m.scale}×</td>
                      <td className="tabular">{m.size_mb > 0 ? `${m.size_mb.toFixed(1)} MB` : "Optional"}</td>
                      <td style={{ color: "var(--ink-secondary)" }}>{m.license}</td>
                      <td style={{ textAlign: "right", whiteSpace: "nowrap" }}>
                        {isDownloading ? (
                          <span className="tabular" style={{ color: "var(--accent)" }}>
                            {Math.round((dl.progress || 0) * 100)}%
                          </span>
                        ) : m.installed ? (
                          <button className="tool-btn" onClick={() => handleRemove(m.id)} title="Remove weights">
                            <Trash2 size={13} /> Installed
                          </button>
                        ) : m.backend === "kandinsky" ? (
                          <span style={{ color: "var(--ink-muted)", fontSize: 12 }}>
                            Requires pip package
                          </span>
                        ) : (
                          <button className="tool-btn active" onClick={() => handleDownload(m.id)}>
                            <Download size={13} /> Download
                          </button>
                        )}
                      </td>
                    </tr>
                  );
                })}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  );
};

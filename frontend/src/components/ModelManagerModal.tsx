import React, { useEffect, useRef, useState } from "react";
import { X, Download, Trash2, Upload, ShieldCheck, HardDrive } from "lucide-react";
import { api, isEdgeMode } from "../api";
import { t, translateModelDesc, translateModelName, type Lang } from "../i18n";
import type { JobRecord, ModelInfo } from "../types";

interface ModelManagerModalProps {
  lang?: Lang;
  models: ModelInfo[];
  diskFreeGb?: number;
  onRefresh: () => void;
  onClose: () => void;
  activeDownloads: Record<string, JobRecord>;
}

export const ModelManagerModal: React.FC<ModelManagerModalProps> = ({
  lang = "en",
  models,
  diskFreeGb,
  onRefresh,
  onClose,
  activeDownloads,
}) => {
  const fileRef = useRef<HTMLInputElement>(null);
  const [error, setError] = useState<string | null>(null);
  const [importing, setImporting] = useState(false);
  const [pendingTerms, setPendingTerms] = useState<ModelInfo | null>(null);
  const [edgeDlMsg, setEdgeDlMsg] = useState<Record<string, string>>({});
  const edge = isEdgeMode();

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") {
        if (pendingTerms) setPendingTerms(null);
        else onClose();
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [onClose, pendingTerms]);

  const executeDownload = async (id: string) => {
    setError(null);
    setPendingTerms(null);
    try {
      await api.downloadModel(id, (_f, msg) => {
        setEdgeDlMsg((prev) => ({ ...prev, [id]: msg }));
      });
      setEdgeDlMsg((prev) => {
        const next = { ...prev };
        delete next[id];
        return next;
      });
      onRefresh();
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    }
  };

  const handleDownloadClick = (m: ModelInfo) => {
    if (m.requires_terms_acceptance && m.terms_notice) {
      setPendingTerms(m);
      return;
    }
    executeDownload(m.id);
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
      <div className="modal-card" role="dialog" aria-modal="true" aria-label={t(lang, "modelManager")} onClick={(e) => e.stopPropagation()}>
        <div className="modal-header">
          <div style={{ display: "flex", alignItems: "center", gap: 14 }}>
            <h2>{t(lang, "modelManager")}</h2>
            {!edge && typeof diskFreeGb === "number" && diskFreeGb > 0 && (
              <span className="tabular" style={{ display: "inline-flex", alignItems: "center", gap: 5, fontSize: 12, color: "var(--ink-secondary)" }}>
                <HardDrive size={13} /> {diskFreeGb.toFixed(1)} {t(lang, "mmFreeDisk")}
              </span>
            )}
            {edge && (
              <span style={{ fontSize: 12, color: "var(--ink-secondary)" }}>
                {t(lang, "mmBrowserCacheLabel")}
              </span>
            )}
          </div>
          <div style={{ display: "flex", gap: 8 }}>
            {!edge && (
              <>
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
                  <Upload size={14} /> {importing ? t(lang, "mmValidating") : t(lang, "mmImportCustom")}
                </button>
              </>
            )}
            <button className="tool-btn tool-btn-quiet" aria-label={t(lang, "ariaClose")} onClick={onClose}>
              <X size={16} />
            </button>
          </div>
        </div>
        <div className="modal-body">
          <p style={{ margin: "0 0 12px", color: "var(--ink-secondary)", fontSize: 13 }}>
            {edge ? t(lang, "mmDescEdge") : t(lang, "mmDescLocal")}
          </p>

          {pendingTerms && (
            <div className="terms-banner">
              <strong style={{ display: "block", marginBottom: 4 }}>
                {t(lang, "termsRequired")}: {translateModelName(lang, pendingTerms.id, pendingTerms.name)}
              </strong>
              <p style={{ margin: "0 0 10px", fontSize: 12.5 }}>{pendingTerms.terms_notice}</p>
              <div style={{ display: "flex", gap: 8 }}>
                <button className="tool-btn active" onClick={() => executeDownload(pendingTerms.id)}>
                  {t(lang, "acceptAndDownload")}
                </button>
                <button className="tool-btn" onClick={() => setPendingTerms(null)}>
                  {t(lang, "cancel")}
                </button>
              </div>
            </div>
          )}

          {error && (
            <div className="error-banner" style={{ marginBottom: 12 }}>
              {error}
            </div>
          )}

          <table className="model-table">
            <thead>
              <tr>
                <th>{t(lang, "mmColModel")}</th>
                <th>{t(lang, "mmColArch")}</th>
                <th>{t(lang, "mmColScale")}</th>
                <th>{t(lang, "mmColSize")}</th>
                <th>{t(lang, "mmColLicense")}</th>
                <th style={{ textAlign: "right" }}>{t(lang, "mmColAction")}</th>
              </tr>
            </thead>
            <tbody>
              {models
                .filter((m) => m.id !== "general_wdn")
                .map((m) => {
                  const dl = activeDownloads[m.id];
                  const isDownloading = dl && (dl.status === "queued" || dl.status === "running");
                  const isCachedEdge = edge && m.tags?.includes("cached");
                  return (
                    <tr key={m.id}>
                      <td>
                        <div style={{ display: "flex", alignItems: "center", gap: 6, fontWeight: 600, color: "var(--ink-primary)" }}>
                          {translateModelName(lang, m.id, m.name)}
                          {m.sha256_pinned && (
                            <span title={t(lang, "shaVerified")} style={{ display: "inline-flex", color: "var(--success)" }}>
                              <ShieldCheck size={13} />
                            </span>
                          )}
                        </div>
                        <div style={{ color: "var(--ink-muted)", maxWidth: 360 }}>{translateModelDesc(lang, m.id, m.description)}</div>
                      </td>
                      <td>{m.arch}</td>
                      <td className="tabular">{m.scale}×</td>
                      <td className="tabular">{m.size_mb > 0 ? `${m.size_mb.toFixed(1)} MB` : t(lang, "mmOptional")}</td>
                      <td style={{ color: "var(--ink-secondary)" }}>{lang === "zh" ? m.license.replace("(code)", "(代码)") : m.license}</td>
                      <td style={{ textAlign: "right", whiteSpace: "nowrap" }}>
                        {edge ? (
                          edgeDlMsg[m.id] ? (
                            <span className="tabular" style={{ color: "var(--accent)", fontSize: 12 }}>
                              {edgeDlMsg[m.id]}
                            </span>
                          ) : isCachedEdge ? (
                            <button className="tool-btn" onClick={() => handleRemove(m.id)} title={t(lang, "mmEvictCache")}>
                              <Trash2 size={13} /> {t(lang, "mmCached")}
                            </button>
                          ) : (
                            <button className="tool-btn active" onClick={() => handleDownloadClick(m)}>
                              <Download size={13} /> {t(lang, "mmPreCache")}
                            </button>
                          )
                        ) : isDownloading ? (
                          <span className="tabular" style={{ color: "var(--accent)" }}>
                            {Math.round((dl.progress || 0) * 100)}%
                          </span>
                        ) : m.installed ? (
                          <button className="tool-btn" onClick={() => handleRemove(m.id)} title={t(lang, "mmRemoveWeights")}>
                            <Trash2 size={13} /> {t(lang, "mmInstalled")}
                          </button>
                        ) : m.backend === "kandinsky" ? (
                          <span style={{ color: "var(--ink-muted)", fontSize: 12 }}>
                            {t(lang, "mmRequiresPip")}
                          </span>
                        ) : (
                          <button className="tool-btn active" onClick={() => handleDownloadClick(m)}>
                            <Download size={13} /> {t(lang, "mmDownload")}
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

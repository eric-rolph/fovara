import React, { useEffect } from "react";
import { X, Keyboard } from "lucide-react";
import { t, type Lang } from "../i18n";

interface ShortcutsModalProps {
  lang: Lang;
  onClose: () => void;
}

export const ShortcutsModal: React.FC<ShortcutsModalProps> = ({ lang, onClose }) => {
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape" || e.key === "?") {
        e.preventDefault();
        onClose();
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [onClose]);

  const rows: { keys: string[]; desc: string }[] = [
    { keys: ["Space"], desc: t(lang, "scPeek") },
    { keys: ["1", "–", "6"], desc: t(lang, "scViews") },
    { keys: ["Ctrl", "V"], desc: t(lang, "scPaste") },
    { keys: ["Ctrl", "Enter"], desc: t(lang, "scEnhance") },
    { keys: ["Ctrl", "Z"], desc: t(lang, "scUndo") },
    { keys: ["Ctrl", "Y"], desc: t(lang, "scRedo") },
    { keys: ["Ctrl", "K"], desc: t(lang, "scPalette") },
    { keys: ["Ctrl", "Shift", "C"], desc: t(lang, "scCopyPng") },
    { keys: ["J"], desc: t(lang, "scClip") },
    { keys: ["[", "/", "]"], desc: t(lang, "scBrush") },
    { keys: [t(lang, "dblClickKey")], desc: t(lang, "scResetSlider") },
    { keys: ["?"], desc: t(lang, "scToggleSheet") },
  ];

  return (
    <div className="modal-backdrop" onClick={onClose} role="dialog" aria-modal="true" aria-label={t(lang, "shortcutsTitle")}>
      <div className="modal-card shortcuts-card" onClick={(e) => e.stopPropagation()}>
        <div className="modal-header">
          <div style={{ display: "flex", alignItems: "center", gap: 8 }}>
            <Keyboard size={16} color="var(--accent)" />
            <h3 style={{ margin: 0, fontSize: 15, fontWeight: 600 }}>{t(lang, "shortcutsTitle")}</h3>
          </div>
          <button type="button" className="tool-btn tool-btn-quiet" onClick={onClose} aria-label={t(lang, "cancel")}>
            <X size={16} />
          </button>
        </div>
        <div className="shortcuts-grid">
          {rows.map((row, idx) => (
            <div key={idx} className="shortcut-row">
              <span className="shortcut-desc">{row.desc}</span>
              <span className="shortcut-keys">
                {row.keys.map((k, ki) =>
                  k === "–" || k === "/" ? (
                    <span key={ki} className="shortcut-sep">{k}</span>
                  ) : (
                    <kbd key={ki} className="shortcut-kbd">{k}</kbd>
                  )
                )}
              </span>
            </div>
          ))}
        </div>
      </div>
    </div>
  );
};

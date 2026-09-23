import { useRef, useState } from "react";
import Icon from "./Icon.jsx";

// Sanity bound only, not real validation — the backend is the actual
// authority on what it can ingest (docling / ColPali, DPR §20).
const MAX_FILE_BYTES = 20 * 1024 * 1024; // 20MB
const ACCEPTED_EXTENSIONS = [".pdf", ".png", ".jpg", ".jpeg", ".webp", ".tiff", ".docx", ".txt"];

export default function InputBar({ value, onChange, onSend, isGenerating, disabled = false, onStop, file, onFileChange }) {
  const [fileWarning, setFileWarning] = useState(null);
  const fileInputRef = useRef(null);
  const canSend = Boolean(value.trim() || file);

  function handleKeyDown(e) {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      if (canSend && !isGenerating && !disabled) onSend();
    }
  }

  function handleFilePick(e) {
    const picked = e.target.files?.[0];
    e.target.value = ""; // allow re-picking the same file later (e.g. after removing it)
    if (!picked) return;

    const ext = picked.name.slice(picked.name.lastIndexOf(".")).toLowerCase();
    if (!ACCEPTED_EXTENSIONS.includes(ext)) {
      setFileWarning(`Unsupported file type: ${ext || "unknown"}`);
      return;
    }
    if (picked.size > MAX_FILE_BYTES) {
      setFileWarning("File is too large (max 20MB).");
      return;
    }
    setFileWarning(null);
    onFileChange(picked);
  }

  function handleRemoveFile() {
    setFileWarning(null);
    onFileChange(null);
  }

  return (
    <div className="w-full bg-gradient-to-t from-surface via-surface/95 to-transparent px-4 pb-4 pt-3 md:px-6">
      <div className="mx-auto max-w-3xl space-y-2">
        {(file || fileWarning) && (
          <div className="flex items-center gap-2 px-1">
            {file && (
              <span className="inline-flex max-w-full items-center gap-1.5 rounded-full border border-outline-variant/40 bg-surface-container-lowest px-3 py-1 font-label text-[11px] text-on-surface-variant">
                <Icon name="description" size={14} />
                <span className="max-w-[220px] truncate">{file.name}</span>
                <button
                  type="button"
                  onClick={handleRemoveFile}
                  title="Remove attachment"
                  className="ml-0.5 flex h-4 w-4 shrink-0 items-center justify-center rounded-full text-outline transition-colors hover:text-error"
                >
                  <Icon name="close" size={12} />
                </button>
              </span>
            )}
            {fileWarning && <span className="font-body text-xs text-error">{fileWarning}</span>}
          </div>
        )}
        <div className="flex items-center gap-2 rounded-full border border-outline-variant/40 bg-surface-container-lowest px-3 py-1.5 shadow-[0_10px_25px_-5px_rgba(15,23,42,0.06),0_8px_10px_-6px_rgba(15,23,42,0.03)] focus-within:border-primary focus-within:ring-2 focus-within:ring-primary/20">
          <input
            ref={fileInputRef}
            type="file"
            accept={ACCEPTED_EXTENSIONS.join(",")}
            onChange={handleFilePick}
            className="hidden"
          />
          <button
            type="button"
            onClick={() => fileInputRef.current?.click()}
            disabled={isGenerating || disabled}
            title="Attach a file"
            className="flex h-8 w-8 shrink-0 items-center justify-center rounded-full text-outline transition-colors hover:bg-surface-container-low hover:text-on-surface disabled:opacity-40"
          >
            <Icon name="attach_file" size={18} />
          </button>
          <input
            value={value}
            onChange={(e) => onChange(e.target.value)}
            onKeyDown={handleKeyDown}
            placeholder="Ask anything..."
            className="flex-1 bg-transparent px-3 py-2 font-body text-base text-on-surface outline-none placeholder:text-outline"
          />
          {isGenerating && (
            <button
              type="button"
              onClick={onStop}
              title="Stop generating"
              className="flex h-8 w-8 shrink-0 items-center justify-center rounded-full border border-primary/40 text-primary transition-colors hover:border-primary hover:bg-primary/5"
            >
              <Icon name="stop" size={16} />
            </button>
          )}
          <button
            type="button"
            onClick={onSend}
            disabled={isGenerating || disabled || !canSend}
            title="Send"
            className="flex h-9 w-9 shrink-0 items-center justify-center rounded-full bg-primary-container text-on-primary shadow-sm transition-all hover:opacity-95 active:scale-95 disabled:opacity-40"
          >
            <Icon name="arrow_upward" size={18} />
          </button>
        </div>
        <p className="text-center font-body text-[11px] text-outline">
          Answers are generated using live web search and may include citations.
        </p>
      </div>
    </div>
  );
}

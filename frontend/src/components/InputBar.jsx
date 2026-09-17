import Icon from "./Icon.jsx";

export default function InputBar({ value, onChange, onSend, isGenerating, onStop }) {
  function handleKeyDown(e) {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      if (value.trim() && !isGenerating) onSend();
    }
  }

  return (
    <div className="w-full bg-gradient-to-t from-surface via-surface/95 to-transparent px-4 pb-4 pt-3 md:px-6">
      <div className="mx-auto max-w-3xl space-y-2">
        <div className="flex items-center gap-2 rounded-full border border-outline-variant/40 bg-surface-container-lowest px-3 py-1.5 shadow-[0_10px_25px_-5px_rgba(15,23,42,0.06),0_8px_10px_-6px_rgba(15,23,42,0.03)] focus-within:border-primary focus-within:ring-2 focus-within:ring-primary/20">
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
            disabled={isGenerating || !value.trim()}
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

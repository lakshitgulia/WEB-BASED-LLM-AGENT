import Icon from "./Icon.jsx";

// `message` is a specific, non-retryable server message (e.g. the daily quota
// being spent — retrying can't help until it resets), so it replaces the
// generic text and hides the Retry button. Same card, no new elements.
export default function ErrorMessage({ message, onRetry }) {
  return (
    <div className="flex gap-4">
      <div className="mt-0.5 flex h-8 w-8 shrink-0 items-center justify-center rounded-full bg-primary-fixed text-primary shadow-sm">
        <Icon name="auto_awesome" size={18} />
      </div>
      <div className="flex-1 space-y-3">
        <span className="font-headline text-sm font-semibold text-on-surface">Searchly</span>
        <div className="flex max-w-xl items-center justify-between gap-4 rounded-2xl border border-error/30 bg-error-container/40 p-4">
          <div className="flex items-center gap-3">
            <Icon name="error_outline" size={20} className="text-error" />
            <span className="font-body text-sm font-medium text-on-error-container">
              {message ?? "Something went wrong. Please try again."}
            </span>
          </div>
          {!message && (
            <button
              type="button"
              onClick={onRetry}
              className="flex shrink-0 items-center gap-1.5 rounded-full border border-error/40 bg-surface-container-lowest px-3 py-1.5 font-body text-xs font-medium text-error transition-colors hover:bg-error-container/30"
            >
              <Icon name="refresh" size={14} />
              <span>Retry</span>
            </button>
          )}
        </div>
      </div>
    </div>
  );
}

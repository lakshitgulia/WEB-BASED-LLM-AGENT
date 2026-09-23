import Icon from "./Icon.jsx";

// Shared by both of Phase 9's binary asks (DPR §20.6/v11 ambiguous intent,
// §20.6 search-failure document offer) — same component, question/options
// text differs by which one is pending. Labels cover all four
// ChatResumeRequest choice values across both asks.
const OPTION_LABELS = {
  web_search: "Search the web",
  document_only: "Just my document",
  use_document: "Use my document",
  decline: "No thanks",
};

export default function ChoicePrompt({ question, options, resolvedChoice, isResolving, error, onChoose }) {
  return (
    <div className="flex gap-4">
      <div className="mt-0.5 flex h-8 w-8 shrink-0 items-center justify-center rounded-full bg-primary-fixed text-primary shadow-sm">
        <Icon name="help" size={18} />
      </div>
      <div className="min-w-0 flex-1 space-y-3">
        <span className="font-headline text-sm font-semibold text-on-surface">Searchly</span>
        <p className="max-w-xl font-body text-base text-on-surface">{question}</p>
        <div className="flex flex-wrap gap-2">
          {options.map((option) => {
            const chosen = resolvedChoice === option;
            return (
              <button
                key={option}
                type="button"
                disabled={Boolean(resolvedChoice) || isResolving}
                onClick={() => onChoose(option)}
                className={`flex items-center gap-1.5 rounded-full border px-3.5 py-1.5 font-body text-xs font-medium transition-colors disabled:opacity-50 ${
                  chosen
                    ? "border-primary/40 bg-primary-fixed text-primary"
                    : "border-outline-variant/30 bg-surface-container-lowest text-on-surface hover:bg-surface-container-low"
                }`}
              >
                {chosen && <Icon name="check" size={14} />}
                {OPTION_LABELS[option] ?? option}
              </button>
            );
          })}
        </div>
        {isResolving && <span className="font-label text-xs text-on-surface-variant">Sending your choice…</span>}
        {error && <p className="max-w-xl font-body text-xs font-medium text-error">{error}</p>}
      </div>
    </div>
  );
}

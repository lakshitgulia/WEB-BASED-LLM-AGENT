import Icon from "./Icon.jsx";

const SUGGESTIONS = [
  "What's the latest news on renewable energy?",
  "Compare the best laptops under $1000",
  "Explain how blockchain works",
  "Best budget travel destinations in 2025",
];

export default function EmptyState({ onPickSuggestion }) {
  return (
    <div className="flex flex-1 flex-col items-center justify-center px-4 text-center">
      <div className="mb-5 flex h-14 w-14 items-center justify-center rounded-full bg-primary-fixed text-primary">
        <Icon name="auto_awesome" size={28} />
      </div>
      <h2 className="font-headline text-3xl font-bold tracking-tight text-on-surface">Ask me anything</h2>
      <p className="mt-2 max-w-md font-body text-base text-on-surface-variant">
        {"Ask me anything — I'll search the web and cite my sources."}
      </p>
      <div className="mt-6 flex flex-wrap justify-center gap-2.5">
        {SUGGESTIONS.map((suggestion) => (
          <button
            key={suggestion}
            type="button"
            onClick={() => onPickSuggestion(suggestion)}
            className="rounded-full border border-outline-variant/50 bg-surface-container-lowest px-4 py-2.5 font-body text-sm text-on-surface-variant shadow-sm transition-colors hover:border-outline-variant hover:bg-surface-container-low"
          >
            {suggestion}
          </button>
        ))}
      </div>
    </div>
  );
}

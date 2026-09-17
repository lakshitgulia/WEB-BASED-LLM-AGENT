import Icon from "./Icon.jsx";

export default function LoadingMessage({ statusText }) {
  return (
    <div className="flex gap-4">
      <div className="mt-0.5 flex h-8 w-8 shrink-0 items-center justify-center rounded-full bg-primary-fixed text-primary shadow-sm">
        <Icon name="auto_awesome" size={18} className="animate-pulse" />
      </div>
      <div className="flex-1 space-y-3">
        <span className="font-headline text-sm font-semibold text-on-surface">Searchly</span>
        <div className="inline-flex items-center gap-2 rounded-full border border-outline-variant/30 bg-surface-container-low px-3 py-1.5">
          <span className="relative flex h-2 w-2">
            <span className="absolute inline-flex h-full w-full animate-ping rounded-full bg-primary opacity-75" />
            <span className="relative inline-flex h-2 w-2 rounded-full bg-primary" />
          </span>
          <span className="font-label text-xs font-medium text-on-surface-variant">{statusText}</span>
        </div>
      </div>
    </div>
  );
}

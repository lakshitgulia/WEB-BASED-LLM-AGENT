import { useState } from "react";
import Icon from "./Icon.jsx";

export default function TopBar({ title, onRename, onOpenSidebar, onNewChat }) {
  const [editing, setEditing] = useState(false);
  const [draft, setDraft] = useState(title ?? "");

  function startEditing() {
    if (!title) return; // nothing to rename before a chat exists
    setDraft(title);
    setEditing(true);
  }

  function commit() {
    setEditing(false);
    const trimmed = draft.trim();
    if (trimmed && trimmed !== title) onRename(trimmed);
  }

  return (
    <header className="sticky top-0 z-20 flex h-14 shrink-0 items-center justify-between border-b border-outline-variant/30 bg-surface/80 px-4 backdrop-blur-md md:px-6">
      <div className="flex min-w-0 items-center gap-2">
        <button
          type="button"
          onClick={onOpenSidebar}
          className="-ml-2 rounded-full p-2 text-on-surface-variant hover:bg-surface-container-low md:hidden"
          aria-label="Open sidebar"
        >
          <Icon name="menu" />
        </button>

        {editing ? (
          <input
            autoFocus
            value={draft}
            onChange={(e) => setDraft(e.target.value)}
            onBlur={commit}
            onKeyDown={(e) => {
              if (e.key === "Enter") commit();
              if (e.key === "Escape") setEditing(false);
            }}
            className="min-w-0 rounded-lg border border-outline-variant bg-surface-container-lowest px-2 py-1 font-headline text-sm font-semibold text-on-surface outline-none focus:border-primary"
          />
        ) : (
          <div className="group flex min-w-0 items-center gap-1.5">
            <h1 className="truncate font-headline text-sm font-semibold tracking-tight text-on-surface">
              {title ?? ""}
            </h1>
            {title && (
              <button
                type="button"
                onClick={startEditing}
                title="Rename session"
                className="rounded-full p-1 text-outline opacity-0 transition-opacity hover:bg-surface-container-low hover:text-on-surface group-hover:opacity-100"
              >
                <Icon name="edit" size={16} />
              </button>
            )}
          </div>
        )}
      </div>

      <button
        type="button"
        onClick={onNewChat}
        aria-label="New chat"
        className="flex h-8 w-8 items-center justify-center rounded-full border border-outline-variant/40 bg-surface-container-low text-primary transition-colors hover:bg-surface-container md:hidden"
      >
        <Icon name="add" size={20} />
      </button>
    </header>
  );
}

import Icon from "./Icon.jsx";
import { relativeTime } from "../lib/relativeTime.js";

export default function Sidebar({ sessions, currentSessionId, onSelectSession, onNewChat, onDeleteSession, isOpen, onClose }) {
  return (
    <>
      {isOpen && (
        <div className="fixed inset-0 z-40 bg-black/40 md:hidden" onClick={onClose} aria-hidden="true" />
      )}
      <aside
        className={`fixed inset-y-0 left-0 z-50 flex w-72 shrink-0 flex-col justify-between border-r border-outline-variant/30 bg-surface transition-transform duration-200 md:static md:z-auto md:translate-x-0 ${
          isOpen ? "translate-x-0" : "-translate-x-full"
        }`}
      >
        <div className="space-y-4 p-4">
          <div className="flex items-center gap-2.5 px-2">
            <div className="flex h-8 w-8 items-center justify-center rounded-full bg-primary-fixed text-primary">
              <Icon name="auto_awesome" size={20} />
            </div>
            <span className="font-headline text-lg font-semibold tracking-tight text-on-surface">Searchly</span>
          </div>

          <button
            type="button"
            onClick={onNewChat}
            className="flex w-full items-center justify-center gap-2 rounded-full bg-primary-container px-4 py-2.5 font-headline text-sm font-semibold text-on-primary shadow-sm transition-opacity hover:opacity-95 active:scale-95"
          >
            <Icon name="add" size={18} />
            <span>New Chat</span>
          </button>
        </div>

        <div className="flex-1 space-y-1 overflow-y-auto px-3">
          {sessions.map((session) => (
            <div
              key={session.id}
              className={`group relative flex items-center justify-between rounded-full px-3 py-2.5 transition-colors duration-150 ${
                session.id === currentSessionId
                  ? "bg-primary-fixed text-on-primary-fixed"
                  : "text-on-surface-variant hover:bg-surface-container-low"
              }`}
            >
              <button
                type="button"
                onClick={() => onSelectSession(session.id)}
                className="min-w-0 flex-1 truncate text-left font-body text-sm"
              >
                {session.title}
              </button>
              <span className="ml-2 shrink-0 font-label text-[11px] text-current opacity-70 group-hover:hidden">
                {relativeTime(session.updatedAt)}
              </span>
              <button
                type="button"
                onClick={() => onDeleteSession(session.id)}
                title="Delete conversation"
                className="hidden shrink-0 rounded-full p-1 text-current transition-colors hover:text-error group-hover:flex"
              >
                <Icon name="delete" size={16} />
              </button>
            </div>
          ))}
        </div>

        <div className="border-t border-outline-variant/30 p-3">
          <div className="flex items-center gap-3 rounded-2xl p-2">
            <div className="flex h-9 w-9 shrink-0 items-center justify-center rounded-full border border-outline-variant/40 bg-surface-container-low font-headline text-sm text-on-surface">
              AK
            </div>
            <div className="min-w-0">
              <p className="truncate font-headline text-sm leading-tight text-on-surface">Alex Kim</p>
              <p className="truncate font-body text-xs leading-tight text-on-surface-variant">alex.kim@example.com</p>
            </div>
          </div>
        </div>
      </aside>
    </>
  );
}

/** "2h ago" / "Yesterday" / "3 days ago" — matches the wording used in the approved sidebar screens.
 * `now` defaults to the real clock but is overridable so callers get a fixed reference to
 * render against and tests can assert against fixed instants instead of a moving Date.now(). */
export function relativeTime(timestampMs, now = Date.now()) {
  const diffMs = now - timestampMs;
  const minutes = Math.floor(diffMs / 60000);
  const hours = Math.floor(diffMs / 3600000);
  const days = Math.floor(diffMs / 86400000);

  if (minutes < 1) return "Just now";
  if (minutes < 60) return `${minutes}m ago`;
  if (hours < 24) return `${hours}h ago`;
  if (days === 1) return "Yesterday";
  return `${days} days ago`;
}

import { useEffect, useState } from "react";

/** The current time, re-read every `intervalMs`. A "2h ago" label rendered from
 * `Date.now()` at one render only ever updates on the NEXT render — with no other
 * state change to trigger one, it stays stuck at whatever it read when the page
 * loaded, however long the tab is left open (seen live: "5h ago" never advancing).
 * Consuming this value gives the caller a re-render on a timer, so a relative-time
 * label keeps advancing without a manual refresh or any other page activity. */
export function useNow(intervalMs = 60000) {
  const [now, setNow] = useState(() => Date.now());

  useEffect(() => {
    const id = setInterval(() => setNow(Date.now()), intervalMs);
    return () => clearInterval(id);
  }, [intervalMs]);

  return now;
}

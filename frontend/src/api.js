// Thin wrapper around the actual backend surface (backend/app/main.py).
// Deliberately does NOT wrap POST /chat/batch: no approved Stitch screen
// has any UI for sending multiple prompts at once (the input bar sends
// one message at a time), so there is no caller for it on this frontend.
// See DPR.md "Frontend pivot" note for the reasoning.

const API_BASE = import.meta.env.VITE_API_BASE ?? "/api";

async function request(path, options) {
  const res = await fetch(`${API_BASE}${path}`, {
    headers: { "Content-Type": "application/json" },
    ...options,
  });
  if (!res.ok) {
    throw new Error(`${options?.method ?? "GET"} ${path} failed: ${res.status}`);
  }
  return res.json();
}

/** GET /sessions — SessionOut[] */
export function listSessions() {
  return request("/sessions");
}

/** GET /sessions/{id}/history — MessageOut[] */
export function getSessionHistory(sessionId) {
  return request(`/sessions/${sessionId}/history`);
}

/** PATCH /sessions/{id} — SessionOut (the renamed session) */
export function renameSession(sessionId, title) {
  return request(`/sessions/${sessionId}`, { method: "PATCH", body: JSON.stringify({ title }) });
}

/** DELETE /sessions/{id} */
export function deleteSession(sessionId) {
  return request(`/sessions/${sessionId}`, { method: "DELETE" });
}

/**
 * POST /chat/stream — real Server-Sent Events, not a timed simulation
 * (backend/app/core/streaming.py). `fetch` + manual SSE parsing is used
 * instead of `EventSource` because EventSource can't send a POST body,
 * and the message text has to go in the body, not a query string.
 *
 * Calls `onStatus(text)` for each real pipeline-stage event, resolves with
 * the final `{answer, citations, sources_consulted, session_id}` on the
 * `done` event, and throws on an `error` event (an Error carrying the
 * server's `code` and user-safe `message`), a non-OK response, or `signal`
 * abort (AbortError — callers distinguish a user-initiated stop from a real
 * failure by err.name).
 */
export async function streamChat(message, sessionId, { signal, onStatus } = {}) {
  const res = await fetch(`${API_BASE}/chat/stream`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ message, session_id: sessionId ?? null }),
    signal,
  });
  if (!res.ok || !res.body) {
    throw new Error(`POST /chat/stream failed: ${res.status}`);
  }

  const reader = res.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";

  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });

    let boundary;
    while ((boundary = buffer.indexOf("\n\n")) !== -1) {
      const rawEvent = buffer.slice(0, boundary);
      buffer = buffer.slice(boundary + 2);

      const eventLine = rawEvent.split("\n").find((line) => line.startsWith("event: "));
      const dataLine = rawEvent.split("\n").find((line) => line.startsWith("data: "));
      if (!eventLine || !dataLine) continue;

      const eventType = eventLine.slice("event: ".length);
      const data = JSON.parse(dataLine.slice("data: ".length));

      if (eventType === "status") {
        onStatus?.(data.status);
      } else if (eventType === "error") {
        throw Object.assign(new Error(data.message), { code: data.code });
      } else if (eventType === "done") {
        return data;
      }
    }
  }
  throw new Error("Stream ended without a final result");
}

/**
 * POST /chat/attachment — multipart file upload (`FormData`, not JSON, so
 * this can't reuse `request()`). Plain request/response, unlike
 * `/chat/stream`: no SSE, no `onStatus` callback, just a single resolved
 * result. `message` may be an empty string — a file-only submission with no
 * query text is a valid, first-class case here, not an error.
 *
 * Resolves with the same shape `streamChat` does
 * (`{answer, citations, sources_consulted, session_id}`), plus
 * `ingested_via` ("docling" | "colpali_vision" | null). Throws on a non-OK
 * response or `signal` abort (AbortError), same as `streamChat`.
 */
export async function sendAttachment(file, message, sessionId, { signal } = {}) {
  const formData = new FormData();
  formData.append("file", file);
  formData.append("message", message ?? "");
  if (sessionId) formData.append("session_id", sessionId);

  const res = await fetch(`${API_BASE}/chat/attachment`, {
    method: "POST",
    body: formData,
    signal,
  });
  if (!res.ok) {
    throw new Error(`POST /chat/attachment failed: ${res.status}`);
  }
  return res.json();
}

/**
 * POST /chat/resume — continues a turn that paused on one of the two
 * binary asks (DPR §20.6/v11 ambiguous intent, or §20.6 search-failure
 * document offer). `choice` must be one of the four ChatResumeRequest
 * literals the backend accepts; whichever ask is actually pending
 * validates it's one of *its own* two choices. Resolves with the same
 * ChatResponse shape `sendAttachment` does — `awaiting_choice` may be set
 * again if the resumed turn pauses on a second ask, otherwise it's the
 * final answer.
 */
export function resumeChat(sessionId, choice) {
  return request("/chat/resume", { method: "POST", body: JSON.stringify({ session_id: sessionId, choice }) });
}

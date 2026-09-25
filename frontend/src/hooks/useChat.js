import { useCallback, useRef, useState } from "react";
import {
  streamChat,
  sendAttachment as apiSendAttachment,
  resumeChat as apiResumeChat,
  listSessions as apiListSessions,
  getSessionHistory,
  renameSession as apiRenameSession,
  deleteSession as apiDeleteSession,
} from "../api.js";
import { parseUtc } from "../lib/parseUtc.js";

function toDisplayCitations(citations) {
  return citations.map((c, i) => ({ index: c.index ?? i + 1, url: c.url, title: c.title, snippet: c.snippet ?? null }));
}

function toDisplaySources(sourcesConsulted) {
  return (sourcesConsulted ?? [])
    .slice()
    .sort((a, b) => a.rank - b.rank)
    .map((s) => ({ rank: s.rank, url: s.url, title: s.title }));
}

// Shared by sendAttachment and resolveChoice: turns a ChatResponse into
// the one message the timeline appends next — a paused "choice" card (DPR
// §20.6/v11's two binary asks share this same {question, options} shape;
// see app/schemas.py::ChatChoicePrompt) or a normal completed answer.
function toResponseMessage(response) {
  if (response.awaiting_choice) {
    return {
      id: crypto.randomUUID(),
      role: "choice",
      question: response.awaiting_choice.question,
      options: response.awaiting_choice.options,
      resolvedChoice: null,
    };
  }
  return {
    id: crypto.randomUUID(),
    role: "assistant",
    content: response.answer,
    citations: toDisplayCitations(response.citations),
    sourcesConsulted: toDisplaySources(response.sources_consulted),
    ingestedVia: response.ingested_via ?? null,
  };
}

export default function useChat() {
  const [sessions, setSessions] = useState([]);
  const [currentSessionId, setCurrentSessionId] = useState(null);
  const [currentTitle, setCurrentTitle] = useState(null);
  const [messages, setMessages] = useState([]);
  const [statusText, setStatusText] = useState(null);
  const [errorFor, setErrorFor] = useState(null); // the user text a failed turn should retry
  const [errorMessage, setErrorMessage] = useState(null); // a specific, non-retryable server message (e.g. daily quota); null = the generic retry card

  const abortRef = useRef(null);

  // Returns the fresh list (or null on failure) so callers can read a
  // session's server-side title without a second request.
  const refreshSessions = useCallback(async () => {
    try {
      const list = (await apiListSessions()).map((s) => ({
        id: s.session_id,
        title: s.title,
        updatedAt: parseUtc(s.updated_at).getTime(),
      }));
      setSessions(list);
      return list;
    } catch {
      // Sidebar just stays as-is on a transient failure — not worth surfacing
      // as a chat error, since it doesn't block sending/reading messages.
      return null;
    }
  }, []);

  const runTurn = useCallback(
    async (text) => {
      setErrorFor(null);
      setErrorMessage(null);
      setMessages((prev) => [...prev, { id: crypto.randomUUID(), role: "user", content: text }]);

      const controller = new AbortController();
      abortRef.current = controller;

      try {
        const response = await streamChat(text, currentSessionId, {
          signal: controller.signal,
          onStatus: setStatusText,
        });

        setMessages((prev) => [
          ...prev,
          {
            id: crypto.randomUUID(),
            role: "assistant",
            content: response.answer,
            citations: toDisplayCitations(response.citations),
            sourcesConsulted: toDisplaySources(response.sources_consulted),
          },
        ]);

        if (!currentSessionId) setCurrentSessionId(response.session_id); // synchronously — a quick second message must continue THIS session
        const list = await refreshSessions();
        if (!currentSessionId) {
          setCurrentTitle(list?.find((session) => session.id === response.session_id)?.title ?? null); // the server names it, from the first message
        }
      } catch (err) {
        if (err.name === "AbortError") {
          // User-initiated stop — not a failure, no error card.
        } else {
          setErrorFor(text);
          if (err.code === "daily_quota_exhausted" || err.code === "search_unavailable") setErrorMessage(err.message);
        }
      } finally {
        setStatusText(null);
        abortRef.current = null;
      }
    },
    [currentSessionId, refreshSessions]
  );

  // Mirrors runTurn's bookkeeping (optimistic message, session-id bootstrap,
  // error handling) but posts to the non-streaming /chat/attachment endpoint
  // instead of /chat/stream. `text` may be "" — a file-only turn.
  const sendAttachment = useCallback(
    async (text, file) => {
      setErrorFor(null);
      setErrorMessage(null);
      setMessages((prev) => [
        ...prev,
        { id: crypto.randomUUID(), role: "user", content: text, attachmentName: file.name },
      ]);
      setStatusText("Reading your attachment…"); // no SSE here, so just one static status while in flight

      const controller = new AbortController();
      abortRef.current = controller;

      try {
        const response = await apiSendAttachment(file, text, currentSessionId, { signal: controller.signal });

        setMessages((prev) => [...prev, toResponseMessage(response)]);

        // A paused turn still has a real session_id (the thread the pause
        // lives on) — bootstrap it exactly as a completed turn would, so
        // resolveChoice below has a session_id to resume.
        if (!currentSessionId) setCurrentSessionId(response.session_id);
        const list = await refreshSessions();
        if (!currentSessionId) {
          setCurrentTitle(list?.find((session) => session.id === response.session_id)?.title ?? null);
        }
      } catch (err) {
        if (err.name === "AbortError") {
          // User-initiated stop — not a failure, no error card.
        } else {
          // Retry can't re-attach the file (it's already gone from the file
          // picker by the time an error card could show a Retry button), so
          // this always takes ErrorMessage's non-retryable branch — the same
          // mechanism runTurn uses for daily_quota_exhausted.
          setErrorFor(text || file.name);
          setErrorMessage(
            err.code === "daily_quota_exhausted" ? err.message : "Couldn't process the attachment. Please attach it again."
          );
        }
      } finally {
        setStatusText(null);
        abortRef.current = null;
      }
    },
    [currentSessionId, refreshSessions]
  );

  // Answers a pending "choice" message (Phase 9 Workstream H) by posting
  // the user's pick to the real POST /chat/resume and continuing that SAME
  // turn. `messageId` identifies which choice card was answered, not which
  // session — resume always targets currentSessionId, the thread the ask
  // is paused on (set when the pausing response first arrived).
  const resolveChoice = useCallback(
    async (messageId, choice) => {
      setMessages((prev) => prev.map((m) => (m.id === messageId ? { ...m, isResolving: true, error: null } : m)));

      try {
        const response = await apiResumeChat(currentSessionId, choice);
        setMessages((prev) => [
          ...prev.map((m) => (m.id === messageId ? { ...m, resolvedChoice: choice, isResolving: false } : m)),
          toResponseMessage(response),
        ]);
        refreshSessions();
      } catch {
        setMessages((prev) =>
          prev.map((m) =>
            m.id === messageId ? { ...m, isResolving: false, error: "Couldn't send your choice. Please try again." } : m
          )
        );
      }
    },
    [currentSessionId, refreshSessions]
  );

  const stopGenerating = useCallback(() => {
    abortRef.current?.abort();
  }, []);

  const retry = useCallback(() => {
    if (!errorFor) return;
    const text = errorFor;
    setMessages((prev) => prev.slice(0, -1)); // drop the failed turn's user message; runTurn re-adds it
    runTurn(text);
  }, [errorFor, runTurn]);

  const newChat = useCallback(() => {
    abortRef.current?.abort();
    setCurrentSessionId(null);
    setCurrentTitle(null);
    setMessages([]);
    setStatusText(null);
    setErrorFor(null);
    setErrorMessage(null);
  }, []);

  const selectSession = useCallback(async (id) => {
    abortRef.current?.abort();
    setStatusText(null);
    setErrorFor(null);
    setErrorMessage(null);
    const [history, list] = await Promise.all([getSessionHistory(id), apiListSessions()]);
    setMessages(
      history.map((m) => ({
        id: m.message_id,
        role: m.role,
        content: m.content,
        citations: m.role === "assistant" ? toDisplayCitations(m.citations) : undefined,
        sourcesConsulted: m.role === "assistant" ? toDisplaySources(m.sources_consulted) : undefined,
        ingestedVia: m.role === "assistant" ? m.ingested_via ?? null : undefined,
      }))
    );
    setCurrentSessionId(id);
    setCurrentTitle(list.find((s) => s.session_id === id)?.title ?? null);
  }, []);

  const deleteSession = useCallback(
    async (id) => {
      await apiDeleteSession(id);
      await refreshSessions();
      if (id === currentSessionId) newChat();
    },
    [currentSessionId, newChat, refreshSessions]
  );

  const rename = useCallback(
    async (title) => {
      if (!currentSessionId) return;
      try {
        const renamed = await apiRenameSession(currentSessionId, title);
        setCurrentTitle(renamed.title);
        refreshSessions();
      } catch {
        // Rename failed — the title just stays as it was.
      }
    },
    [currentSessionId, refreshSessions]
  );

  return {
    sessions,
    currentSessionId,
    currentTitle,
    messages,
    statusText,
    errorFor,
    errorMessage,
    sendMessage: runTurn,
    sendAttachment,
    resolveChoice,
    stopGenerating,
    retry,
    newChat,
    selectSession,
    deleteSession,
    rename,
    refreshSessions,
  };
}

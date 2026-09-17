import { useCallback, useRef, useState } from "react";
import { streamChat, listSessions as apiListSessions, getSessionHistory, deleteSession as apiDeleteSession } from "../api.js";

function toDisplayCitations(citations) {
  return citations.map((c, i) => ({ index: c.index ?? i + 1, url: c.url, title: c.title }));
}

function toDisplaySources(sourcesConsulted) {
  return (sourcesConsulted ?? [])
    .slice()
    .sort((a, b) => a.rank - b.rank)
    .map((s) => ({ rank: s.rank, url: s.url, title: s.title }));
}

export default function useChat() {
  const [sessions, setSessions] = useState([]);
  const [currentSessionId, setCurrentSessionId] = useState(null);
  const [currentTitle, setCurrentTitle] = useState(null);
  const [messages, setMessages] = useState([]);
  const [statusText, setStatusText] = useState(null);
  const [errorFor, setErrorFor] = useState(null); // the user text a failed turn should retry

  const abortRef = useRef(null);

  const refreshSessions = useCallback(async () => {
    try {
      const list = await apiListSessions();
      setSessions(list.map((s) => ({ id: s.session_id, title: s.title, updatedAt: new Date(s.updated_at).getTime() })));
    } catch {
      // Sidebar just stays as-is on a transient failure — not worth surfacing
      // as a chat error, since it doesn't block sending/reading messages.
    }
  }, []);

  const runTurn = useCallback(
    async (text) => {
      setErrorFor(null);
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

        if (!currentSessionId) {
          setCurrentSessionId(response.session_id);
          setCurrentTitle(text.length > 60 ? `${text.slice(0, 60)}...` : text);
        }
        refreshSessions();
      } catch (err) {
        if (err.name === "AbortError") {
          // User-initiated stop — not a failure, no error card.
        } else {
          setErrorFor(text);
        }
      } finally {
        setStatusText(null);
        abortRef.current = null;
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
  }, []);

  const selectSession = useCallback(async (id) => {
    abortRef.current?.abort();
    setStatusText(null);
    setErrorFor(null);
    const [history, list] = await Promise.all([getSessionHistory(id), apiListSessions()]);
    setMessages(
      history.map((m) => ({
        id: m.message_id,
        role: m.role,
        content: m.content,
        citations: m.role === "assistant" ? toDisplayCitations(m.citations) : undefined,
        sourcesConsulted: m.role === "assistant" ? toDisplaySources(m.sources_consulted) : undefined,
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

  const rename = useCallback((title) => {
    // Display-only for the current render — there is no PATCH /sessions/{id}
    // endpoint (out of scope for this round; DPR.md notes it as a possible
    // future addition), so this does not persist across reload/reselect.
    setCurrentTitle(title);
  }, []);

  return {
    sessions,
    currentSessionId,
    currentTitle,
    messages,
    statusText,
    errorFor,
    sendMessage: runTurn,
    stopGenerating,
    retry,
    newChat,
    selectSession,
    deleteSession,
    rename,
    refreshSessions,
  };
}

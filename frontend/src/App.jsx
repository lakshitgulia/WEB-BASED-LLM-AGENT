import { useEffect, useState } from "react";
import Sidebar from "./components/Sidebar.jsx";
import TopBar from "./components/TopBar.jsx";
import ChatThread from "./components/ChatThread.jsx";
import InputBar from "./components/InputBar.jsx";
import useChat from "./hooks/useChat.js";

export default function App() {
  const {
    sessions,
    currentSessionId,
    currentTitle,
    messages,
    statusText,
    errorFor,
    errorMessage,
    sendMessage,
    sendAttachment,
    resolveChoice,
    stopGenerating,
    retry,
    newChat,
    selectSession,
    deleteSession,
    rename,
    refreshSessions,
  } = useChat();

  const [input, setInput] = useState("");
  const [file, setFile] = useState(null);
  const [sidebarOpen, setSidebarOpen] = useState(false);
  const isGenerating = Boolean(statusText);
  // An unresolved "choice" message (Phase 9 Workstreams D/F's binary asks)
  // pauses the turn on the backend thread — a new message sent in the
  // meantime would target that same thread without a Command(resume=...),
  // an interaction LangGraph's pause/resume contract was never built or
  // tested for, so sending is blocked until the choice is answered. Kept
  // separate from isGenerating so InputBar's Stop button (which only makes
  // sense mid-stream) doesn't appear for this case.
  const hasPendingChoice = messages.some((m) => m.role === "choice" && !m.resolvedChoice);

  useEffect(() => {
    refreshSessions();
  }, [refreshSessions]);

  function handleSend(text) {
    const message = (text ?? input).trim();
    if (isGenerating || hasPendingChoice) return;
    if (!message && !file) return; // file-only submission is valid; empty-both is not
    setInput("");
    if (file) {
      const attachedFile = file;
      setFile(null);
      sendAttachment(message, attachedFile);
    } else {
      sendMessage(message);
    }
  }

  function handleNewChat() {
    newChat();
    setSidebarOpen(false);
  }

  function handleSelectSession(id) {
    selectSession(id);
    setSidebarOpen(false);
  }

  return (
    <div className="flex h-full w-full">
      <Sidebar
        sessions={sessions}
        currentSessionId={currentSessionId}
        onSelectSession={handleSelectSession}
        onNewChat={handleNewChat}
        onDeleteSession={deleteSession}
        isOpen={sidebarOpen}
        onClose={() => setSidebarOpen(false)}
      />
      <main className="relative flex h-screen flex-1 flex-col overflow-hidden bg-surface-container-lowest">
        <TopBar
          title={currentTitle}
          onRename={rename}
          onOpenSidebar={() => setSidebarOpen(true)}
          onNewChat={handleNewChat}
        />
        <ChatThread
          messages={messages}
          statusText={statusText}
          errorFor={errorFor}
          errorMessage={errorMessage}
          onRetry={retry}
          onPickSuggestion={handleSend}
          onChooseOption={resolveChoice}
        />
        <InputBar
          value={input}
          onChange={setInput}
          onSend={() => handleSend()}
          isGenerating={isGenerating}
          disabled={hasPendingChoice}
          onStop={stopGenerating}
          file={file}
          onFileChange={setFile}
        />
      </main>
    </div>
  );
}

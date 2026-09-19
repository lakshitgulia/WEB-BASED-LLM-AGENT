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
    stopGenerating,
    retry,
    newChat,
    selectSession,
    deleteSession,
    rename,
    refreshSessions,
  } = useChat();

  const [input, setInput] = useState("");
  const [sidebarOpen, setSidebarOpen] = useState(false);
  const isGenerating = Boolean(statusText);

  useEffect(() => {
    refreshSessions();
  }, [refreshSessions]);

  function handleSend(text) {
    const message = (text ?? input).trim();
    if (!message || isGenerating) return;
    setInput("");
    sendMessage(message);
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
        />
        <InputBar
          value={input}
          onChange={setInput}
          onSend={() => handleSend()}
          isGenerating={isGenerating}
          onStop={stopGenerating}
        />
      </main>
    </div>
  );
}

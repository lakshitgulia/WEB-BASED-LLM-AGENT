import { useEffect, useRef } from "react";
import { UserMessage, AssistantMessage } from "./Message.jsx";
import LoadingMessage from "./LoadingMessage.jsx";
import ErrorMessage from "./ErrorMessage.jsx";
import EmptyState from "./EmptyState.jsx";

export default function ChatThread({ messages, statusText, errorFor, errorMessage, onRetry, onPickSuggestion }) {
  const bottomRef = useRef(null);

  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: "smooth", block: "end" });
  }, [messages, statusText, errorFor]);

  if (messages.length === 0 && !statusText && !errorFor) {
    return <EmptyState onPickSuggestion={onPickSuggestion} />;
  }

  return (
    <div className="flex-1 overflow-y-auto px-4 py-8 md:px-6">
      <div className="mx-auto max-w-3xl space-y-8">
        {messages.map((message) =>
          message.role === "user" ? (
            <UserMessage key={message.id} content={message.content} attachmentName={message.attachmentName} />
          ) : (
            <AssistantMessage
              key={message.id}
              id={message.id}
              content={message.content}
              citations={message.citations}
              sourcesConsulted={message.sourcesConsulted}
              ingestedVia={message.ingestedVia}
            />
          )
        )}
        {statusText && <LoadingMessage statusText={statusText} />}
        {errorFor && !statusText && <ErrorMessage message={errorMessage} onRetry={onRetry} />}
        <div ref={bottomRef} />
      </div>
    </div>
  );
}

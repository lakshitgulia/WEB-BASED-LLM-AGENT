import { useRef, useState } from "react";
import Icon from "./Icon.jsx";
import { CitedSources, SourcesConsulted } from "./Sources.jsx";
import renderMarkdown from "../lib/markdown.jsx";

export function UserMessage({ content, attachmentName }) {
  return (
    <div className="flex justify-end">
      <div className="max-w-[85%] rounded-2xl rounded-tr-sm border border-outline-variant/30 bg-surface-container-low px-5 py-3.5 text-on-surface shadow-[0_1px_3px_rgba(15,23,42,0.03)] sm:max-w-[75%]">
        {attachmentName && (
          <div className="mb-2 inline-flex max-w-full items-center gap-1.5 rounded-full border border-outline-variant/30 bg-surface-container-lowest px-2.5 py-1 font-label text-[11px] text-on-surface-variant">
            <Icon name="description" size={14} />
            <span className="max-w-[220px] truncate">{attachmentName}</span>
          </div>
        )}
        {content && <p className="font-body text-base">{content}</p>}
      </div>
    </div>
  );
}

export function AssistantMessage({ id, content, citations, sourcesConsulted, ingestedVia }) {
  const [highlightedIndex, setHighlightedIndex] = useState(null);
  const highlightTimeout = useRef(null);

  function handleCiteClick(index) {
    const el = document.getElementById(`${id}-source-${index}`);
    el?.scrollIntoView({ behavior: "smooth", block: "center" });
    setHighlightedIndex(index);
    clearTimeout(highlightTimeout.current);
    highlightTimeout.current = setTimeout(() => setHighlightedIndex(null), 1600);
  }

  return (
    <div className="flex gap-4">
      <div className="mt-0.5 flex h-8 w-8 shrink-0 items-center justify-center rounded-full bg-primary-fixed text-primary shadow-sm">
        <Icon name="auto_awesome" size={18} />
      </div>
      <div className="min-w-0 flex-1 space-y-3">
        <div className="flex items-center gap-2">
          <span className="font-headline text-sm font-semibold text-on-surface">Searchly</span>
          {ingestedVia && (
            <span className="inline-flex items-center gap-1 rounded-full border border-outline-variant/30 bg-surface-container-low px-2 py-0.5 font-label text-[10px] font-medium text-on-surface-variant">
              <Icon name={ingestedVia === "colpali_vision" ? "visibility" : "description"} size={12} />
              {ingestedVia === "colpali_vision" ? "From your document (visual)" : "From your document"}
            </span>
          )}
        </div>
        <div className="space-y-3">{renderMarkdown(content, { citations, onCiteClick: handleCiteClick })}</div>
        <CitedSources citations={citations} idPrefix={id} highlightedIndex={highlightedIndex} />
        <SourcesConsulted sources={sourcesConsulted} />
      </div>
    </div>
  );
}

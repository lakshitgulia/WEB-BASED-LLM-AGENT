import { useRef, useState } from "react";
import Icon from "./Icon.jsx";
import { CitedSources, SourcesConsulted } from "./Sources.jsx";
import renderMarkdown from "../lib/markdown.jsx";

export function UserMessage({ content }) {
  return (
    <div className="flex justify-end">
      <div className="max-w-[85%] rounded-2xl rounded-tr-sm border border-outline-variant/30 bg-surface-container-low px-5 py-3.5 text-on-surface shadow-[0_1px_3px_rgba(15,23,42,0.03)] sm:max-w-[75%]">
        <p className="font-body text-base">{content}</p>
      </div>
    </div>
  );
}

export function AssistantMessage({ id, content, citations, sourcesConsulted }) {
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
        <span className="font-headline text-sm font-semibold text-on-surface">Searchly</span>
        <div className="space-y-3">{renderMarkdown(content, { citations, onCiteClick: handleCiteClick })}</div>
        <CitedSources citations={citations} idPrefix={id} highlightedIndex={highlightedIndex} />
        <SourcesConsulted sources={sourcesConsulted} />
      </div>
    </div>
  );
}

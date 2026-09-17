// Minimal markdown renderer for assistant answers. Deliberately scoped to
// exactly what the spec asks for — "headings, bold, lists, code blocks" —
// plus inline [n] citation markers. Not a general-purpose markdown engine
// (no tables, images, nested lists, etc.) because the answer text this
// renders is LLM prose from one structured-output schema (AnswerWithCitations),
// not arbitrary user-authored markdown, so the full CommonMark surface
// would be unused complexity.

function renderInline(text, citations, onCiteClick, keyPrefix) {
  // Split on **bold**, `code`, and [n] citation markers in one pass.
  const pattern = /(\*\*[^*]+\*\*|`[^`]+`|\[(\d+)\])/g;
  const nodes = [];
  let lastIndex = 0;
  let match;
  let i = 0;

  while ((match = pattern.exec(text)) !== null) {
    if (match.index > lastIndex) {
      nodes.push(text.slice(lastIndex, match.index));
    }
    const token = match[0];
    const key = `${keyPrefix}-${i++}`;
    if (token.startsWith("**")) {
      nodes.push(
        <strong key={key} className="font-semibold text-on-surface">
          {token.slice(2, -2)}
        </strong>
      );
    } else if (token.startsWith("`")) {
      nodes.push(
        <code
          key={key}
          className="rounded bg-surface-container px-1.5 py-0.5 font-label text-[0.85em] text-on-surface"
        >
          {token.slice(1, -1)}
        </code>
      );
    } else {
      const index = Number(match[2]);
      const citation = citations?.find((c) => c.index === index);
      nodes.push(
        <button
          key={key}
          type="button"
          onClick={() => onCiteClick?.(index)}
          disabled={!citation}
          className="mx-0.5 inline-flex h-4 min-w-4 items-center justify-center rounded-full bg-primary-fixed px-1 align-super font-label text-[10px] font-semibold leading-none text-primary hover:bg-primary-container hover:text-on-primary disabled:opacity-50"
          aria-label={`Jump to source ${index}`}
        >
          {index}
        </button>
      );
    }
    lastIndex = match.index + token.length;
  }
  if (lastIndex < text.length) nodes.push(text.slice(lastIndex));
  return nodes;
}

export default function renderMarkdown(text, { citations, onCiteClick } = {}) {
  const lines = (text ?? "").replace(/\r\n/g, "\n").split("\n");
  const blocks = [];
  let i = 0;

  while (i < lines.length) {
    const line = lines[i];

    if (line.trim().startsWith("```")) {
      const codeLines = [];
      i++;
      while (i < lines.length && !lines[i].trim().startsWith("```")) {
        codeLines.push(lines[i]);
        i++;
      }
      i++; // skip closing fence
      blocks.push({ type: "code", content: codeLines.join("\n") });
      continue;
    }

    const heading = /^(#{1,3})\s+(.*)/.exec(line);
    if (heading) {
      blocks.push({ type: "heading", level: heading[1].length, content: heading[2] });
      i++;
      continue;
    }

    if (/^\s*[-*]\s+/.test(line)) {
      const items = [];
      while (i < lines.length && /^\s*[-*]\s+/.test(lines[i])) {
        items.push(lines[i].replace(/^\s*[-*]\s+/, ""));
        i++;
      }
      blocks.push({ type: "ul", items });
      continue;
    }

    if (/^\s*\d+\.\s+/.test(line)) {
      const items = [];
      while (i < lines.length && /^\s*\d+\.\s+/.test(lines[i])) {
        items.push(lines[i].replace(/^\s*\d+\.\s+/, ""));
        i++;
      }
      blocks.push({ type: "ol", items });
      continue;
    }

    if (line.trim() === "") {
      i++;
      continue;
    }

    const paragraphLines = [line];
    i++;
    while (i < lines.length && lines[i].trim() !== "" && !/^(#{1,3})\s+/.test(lines[i]) && !/^\s*[-*\d]/.test(lines[i])) {
      paragraphLines.push(lines[i]);
      i++;
    }
    blocks.push({ type: "p", content: paragraphLines.join(" ") });
  }

  const headingClass = {
    1: "font-headline text-2xl font-bold text-on-surface mt-1",
    2: "font-headline text-xl font-bold text-on-surface mt-1",
    3: "font-headline text-lg font-semibold text-on-surface mt-1",
  };

  return blocks.map((block, idx) => {
    const key = `block-${idx}`;
    switch (block.type) {
      case "heading":
        return (
          <div key={key} className={headingClass[block.level]}>
            {renderInline(block.content, citations, onCiteClick, key)}
          </div>
        );
      case "ul":
        return (
          <ul key={key} className="list-disc space-y-1.5 pl-5 font-body text-on-surface-variant">
            {block.items.map((item, itemIdx) => (
              <li key={`${key}-${itemIdx}`}>{renderInline(item, citations, onCiteClick, `${key}-${itemIdx}`)}</li>
            ))}
          </ul>
        );
      case "ol":
        return (
          <ol key={key} className="list-decimal space-y-1.5 pl-5 font-body text-on-surface-variant">
            {block.items.map((item, itemIdx) => (
              <li key={`${key}-${itemIdx}`}>{renderInline(item, citations, onCiteClick, `${key}-${itemIdx}`)}</li>
            ))}
          </ol>
        );
      case "code":
        return (
          <pre
            key={key}
            className="overflow-x-auto rounded-xl border border-outline-variant bg-surface-container p-4 font-label text-sm text-on-surface"
          >
            <code>{block.content}</code>
          </pre>
        );
      default:
        return (
          <p key={key} className="font-body leading-relaxed text-on-surface-variant">
            {renderInline(block.content, citations, onCiteClick, key)}
          </p>
        );
    }
  });
}

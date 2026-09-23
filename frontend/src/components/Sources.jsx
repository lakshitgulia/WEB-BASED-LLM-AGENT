import { useState } from "react";
import Icon from "./Icon.jsx";

// Matches the scheme attachment_chunk_embed_retrieve_node gives a
// document-sourced chunk (backend/app/graph/nodes.py::ATTACHMENT_URL_SCHEME)
// -- not a real, navigable URL, so it needs its own card treatment instead
// of being wrapped in an <a href> that goes nowhere.
const ATTACHMENT_URL_SCHEME = "attachment://";

function domainFromUrl(url) {
  try {
    return new URL(url).hostname.replace(/^www\./, "");
  } catch {
    return url;
  }
}

/**
 * Shared card shell for both the cited-sources grid and the sources-
 * consulted list.
 *
 * Two fixes from UI review, both bugs in the ORIGINAL implementation, not
 * new in this round:
 * 1. Contrast — the domain line used `text-outline` (the same muted tone
 *    as hairline borders), which is legible against surface-container-low
 *    in light mode but far too low-contrast against the dark theme's
 *    surface-container-low. Switched to `text-on-surface-variant`, which
 *    the design system defines specifically for secondary-but-readable
 *    text in both modes (index.css: light #464555 on white-ish, dark
 *    #94a3b8 on near-black).
 * 2. Shape — `rounded-xl` resolves to 3rem in this project's Tailwind
 *    config (tailwind.config.js), a token reserved for single-line pill
 *    controls (buttons, chips) per the Stitch design system's own
 *    guidelines. On a two-line card (title + domain) a 3rem radius
 *    exceeds half the card's height, so every corner reads as fully
 *    rounded — a stretched pill, not a card. `rounded-2xl` (this
 *    project's Tailwind default, 1rem — left untouched by the custom
 *    token overrides) is what Stitch's own guidelines describe as the
 *    actual card radius ("Cards, Panels & Code Containers... ~1.25rem").
 */
function SourceCard({ id, href, badge, badgeTone, title, snippet, highlighted }) {
  if (href.startsWith(ATTACHMENT_URL_SCHEME)) {
    return <DocumentSourceCard id={id} badge={badge} badgeTone={badgeTone} title={title} snippet={snippet} highlighted={highlighted} />;
  }

  return (
    <a
      id={id}
      href={href}
      target="_blank"
      rel="noopener noreferrer"
      className={`group flex flex-col justify-between rounded-2xl border bg-surface-container-low p-2.5 transition-all duration-150 hover:border-primary ${
        highlighted ? "border-primary ring-2 ring-primary/30" : "border-outline-variant/30"
      }`}
    >
      <div>
        <div className="flex items-center justify-between">
          <span
            className={`flex h-5 w-5 items-center justify-center rounded-full font-label text-[11px] font-bold ${badgeTone}`}
          >
            {badge}
          </span>
          <Icon name="open_in_new" size={14} className="text-outline transition-colors group-hover:text-primary" />
        </div>
        <p className="mt-1.5 line-clamp-1 font-body text-sm font-medium text-on-surface transition-colors group-hover:text-primary">
          {title}
        </p>
      </div>
      <span className="mt-1 truncate font-label text-[11px] text-on-surface-variant">{domainFromUrl(href)}</span>
    </a>
  );
}

/**
 * A document-sourced citation's url (ATTACHMENT_URL_SCHEME + filename)
 * isn't a real link -- rendering it as a clickable <a> would go nowhere,
 * which is exactly the dishonest "fake link" treatment this replaces.
 * Instead: a non-navigating card, honestly labeled "From your document",
 * that expands in place to show the ACTUAL retrieved excerpt (`snippet`)
 * the answer was grounded in -- genuinely functional, not cosmetic.
 */
function DocumentSourceCard({ id, badge, badgeTone, title, snippet, highlighted }) {
  const [expanded, setExpanded] = useState(false);
  const canExpand = Boolean(snippet);

  return (
    <div
      id={id}
      className={`flex flex-col justify-between rounded-2xl border bg-surface-container-low p-2.5 ${
        highlighted ? "border-primary ring-2 ring-primary/30" : "border-outline-variant/30"
      }`}
    >
      <button
        type="button"
        onClick={() => canExpand && setExpanded((prev) => !prev)}
        disabled={!canExpand}
        className="flex w-full flex-col items-stretch text-left disabled:cursor-default"
      >
        <div className="flex items-center justify-between">
          <span
            className={`flex h-5 w-5 shrink-0 items-center justify-center rounded-full font-label text-[11px] font-bold ${badgeTone}`}
          >
            {badge}
          </span>
          {canExpand && (
            <Icon name={expanded ? "expand_less" : "expand_more"} size={16} className="text-outline" />
          )}
        </div>
        <p className="mt-1.5 line-clamp-1 font-body text-sm font-medium text-on-surface">{title}</p>
        <span className="mt-1 inline-flex items-center gap-1 truncate font-label text-[11px] text-on-surface-variant">
          <Icon name="description" size={12} />
          From your document
        </span>
      </button>
      {expanded && canExpand && (
        <blockquote className="mt-2 max-h-40 overflow-y-auto rounded-lg border border-outline-variant/20 bg-surface-container-lowest p-2 font-body text-xs italic text-on-surface-variant">
          “{snippet}”
        </blockquote>
      )}
    </div>
  );
}

/** The sources actually cited inline in the answer (numbered [n] badges, indigo — matches the citation markers in the text). */
export function CitedSources({ citations, idPrefix, highlightedIndex }) {
  if (!citations?.length) return null;

  return (
    <div className="mt-2 grid grid-cols-1 gap-2.5 pt-1 sm:grid-cols-3">
      {citations.map((citation) => (
        <SourceCard
          key={citation.index}
          id={`${idPrefix}-source-${citation.index}`}
          href={citation.url}
          badge={citation.index}
          badgeTone="bg-primary-fixed text-primary"
          title={citation.title}
          snippet={citation.snippet}
          highlighted={highlightedIndex === citation.index}
        />
      ))}
    </div>
  );
}

/**
 * The full ranked top-10 search results for this turn (DPR §9) — a
 * superset of `citations`: most of these were never quoted in the answer,
 * this is what lets the user see everything that was actually searched,
 * not only what the model chose to cite. Visually distinct from
 * CitedSources (neutral rank badge, not the indigo citation-marker color)
 * so the two aren't mistaken for each other.
 */
export function SourcesConsulted({ sources }) {
  if (!sources?.length) return null;

  return (
    <div className="mt-4 space-y-2">
      <span className="font-label text-xs font-medium uppercase tracking-wide text-on-surface-variant">
        Sources consulted
      </span>
      <div className="grid grid-cols-1 gap-2.5 sm:grid-cols-3">
        {sources.map((source) => (
          <SourceCard
            key={source.rank}
            href={source.url}
            badge={source.rank}
            badgeTone="bg-surface-container text-on-surface-variant"
            title={source.title}
          />
        ))}
      </div>
    </div>
  );
}

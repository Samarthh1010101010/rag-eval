import { useEffect, useState } from "react";
import { api, type Doc } from "./api";
import { closestSentence, parseAnswer, sentences } from "./evidence";

export interface Selection { id: string; claim: string }

/** Answer text whose citations open the source. */
export function CitedText({ answer, citations, selected, onSelect }: {
  answer: string; citations: string[]; selected: Selection | null; onSelect: (s: Selection) => void;
}) {
  return (
    <p className="answer">
      {parseAnswer(answer, citations).map((p, i) => {
        if (p.kind === "text") return <span key={i}>{p.text}</span>;
        const n = citations.indexOf(p.id) + 1;
        const open = selected?.id === p.id && selected.claim === p.claim;
        return (
          <button key={i} type="button" className="cite" aria-pressed={open}
            aria-label={`Read source ${n}`} onClick={(e) => {
              onSelect({ id: p.id, claim: p.claim });
              const button = e.currentTarget; // on phones the source covers the lower part of the page
              requestAnimationFrame(() => button.scrollIntoView?.({ block: "nearest" }));
            }}>{n}</button>
        );
      })}
    </p>
  );
}

const cache = new Map<string, Promise<Doc>>();
function load(id: string) {
  let doc = cache.get(id);
  if (!doc) {
    doc = api.document(id);
    doc.catch(() => cache.delete(id)); // let a failed load be tried again
    cache.set(id, doc);
  }
  return doc;
}

export function SourcePanel({ selection, onClose }: { selection: Selection; onClose: () => void }) {
  const [doc, setDoc] = useState<Doc | null>(null);
  const [error, setError] = useState("");
  useEffect(() => {
    let current = true;
    setDoc(null);
    setError("");
    load(selection.id).then((d) => current && setDoc(d), (e: Error) => current && setError(e.message));
    return () => { current = false; };
  }, [selection.id]);
  useEffect(() => {
    const key = (e: KeyboardEvent) => e.key === "Escape" && onClose();
    window.addEventListener("keydown", key);
    return () => window.removeEventListener("keydown", key);
  }, [onClose]);

  const hit = doc ? closestSentence(selection.claim, doc.text) : -1;
  return (
    <aside className="source" aria-label="Source" aria-live="polite">
      <button type="button" className="quiet close" onClick={onClose}>Close source</button>
      {error && <p className="error">{error}</p>}
      {!doc && !error && <p>Opening the source…</p>}
      {doc && <>
        <h2>{doc.title || "Untitled abstract"}</h2>
        <p className="abstract">
          {sentences(doc.text).map((s, i) => <span key={i}>{i === hit ? <mark>{s}</mark> : s} </span>)}
        </p>
        <p className="hint">
          {hit >= 0
            ? "The highlighted sentence shares the most words with the answer. Read it to judge whether it supports the claim."
            : "No sentence closely matches the wording of the answer. Read the abstract before relying on it."}
        </p>
        <p className="hint">Document {doc.doc_id}</p>
      </>}
    </aside>
  );
}

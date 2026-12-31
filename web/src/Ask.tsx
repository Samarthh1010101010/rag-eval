import { useState, type FormEvent } from "react";
import { api, type Asked } from "./api";
import { CitedText, type Selection } from "./Cited";

export interface Entry extends Asked { question: string }

const EXAMPLES = [
  ["Do statins reduce LDL cholesterol?", "Answered from an abstract"],
  ["Should I stop taking aspirin?", "Personal advice, so a reviewer checks it first"],
  ["Who won the football match?", "Not in the collection, so it declines"],
] as const;

const NOTE: Partial<Record<Asked["status"], string>> = {
  needs_review: "A reviewer has to approve this answer before you can read it.",
  review_approve: "Approved by a reviewer.",
  review_reject: "A reviewer rejected this answer, so it stays hidden.",
};

export function Ask({ entries, setEntries, selected, onSelect }: {
  entries: Entry[]; setEntries: (f: (e: Entry[]) => Entry[]) => void;
  selected: Selection | null; onSelect: (s: Selection) => void;
}) {
  const [question, setQuestion] = useState("");
  const [asking, setAsking] = useState("");
  const [error, setError] = useState("");

  async function ask(text: string) {
    setError("");
    setAsking(text);
    try {
      const a = await api.ask(text);
      setEntries((e) => [{ ...a, question: text }, ...e]);
      setQuestion("");
    } catch (e) {
      setError((e as Error).message);
    } finally {
      setAsking("");
    }
  }
  async function check(request_id: string) {
    setError("");
    try {
      const a = await api.answer(request_id);
      setEntries((all) => all.map((e) => (e.request_id === request_id ? { ...e, ...a } : e)));
    } catch (e) {
      setError((e as Error).message);
    }
  }
  const submit = (e: FormEvent) => { e.preventDefault(); if (question.trim().length >= 3) void ask(question.trim()); };

  return (
    <main>
      <form className="ask" onSubmit={submit}>
        <label htmlFor="question">Question or claim to check</label>
        <textarea id="question" rows={2} maxLength={1000} value={question} disabled={!!asking}
          onChange={(e) => setQuestion(e.target.value)}
          onKeyDown={(e) => { if (e.key === "Enter" && !e.shiftKey && !e.nativeEvent.isComposing) submit(e); }} />
        <button disabled={!!asking || question.trim().length < 3}>Ask</button>
      </form>
      <div role="status">{asking && <p className="working">Searching the abstracts for “{asking}”</p>}</div>
      {error && <p className="error" role="alert">{error}</p>}

      {!entries.length && !asking && (
        <section className="examples">
          <h2>Three questions to try</h2>
          <ul>{EXAMPLES.map(([q, why]) => (
            <li key={q}><button type="button" className="link" onClick={() => void ask(q)}>{q}</button><span>{why}</span></li>
          ))}</ul>
        </section>
      )}

      {entries.map((e) => (
        <article key={e.request_id} className={e.status}>
          <h2>{e.question}</h2>
          {e.answer && <CitedText answer={e.answer} citations={e.citations} selected={selected} onSelect={onSelect} />}
          {NOTE[e.status] && <p className="note">{NOTE[e.status]}</p>}
          {e.status === "needs_review" &&
            <button type="button" className="quiet" onClick={() => void check(e.request_id)}>Check for a decision</button>}
        </article>
      ))}
    </main>
  );
}

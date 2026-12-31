import { useCallback, useEffect, useState } from "react";
import { api, type Pending } from "./api";
import { CitedText, type Selection } from "./Cited";

const REASON: Record<string, string> = {
  patient_specific: "asks about a particular person's care",
  dosing: "asks about dosing",
  adverse_event: "mentions side effects or overdose",
  off_label: "asks about off-label use",
  failed_citation_check: "has a sentence without a valid citation",
};

export function Review({ selected, onSelect }: { selected: Selection | null; onSelect: (s: Selection) => void }) {
  const [items, setItems] = useState<Pending[] | null>(null);
  const [notes, setNotes] = useState<Record<string, string>>({});
  const [error, setError] = useState("");
  const [busy, setBusy] = useState("");

  const refresh = useCallback(() => api.reviews().then(setItems, (e: Error) => setError(e.message)), []);
  useEffect(() => { void refresh(); }, [refresh]);

  async function decide(id: string, decision: "approve" | "reject") {
    setBusy(id);
    setError("");
    try {
      await api.decide(id, decision, notes[id] ?? "");
    } catch (e) {
      setError((e as Error).message);
    }
    await refresh(); // also after an error: someone else may have decided it
    setBusy("");
  }

  return (
    <main>
      <div className="row"><h1>Answers waiting for review</h1>
        <button type="button" className="quiet" onClick={() => { setError(""); void refresh(); }}>Refresh</button></div>
      {error && <p className="error" role="alert">{error}</p>}
      {!items && !error && <p>Loading…</p>}
      {items?.length === 0 && <p>Nothing is waiting. Held answers appear here when someone asks for personal or dosing advice.</p>}
      {items?.map(({ request_id: id, data }) => (
        <article key={id} className="needs_review">
          <h2>{data.question}</h2>
          <p className="note">Held because it {data.review_reasons.map((r) => REASON[r] ?? r).join(" and ")}.</p>
          <CitedText answer={data.answer} citations={data.citations} selected={selected} onSelect={onSelect} />
          <label htmlFor={`note-${id}`}>Note for the audit log (optional)</label>
          <input id={`note-${id}`} maxLength={2000} value={notes[id] ?? ""}
            onChange={(e) => setNotes((n) => ({ ...n, [id]: e.target.value }))} />
          <div className="actions">
            <button disabled={busy === id} onClick={() => void decide(id, "approve")}>Approve</button>
            <button disabled={busy === id} className="quiet" onClick={() => void decide(id, "reject")}>Reject</button>
          </div>
        </article>
      ))}
    </main>
  );
}

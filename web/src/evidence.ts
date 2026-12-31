export type Part = { kind: "text"; text: string } | { kind: "cite"; id: string; claim: string };

// same pattern as src/guardrails.py: one id or a comma-separated list
const CITATION = /\[\s*([A-Za-z0-9_-]+(?:\s*[,;]\s*[A-Za-z0-9_-]+)*)\s*\]/g;

/** Split an answer into text and citations. Each citation keeps the claim it follows. */
export function parseAnswer(answer: string, known: string[]): Part[] {
  const parts: Part[] = [];
  let at = 0;
  let claim = "";
  for (const m of answer.matchAll(CITATION)) {
    const ids = m[1]!.split(/\s*[,;]\s*/);
    if (!ids.every((i) => known.includes(i))) continue; // leave unknown ids visible as plain text
    const text = answer.slice(at, m.index);
    if (text.trim()) { parts.push({ kind: "text", text }); claim = text.replace(/^[.!?\s]+/, "").trim(); }
    ids.forEach((id) => parts.push({ kind: "cite", id, claim }));
    at = m.index + m[0].length;
  }
  if (at < answer.length) parts.push({ kind: "text", text: answer.slice(at) });
  return parts;
}

export const sentences = (text: string) => text.split(/(?<=[.!?])\s+(?=[A-Z0-9])/).filter(Boolean);

const words = (t: string) => new Set(t.toLowerCase().match(/[a-z0-9]{4,}/g) ?? []);

/** Index of the sentence sharing the most words with the claim, or -1. A reading aid, not proof. */
export function closestSentence(claim: string, text: string): number {
  const wanted = words(claim);
  let best = -1;
  let most = 1; // one shared word is not a match
  sentences(text).forEach((s, i) => {
    const shared = [...words(s)].filter((w) => wanted.has(w)).length;
    if (shared > most) { most = shared; best = i; }
  });
  return best;
}

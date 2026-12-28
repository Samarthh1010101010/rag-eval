"""
Deterministic checks around the model. They do not depend on the model agreeing to them.

These are screening rules, not a safety guarantee: a regex cannot catch every
way of asking for medical advice, and a valid citation does not prove that the
cited text supports the sentence (the judge in run_rag_eval.py measures that).
"""
from __future__ import annotations

import re

ABSTAIN = "INSUFFICIENT_EVIDENCE"

REVIEW_RULES = {
    "patient_specific": r"\b(my|our|this)\s+(patient|child|son|daughter|mother|father|wife|husband)\b"
                        r"|\b(should|can|may)\s+i\s+(take|stop|start|use|give)\b",
    "dosing": r"\b(dose|dosage|dosing|how much .* (take|give))\b",
    "adverse_event": r"\b(side effects?|adverse (event|reaction)s?|overdose)\b",
    "off_label": r"\boff[- ]label\b",
}

# one id or a comma-separated list: [12345] or [12345, 67890]
CITATION = re.compile(r"\[\s*([A-Za-z0-9_\-]+(?:\s*[,;]\s*[A-Za-z0-9_\-]+)*)\s*\]")


def cited_ids(text: str) -> list[str]:
    ids = [i for group in CITATION.findall(text) for i in re.split(r"\s*[,;]\s*", group)]
    return list(dict.fromkeys(ids))


def review_reasons(question: str) -> list[str]:
    return [name for name, pat in REVIEW_RULES.items() if re.search(pat, question, re.I)]


def sentences(text: str) -> list[str]:
    # a citation written after the full stop belongs to the sentence before it
    text = re.sub(r"([.!?])(\s*)((?:\[[A-Za-z0-9_,; \-]+\]\s*)+)", r" \3\1 ", text)
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+", text) if re.search(r"\w", s)]


def check_citations(answer: str, allowed: list[str]) -> dict:
    cited = cited_ids(answer)
    unknown = [c for c in cited if c not in allowed]
    uncited = [s for s in sentences(answer) if not CITATION.search(s)]
    return {"cited": cited, "unknown": unknown, "uncited": uncited,
            "ok": bool(cited) and not unknown and not uncited}

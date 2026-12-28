"""Tools the model may call, plus a record of which documents it was actually shown."""
from __future__ import annotations

from typing import Any

from src.retrievers import reciprocal_rank_fusion

DECLARATIONS = [
    {
        "name": "search_literature",
        "description": "Search the scientific abstract collection. Use a focused query.",
        "parameters": {
            "type": "object",
            "properties": {"query": {"type": "string"}},
            "required": ["query"],
        },
    },
    {
        "name": "get_document",
        "description": "Read the full text of one document returned by a search.",
        "parameters": {
            "type": "object",
            "properties": {"doc_id": {"type": "string"}},
            "required": ["doc_id"],
        },
    },
]


class SearchIndex:
    """One or more indexed retrievers, fused with RRF when there are several."""

    def __init__(self, corpus: dict[str, dict[str, str]], retrievers: list):
        self.corpus = corpus
        self.retrievers = retrievers

    def search(self, query: str, k: int = 5) -> list[str]:
        runs = [r.search({"q": query}, k=max(k, 20)) for r in self.retrievers]
        run = runs[0] if len(runs) == 1 else reciprocal_rank_fusion(runs, k=max(k, 20))
        return run["q"][:k]


class Toolbox:
    def __init__(self, index: SearchIndex, k: int = 5, snippet_chars: int = 2500):
        self.index = index
        self.k = k
        self.snippet_chars = snippet_chars
        self.seen: list[str] = []
        self.trace: list[dict[str, Any]] = []

    def _show(self, doc_id: str, chars: int | None = None) -> dict[str, str]:
        if doc_id not in self.seen:
            self.seen.append(doc_id)
        doc = self.index.corpus[doc_id]
        return {"doc_id": doc_id, "title": doc.get("title", ""), "text": doc.get("text", "")[:chars]}

    def search_literature(self, query: str) -> dict:
        ids = self.index.search(query, self.k)
        return {"results": [self._show(i, self.snippet_chars) for i in ids]}

    def get_document(self, doc_id: str) -> dict:
        if doc_id not in self.index.corpus:
            return {"error": f"unknown doc_id {doc_id!r}"}
        return self._show(doc_id)

    def call(self, name: str, args: dict) -> dict:
        self.trace.append({"tool": name, "args": args})
        fn = {"search_literature": self.search_literature, "get_document": self.get_document}.get(name)
        if fn is None:
            return {"error": f"unknown tool {name!r}"}
        try:
            return fn(**args)
        except TypeError as exc:
            return {"error": f"bad arguments: {exc}"}

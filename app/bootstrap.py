"""Build the search index once. RETRIEVER=bm25 needs no torch; hybrid adds a dense retriever."""
from __future__ import annotations

import json
import os
from pathlib import Path

from src.data import load
from src.retrievers import BM25Retriever, DenseRetriever, chunk_documents
from src.tools import SearchIndex


def build_index(corpus: dict, mode: str | None = None) -> SearchIndex:
    mode = mode or os.getenv("RETRIEVER", "bm25")
    chunks = chunk_documents(corpus)
    dense = lambda: DenseRetriever(
        model_name="BAAI/bge-base-en-v1.5",
        query_prefix="Represent this sentence for searching relevant passages: ").index(chunks)
    if mode == "bm25":
        retrievers = [BM25Retriever().index(chunks)]
    elif mode == "dense":
        retrievers = [dense()]
    elif mode == "hybrid":
        retrievers = [BM25Retriever().index(chunks), dense()]
    else:
        raise ValueError(f"unknown RETRIEVER {mode!r}")
    return SearchIndex(corpus, retrievers)


def default_index() -> SearchIndex:
    name = os.getenv("DATASET", "scifact")
    if name == "sample":
        path = Path(__file__).resolve().parent.parent / "sample" / "corpus.json"
        return build_index(json.loads(path.read_text(encoding="utf-8")))
    return build_index(load(name, Path(os.getenv("DATA_DIR", "data"))).corpus)

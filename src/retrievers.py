"""
Retrievers: lexical (BM25), dense (bi-encoder), and hybrid fusion.

Design notes that are deliberate rather than incidental:

* **Exact dense search, no ANN.** At SciFact's 5,183 documents an HNSW or IVF
  index costs recall and saves no measurable latency — a 5k x 384 matmul is
  well under a millisecond on GPU. ANN belongs in this project as a *measured
  trade-off* on a corpus large enough to need it, not as an unexamined default.
  `DenseRetriever.search` reports its own latency so that claim stays checkable.

* **Chunking aggregates by max-pool.** A document scores as its best-matching
  chunk. Mean-pooling would penalise long documents for containing anything
  irrelevant, which is the opposite of what retrieval wants.

* **Hybrid uses Reciprocal Rank Fusion, not score interpolation.** BM25 scores
  and cosine similarities live on different, corpus-dependent scales; combining
  them with a weight requires normalising, and every normalisation choice is
  another unjustified hyperparameter. RRF only uses ranks, so it has one
  parameter and no scale assumptions.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Sequence

import numpy as np


# ---------------------------------------------------------------- chunking


@dataclass
class Chunk:
    doc_id: str
    text: str


def chunk_documents(
    corpus: dict[str, dict[str, str]],
    max_words: int | None = None,
    overlap_words: int = 0,
) -> list[Chunk]:
    """
    Flatten a BEIR corpus into chunks.

    `max_words=None` means one chunk per document — the standard BEIR setup, and
    the baseline every chunked configuration is compared against.

    Title is prepended to the first chunk only. Repeating it on every chunk
    inflates lexical overlap for long documents and would quietly advantage
    BM25 in the chunk-size ablation.
    """
    chunks: list[Chunk] = []

    for doc_id, doc in corpus.items():
        title = (doc.get("title") or "").strip()
        text = (doc.get("text") or "").strip()

        if max_words is None:
            body = f"{title} {text}".strip()
            chunks.append(Chunk(doc_id=doc_id, text=body))
            continue

        words = text.split()
        if not words:
            chunks.append(Chunk(doc_id=doc_id, text=title))
            continue

        step = max(1, max_words - overlap_words)
        first = True
        for start in range(0, len(words), step):
            window = words[start : start + max_words]
            if not window:
                break
            body = " ".join(window)
            if first and title:
                body = f"{title} {body}"
                first = False
            chunks.append(Chunk(doc_id=doc_id, text=body))
            if start + max_words >= len(words):
                break

    return chunks


def _pool_to_docs(
    chunk_ids: Sequence[str], scores: Sequence[float], k: int
) -> list[str]:
    """Max-pool chunk scores to document scores, return top-k doc ids."""
    best: dict[str, float] = {}
    for doc_id, score in zip(chunk_ids, scores):
        if score > best.get(doc_id, -np.inf):
            best[doc_id] = score
    return [d for d, _ in sorted(best.items(), key=lambda x: -x[1])[:k]]


# ---------------------------------------------------------------- BM25


@dataclass
class BM25Retriever:
    k1: float = 0.9
    b: float = 0.4          # BEIR's Anserini defaults, not Robertson's 1.2/0.75
    name: str = "bm25"
    _chunks: list[Chunk] = field(default_factory=list, repr=False)
    index_seconds: float = 0.0
    query_seconds: float = 0.0

    def index(self, chunks: list[Chunk]) -> "BM25Retriever":
        import bm25s
        import Stemmer

        t0 = time.perf_counter()
        self._chunks = chunks
        self._stemmer = Stemmer.Stemmer("english")
        tokens = bm25s.tokenize(
            [c.text for c in chunks], stopwords="en", stemmer=self._stemmer,
            show_progress=False,
        )
        self._bm25 = bm25s.BM25(k1=self.k1, b=self.b)
        self._bm25.index(tokens, show_progress=False)
        self.index_seconds = time.perf_counter() - t0
        return self

    def search(self, queries: dict[str, str], k: int = 100) -> dict[str, list[str]]:
        import bm25s

        # over-retrieve chunks so max-pooling can still fill k distinct docs
        depth = min(len(self._chunks), k * 5)
        t0 = time.perf_counter()
        qids = list(queries)
        toks = bm25s.tokenize(
            [queries[q] for q in qids], stopwords="en", stemmer=self._stemmer,
            show_progress=False,
        )
        idx, scores = self._bm25.retrieve(toks, k=depth, show_progress=False)
        self.query_seconds = time.perf_counter() - t0

        run = {}
        for row, qid in enumerate(qids):
            cids = [self._chunks[i].doc_id for i in idx[row]]
            run[qid] = _pool_to_docs(cids, scores[row], k)
        return run


# ---------------------------------------------------------------- dense


@dataclass
class DenseRetriever:
    model_name: str = "BAAI/bge-small-en-v1.5"
    batch_size: int = 256
    query_prefix: str = ""
    doc_prefix: str = ""
    name: str = "dense"
    device: str | None = None
    index_seconds: float = 0.0
    query_seconds: float = 0.0
    _chunks: list[Chunk] = field(default_factory=list, repr=False)

    def _model(self):
        if not hasattr(self, "_m"):
            from sentence_transformers import SentenceTransformer
            import torch

            dev = self.device or ("cuda" if torch.cuda.is_available() else "cpu")
            self._m = SentenceTransformer(self.model_name, device=dev)
            self.device = dev
        return self._m

    def index(self, chunks: list[Chunk]) -> "DenseRetriever":
        t0 = time.perf_counter()
        self._chunks = chunks
        texts = [self.doc_prefix + c.text for c in chunks]
        self._emb = self._model().encode(
            texts, batch_size=self.batch_size, normalize_embeddings=True,
            convert_to_numpy=True, show_progress_bar=False,
        )
        self.index_seconds = time.perf_counter() - t0
        return self

    def search(self, queries: dict[str, str], k: int = 100) -> dict[str, list[str]]:
        t0 = time.perf_counter()
        qids = list(queries)
        q_emb = self._model().encode(
            [self.query_prefix + queries[q] for q in qids],
            batch_size=self.batch_size, normalize_embeddings=True,
            convert_to_numpy=True, show_progress_bar=False,
        )
        # embeddings are L2-normalised, so the dot product is cosine similarity
        sims = q_emb @ self._emb.T
        depth = min(sims.shape[1], k * 5)

        run = {}
        for row, qid in enumerate(qids):
            top = np.argpartition(-sims[row], depth - 1)[:depth]
            top = top[np.argsort(-sims[row][top])]
            cids = [self._chunks[i].doc_id for i in top]
            run[qid] = _pool_to_docs(cids, sims[row][top], k)
        self.query_seconds = time.perf_counter() - t0
        return run


# ---------------------------------------------------------------- hybrid


def reciprocal_rank_fusion(
    runs: Sequence[dict[str, list[str]]], k: int = 100, rrf_k: int = 60
) -> dict[str, list[str]]:
    """
    Combine ranked lists by summing 1 / (rrf_k + rank).

    rrf_k = 60 is the value from Cormack et al. 2009 and is used unchanged
    rather than tuned, so hybrid gets no unfair advantage over its components
    from a hyperparameter the baselines never received.
    """
    fused: dict[str, list[str]] = {}
    all_qids = {qid for run in runs for qid in run}

    for qid in all_qids:
        scores: dict[str, float] = {}
        for run in runs:
            for rank, doc_id in enumerate(run.get(qid, []), start=1):
                scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (rrf_k + rank)
        fused[qid] = [d for d, _ in sorted(scores.items(), key=lambda x: -x[1])[:k]]
    return fused

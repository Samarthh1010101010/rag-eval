"""
Cross-encoder reranking.

The baseline run localised the remaining headroom precisely: recall@100 is
0.9650 while nDCG@10 is 0.7198. The right document is already inside the top 100
for 96.5% of queries and is simply ranked badly. That gap belongs to a reranker,
and 0.9650 is its hard ceiling — no amount of reranking can retrieve a document
the first stage never returned.

A bi-encoder embeds query and document independently, so it can never model
term-level interaction between them. A cross-encoder concatenates the pair and
runs full attention across both, which is far more accurate and far more
expensive: it is O(depth) forward passes per query instead of one vector lookup.
That cost is the reason reranking is applied to a shallow prefix of the
candidate list rather than the whole corpus, and the reason rerank depth is an
ablation here rather than a constant.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Sequence


@dataclass
class CrossEncoderReranker:
    model_name: str = "BAAI/bge-reranker-base"
    batch_size: int = 128
    max_length: int = 512
    device: str | None = None
    name: str = "rerank"
    rerank_seconds: float = 0.0
    pairs_scored: int = 0
    _model: object = field(default=None, repr=False)

    def _get(self):
        if self._model is None:
            from sentence_transformers import CrossEncoder
            import torch

            dev = self.device or ("cuda" if torch.cuda.is_available() else "cpu")
            self._model = CrossEncoder(self.model_name, max_length=self.max_length,
                                       device=dev)
            self.device = dev
        return self._model

    def rerank(
        self,
        run: dict[str, list[str]],
        queries: dict[str, str],
        corpus: dict[str, dict[str, str]],
        depth: int = 100,
        top_k: int = 100,
    ) -> dict[str, list[str]]:
        """
        Rescore the top `depth` candidates of each query with the cross-encoder.

        Documents below `depth` keep their original relative order and are
        appended after the reranked prefix. Dropping them instead would make
        recall@k for k > depth artificially collapse and hide the fact that the
        first stage had actually found them.
        """
        model = self._get()

        pairs: list[tuple[str, str]] = []
        owners: list[str] = []
        for qid, docs in run.items():
            q = queries[qid]
            for doc_id in docs[:depth]:
                d = corpus.get(doc_id, {})
                text = (d.get("title", "") + " " + d.get("text", "")).strip()
                pairs.append((q, text))
                owners.append(qid)

        if not pairs:
            return dict(run)

        t0 = time.perf_counter()
        scores = model.predict(
            pairs, batch_size=self.batch_size, show_progress_bar=False,
            convert_to_numpy=True,
        )
        self.rerank_seconds = time.perf_counter() - t0
        self.pairs_scored = len(pairs)

        by_query: dict[str, list[float]] = {}
        cursor = 0
        for qid, docs in run.items():
            n = len(docs[:depth])
            by_query[qid] = list(scores[cursor : cursor + n])
            cursor += n

        out: dict[str, list[str]] = {}
        for qid, docs in run.items():
            head = docs[:depth]
            tail = docs[depth:]
            order = sorted(range(len(head)), key=lambda i: -by_query[qid][i])
            out[qid] = ([head[i] for i in order] + tail)[:top_k]
        return out


def rerank_depths() -> Sequence[int]:
    """Depths worth measuring: cost scales linearly, accuracy saturates."""
    return (10, 25, 50, 100)

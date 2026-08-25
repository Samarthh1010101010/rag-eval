"""
Run retrieval configurations against a BEIR dataset and report metrics.

    python scripts/run_eval.py --dataset scifact --configs baseline
    python scripts/run_eval.py --dataset scifact --configs chunking
    python scripts/run_eval.py --dataset scifact --configs models

Every run writes results/<dataset>_<suite>.json with per-config metrics plus
index and query wall time, so a configuration that wins on nDCG while costing
10x the indexing time is visible rather than hidden.
"""

from __future__ import annotations

import argparse
import json
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data import load                                          # noqa: E402
from src.metrics import evaluate, per_query_scores                 # noqa: E402
from src.rerank import CrossEncoderReranker                        # noqa: E402
from src.retrievers import (                                       # noqa: E402
    BM25Retriever,
    DenseRetriever,
    chunk_documents,
    reciprocal_rank_fusion,
)

K_VALUES = (1, 5, 10, 100)
METRICS = ("ndcg", "recall", "mrr", "map")
TOP_K = 100


def _env() -> dict:
    info = {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    try:
        import torch

        info["torch"] = torch.__version__
        info["cuda_available"] = torch.cuda.is_available()
        if torch.cuda.is_available():
            info["gpu"] = torch.cuda.get_device_name(0)
    except Exception:
        pass
    return info


def suite_baseline(ds):
    """BM25 vs dense vs hybrid, one chunk per document."""
    chunks = chunk_documents(ds.corpus, max_words=None)

    bm25 = BM25Retriever().index(chunks)
    bm25_run = bm25.search(ds.queries, k=TOP_K)
    yield "bm25", bm25_run, bm25.index_seconds, bm25.query_seconds

    dense = DenseRetriever(
        model_name="BAAI/bge-small-en-v1.5",
        query_prefix="Represent this sentence for searching relevant passages: ",
    ).index(chunks)
    dense_run = dense.search(ds.queries, k=TOP_K)
    yield "dense_bge_small", dense_run, dense.index_seconds, dense.query_seconds

    fused = reciprocal_rank_fusion([bm25_run, dense_run], k=TOP_K)
    yield "hybrid_rrf", fused, (
        bm25.index_seconds + dense.index_seconds
    ), (bm25.query_seconds + dense.query_seconds)


def suite_chunking(ds):
    """Does chunking help on a corpus of short abstracts? Dense retriever held fixed."""
    for max_words, overlap in [(None, 0), (256, 32), (128, 32), (64, 16)]:
        chunks = chunk_documents(ds.corpus, max_words=max_words, overlap_words=overlap)
        label = "whole_doc" if max_words is None else f"chunk{max_words}_ov{overlap}"
        dense = DenseRetriever(
            model_name="BAAI/bge-small-en-v1.5",
            query_prefix="Represent this sentence for searching relevant passages: ",
        ).index(chunks)
        run = dense.search(ds.queries, k=TOP_K)
        yield (
            f"{label} ({len(chunks):,} chunks)",
            run,
            dense.index_seconds,
            dense.query_seconds,
        )


def suite_models(ds):
    """Embedding model sweep at fixed chunking."""
    chunks = chunk_documents(ds.corpus, max_words=None)
    specs = [
        ("BAAI/bge-small-en-v1.5",
         "Represent this sentence for searching relevant passages: "),
        ("BAAI/bge-base-en-v1.5",
         "Represent this sentence for searching relevant passages: "),
        ("sentence-transformers/all-MiniLM-L6-v2", ""),
        ("intfloat/e5-base-v2", "query: "),
    ]
    for model_name, qprefix in specs:
        dprefix = "passage: " if "e5" in model_name else ""
        dense = DenseRetriever(
            model_name=model_name, query_prefix=qprefix, doc_prefix=dprefix
        ).index(chunks)
        run = dense.search(ds.queries, k=TOP_K)
        yield model_name.split("/")[-1], run, dense.index_seconds, dense.query_seconds


def suite_rerank(ds, depths=(10, 25, 50, 100)):
    """
    Cross-encoder reranking over the hybrid candidate list, swept by depth.

    The hybrid run is built once and reused for every depth, so the only thing
    varying is the reranker. Reranking cannot raise recall@100 above the first
    stage's 0.9650 — that number is reported alongside nDCG@10 precisely so the
    reranker is seen moving ranking quality and not retrieval coverage.
    """
    chunks = chunk_documents(ds.corpus, max_words=None)

    bm25 = BM25Retriever().index(chunks)
    bm25_run = bm25.search(ds.queries, k=TOP_K)
    dense = DenseRetriever(
        model_name="BAAI/bge-small-en-v1.5",
        query_prefix="Represent this sentence for searching relevant passages: ",
    ).index(chunks)
    dense_run = dense.search(ds.queries, k=TOP_K)
    base = reciprocal_rank_fusion([bm25_run, dense_run], k=TOP_K)
    index_s = bm25.index_seconds + dense.index_seconds
    retrieve_s = bm25.query_seconds + dense.query_seconds

    yield "hybrid (no rerank)", base, index_s, retrieve_s

    reranker = CrossEncoderReranker()
    for depth in depths:
        run = reranker.rerank(base, ds.queries, ds.corpus, depth=depth, top_k=TOP_K)
        label = (
            f"hybrid + rerank top-{depth} "
            f"({reranker.pairs_scored:,} pairs, {reranker.rerank_seconds:.1f}s)"
        )
        yield label, run, index_s, retrieve_s + reranker.rerank_seconds


SUITES = {
    "baseline": suite_baseline,
    "chunking": suite_chunking,
    "models": suite_models,
    "rerank": suite_rerank,
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="scifact")
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--configs", default="baseline", choices=sorted(SUITES))
    ap.add_argument("--out-dir", default="results")
    ap.add_argument("--depths", type=int, nargs="+", default=None,
                    help="rerank suite only: which candidate depths to sweep")
    args = ap.parse_args()

    ds = load(args.dataset, Path(args.data_dir))
    print(ds)
    print()

    rows = []
    per_query: dict[str, dict[str, float]] = {}
    runs: dict[str, dict[str, list[str]]] = {}
    suite = SUITES[args.configs]
    gen = (suite(ds, depths=tuple(args.depths))
           if args.configs == "rerank" and args.depths else suite(ds))
    for label, run, idx_s, q_s in gen:
        scores = evaluate(run, ds.qrels, k_values=K_VALUES, metrics=METRICS)
        scores.update(
            {"index_seconds": round(idx_s, 2), "query_seconds": round(q_s, 3)}
        )
        rows.append({"config": label, **scores})
        # per-query nDCG@10 is kept so significance tests can run offline
        # without repeating the GPU work that produced the run
        per_query[label] = per_query_scores(run, ds.qrels, "ndcg", 10)
        runs[label] = {q: list(d) for q, d in run.items()}
        print(
            f"  {label:<44} nDCG@10 {scores['ndcg@10']:.4f}  "
            f"R@100 {scores['recall@100']:.4f}  "
            f"index {idx_s:6.1f}s  query {q_s:5.2f}s"
        )

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"{args.dataset}_{args.configs}.json"
    path.write_text(
        json.dumps(
            {
                "dataset": args.dataset,
                "suite": args.configs,
                "n_docs": len(ds.corpus),
                "n_queries": len(ds.queries),
                "top_k": TOP_K,
                "env": _env(),
                "results": rows,
                "per_query_ndcg10": per_query,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    runs_path = out / f"{args.dataset}_{args.configs}_runs.json"
    runs_path.write_text(
        json.dumps({"dataset": args.dataset, "suite": args.configs,
                    "top_k": TOP_K, "runs": runs}),
        encoding="utf-8",
    )

    print()
    print(f"  {'config':<44} {'nDCG@10':>8} {'R@10':>8} {'R@100':>8} {'MRR@10':>8}")
    print("  " + "-" * 80)
    for r in rows:
        print(
            f"  {r['config']:<44} {r['ndcg@10']:>8.4f} {r['recall@10']:>8.4f} "
            f"{r['recall@100']:>8.4f} {r['mrr@10']:>8.4f}"
        )
    print(f"\n  written to {path}")


if __name__ == "__main__":
    main()

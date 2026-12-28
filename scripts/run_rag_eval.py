"""
End-to-end evaluation against BEIR relevance judgments.

    python scripts/run_rag_eval.py --limit 50 --judge

citation precision/recall compare the cited ids with the human qrels.
faithfulness (with --judge) is an LLM's opinion of whether cited text supports
each sentence; spot-check it by hand before quoting it.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.guardrails import CITATION, sentences  # noqa: E402

JUDGE = ("You check citations. Reply with exactly SUPPORTED or UNSUPPORTED: "
         "is the sentence supported by the documents?")


def judge(llm, answer: str, corpus: dict) -> list[bool]:
    verdicts = []
    for s in sentences(answer):
        docs = "\n\n".join(corpus[i].get("text", "") for i in CITATION.findall(s) if i in corpus)
        if not docs:
            verdicts.append(False)
            continue
        msg = [{"role": "user", "parts": [{"text": f"Sentence: {s}\n\nDocuments:\n{docs}"}]}]
        verdicts.append(llm.generate(JUDGE, msg).text.strip().upper() == "SUPPORTED")
    return verdicts


def mean(xs: list) -> float | None:
    return round(sum(xs) / len(xs), 4) if xs else None


def percentile(xs: list[float], q: float) -> float | None:
    return sorted(xs)[min(len(xs) - 1, int(q * len(xs)))] if xs else None


def score(rows: list[dict]) -> dict:
    """rows: {status, citations, retrieved, relevant, latency_seconds, *_tokens, supported}"""
    attempted = [r for r in rows if r["citations"]]
    return {
        "n": len(rows),
        "retrieval_hit_rate": mean([bool(set(r["retrieved"]) & set(r["relevant"])) for r in rows]),
        "citation_precision": mean([len(set(r["citations"]) & set(r["relevant"])) / len(set(r["citations"]))
                                    for r in attempted]),
        "citation_recall": mean([len(set(r["citations"]) & set(r["relevant"])) / len(r["relevant"])
                                 for r in rows if r["relevant"]]),
        "abstention_rate": mean([r["status"] == "abstained" for r in rows]),
        "review_rate": mean([r["status"] == "needs_review" for r in rows]),
        "faithfulness": mean([v for r in rows for v in r.get("supported", [])]),
        "p50_latency_seconds": percentile([r["latency_seconds"] for r in rows], 0.5),
        "p95_latency_seconds": percentile([r["latency_seconds"] for r in rows], 0.95),
        "mean_input_tokens": mean([r["input_tokens"] for r in rows]),
        "mean_output_tokens": mean([r["output_tokens"] for r in rows]),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="scifact")
    ap.add_argument("--limit", type=int, default=50)
    ap.add_argument("--retriever", default="bm25", choices=["bm25", "dense", "hybrid"])
    ap.add_argument("--judge", action="store_true")
    ap.add_argument("--sleep", type=float, default=0.0, help="pause between queries for rate limits")
    args = ap.parse_args()

    from app.bootstrap import build_index
    from src.agent import Agent
    from src.data import load
    from src.llm import GeminiLLM

    ds = load(args.dataset, Path("data"))
    llm = GeminiLLM()
    agent = Agent(llm, build_index(ds.corpus, args.retriever))
    rows, failed, in_a_row = [], 0, 0
    for qid in sorted(ds.queries)[: args.limit]:
        try:
            r = agent.ask(ds.queries[qid]).to_dict()
            r["relevant"] = [d for d, g in ds.qrels[qid].items() if g > 0]
            if args.judge and r["citations"]:
                r["supported"] = judge(llm, r["answer"], ds.corpus)
            rows.append(r)
            in_a_row = 0
            print(f"{len(rows):4d} {r['status']:13s} {r['latency_seconds']:.1f}s", flush=True)
        except Exception as exc:
            failed += 1
            in_a_row += 1
            print(f"  query {qid} failed: {exc}", flush=True)
            if in_a_row == 3:                  # quota used up or service down
                print("stopping after 3 failures in a row")
                break
        time.sleep(args.sleep)

    if not rows:
        sys.exit(f"all {failed} queries failed; nothing written")

    out = {"dataset": args.dataset, "retriever": args.retriever, "model": llm.model,
           "failed": failed, "summary": score(rows), "rows": rows}
    path = Path("results") / f"{args.dataset}_rag_{args.retriever}.json"
    path.write_text(json.dumps(out, indent=2))
    print(json.dumps(out["summary"], indent=2), f"\nfailed: {failed}\nwrote {path}")


if __name__ == "__main__":
    main()

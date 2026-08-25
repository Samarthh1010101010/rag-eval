"""
Pairwise significance testing over a results file.

    python scripts/compare.py results/scifact_chunking.json

A retrieval benchmark that reports point estimates alone invites the reader to
believe every difference is real. On 300 queries a gap of 0.01 nDCG usually is
not. This reads the per-query scores saved by run_eval.py and, for each pair of
configurations, reports the mean difference, a bootstrap confidence interval on
it, and a paired randomisation p-value.

No GPU work is repeated — the per-query scores are already in the JSON.
"""

from __future__ import annotations

import argparse
import json
import sys
from itertools import combinations
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data import load                                            # noqa: E402
from src.metrics import (                                            # noqa: E402
    paired_bootstrap,
    paired_randomisation_test,
    per_query_scores,
)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("results_file")
    ap.add_argument("--alpha", type=float, default=0.05)
    ap.add_argument("--baseline", default=None,
                    help="compare everything against this config only")
    ap.add_argument("--metric", default="ndcg")
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--data-dir", default="data")
    args = ap.parse_args()

    path = Path(args.results_file)
    blob = json.loads(path.read_text(encoding="utf-8"))

    # Prefer the saved ranked runs: they allow ANY metric at ANY cutoff to be
    # tested without repeating retrieval. Fall back to the stored per-query
    # nDCG@10 only when a runs file is absent.
    runs_path = path.with_name(path.stem + "_runs.json")
    if runs_path.exists():
        runs = json.loads(runs_path.read_text(encoding="utf-8"))["runs"]
        ds = load(blob["dataset"], Path(args.data_dir))
        pq = {
            label: per_query_scores(run, ds.qrels, args.metric, args.k)
            for label, run in runs.items()
        }
        source = f"{runs_path.name} ({args.metric}@{args.k}, recomputed)"
    else:
        pq = blob.get("per_query_ndcg10")
        if not pq:
            sys.exit(
                f"Neither {runs_path.name} nor per_query_ndcg10 found. "
                "Re-run that suite to enable significance testing."
            )
        if (args.metric, args.k) != ("ndcg", 10):
            sys.exit("Only ndcg@10 available without a runs file.")
        source = f"{path.name} (stored ndcg@10)"
    print(f"source: {source}")

    labels = list(pq)
    pairs = (
        [(args.baseline, b) for b in labels if b != args.baseline]
        if args.baseline
        else list(combinations(labels, 2))
    )

    print(f"metric: {args.metric}@{args.k}   queries: {len(next(iter(pq.values())))}   "
          f"alpha: {args.alpha}")
    print("paired bootstrap CI (10k resamples) + paired randomisation test (10k)\n")

    for a, b in pairs:
        if a not in pq or b not in pq:
            continue
        boot = paired_bootstrap(pq[a], pq[b], n_resamples=10000)
        p = paired_randomisation_test(pq[a], pq[b], n_permutations=10000)
        verdict = "SIGNIFICANT    " if p < args.alpha else "not significant"
        print(f"  {a}\n  vs {b}")
        print(
            f"    diff {boot['mean_diff']:+.4f}  "
            f"95% CI [{boot['ci_low']:+.4f}, {boot['ci_high']:+.4f}]  "
            f"p = {p:.4f}  -> {verdict}"
        )
        print()


if __name__ == "__main__":
    main()

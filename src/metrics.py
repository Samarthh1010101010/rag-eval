"""
Information-retrieval metrics.

Implemented here rather than pulled from pytrec_eval on purpose: the eval
harness is the deliverable of this project, so its arithmetic should be visible
and tested rather than trusted. `tests/test_metrics.py` checks every function
against values computed by hand, and against the degenerate cases (perfect
ranking, empty result set, no relevant documents) where off-by-one errors hide.

Conventions follow TREC / pytrec_eval so numbers are comparable to published
BEIR results:

  * Relevance is an integer. 0 (or absent from qrels) means not relevant.
    BEIR SciFact is binary; NFCorpus and TREC-COVID are graded, so nothing here
    assumes binary.
  * "@k" truncates the *ranking*, never the qrels. Recall@k therefore divides by
    the total number of relevant documents for the query, including any that
    fall outside the top k. This is the definition that makes recall@k a ceiling
    on what a downstream reranker can achieve, which is the reason to measure it.
  * A query with no relevant documents in qrels is undefined for these metrics
    and is excluded from the mean rather than scored as 0.0. Scoring it 0 would
    silently drag every reported number down in proportion to how many such
    queries a dataset happens to contain.
"""

from __future__ import annotations

import math
from typing import Iterable, Mapping, Sequence

Qrels = Mapping[str, int]


def _gains(ranking: Sequence[str], qrels: Qrels, k: int) -> list[int]:
    """Relevance grade of each of the top-k retrieved documents, in rank order."""
    return [int(qrels.get(doc_id, 0)) for doc_id in ranking[:k]]


def _n_relevant(qrels: Qrels) -> int:
    return sum(1 for grade in qrels.values() if grade > 0)


def recall_at_k(ranking: Sequence[str], qrels: Qrels, k: int) -> float:
    """
    Fraction of all relevant documents that appear in the top k.

    Denominator is the total number of relevant documents for the query, not
    min(k, n_relevant). When n_relevant > k this metric cannot reach 1.0, which
    is correct and intentional — it is the honest ceiling for a reranker that
    only sees the top k.
    """
    total = _n_relevant(qrels)
    if total == 0:
        return float("nan")
    found = sum(1 for grade in _gains(ranking, qrels, k) if grade > 0)
    return found / total


def precision_at_k(ranking: Sequence[str], qrels: Qrels, k: int) -> float:
    """Fraction of the top k that are relevant. Denominator is k, not len(ranking)."""
    if k <= 0:
        return float("nan")
    if _n_relevant(qrels) == 0:
        return float("nan")
    return sum(1 for grade in _gains(ranking, qrels, k) if grade > 0) / k


def mrr_at_k(ranking: Sequence[str], qrels: Qrels, k: int) -> float:
    """Reciprocal rank of the first relevant document in the top k, else 0.0."""
    if _n_relevant(qrels) == 0:
        return float("nan")
    for i, grade in enumerate(_gains(ranking, qrels, k), start=1):
        if grade > 0:
            return 1.0 / i
    return 0.0


def dcg_at_k(gains: Iterable[int], k: int) -> float:
    """
    Discounted cumulative gain, TREC formulation: sum(rel_i / log2(i + 1)).

    Note this uses linear gain, not (2^rel - 1). For binary relevance the two
    agree; for graded relevance they do not, and pytrec_eval's `ndcg` uses the
    linear form, so this matches published BEIR numbers.
    """
    return sum(g / math.log2(i + 1) for i, g in enumerate(list(gains)[:k], start=1))


def ndcg_at_k(ranking: Sequence[str], qrels: Qrels, k: int) -> float:
    """
    Normalised DCG at k.

    The ideal ranking is every relevant document sorted by grade descending,
    truncated to k. If a query has fewer than k relevant documents the ideal
    DCG is computed over however many exist, so nDCG can still reach 1.0.
    """
    if _n_relevant(qrels) == 0:
        return float("nan")

    actual = dcg_at_k(_gains(ranking, qrels, k), k)
    ideal_gains = sorted((g for g in qrels.values() if g > 0), reverse=True)
    ideal = dcg_at_k(ideal_gains, k)
    if ideal == 0:
        return float("nan")
    return actual / ideal


def average_precision(ranking: Sequence[str], qrels: Qrels, k: int) -> float:
    """
    Average precision at k: mean of precision@i over ranks i holding a relevant
    document. Divided by the total relevant count, so documents beyond k that
    were never retrieved correctly count against the score.
    """
    total = _n_relevant(qrels)
    if total == 0:
        return float("nan")

    hits = 0
    running = 0.0
    for i, grade in enumerate(_gains(ranking, qrels, k), start=1):
        if grade > 0:
            hits += 1
            running += hits / i
    return running / total


METRICS = {
    "ndcg": ndcg_at_k,
    "recall": recall_at_k,
    "precision": precision_at_k,
    "mrr": mrr_at_k,
    "map": average_precision,
}


def evaluate(
    run: Mapping[str, Sequence[str]],
    qrels: Mapping[str, Qrels],
    k_values: Sequence[int] = (1, 3, 5, 10, 20, 100),
    metrics: Sequence[str] = ("ndcg", "recall", "mrr", "map"),
) -> dict[str, float]:
    """
    Aggregate metrics over a run.

    `run`   : query_id -> ranked list of doc_ids, best first
    `qrels` : query_id -> {doc_id: relevance grade}

    Queries present in qrels but missing from the run are scored as an empty
    ranking (every metric 0.0) rather than skipped — a retriever that returns
    nothing for a query has failed that query, and dropping it would hide the
    failure. Queries with no relevant documents are excluded, as documented above.
    """
    out: dict[str, float] = {}

    for name in metrics:
        fn = METRICS[name]
        for k in k_values:
            scores = []
            for qid, q_qrels in qrels.items():
                if _n_relevant(q_qrels) == 0:
                    continue
                ranking = run.get(qid, [])
                scores.append(fn(ranking, q_qrels, k))
            out[f"{name}@{k}"] = sum(scores) / len(scores) if scores else float("nan")

    out["n_queries_scored"] = float(
        sum(1 for q in qrels.values() if _n_relevant(q) > 0)
    )
    out["n_queries_missing_from_run"] = float(
        sum(
            1
            for qid, q in qrels.items()
            if _n_relevant(q) > 0 and not run.get(qid)
        )
    )
    return out


# --------------------------------------------------------------------------
# Significance testing
#
# With 300 queries, a difference of 0.01 nDCG between two configurations is
# well inside the range that resampling the query set could produce by chance.
# Reporting point estimates alone would let any of the chunking configurations
# be declared a winner. These functions make the claim testable instead.
#
# The paired randomisation test is the one Smucker, Allan & Carterette (2007)
# recommend for IR: it makes no distributional assumption and respects the
# pairing, since both systems are evaluated on exactly the same queries.
# --------------------------------------------------------------------------


def per_query_scores(
    run: Mapping[str, Sequence[str]],
    qrels: Mapping[str, Qrels],
    metric: str = "ndcg",
    k: int = 10,
) -> dict[str, float]:
    """Score every query individually, so two runs can be compared pairwise."""
    fn = METRICS[metric]
    out = {}
    for qid, q_qrels in qrels.items():
        if _n_relevant(q_qrels) == 0:
            continue
        out[qid] = fn(run.get(qid, []), q_qrels, k)
    return out


def paired_bootstrap(
    a: Mapping[str, float],
    b: Mapping[str, float],
    n_resamples: int = 10000,
    seed: int = 42,
    confidence: float = 0.95,
) -> dict[str, float]:
    """
    Bootstrap confidence interval on the mean per-query difference (a - b).

    Queries are resampled with replacement as units. If the interval contains
    zero, the two systems are not distinguishable on this query set.
    """
    import random

    qids = sorted(set(a) & set(b))
    if not qids:
        return {"n": 0}
    diffs = [a[q] - b[q] for q in qids]
    n = len(diffs)
    observed = sum(diffs) / n

    rng = random.Random(seed)
    means = []
    for _ in range(n_resamples):
        means.append(sum(diffs[rng.randrange(n)] for _ in range(n)) / n)
    means.sort()

    lo_i = int((1 - confidence) / 2 * n_resamples)
    hi_i = int((1 + confidence) / 2 * n_resamples) - 1
    return {
        "n": n,
        "mean_diff": observed,
        "ci_low": means[lo_i],
        "ci_high": means[hi_i],
        "crosses_zero": means[lo_i] <= 0.0 <= means[hi_i],
    }


def paired_randomisation_test(
    a: Mapping[str, float],
    b: Mapping[str, float],
    n_permutations: int = 10000,
    seed: int = 42,
) -> float:
    """
    Two-sided paired randomisation test. Returns a p-value.

    Under the null hypothesis the two systems are interchangeable, so for each
    query the labels 'a' and 'b' can be swapped freely. Swapping them at random
    many times builds the null distribution of the mean difference; the p-value
    is how often that distribution is at least as extreme as what was observed.
    """
    import random

    qids = sorted(set(a) & set(b))
    if not qids:
        return float("nan")
    diffs = [a[q] - b[q] for q in qids]
    n = len(diffs)
    observed = abs(sum(diffs) / n)

    rng = random.Random(seed)
    at_least_as_extreme = 0
    for _ in range(n_permutations):
        total = 0.0
        for d in diffs:
            total += d if rng.random() < 0.5 else -d
        if abs(total / n) >= observed - 1e-12:
            at_least_as_extreme += 1

    # add-one correction: a p-value of exactly 0 is not supportable from a
    # finite number of permutations
    return (at_least_as_extreme + 1) / (n_permutations + 1)

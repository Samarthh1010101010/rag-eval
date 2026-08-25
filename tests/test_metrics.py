"""
Tests for src/metrics.py.

Every expected value here is computed by hand in the test itself, not copied
from a library. If these metrics are wrong, every number this project reports is
wrong, and a benchmark that silently mis-scores is worse than no benchmark.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.metrics import (  # noqa: E402
    average_precision,
    dcg_at_k,
    evaluate,
    mrr_at_k,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
)

# A query with 3 relevant documents, retriever puts them at ranks 1, 3, 6.
RANKING = ["d1", "x1", "d2", "x2", "x3", "d3", "x4", "x5", "x6", "x7"]
QRELS = {"d1": 1, "d2": 1, "d3": 1}


class TestRecall:
    def test_all_relevant_in_top_10(self):
        assert recall_at_k(RANKING, QRELS, 10) == pytest.approx(3 / 3)

    def test_partial(self):
        # top 3 contains d1 (rank 1) and d2 (rank 3) -> 2 of 3
        assert recall_at_k(RANKING, QRELS, 3) == pytest.approx(2 / 3)

    def test_at_1(self):
        assert recall_at_k(RANKING, QRELS, 1) == pytest.approx(1 / 3)

    def test_denominator_is_total_relevant_not_k(self):
        """With 3 relevant docs and k=1, recall cannot exceed 1/3."""
        assert recall_at_k(["d1"], QRELS, 1) == pytest.approx(1 / 3)

    def test_no_relevant_docs_is_nan(self):
        assert math.isnan(recall_at_k(RANKING, {"d9": 0}, 10))

    def test_empty_ranking(self):
        assert recall_at_k([], QRELS, 10) == 0.0


class TestPrecision:
    def test_at_3(self):
        # ranks 1..3 = d1(rel), x1, d2(rel) -> 2/3
        assert precision_at_k(RANKING, QRELS, 3) == pytest.approx(2 / 3)

    def test_divides_by_k_not_ranking_length(self):
        """Only 2 docs retrieved, k=10 -> denominator stays 10."""
        assert precision_at_k(["d1", "d2"], QRELS, 10) == pytest.approx(2 / 10)


class TestMRR:
    def test_first_relevant_at_rank_1(self):
        assert mrr_at_k(RANKING, QRELS, 10) == pytest.approx(1.0)

    def test_first_relevant_at_rank_3(self):
        assert mrr_at_k(["x", "y", "d1"], QRELS, 10) == pytest.approx(1 / 3)

    def test_zero_when_no_relevant_in_top_k(self):
        assert mrr_at_k(["x", "y", "d1"], QRELS, 2) == 0.0


class TestDCG:
    def test_hand_computed_binary(self):
        # gains [1,0,1] -> 1/log2(2) + 0 + 1/log2(4) = 1.0 + 0.5 = 1.5
        assert dcg_at_k([1, 0, 1], 3) == pytest.approx(1.5)

    def test_graded_uses_linear_gain(self):
        # gains [2,1] -> 2/log2(2) + 1/log2(3) = 2 + 0.6309 = 2.6309
        assert dcg_at_k([2, 1], 2) == pytest.approx(2 + 1 / math.log2(3), rel=1e-9)

    def test_truncation(self):
        assert dcg_at_k([1, 1, 1], 1) == pytest.approx(1.0)


class TestNDCG:
    def test_perfect_ranking_is_one(self):
        assert ndcg_at_k(["d1", "d2", "d3"], QRELS, 10) == pytest.approx(1.0)

    def test_hand_computed(self):
        # ranking d1,x,d2 at k=3 -> DCG = 1/log2(2) + 0 + 1/log2(4) = 1.5
        # ideal: 3 relevant docs, but only k=3 slots
        #        IDCG = 1/log2(2) + 1/log2(3) + 1/log2(4) = 1 + 0.63093 + 0.5
        idcg = 1 + 1 / math.log2(3) + 0.5
        assert ndcg_at_k(RANKING, QRELS, 3) == pytest.approx(1.5 / idcg, rel=1e-9)

    def test_reachable_when_fewer_relevant_than_k(self):
        """One relevant doc, k=10, retrieved first -> nDCG must be exactly 1.0."""
        assert ndcg_at_k(["a", "b"], {"a": 1}, 10) == pytest.approx(1.0)

    def test_graded_relevance_prefers_higher_grade_first(self):
        qrels = {"hi": 2, "lo": 1}
        good = ndcg_at_k(["hi", "lo"], qrels, 2)
        bad = ndcg_at_k(["lo", "hi"], qrels, 2)
        assert good == pytest.approx(1.0)
        assert bad < good

    def test_empty_ranking_is_zero(self):
        assert ndcg_at_k([], QRELS, 10) == 0.0


class TestAveragePrecision:
    def test_hand_computed(self):
        # relevant at ranks 1, 3, 6 -> (1/1 + 2/3 + 3/6) / 3
        expected = (1 / 1 + 2 / 3 + 3 / 6) / 3
        assert average_precision(RANKING, QRELS, 10) == pytest.approx(expected)

    def test_unretrieved_relevant_docs_count_against(self):
        """Only d1 retrieved of 3 relevant -> AP = (1/1) / 3, not 1.0."""
        assert average_precision(["d1"], QRELS, 10) == pytest.approx(1 / 3)


class TestEvaluate:
    def test_aggregates_over_queries(self):
        run = {"q1": ["d1", "d2"], "q2": ["z", "d3"]}
        qrels = {"q1": {"d1": 1, "d2": 1}, "q2": {"d3": 1}}
        got = evaluate(run, qrels, k_values=(2,), metrics=("recall", "mrr"))
        assert got["recall@2"] == pytest.approx(1.0)
        # q1 first relevant at rank 1 -> 1.0 ; q2 at rank 2 -> 0.5 ; mean 0.75
        assert got["mrr@2"] == pytest.approx(0.75)

    def test_query_with_no_relevant_docs_is_excluded_not_zeroed(self):
        run = {"q1": ["d1"], "q2": ["whatever"]}
        qrels = {"q1": {"d1": 1}, "q2": {"d9": 0}}
        got = evaluate(run, qrels, k_values=(1,), metrics=("recall",))
        assert got["recall@1"] == pytest.approx(1.0)   # not 0.5
        assert got["n_queries_scored"] == 1.0

    def test_missing_query_counts_as_failure_not_skip(self):
        run = {"q1": ["d1"]}
        qrels = {"q1": {"d1": 1}, "q2": {"d2": 1}}
        got = evaluate(run, qrels, k_values=(1,), metrics=("recall",))
        assert got["recall@1"] == pytest.approx(0.5)   # q2 scored 0, not dropped
        assert got["n_queries_missing_from_run"] == 1.0

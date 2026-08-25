# rag-eval

A retrieval system with a measurement harness, evaluated on BEIR.

The retrieval part of RAG is the part that decides whether the answer can be
right. This project builds lexical, dense, and hybrid retrieval over a corpus
that ships with human relevance judgments, so every claim is a number against
published ground truth rather than a demo that looks convincing.

## Results — BEIR SciFact

5,183 docs, 300 test queries. RTX 5060 Laptop (8 GB), torch 2.11+cu128.
Exact dense search, no ANN. Full output in `results/scifact_baseline.json`.

| Config | nDCG@10 | R@10 | R@100 | MRR@10 | Index | Query (300q) |
|---|---:|---:|---:|---:|---:|---:|
| BM25 | 0.6762 | 0.8013 | 0.9127 | 0.6413 | 0.8 s | 0.06 s |
| Dense (bge-small-en-v1.5) | 0.7127 | 0.8362 | 0.9417 | 0.6822 | 68.6 s | 0.34 s |
| **Hybrid (RRF)** | **0.7198** | **0.8546** | **0.9650** | 0.6823 | 69.4 s | 0.40 s |

**Sanity check on the harness.** BM25 at 0.6762 sits close to the BM25 figure
published for SciFact in the BEIR paper (~0.665 — verify against the paper
before quoting). Landing within about 0.01 of an independently published number
is the evidence that the metric code and the BM25 parameters are right. A
hand-rolled harness that disagreed with published baselines would be measuring
something else, and every number after it would be worthless.

**BM25 costs 1/86th of dense indexing for 94% of its nDCG.** 0.8 s versus 68.6 s
to build, 0.06 s versus 0.34 s to serve 300 queries. On a corpus this size that
is not an argument for BM25 — it is the number that tells you what dense
retrieval is actually buying, which is +0.037 nDCG@10 for two orders of
magnitude more index time.

**Hybrid wins on every metric, and most on recall@100** (0.9127 / 0.9417 →
0.9650). Lexical and dense fail on different queries, which is the case for
fusion and is visible here rather than assumed.

**Where the remaining headroom is.** R@100 = 0.965 against nDCG@10 = 0.720 means
the right document is already in the top 100 for 96.5% of queries but is not
ranked highly. That gap is a reranker's job, not a better first-stage retriever's.
A cross-encoder over the top 100 has a hard ceiling of 0.965 and is the single
highest-value thing left to build.

Not yet run: `--configs chunking`, `--configs models`.

## Why BEIR

Most portfolio RAG projects report no retrieval metric at all, because
hand-labelling a corpus is a day of work before the first number exists. BEIR
ships the judgments, so `nDCG@10`, `recall@k`, `MRR` and `MAP` are computable
immediately — and published BM25 and dense baselines exist for the same splits,
which means the numbers have an external yardstick instead of being self-graded.

SciFact specifically: small enough to iterate on a laptop GPU, and sparse enough
(1.1 relevant documents per query) that `recall@k` saturates early and `nDCG@10`
is the metric that actually discriminates between configurations.

## Why the metrics are hand-rolled

`src/metrics.py` implements nDCG, recall, precision, MRR and MAP rather than
importing `pytrec_eval`. The eval harness is the deliverable, so its arithmetic
should be visible and tested rather than trusted. Three decisions that are easy
to get silently wrong, and how they are resolved here:

- **`recall@k` divides by total relevant, not `min(k, n_relevant)`.** This makes
  it a true ceiling on what a downstream reranker over the top k can achieve,
  which is the only reason to measure recall at a cutoff.
- **Queries with no relevant documents are excluded, not scored 0.** Scoring
  them zero drags every reported metric down in proportion to how many such
  queries a dataset happens to contain.
- **Queries missing from the run are scored 0, not skipped.** A retriever that
  returns nothing has failed that query; dropping it would hide the failure.
  Reported separately as `n_queries_missing_from_run`.

`tests/test_metrics.py` checks each against values computed by hand, including
the degenerate cases where off-by-one errors hide.

## Design decisions

- **Exact dense search, no ANN.** At 5,183 documents an HNSW index costs recall
  and saves no measurable latency. ANN belongs here as a measured trade-off on a
  corpus large enough to need it, not as an unexamined default. Latency is
  reported so the claim stays checkable.
- **Chunk scores max-pool to document scores.** A document is as good as its
  best chunk. Mean-pooling would penalise long documents for containing anything
  irrelevant.
- **Hybrid uses Reciprocal Rank Fusion, not score interpolation.** BM25 scores
  and cosine similarities live on different, corpus-dependent scales. RRF uses
  only ranks — one parameter, no normalisation assumptions. `rrf_k=60` is taken
  from Cormack et al. 2009 unchanged, so hybrid gets no tuning advantage its
  component baselines did not receive.
- **BM25 uses `k1=0.9, b=0.4`**, the Anserini/BEIR defaults, not Robertson's
  `1.2/0.75`. Using the same parameters as the published baselines is the
  difference between a comparable number and a flattering one.

## Layout

```
src/metrics.py      nDCG, recall, precision, MRR, MAP  (+ 24 unit tests)
src/data.py         BEIR download and load, with corpus-size assertions
src/retrievers.py   chunking, BM25, dense bi-encoder, RRF fusion
scripts/run_eval.py suite runner -> results/<dataset>_<suite>.json
tests/              metric correctness tests
```

## Run

```bash
python -m src.data --dataset scifact --data-dir data
```

```bash
python -m pytest tests/ -q
```

```bash
python scripts/run_eval.py --dataset scifact --configs baseline
```

```bash
python scripts/run_eval.py --dataset scifact --configs chunking
```

```bash
python scripts/run_eval.py --dataset scifact --configs models
```

## Not done yet

Stated so the gaps are not mistaken for completeness:

- No reranker. A cross-encoder over the top 100 is the single biggest expected
  nDCG gain and is not implemented.
- No generation. This is retrieval and its measurement only; answer synthesis,
  groundedness and faithfulness scoring are out of scope so far.
- One dataset. Conclusions from SciFact alone do not transfer — FiQA and
  NFCorpus are wired into `src/data.py` but not yet run.
- No ANN comparison. Justified above at this corpus size, unmeasured beyond it.

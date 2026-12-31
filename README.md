# rag-eval

A retrieval system with a measurement harness, evaluated on BEIR.

The retrieval part of RAG is the part that decides whether the answer can be
right. This project builds lexical, dense, and hybrid retrieval over a corpus
that ships with human relevance judgments, so every claim is a number against
published ground truth rather than a demo that looks convincing.

## Results — BEIR SciFact

5,183 docs, 300 test queries, 1.1 relevant docs/query. RTX 5060 Laptop (8 GB),
torch 2.11+cu128, exact dense search (no ANN). Raw output in `results/`.

| Config | nDCG@10 | R@10 | R@100 | MRR@10 | Index | Query (300q) |
|---|---:|---:|---:|---:|---:|---:|
| BM25 | 0.6762 | 0.8013 | 0.9127 | 0.6413 | 0.8 s | 0.06 s |
| Dense (bge-small-en-v1.5) | 0.7127 | 0.8362 | 0.9417 | 0.6822 | 68.6 s | 0.34 s |
| Hybrid (RRF) | 0.7198 | 0.8546 | 0.9650 | 0.6823 | 69.4 s | 0.40 s |
| + rerank top-10 | 0.7298 | 0.8546 | 0.9650 | 0.6973 | 69.4 s | 55.8 s |
| + rerank top-100 | 0.7156 | 0.8471 | 0.9650 | 0.6814 | 69.4 s | 560.6 s |

### Which of those differences are real

Point estimates on 300 queries are not evidence. Every claim below is a paired
randomisation test (10k permutations) with a paired bootstrap CI (10k resamples)
on the per-query nDCG@10 difference. `scripts/compare.py` reproduces all of it.

| Comparison | Δ nDCG@10 | 95% CI | p | Verdict |
|---|---:|---|---:|---|
| BM25 → dense | +0.0365 | [0.0031, 0.0689] | 0.0297 | **significant** |
| BM25 → hybrid | +0.0437 | [0.0226, 0.0643] | 0.0002 | **significant** |
| dense → hybrid | +0.0071 | [−0.0150, 0.0291] | 0.5334 | not significant |
| whole_doc → chunk256 | +0.0021 | [−0.0041, 0.0092] | 0.5523 | not significant |
| whole_doc → chunk128 | +0.0013 | [−0.0138, 0.0169] | 0.8629 | not significant |
| whole_doc → chunk64 | +0.0101 | [−0.0068, 0.0277] | 0.2618 | not significant |
| hybrid → rerank top-10 | +0.0100 | [−0.0092, 0.0296] | 0.3031 | not significant |
| hybrid → rerank top-100 | −0.0043 | [−0.0309, 0.0228] | 0.7500 | not significant |

**Exactly one thing measurably matters on SciFact: using a dense retriever
instead of BM25.** Fusion, chunk size, and cross-encoder reranking are all
within noise. That is the finding, and it is the opposite of what the point
estimates suggest.

### What that costs, and what it doesn't buy

**Dense retrieval buys +0.037 nDCG@10 for 86x the index time** — 0.8 s to 68.6 s.
Real, but that is the exchange rate, and most RAG projects never measure it.

**RRF fusion is not justified by this data.** Hybrid's headline 0.7198 is the
best number in the table and it is *not* distinguishable from dense alone
(p = 0.53). It doubles query cost for an effect that cannot be established on
300 queries. An earlier revision of this README asserted "hybrid wins on every
metric"; that claim did not survive testing and has been withdrawn.

**Chunk size does nothing here.** Four configurations spanning 5,183 to 22,409
chunks land within 0.0101 nDCG@10 of each other, none significant. SciFact
documents are abstracts, so most fit in one chunk regardless. Chunk size is the
knob most RAG tutorials centre on; on this corpus it is not the lever.

**Cross-encoder reranking does nothing here either — at 560 s.** Reranking the
top 100 with `bge-reranker-base` scores *below* the un-reranked baseline
(p = 0.75) while costing 1,400x the retrieval time. A sanity check confirms the
reranker is working: on 6 sampled queries it ranks the known-relevant document
above 20 distractors in 5 of them. It is simply not better than the first stage
it is overwriting — its scores on relevant scientific claim/evidence pairs are
mostly in the 0.02–0.05 range, which is what a domain mismatch looks like. The
model is trained largely on MS MARCO-style web QA, not claim verification.

The R@100 = 0.9650 ceiling reported earlier is real and unchanged — the right
document is in the top 100 for 96.5% of queries. What these results establish is
that *this* reranker cannot convert that headroom, not that the headroom is
absent.

## Does it transfer? — BEIR NFCorpus

One dataset proves nothing. NFCorpus was chosen because it stresses the opposite
regime: **38.2 relevant documents per query against SciFact's 1.1**, graded
relevance (grades 1 and 2, not binary), and a different domain (nutrition/medical
literature rather than scientific claim verification).

3,633 docs, 323 queries.

| Config | nDCG@10 | R@10 | R@100 | MRR@10 | Index |
|---|---:|---:|---:|---:|---:|
| BM25 | 0.3184 | 0.1448 | 0.2496 | 0.5200 | 0.6 s |
| Dense (bge-small-en-v1.5) | 0.3431 | 0.1620 | 0.3110 | 0.5269 | 34.3 s |
| Hybrid (RRF) | 0.3523 | 0.1652 | 0.3030 | 0.5606 | 34.9 s |

| Comparison | Δ nDCG@10 | 95% CI | p | Verdict |
|---|---:|---|---:|---|
| BM25 → dense | +0.0247 | [0.0035, 0.0456] | 0.0206 | **significant** |
| BM25 → hybrid | +0.0339 | [0.0211, 0.0473] | 0.0001 | **significant** |
| dense → hybrid | +0.0092 | [−0.0044, 0.0239] | 0.1961 | not significant |

**The conclusion replicates exactly.** Dense significantly beats BM25; hybrid
significantly beats BM25; hybrid is not distinguishable from dense alone. Same
three verdicts, on a corpus 35x denser in relevance judgments with graded labels.
A finding that survives that change of regime is worth more than one tuned into
existence on a single split.

Two things that do *not* transfer, and are worth noting because they show the
metrics behaving as they should:

- **Absolute scores are far lower** (nDCG@10 ~0.35 vs ~0.72). With 38 relevant
  documents competing for 10 slots, the ideal DCG is much larger, so the same
  retrieval quality scores lower. This is the graded-relevance path in
  `ndcg_at_k` doing its job.
- **recall@100 is 0.25–0.31, not 0.94.** Structural: recall@10 here cannot exceed
  10/38 ≈ 0.26 no matter how good the retriever is. This is exactly why
  `recall@k` divides by total relevant rather than `min(k, n_relevant)` — the
  ceiling is visible instead of being hidden by a flattering denominator.


## Embedding model choice — the other thing that matters

Same chunking, same corpus, only the bi-encoder varies.

| Model | nDCG@10 | R@10 | R@100 | MRR@10 | Index |
|---|---:|---:|---:|---:|---:|
| all-MiniLM-L6-v2 | 0.6451 | 0.7833 | 0.9250 | 0.6047 | 21.9 s |
| bge-small-en-v1.5 | 0.7127 | 0.8362 | 0.9417 | 0.6822 | 68.6 s |
| e5-base-v2 | 0.7194 | 0.8465 | 0.9627 | 0.6840 | 79.5 s |
| **bge-base-en-v1.5** | **0.7404** | **0.8742** | **0.9667** | **0.7034** | 80.7 s |

| vs bge-small | Δ nDCG@10 | 95% CI | p | Verdict |
|---|---:|---|---:|---|
| bge-base-en-v1.5 | +0.0277 | [0.0070, 0.0482] | 0.0101 | **significant** |
| all-MiniLM-L6-v2 | −0.0676 | [−0.0937, −0.0413] | 0.0001 | **significantly worse** |
| e5-base-v2 | +0.0067 | [−0.0167, 0.0316] | 0.5878 | not significant |

Model choice is the second lever that survives testing — and the gap between the
best and worst model here (0.0953 nDCG@10) is larger than every other
intervention in this project combined.

### The result the whole project points at

`bge-base` is a plain dense retriever: no BM25 index, no fusion, no reranker.
Tested against the elaborate pipelines:

| bge-base vs | Δ nDCG@10 | p | Verdict |
|---|---:|---:|---|
| dense bge-small | +0.0277 | 0.0101 | **significant** |
| hybrid RRF (BM25 + bge-small) | +0.0205 | 0.1115 | not significant |
| hybrid + rerank top-10 | +0.0106 | 0.4559 | not significant |
| hybrid + rerank top-100 | +0.0248 | 0.1063 | not significant |

**Swapping the embedding model matches the entire hybrid-plus-reranking pipeline,
and cannot be distinguished from it on 300 queries.** It also costs a fraction as
much to serve: 0.34 s per 300 queries against 560 s for hybrid + rerank top-100,
and it needs no second index.

The practical reading: on these datasets, effort spent on fusion and reranking
would have been better spent picking a stronger bi-encoder. That is a cheaper,
more boring answer than a multi-stage architecture, and it is the one the data
supports.

Two caveats stated plainly. Non-significance is not proof of equivalence — with
300 queries this harness cannot resolve differences below roughly 0.03 nDCG@10,
and several of these gaps sit under that floor. And `bge-base` costs more to
index (80.7 s vs 68.6 s) and more memory per vector (768 vs 384 dims), which is
a real trade at corpus sizes far above 5k documents.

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

## Setup

Needs a CUDA GPU for the dense/rerank suites (an 8 GB laptop card is enough);
everything runs on CPU too, more slowly. `torch` must come from the CUDA index
or it installs the CPU build:

```bash
python -m venv .venv && .venv/Scripts/python -m pip install torch --index-url https://download.pytorch.org/whl/cu128
```

```bash
.venv/Scripts/python -m pip install -r requirements.txt
```

## Run

Datasets download themselves on first use (~3 MB each) into `data/`:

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

```bash
python scripts/run_eval.py --dataset scifact --configs rerank --depths 10 100
```

Significance-test any suite. Recomputes per-query scores from the saved ranked
runs, so it needs no GPU and can test any metric at any cutoff:

```bash
python scripts/compare.py results/scifact_baseline.json
```

## Cited answers on top of retrieval

```
question -> retrieve -> Gemini (may call search_literature / get_document)
         -> citation check (one repair) -> review rules -> answer | abstain | hold for a human
         -> hash-chained audit log
```

| Piece | File |
|---|---|
| Tool-calling loop | `src/agent.py`, `src/tools.py` |
| Citation check, review rules | `src/guardrails.py` |
| Audit trail | `src/audit.py` |
| API with reviewer approval and metrics | `app/api.py` |
| Accounts, sessions, rate limits | `app/auth.py`, `app/users.py` |
| AWS deployment | `deploy/` |
| Web interface (React, TypeScript) | `web/` |
| MCP server | `mcp_server.py` |
| End-to-end evaluation | `scripts/run_rag_eval.py` |

```bash
pip install -r requirements-app.txt
export GEMINI_API_KEY=...  COOKIE_SECURE=0      # PowerShell: $env:GEMINI_API_KEY="..."
python -m app.users YOURNAME --role reviewer
uvicorn app.api:create_app --factory
python scripts/run_rag_eval.py --limit 50 --judge
```

The web page has to be built once (Node 22): `cd web && npm ci && npm run build`.
While changing it, run `npm run dev` in `web/` next to the API. Tests: `npm test`.
Clicking a citation opens the abstract and highlights the sentence that shares the
most words with the claim. That is a reading aid, not a check that the claim is supported.

`RETRIEVER=bm25` (default) needs no GPU; `dense` and `hybrid` need `requirements.txt` as well.

Open http://127.0.0.1:8000 for the web page. To try it with no API key and no
download, set `LLM=demo` and `DATASET=sample`: a six-document sample and a
stand-in that quotes retrieved text (not a language model).

```bash
LLM=demo DATASET=sample COOKIE_SECURE=0 uvicorn app.api:create_app --factory
```

### End-to-end check (small sample)

First 20 SciFact test claims by id, BM25 retrieval, `gemini-3.5-flash-lite`
(`results/scifact_rag_bm25.json`).

| Measure | Value |
|---|---:|
| Retrieval hit rate (top 5 plus tool searches) | 0.80 |
| Citation precision / recall against qrels | 0.73 / 0.40 |
| Abstention rate | 0.45 |
| Faithfulness (same model as judge, answered claims only) | 1.00 |

Twenty claims are far too few to compare systems. The faithfulness score is the
model grading itself and has not been checked by hand. An earlier run on the
same claims exposed two bugs (grouped citations rejected, abstracts truncated),
which were fixed before this one. Latency in the results file includes pauses
for the rate limit.

**Limits.** The review rules are regular expressions and will miss rephrasings.
A valid citation does not prove support.
Limits are per address for guests, so people behind one network share them.

**Access.** Questions need a guest session or an account. Defaults: 5 questions an
hour for guests, 30 for accounts, 200 a day for everyone together (`GUEST_HOURLY`,
`USER_HOURLY`, `DAILY_LIMIT`). An answer can be read by whoever asked it and by
reviewers. `COOKIE_SECURE=0` is only for plain http on your own machine.

## Not done yet

- FiQA is wired into `src/data.py` but not yet run.
- No ANN comparison. Justified above at this corpus size, unmeasured beyond it.
- End-to-end quality is measured on 20 claims only, not the full 300.
- The model abstained on several claims where a relevant abstract was retrieved; not yet investigated.

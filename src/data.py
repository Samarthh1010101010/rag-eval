"""
BEIR dataset loading.

BEIR ships corpora with human relevance judgments, which is the reason this
project uses it: recall@k and nDCG@10 are computable on day one with no
hand-labelling, and published baselines exist for the same splits, so the
numbers have an external yardstick instead of being self-graded.

Layout of a BEIR dataset once unpacked:

    <name>/corpus.jsonl      {"_id", "title", "text"}
    <name>/queries.jsonl     {"_id", "text"}
    <name>/qrels/test.tsv    query-id \t corpus-id \t score   (with header row)
"""

from __future__ import annotations

import json
import zipfile
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import requests

BEIR_URL = "https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/{name}.zip"

# Corpus sizes are from the BEIR paper; they are asserted after load so a
# truncated download fails loudly instead of quietly producing better metrics
# on a smaller corpus.
EXPECTED = {
    "scifact": {"corpus": 5183, "queries_test": 300},
    "nfcorpus": {"corpus": 3633, "queries_test": 323},
    "fiqa": {"corpus": 57638, "queries_test": 648},
}


@dataclass
class Dataset:
    name: str
    corpus: dict[str, dict[str, str]]        # doc_id -> {title, text}
    queries: dict[str, str]                  # query_id -> text
    qrels: dict[str, dict[str, int]]         # query_id -> {doc_id: grade}

    def __repr__(self) -> str:
        rel = sum(len(v) for v in self.qrels.values())
        return (
            f"Dataset({self.name}: {len(self.corpus):,} docs, "
            f"{len(self.queries):,} queries, {rel:,} judgments, "
            f"{rel / max(len(self.qrels), 1):.1f} relevant/query)"
        )


def download(name: str, root: Path) -> Path:
    """Download and unpack a BEIR dataset. Returns its directory. Idempotent."""
    root.mkdir(parents=True, exist_ok=True)
    target = root / name
    if (target / "corpus.jsonl").exists():
        return target

    zip_path = root / f"{name}.zip"
    if not zip_path.exists():
        url = BEIR_URL.format(name=name)
        print(f"  downloading {url}")
        with requests.get(url, stream=True, timeout=120) as r:
            r.raise_for_status()
            total = int(r.headers.get("content-length", 0))
            done = 0
            with open(zip_path, "wb") as f:
                for chunk in r.iter_content(chunk_size=1 << 20):
                    f.write(chunk)
                    done += len(chunk)
                    if total:
                        print(f"\r  {done / 1e6:6.1f} / {total / 1e6:.1f} MB", end="")
        print()

    print(f"  unpacking {zip_path.name}")
    with zipfile.ZipFile(zip_path) as z:
        z.extractall(root)
    zip_path.unlink(missing_ok=True)
    return target


def _read_jsonl(path: Path):
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line)


def load(name: str, root: Path, split: str = "test") -> Dataset:
    """Load a BEIR dataset, downloading it if absent."""
    d = download(name, root)

    corpus = {
        row["_id"]: {"title": row.get("title", ""), "text": row.get("text", "")}
        for row in _read_jsonl(d / "corpus.jsonl")
    }
    queries = {row["_id"]: row["text"] for row in _read_jsonl(d / "queries.jsonl")}

    qrels: dict[str, dict[str, int]] = defaultdict(dict)
    qrels_path = d / "qrels" / f"{split}.tsv"
    with open(qrels_path, encoding="utf-8") as f:
        header = next(f)
        if not header.lower().startswith("query"):
            f.seek(0)                                    # no header after all
        for line in f:
            parts = line.strip().split("\t")
            if len(parts) < 3:
                continue
            qid, did, score = parts[0], parts[1], int(parts[2])
            qrels[qid][did] = score

    # BEIR ships every split's queries in one file; keep only the judged ones.
    queries = {qid: text for qid, text in queries.items() if qid in qrels}

    ds = Dataset(name=name, corpus=corpus, queries=queries, qrels=dict(qrels))

    exp = EXPECTED.get(name)
    if exp:
        assert len(corpus) == exp["corpus"], (
            f"{name}: expected {exp['corpus']:,} docs, got {len(corpus):,} — "
            "truncated download?"
        )
        if split == "test":
            assert len(queries) == exp["queries_test"], (
                f"{name}: expected {exp['queries_test']} test queries, "
                f"got {len(queries)}"
            )
    return ds


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="scifact")
    ap.add_argument("--data-dir", default="data")
    args = ap.parse_args()

    ds = load(args.dataset, Path(args.data_dir))
    print(ds)
    qid = next(iter(ds.queries))
    print(f"\n  sample query [{qid}]: {ds.queries[qid][:120]}")
    print(f"  its judgments: {ds.qrels[qid]}")
    did = next(iter(ds.corpus))
    print(f"\n  sample doc [{did}]: {ds.corpus[did]['title'][:90]}")
    print(f"  {ds.corpus[did]['text'][:200]}...")

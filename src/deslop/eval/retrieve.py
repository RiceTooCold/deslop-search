"""Retrieval baselines (adr/0008): rank all passages plus W3's versions for each query, top 100 as a run (adr/0006).
Run: uv run python -m deslop.eval.retrieve <ranker> [n | query_id file] [--data DIR]   (default all queries, data/)
- ranker: bm25 or a key of DENSE; writes one run per kind of query (QUERIES), <data>/runs/<ranker>-<kind>.run:
  - kw: article title + section title (W2's `query`)
  - kwsub: kw followed by the titles of the section's subsections (W2's `query_subsections`; equal to kw when the
    section has none, 82% of the 1,000-query subset)
  - nl: kw rewritten as a sentence from a template (`query_sentence`, adr/0009)
- index: <data>/corpus/passages.parquet plus <data>/slop/versions.parquet (adr/0010), `text` only
- bm25: bm25s defaults (Lucene BM25, k1 1.5, b 0.75), English stopwords, Snowball stemmer
- dense: sentence-transformers, inputs truncated to 512 tokens; passage embeddings are cached in
  <data>/embeddings/<model>.npy with the doc_ids they belong to, and encoded again when the index changes
"""
import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

K = 100
QUERIES = {
    "kw": ("queries.parquet", "query"),
    "kwsub": ("queries.parquet", "query_subsections"),
    "nl": ("queries_sentence.parquet", "query_sentence"),
}


@dataclass(frozen=True)
class Dense:
    model: str
    query_prefix: str = ""
    passage_prefix: str = ""
    normalize: bool = False


DENSE = {
    "e5": Dense("intfloat/e5-base-v2", "query: ", "passage: ", normalize=True),
    "contriever": Dense("facebook/contriever-msmarco"),  # mean pooling, dot product
}


def load_index(data):
    passages = pd.read_parquet(data / "corpus/passages.parquet", columns=["doc_id", "text"])
    versions = pd.read_parquet(data / "slop/versions.parquet", columns=["doc_id", "text"])
    docs = pd.concat([passages, versions], ignore_index=True)
    if dup := docs.doc_id[docs.doc_id.duplicated()].tolist():
        raise ValueError(f"doc_ids in both passages and versions: {dup[:5]}")
    return docs


def load_queries(data, kind, subset=None):
    """query_id -> text, in query table order; subset is a number of leading queries or a list of query_ids."""
    file, column = QUERIES[kind]
    q = pd.read_parquet(data / "queries" / file, columns=["query_id", column])
    q = q.head(subset) if isinstance(subset, int) else q[q.query_id.isin(subset)] if subset else q
    return dict(zip(q.query_id, q[column]))


def bm25_index(texts):
    import bm25s

    retriever = bm25s.BM25()
    retriever.index(bm25s.tokenize(texts, stopwords="en", stemmer=_stemmer()))
    return retriever


def bm25_tokens(queries):
    """Each query as a list of token strings, so it is looked up in the index's vocabulary (token ids would come
    from a vocabulary of their own)."""
    import bm25s

    return bm25s.tokenize(queries, stopwords="en", stemmer=_stemmer(), return_ids=False)


def _stemmer():
    import Stemmer

    return Stemmer.Stemmer("english")


def bm25_search(texts, queries, k=K):
    """(doc indices, scores), each (len(queries), k), best first."""
    return bm25_index(texts).retrieve(bm25_tokens(queries), k=k)


def dense_search(cfg, docs, queries, cache_dir, k=K):
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(cfg.model, device=device())
    model.max_seq_length = 512

    def encode(texts, prefix):
        return model.encode([prefix + t for t in texts], batch_size=64, normalize_embeddings=cfg.normalize,
                            convert_to_numpy=True, show_progress_bar=True)

    cache = cache_dir / cfg.model.replace("/", "--")
    ids = cache.with_suffix(".doc_ids.txt")
    if ids.exists() and ids.read_text().split("\n") == docs.doc_id.tolist():
        emb = np.load(cache.with_suffix(".npy"))
    else:
        emb = encode(docs.text.tolist(), cfg.passage_prefix)
        cache_dir.mkdir(parents=True, exist_ok=True)
        np.save(cache.with_suffix(".npy"), emb)
        ids.write_text("\n".join(docs.doc_id))
    return top_k(encode(queries, cfg.query_prefix) @ emb.T, k)


def device():
    import torch

    return "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"


def top_k(scores, k=K):
    """(indices, scores) of the k highest scores per row, best first."""
    idx = np.argpartition(-scores, k - 1, axis=1)[:, :k]
    top = np.take_along_axis(scores, idx, axis=1)
    order = np.argsort(-top, axis=1, kind="stable")
    return np.take_along_axis(idx, order, axis=1), np.take_along_axis(top, order, axis=1)


def write_run(path, run_name, query_ids, doc_ids, scores):
    """doc_ids and scores hold one ranked sequence per query, best first."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        for qid, row, row_scores in zip(query_ids, doc_ids, scores):
            for rank, (d, s) in enumerate(zip(row, row_scores), 1):
                f.write(f"{qid} Q0 {d} {rank} {float(s)} {run_name}\n")


def main(ranker, subset, data):
    if ranker != "bm25" and ranker not in DENSE:
        raise ValueError(f"unknown ranker {ranker!r}; use bm25 or one of {list(DENSE)}")
    docs = load_index(data)
    queries = {kind: load_queries(data, kind, subset) for kind in QUERIES}
    if ranker == "bm25":
        # one index serves both kinds of query
        found = bm25_search(docs.text.tolist(), [t for qs in queries.values() for t in qs.values()])
    else:
        found = dense_search(DENSE[ranker], docs, [t for qs in queries.values() for t in qs.values()],
                             data / "embeddings")
    start = 0
    for kind, qs in queries.items():
        rows = slice(start, start + len(qs))
        start += len(qs)
        name = f"{ranker}-{kind}"
        write_run(data / "runs" / f"{name}.run", name, list(qs), docs.doc_id.to_numpy()[found[0][rows]],
                  found[1][rows])
        print(f"{name}: {len(qs)} queries -> {data / 'runs' / name}.run")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("ranker", help=f"bm25 or one of {list(DENSE)}")
    ap.add_argument("subset", nargs="?", help="number of leading queries, or a file with one query_id per line")
    ap.add_argument("--data", type=Path, default=Path("data"))
    a = ap.parse_args()
    subset = int(a.subset) if a.subset and a.subset.isdigit() else Path(a.subset).read_text().split() if a.subset else None
    main(a.ranker, subset, a.data)

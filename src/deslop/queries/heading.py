"""Heading queries (ADR 0005): one query per FA/GA article; its source passage is the only relevant passage.
Run: uv run python -m deslop.queries.heading [corpus_dir] [out_dir]   (default data/corpus, data/queries)
-> <out_dir>/queries.parquet and <out_dir>/qrels.txt
- source passages: FA/GA, not the lead, not list_like, MIN_WORDS..MAX_WORDS words, a heading with text;
  one per article, picked at random (SEED)
- query = article title + level-2 heading; query_subsections adds the subsection headings (equal to query when there
  are none)
- qrels.txt: TREC format "query_id 0 doc_id 1" for each source passage; every other passage counts as non-relevant
- rows are in random order, so the first N queries are a random sample (e.g. the passages W3 rewrites)
"""
import hashlib
import sys
from pathlib import Path

import pandas as pd

from deslop.corpus.passages import check_passages

GRADES = ("FA", "GA")
MIN_WORDS, MAX_WORDS = 50, 800
SEED = 0
QUERY_COLUMNS = ["query_id", "source_doc_id", "query", "query_subsections", "grade"]


def _key(values, seed):
    # a hash instead of a random generator: the same corpus gives the same queries whatever the row order or
    # library version
    return values.map(lambda v: hashlib.blake2b(f"{seed}:{v}".encode(), digest_size=8).hexdigest())


def _join(*parts):
    return " ".join(" ".join(parts).split())  # also collapses newlines and double spaces inside headings


def eligible(d):
    """Passages a query can come from."""
    return d[d.grade.isin(GRADES) & ~d.is_lead & ~d.list_like & d.words.between(MIN_WORDS, MAX_WORDS)
             & (d.section_title.str.strip() != "")]


def make_queries(d, seed=SEED):
    """Passage table -> query table (QUERY_COLUMNS): one random eligible passage per article, rows in random order."""
    p = eligible(d)
    p = p.loc[_key(p.doc_id, seed).sort_values().index].drop_duplicates("page_id")
    # order by article, not by the passage key: the smallest passage key favours articles with many passages
    p = p.loc[_key(p.page_id.astype(str), f"{seed}:order").sort_values().index]
    assert len(p) < 100_000, "query ids have 5 digits"
    return pd.DataFrame({
        "query_id": [f"q{i:05d}" for i in range(len(p))],
        "source_doc_id": p.doc_id.to_numpy(),
        "query": [_join(t, s) for t, s in zip(p.title, p.section_title)],
        "query_subsections": [_join(t, s, *subs) for t, s, subs in zip(p.title, p.section_title, p.subsection_titles)],
        "grade": p.grade.to_numpy(),
    })


def write_qrels(q, path):
    """TREC qrels: the source passage of each query is relevant (1)."""
    Path(path).write_text("".join(f"{i} 0 {doc} 1\n" for i, doc in zip(q.query_id, q.source_doc_id)))


def check_queries(q, passages=None):
    """Raise AssertionError if q is not a valid query table (as read from queries.parquet). With the passage table,
    also check that every source passage exists and is eligible."""
    assert list(q.columns) == QUERY_COLUMNS, list(q.columns)
    assert q.query_id.is_unique and q.query_id.str.fullmatch(r"q\d{5}").all(), "query_id is not unique q#####"
    assert q.source_doc_id.str.extract(r"^(\d+)_s\d+$")[0].is_unique, "more than one query per article"
    assert (q["query"].str.strip() != "").all(), "empty query"
    assert all(sq == s or sq.startswith(s + " ") for s, sq in zip(q["query"], q.query_subsections)), \
        "query_subsections ≠ query + …"
    if passages is not None:
        bad = ~q.source_doc_id.isin(eligible(passages).doc_id)
        assert not bad.any(), q[bad].source_doc_id.head()


def main(corpus, out):
    d = pd.read_parquet(Path(corpus) / "passages.parquet")
    check_passages(d)
    q = make_queries(d)
    check_queries(q, d)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    q.to_parquet(out / "queries.parquet", index=False)
    write_qrels(q, out / "qrels.txt")
    print(f"{len(q)} queries from {len(eligible(d))} eligible passages; by grade {q.grade.value_counts().to_dict()}; "
          f"with subsection headings {(q['query'] != q.query_subsections).mean():.1%}")
    print("saved", out / "queries.parquet", "and", out / "qrels.txt")


if __name__ == "__main__":
    args = sys.argv[1:]
    main(args[0] if args else "data/corpus", args[1] if len(args) > 1 else "data/queries")

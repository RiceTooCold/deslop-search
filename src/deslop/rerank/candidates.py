"""Candidates and run output shared by the W5 methods (adr/0012), so every method reranks what the W4 baselines
reranked and hands back the same kind of run.
- load_candidates(data, kind, control): what to rerank for each query, read from W4's BM25 runs in <data>/runs/
  (bm25-<kind>.run and, for the control setting, bm25-<kind>-ctrl.run; adr/0008).
- family_docs(data, query_ids): the docs of those queries' families, to keep a round's test families out of training.
- save_run(data, method, kind, ranked, control): the reranked candidates as <data>/runs/<method>-<kind>[-ctrl].run
  (adr/0006), each query filled to 100 with the rest of BM25's run.
"""
import pandas as pd

from deslop.eval.rerank import DEPTH, families, fill, read_run
from deslop.eval.retrieve import write_run


def query_families(data):
    """query_id -> the doc_ids of its source family, source passage first."""
    fam = families(data)
    source = pd.read_parquet(data / "queries/queries.parquet", columns=["query_id", "source_doc_id"])
    return {q: fam[s] for q, s in zip(source.query_id, source.source_doc_id) if s in fam}


def family_docs(data, query_ids):
    """The doc_ids of these queries' families. With a round's test queries: the docs its training data must not
    hold, which matters when training on candidates, since BM25 also retrieves members of other queries' families."""
    fam = query_families(data)
    return {d for q in query_ids for d in fam[q]}


def load_candidates(data, kind, control=False):
    """query_id -> [(doc_id, BM25 score)], best first. Real setting: BM25's top 20. Control setting: those plus the
    members of the query's source family that BM25 ranked lower, each placed by its BM25 score."""
    real = {q: rows[:DEPTH] for q, rows in read_run(data / "runs" / f"bm25-{kind}.run").items()}
    if not control:
        return real
    fam = query_families(data)
    # W4's control run lists the candidates first and BM25's remaining docs after them (rerank.fill)
    cands = {}
    for q, rows in read_run(data / "runs" / f"bm25-{kind}-ctrl.run").items():
        members = {d for d, _ in real[q]} | set(fam[q])
        cands[q] = [(d, s) for d, s in rows if d in members]
        if len(cands[q]) != len(members):
            raise ValueError(f"{q}: bm25-{kind}-ctrl.run lacks {sorted(members - {d for d, _ in cands[q]})}")
    return cands


def save_run(data, method, kind, ranked, control=False):
    """ranked: query_id -> [(doc_id, score)], best first, for every query the run should hold: the candidates of
    load_candidates(data, kind, control) in the method's order. Returns the path written."""
    cands = load_candidates(data, kind, control)
    for q, rows in ranked.items():
        if sorted(d for d, _ in rows) != sorted(d for d, _ in cands[q]):
            raise ValueError(f"{q}: the reranked docs are not its {len(cands[q])} candidates")
        scores = [s for _, s in rows]
        if scores != sorted(scores, reverse=True):  # the evaluation orders by score, not by position (adr/0006)
            raise ValueError(f"{q}: scores are not in descending order")
    bm25 = read_run(data / "runs" / f"bm25-{kind}.run")
    name = f"{method}-{kind}" + ("-ctrl" if control else "")
    rows = [fill(ranked[q], [d for d, _ in bm25[q]]) for q in ranked]
    path = data / "runs" / f"{name}.run"
    write_run(path, name, list(ranked), [[d for d, _ in r] for r in rows], [[s for _, s in r] for r in rows])
    return path

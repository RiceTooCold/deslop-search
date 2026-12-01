"""Relevance and quality metrics of one ranking run (run format: adr/0006, versions table: adr/0007).
Run: uv run python -m deslop.eval.evaluate <run> <qrels> [versions.parquet]
- averaged over the run's queries that have qrels, so a run over the first N queries is scored on those N.
- order within a query comes from the score column, ties by doc_id descending, as in trec_eval.
- without a versions table: relevance metrics on the qrels as given.
- with one: every version of a relevant passage is relevant with the same grade, plus quality metrics
  (quality nDCG@10 with each version's quality grade as gain, slop@10, original-vs-version pair shares).
"""
import math, sys  # noqa: E401
from collections import defaultdict

import ir_measures
import pandas as pd
from ir_measures import Qrel, R, RR, nDCG

MEASURES = {"nDCG@10": nDCG @ 10, "MRR@10": RR @ 10, "Recall@100": R @ 100}
TOP_QUALITY = 3  # originals' grade: the top of the quality scale in adr/0007
SLOP_PREFIX, POLISH = "slop_", "polish"


def evaluate(run_path, qrels_path, versions_path=None):
    """Return (metric name -> value, number of queries scored)."""
    run = list(ir_measures.read_trec_run(str(run_path)))
    run_qids = {d.query_id for d in run}
    # ir_measures scores qrels queries missing from the run as 0; a run over a query subset must not be penalized
    qrels = [q for q in ir_measures.read_trec_qrels(str(qrels_path)) if q.query_id in run_qids]
    qids = {q.query_id for q in qrels}
    if not qids:
        raise ValueError(f"no query_id in {run_path} appears in {qrels_path}")
    if versions_path is None:
        return relevance(qrels, run), len(qids)

    versions = defaultdict(list)
    for v in pd.read_parquet(versions_path).itertuples(index=False):
        versions[v.source_doc_id].append(v)
    relevant = [q for q in qrels if q.relevance > 0]
    pairs = [(q, v) for q in relevant for v in versions[q.doc_id]]
    scores = relevance(qrels + [Qrel(q.query_id, v.doc_id, q.relevance) for q, v in pairs], run)
    quality = [Qrel(q.query_id, q.doc_id, TOP_QUALITY) for q in relevant]
    quality += [Qrel(q.query_id, v.doc_id, int(v.quality)) for q, v in pairs]
    scores["quality nDCG@10"] = ir_measures.calc_aggregate([nDCG @ 10], quality, run)[nDCG @ 10]

    ranked = defaultdict(list)
    for d in sorted(run, key=lambda d: (d.score, d.doc_id), reverse=True):
        ranked[d.query_id].append(d.doc_id)
    slop_ids = {v.doc_id for vs in versions.values() for v in vs if v.version.startswith(SLOP_PREFIX)}
    scores["slop@10"] = sum(sum(d in slop_ids for d in ranked[q][:10]) / len(ranked[q][:10]) for q in qids) / len(qids)

    rank = {q: {d: i for i, d in enumerate(docs)} for q, docs in ranked.items()}
    slop = [(q, v) for q, v in pairs if v.version.startswith(SLOP_PREFIX)]
    scores["original-above-slop"] = original_above(slop, rank)
    scores["polish-below-original"] = original_above([(q, v) for q, v in pairs if v.version == POLISH], rank)
    for code in sorted({c for _, v in slop for c in v.codes}):
        scores[f"original-above-slop[{code}]"] = original_above([(q, v) for q, v in slop if code in v.codes], rank)
    return scores, len(qids)


def relevance(qrels, run):
    agg = ir_measures.calc_aggregate(MEASURES.values(), qrels, run)
    return {name: agg[m] for name, m in MEASURES.items()}


def original_above(pairs, rank):
    """Share of (original qrel, version) pairs where the original ranks higher.
    A doc absent from the run ranks below everything; pairs with both absent are skipped."""
    wins = []
    for q, v in pairs:
        r = rank[q.query_id]
        o, s = r.get(q.doc_id, math.inf), r.get(v.doc_id, math.inf)
        if o < math.inf or s < math.inf:
            wins.append(o < s)
    return sum(wins) / len(wins) if wins else math.nan


if __name__ == "__main__":
    scores, n = evaluate(*sys.argv[1:4])
    print(f"queries\t{n}")
    for name, v in scores.items():
        print(f"{name}\t{v:.4f}")

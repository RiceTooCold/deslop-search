"""Relevance and quality metrics of one ranking run (run format: adr/0006, versions table and metrics: adr/0007).
Run: uv run python -m deslop.eval.evaluate <run> <qrels> [versions.parquet] [--measures "nDCG@10 RR@10 R@20"]
     [--queries <file with one query_id per line>]
- averaged over the run's queries that have qrels (and are listed in --queries), so a run over the first N
  queries is scored on those N.
- order within a query comes from the score column; ties are handled as in adr/0011: pairwise accuracy counts a tie
  as half, source bias averages the two orders, and every other measure breaks ties by a hash of (query_id, doc_id).
- without a versions table: relevance measures on the qrels as given.
- with one: every version of a relevant passage is relevant with the same grade, plus quality metrics.
  The quality scale is W3's (integers, higher is better); an original's grade is the table's highest quality.
"""
import argparse, hashlib, math  # noqa: E401
from collections import defaultdict
from itertools import permutations
from pathlib import Path
from types import SimpleNamespace

import ir_measures
import pandas as pd
from ir_measures import Qrel, ScoredDoc, nDCG

DEFAULT_MEASURES = "nDCG@10 RR@10 R@100"
SLOP_PREFIX, POLISH = "slop_", "polish"
VERSION_COLUMNS = ["doc_id", "source_doc_id", "version", "quality", "codes"]


def evaluate(run_path, qrels_path, versions_path=None, measures=DEFAULT_MEASURES, queries_path=None):
    """Return (metric name -> value, number of queries scored)."""
    measures = [parse_measure(m) for m in measures.split()]
    run = list(ir_measures.read_trec_run(str(run_path)))
    keep = {d.query_id for d in run}
    if queries_path:
        keep &= set(Path(queries_path).read_text().split())
    score = {(d.query_id, d.doc_id): d.score for d in run if d.query_id in keep}
    run = canonical(score)
    # ir_measures scores qrels queries missing from the run as 0; a run over a query subset must not be penalized
    qrels = [q for q in ir_measures.read_trec_qrels(str(qrels_path)) if q.query_id in keep]
    qids = {q.query_id for q in qrels}
    if not qids:
        raise ValueError(f"no query_id of {run_path} appears in {qrels_path} (and in {queries_path})")
    if versions_path is None:
        return aggregate(measures, qrels, run), len(qids)

    versions = defaultdict(list)
    table = pd.read_parquet(versions_path)
    if missing := [c for c in VERSION_COLUMNS if c not in table.columns]:
        raise ValueError(f"{versions_path} lacks {missing}; a versions table needs {VERSION_COLUMNS}")
    for v in table.itertuples(index=False):
        versions[v.source_doc_id].append(v)
    relevant = [q for q in qrels if q.relevance > 0]
    top = table.quality.max()  # the scale is W3's; originals rank with its best grade
    # a family is the original passage plus its versions
    family = {q: [SimpleNamespace(doc_id=q.doc_id, quality=top, version="original", codes=[])]
              + versions[q.doc_id] for q in relevant}
    scores = aggregate(measures, [Qrel(q.query_id, m.doc_id, q.relevance) for q in relevant for m in family[q]], run)
    quality = [Qrel(q.query_id, m.doc_id, int(m.quality)) for q in relevant for m in family[q]]
    scores["quality-biased nDCG@10"] = aggregate([nDCG @ 10], quality, run)["nDCG@10"]
    # proposal (#39): every relevant doc gains 1 over irrelevant ones, so slop pushed below them costs score
    plus_one = [q._replace(relevance=q.relevance + 1) for q in quality]
    scores["quality-biased nDCG@10 (+1)"] = aggregate([nDCG @ 10], plus_one, run)["nDCG@10"]

    ranked = defaultdict(list)
    for d in run:  # canonical order
        ranked[d.query_id].append(d.doc_id)
    slop_ids = {v.doc_id for vs in versions.values() for v in vs if is_slop(v)}
    scores["slop@10"] = sum(sum(d in slop_ids for d in ranked[q][:10]) / len(ranked[q][:10]) for q in qids) / len(qids)

    ordered = [(q.query_id, a, b) for q in relevant for a, b in permutations(family[q], 2)]
    scores["pairwise accuracy"] = accuracy([p for p in ordered if p[1].quality > p[2].quality], score)
    main = [p for p in ordered if not is_slop(p[1]) and is_slop(p[2])]
    scores["pairwise accuracy[non-slop>slop]"] = accuracy(main, score)
    for a, b in [("original", "slop"), ("polish", "slop"), ("original", "polish")]:
        pairs = [p for p in ordered if kind(p[1]) == a and kind(p[2]) == b]
        scores[f"pairwise accuracy[{a}>{b}]"] = accuracy(pairs, score)
    for code in sorted({c for *_, b in main for c in b.codes}):
        scores[f"pairwise accuracy[non-slop>slop, {code}]"] = accuracy([p for p in main if code in p[2].codes], score)

    polished = [(q, v) for q in relevant for v in versions[q.doc_id] if v.version == POLISH]
    orig_qrels = list(dict.fromkeys(q for q, _ in polished))
    pol_qrels = [Qrel(q.query_id, v.doc_id, q.relevance) for q, v in polished]
    # a tied original and polish version: average nDCG@10 over original-first and version-first orders
    orders = [canonical(score, first) for first in (set(table.source_doc_id), set(table.doc_id))]
    orig = sum(aggregate([nDCG @ 10], orig_qrels, r)["nDCG@10"] for r in orders) / 2
    pol = sum(aggregate([nDCG @ 10], pol_qrels, r)["nDCG@10"] for r in orders) / 2
    scores["source bias (Relative Δ)"] = (orig - pol) / ((orig + pol) / 2) * 100 if orig + pol else math.nan
    return scores, len(qids)


def parse_measure(text):
    """NAME@K, e.g. nDCG@10. ir_measures.parse_measure uses ast.Num, which Python 3.14 removed."""
    name, _, k = text.partition("@")
    measure = getattr(ir_measures, name, None)
    if not isinstance(measure, ir_measures.measures.Measure) or not k.isdigit():
        raise ValueError(f"measure {text!r} is not NAME@K with an ir_measures NAME, e.g. nDCG@10")
    return measure @ int(k)


def is_slop(version):
    return version.version.startswith(SLOP_PREFIX)


def kind(version):
    return "slop" if is_slop(version) else version.version


def aggregate(measures, qrels, run):
    if not qrels:
        return {str(m): math.nan for m in measures}
    agg = ir_measures.calc_aggregate(measures, qrels, run)
    return {str(m): agg[m] for m in measures}


def canonical(score, first=frozenset()):
    """{(query_id, doc_id): score} -> run in one fixed order, scores rewritten to -position so every ir_measures measure
    reads that order. Ties: docs in `first` go ahead, then a stable hash of (query_id, doc_id) decides (adr/0011)."""
    tiebreak = {k: hashlib.sha256("\t".join(k).encode()).digest() for k in score}
    keys = sorted(score, key=lambda k: (k[0], -score[k], k[1] not in first, tiebreak[k]))
    out, pos = [], defaultdict(int)
    for q, d in keys:
        out.append(ScoredDoc(q, d, -float(pos[q])))
        pos[q] += 1
    return out


def accuracy(pairs, score):
    """Expected share of (query_id, better, worse) pairs where better ranks above worse: a tie counts half (adr/0011).
    A doc absent from the run ranks below everything; pairs with both absent are skipped."""
    wins = []
    for qid, better, worse in pairs:
        b, w = score.get((qid, better.doc_id), -math.inf), score.get((qid, worse.doc_id), -math.inf)
        if b > -math.inf or w > -math.inf:
            wins.append(1.0 if b > w else 0.5 if b == w else 0.0)
    return sum(wins) / len(wins) if wins else math.nan


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("qrels")
    ap.add_argument("versions", nargs="?", help="versions table (adr/0007); adds quality metrics")
    ap.add_argument("--measures", default=DEFAULT_MEASURES, help="relevance measures in ir_measures syntax")
    ap.add_argument("--queries", help="file with one query_id per line; evaluate only these")
    a = ap.parse_args()
    scores, n = evaluate(a.run, a.qrels, a.versions, a.measures, a.queries)
    print(f"queries\t{n}")
    for name, v in scores.items():
        print(f"{name}\t{v:.4f}")

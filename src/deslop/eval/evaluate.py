"""Relevance metrics of one ranking run against TREC qrels (run format: adr/0006).
Run: uv run python -m deslop.eval.evaluate <run> <qrels>
- averaged over the run's queries that have qrels, so a run over the first N queries is scored on those N.
- order within a query comes from the score column (trec_eval ignores the rank column).
"""
import sys

import ir_measures
from ir_measures import R, RR, nDCG

MEASURES = {"nDCG@10": nDCG @ 10, "MRR@10": RR @ 10, "Recall@100": R @ 100}


def evaluate(run_path, qrels_path):
    """Return (metric name -> mean over queries, number of queries scored)."""
    run = list(ir_measures.read_trec_run(str(run_path)))
    run_qids = {d.query_id for d in run}
    # ir_measures scores qrels queries missing from the run as 0; a run over a query subset must not be penalized
    qrels = [q for q in ir_measures.read_trec_qrels(str(qrels_path)) if q.query_id in run_qids]
    n = len({q.query_id for q in qrels})
    if n == 0:
        raise ValueError(f"no query_id in {run_path} appears in {qrels_path}")
    agg = ir_measures.calc_aggregate(MEASURES.values(), qrels, run)
    return {name: agg[m] for name, m in MEASURES.items()}, n


if __name__ == "__main__":
    scores, n = evaluate(*sys.argv[1:3])
    print(f"queries\t{n}")
    for name, v in scores.items():
        print(f"{name}\t{v:.4f}")

"""How much runs differ from a base run on the same queries, with 95% confidence intervals.
Run: uv run python -m deslop.eval.compare <base run> <run> [<run> ...] --qrels Q --versions V [--queries F]
- measures (adr/0007, adr/0013), each run - base: MAIN_PAIRS, nDCG@10 and PLUS_ONE as deslop.eval.evaluate defines them.
- interval: paired bootstrap over queries; every run is resampled with the same queries.
- prints a Markdown table, one row per run.
"""
import argparse
from itertools import product
from pathlib import Path

import ir_measures
import numpy as np
from ir_measures import nDCG

from deslop.eval.evaluate import (canonical, families, is_slop, load, load_versions, quality_qrels, relevance_qrels,
                                  win)

MAIN_PAIRS, PLUS_ONE = "pairwise accuracy[non-slop>slop]", "quality-biased nDCG@10 (+1)"
MEASURES = [MAIN_PAIRS, "nDCG@10", PLUS_ONE]
SAMPLES, SEED = 4000, 0


def per_query(run_path, qrels_path, versions_path, queries_path=None):
    """(query_ids, array of one row per query: pairs won, pairs compared, nDCG@10, quality-biased nDCG@10 (+1))."""
    score, qrels = load(run_path, qrels_path, queries_path)
    family = families([q for q in qrels if q.relevance > 0], load_versions(versions_path))
    run = canonical(score)
    relevance, quality = (
        {m.query_id: m.value for m in ir_measures.iter_calc([nDCG @ 10], q, run)}
        for q in (relevance_qrels(family), quality_qrels(family, plus=1)))
    wins = {q.query_id: [] for q in family}
    for q, members in family.items():
        pairs = product([m for m in members if not is_slop(m)], [m for m in members if is_slop(m)])
        wins[q.query_id] += [w for a, b in pairs if (w := win(score, q.query_id, a, b)) is not None]
    query_ids = sorted(wins)
    return query_ids, np.array([(sum(wins[q]), len(wins[q]), relevance.get(q, 0), quality.get(q, 0))
                                for q in query_ids], dtype=float)


def summarize(rows):
    """Per-query rows (..., query, column) -> the MEASURES over those queries (..., measure)."""
    won, compared, relevance, quality = np.moveaxis(rows, -1, 0)
    return np.stack([won.sum(-1) / compared.sum(-1), relevance.mean(-1), quality.mean(-1)], axis=-1)


def compare(rows, base):
    """(difference, low, high) of each of MEASURES, for per_query rows of the same queries."""
    sample = np.random.default_rng(SEED).integers(0, len(rows), (SAMPLES, len(rows)))
    low, high = np.percentile(summarize(rows[sample]) - summarize(base[sample]), [2.5, 97.5], axis=0)
    return list(zip(summarize(rows) - summarize(base), low, high))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("base")
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--qrels", required=True)
    ap.add_argument("--versions", required=True, help="versions table (adr/0007)")
    ap.add_argument("--queries", help="file with one query_id per line; compare only on these")
    a = ap.parse_args()
    query_ids, base = per_query(a.base, a.qrels, a.versions, a.queries)
    print(f"{len(query_ids)} queries, run - {Path(a.base).stem} [95% CI]\n")
    print(f"| run | {' | '.join(MEASURES)} |\n|---|{'---|' * len(MEASURES)}")
    for path in a.runs:
        ids, rows = per_query(path, a.qrels, a.versions, a.queries)
        if ids != query_ids:
            raise ValueError(f"{path} and {a.base} cover different queries")
        cells = (f"{d:+.3f} [{low:+.3f}, {high:+.3f}]" for d, low, high in compare(rows, base))
        print(f"| {Path(path).stem} | {' | '.join(cells)} |")

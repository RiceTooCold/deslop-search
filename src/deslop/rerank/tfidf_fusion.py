"""Method 2, simple version, step 2 (#36): the TF-IDF slop score (deslop.rerank.tfidf) joined to a relevance reranker.
Run: uv run python -m deslop.rerank.tfidf_fusion [--relevance NAME] [--kinds KIND ...] [--data DIR]
     (default qwen3, kw and nl, data/)
- relevance: the scores W4's reranker gave the candidates, <data>/runs/<relevance>-<kind>.run and -ctrl.run (adr/0008).
- fused score = z(relevance) + λ · z(slop score), each standardised within the query's candidates. λ = 0 is the
  reranker's own order.
- round k (adr/0012): λ is chosen on fold (k+1) mod 5, whose slop scores come from a model fitted on the three folds
  that are neither: the λ of LAMBDAS with the highest quality-biased nDCG@10 in the control setting, the smallest on
  a tie. Fold k's queries then get that λ and the slop scores of the model fitted on the four other folds.
- why that measure: it is adr/0007's measure of relevance and quality together. nDCG@10 counts a slop version as
  relevant, so it falls when a method moves one out of the top 10.
- writes <relevance>-tfidf-<kind>.run and -ctrl.run.
- prints the λ of each round, and for every λ of LAMBDAS the metrics over all queries when every round uses it: the
  trade-off the chosen λ sits on. In both, a query's slop scores come from the model that did not train on it.
"""
import argparse
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from deslop.eval.evaluate import evaluate
from deslop.eval.rerank import fill, read_run
from deslop.eval.retrieve import QUERIES, load_index, write_run
from deslop.rerank.candidates import load_candidates, save_run
from deslop.rerank.folds import FOLDS, load_folds, split
from deslop.rerank.tfidf import fit, load_dataset

LAMBDAS = (0.0, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 5.0)
TARGET = "quality-biased nDCG@10"
MEASURES = "nDCG@10 RR@10 R@20"
QRELS, VERSIONS = "queries/qrels_subset_1000.txt", "slop/versions.parquet"
SHOWN = ["nDCG@10", "RR@10", "R@20", "pairwise accuracy[non-slop>slop]", "source bias (Relative Δ)", TARGET, "slop@10"]


def zscore(x):
    x = np.asarray(x, dtype=float)
    sd = x.std()
    return (x - x.mean()) / sd if sd else np.zeros_like(x)


def fuse(relevance, quality, lam):
    """relevance: [(doc_id, score)] of one query's candidates; quality: doc_id -> score, higher is better.
    Returns [(doc_id, fused score)], best first; docs with equal fused scores keep relevance's order."""
    docs = [d for d, _ in relevance]
    fused = zscore([s for _, s in relevance]) + lam * zscore([quality[d] for d in docs])
    return sorted(zip(docs, fused.tolist()), key=lambda x: -x[1])


def choose(on_validation):
    """on_validation: λ -> the target measure. The best λ, the smallest on a tie."""
    return max(on_validation, key=lambda lam: (on_validation[lam], -lam))


def relevance_scores(data, name, kind, control):
    """query_id -> [(doc_id, score)]: what the reranker gave each candidate, in its order."""
    run = read_run(data / "runs" / f"{name}-{kind}{'-ctrl' if control else ''}.run")
    out = {}
    for q, cands in load_candidates(data, kind, control).items():
        wanted = {d for d, _ in cands}
        out[q] = [(d, s) for d, s in run[q] if d in wanted]
        if len(out[q]) != len(wanted):
            raise ValueError(f"{q}: {name}'s run lacks {sorted(wanted - {d for d, _ in out[q]})}")
    return out


def slop_scores(dataset, text, train, docs):
    """doc_id -> the score of a model fitted on the families of the train queries."""
    docs = sorted(docs)
    return dict(zip(docs, fit("tfidf", dataset, train).score([text[d] for d in docs])))


def measure(folder, data, ranked, first_stage):
    """adr/0007's metrics of query_id -> [(doc_id, score)], filled with the first stage as a saved run is."""
    rows = [fill(r, first_stage[q]) for q, r in ranked.items()]
    path = Path(folder) / "fused.run"
    write_run(path, "fused", list(ranked), [[d for d, _ in r] for r in rows], [[s for _, s in r] for r in rows])
    return evaluate(path, data / QRELS, data / VERSIONS, MEASURES)[0]


def main(relevance, data, kinds=("kw", "nl")):
    folds = load_folds(data)
    docs = load_index(data)
    text = dict(zip(docs.doc_id, docs.text))
    dataset = load_dataset(data)
    rel = {(kind, control): relevance_scores(data, relevance, kind, control)
           for kind in kinds for control in (False, True)}
    first_stage = {kind: {q: [d for d, _ in rows] for q, rows in read_run(data / "runs" / f"bm25-{kind}.run").items()}
                   for kind in kinds}

    def candidates(queries):
        return {d for scored in rel.values() for q in queries for d, _ in scored[q]}

    quality, tuning, validation = {}, {}, {}
    for k in range(FOLDS):
        train, test = split(folds, k)
        validation[k] = split(folds, (k + 1) % FOLDS)[1]
        held_out = set(validation[k])
        quality[k] = slop_scores(dataset, text, train, candidates(test))
        tuning[k] = slop_scores(dataset, text, [q for q in train if q not in held_out], candidates(validation[k]))

    report = {}
    with tempfile.TemporaryDirectory() as tmp:
        for kind in kinds:
            chosen = {}
            for k in range(FOLDS):
                chosen[k] = choose({lam: measure(tmp, data, {q: fuse(rel[kind, True][q], tuning[k], lam)
                                                              for q in validation[k]}, first_stage[kind])[TARGET]
                                    for lam in LAMBDAS})
            print(f"\n{relevance}-tfidf-{kind}: λ of rounds 0-{FOLDS - 1}: {[chosen[k] for k in range(FOLDS)]}")
            for control in (False, True):
                scored = rel[kind, control]
                rows = {f"λ = {lam:g}": measure(tmp, data, {q: fuse(r, quality[folds[q]], lam)
                                                            for q, r in scored.items()}, first_stage[kind])
                        for lam in LAMBDAS}
                ranked = {q: fuse(r, quality[folds[q]], chosen[folds[q]]) for q, r in scored.items()}
                path = save_run(data, f"{relevance}-tfidf", kind, ranked, control)
                rows["λ chosen per round"] = evaluate(path, data / QRELS, data / VERSIONS, MEASURES)[0]
                report[path.stem] = rows
                print(f"{len(ranked)} queries -> {path}")
                print(pd.DataFrame(rows).T[SHOWN].to_string(float_format=lambda x: f"{x:.4f}"))
    return report


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--relevance", default="qwen3", help="the reranker whose runs give the relevance scores")
    ap.add_argument("--kinds", nargs="+", choices=list(QUERIES), default=["kw", "nl"])
    ap.add_argument("--data", type=Path, default=Path("data"))
    a = ap.parse_args()
    main(a.relevance, a.data, tuple(a.kinds))

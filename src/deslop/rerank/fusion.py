"""W5 method 1 (#35), score fusion: rerank W4's candidates by relevance plus λ times a query-independent quality
score, both standardised within the query's candidates; λ is chosen in each round of adr/0012's cross validation.
Run: uv run python -m deslop.rerank.fusion <relevance> <quality> [--suffix S] [--tuning PATH] [--kinds KIND ...]
     [--data DIR]   (default kw and nl, data/)
     e.g. qwen3 fast-detectgpt | luna fast-detectgpt --suffix=-shuf3 | qwen3 length
     (--suffix needs the =: argparse reads a value starting with - as another option)
- relevance: the scores W4's reranker gave the candidates, <data>/runs/<relevance>-<kind>[-ctrl]<suffix>.run
  (adr/0008); candidates as deslop.rerank.candidates gives them (BM25's top 20, plus the family in the control setting).
- quality, higher is better:
  - length: minus the word count, so shorter is better.
  - a score file with one {"doc_id", "score"} object per line, as deslop.eval.quality writes; a bare name is
    <data>/quality/<name>.jsonl, e.g. fast-detectgpt, wqrm, qualt5.
  - per round (method 2): a path with {k}, the scores of the model that did not train on fold k, plus --tuning, a
    path with {k}, the scores of fold (k+1) mod 5 from the model fitted on the remaining three folds.
- fused score = z(relevance) + λ·z(quality), z within the query's candidates (0 when they all score the same);
  λ = 0 is the reranker's own order. LAMBDAS includes negative values: W4 found WQRM and Fast-DetectGPT score slop
  higher (#13), and the training folds, not a hand-set sign, decide which way a signal points.
- λ of round k: the highest quality-biased nDCG@10 in the control setting, the smallest |λ| on a tie (the measure
  of #42; nDCG@10 counts slop versions as relevant, so it falls whenever slop leaves the top 10), on
  - fixed quality (length, W4's signals): the round's 800 training queries (adr/0012);
  - per-round quality: fold (k+1) mod 5 with the --tuning scores.
  Fold k's queries are then ranked with that λ.
- writes, through save_run (adr/0012), <data>/runs/<method>-<kind>[-ctrl].run with method <relevance><suffix>-<quality
  name>, and <data>/w5/fusion/<run name>.tsv: one row per λ, the metrics over all queries when every round uses it
  (the relevance-quality trade-off; λ is not chosen from these rows), then the row of the λ chosen per round. Rows
  add the pairwise accuracy of original > slop and of polish > slop (#35) to adr/0007's metrics.
"""
import argparse
import json
import math
import tempfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

from deslop.eval.evaluate import accuracy, evaluate
from deslop.eval.rerank import fill, read_run
from deslop.eval.retrieve import QUERIES, write_run
from deslop.rerank.candidates import load_candidates, save_run
from deslop.rerank.folds import FOLDS, load_folds, split

POSITIVE = (0.1, 0.2, 0.3, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 5.0)  # #42's grid
LAMBDAS = tuple(sorted({0.0, *POSITIVE, *(-x for x in POSITIVE)}))
TARGET = "quality-biased nDCG@10"
MEASURES = "nDCG@10 RR@10 R@20"
QRELS, VERSIONS = "queries/qrels_subset_1000.txt", "slop/versions.parquet"
ORIGINAL, POLISH = "pairwise accuracy[original>slop]", "pairwise accuracy[polish>slop]"
SHOWN = ["nDCG@10", "RR@10", "R@20", "pairwise accuracy[non-slop>slop]", ORIGINAL, POLISH, "source bias (Relative Δ)",
         TARGET, "slop@10"]


def zscore(x):
    x = np.asarray(x, dtype=float)
    sd = x.std()
    return (x - x.mean()) / sd if sd > 0 else np.zeros_like(x)


def fuse(relevance, quality, lam):
    """relevance: [(doc_id, score)] of one query's candidates; quality: doc_id -> score, higher is better.
    Returns [(doc_id, fused score)], best first; docs with equal fused scores keep the order of `relevance`, which
    relevance_scores gives in load_candidates' order (BM25's). Ties count half in the evaluation anyway (adr/0011)."""
    docs = [d for d, _ in relevance]
    fused = zscore([s for _, s in relevance]) + lam * zscore([quality[d] for d in docs])
    return sorted(zip(docs, fused.tolist()), key=lambda x: -x[1])


def choose(on_tuning):
    """on_tuning: λ -> the target measure. The best λ; on a tie the smallest |λ|, then the smaller λ."""
    return min(on_tuning, key=lambda lam: (-on_tuning[lam] if not math.isnan(on_tuning[lam]) else math.inf,
                                           abs(lam), lam))


def relevance_scores(data, name, kind, control, suffix=""):
    """query_id -> [(doc_id, score)]: what the reranker gave each candidate."""
    path = data / "runs" / f"{name}-{kind}{'-ctrl' if control else ''}{suffix}.run"
    run = read_run(path)
    out = {}
    for q, cands in load_candidates(data, kind, control).items():
        if q not in run:
            continue
        scored = dict(run[q])
        if missing := [d for d, _ in cands if d not in scored]:
            raise ValueError(f"{q}: {path.name} has no score for {missing}")
        out[q] = [(d, scored[d]) for d, _ in cands]
    return out


def read_scores(path):
    """doc_id -> score from a jsonl file of {"doc_id", "score", ...} objects (other fields ignored)."""
    out = {}
    with open(path) as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                out[r["doc_id"]] = float(r["score"])
    return out


def length_scores(data, docs):
    """doc_id -> minus the word count."""
    docs = sorted(docs)
    passages = pd.read_parquet(data / "corpus/passages.parquet", columns=["doc_id", "text"],
                               filters=[("doc_id", "in", docs)])
    versions = pd.read_parquet(data / VERSIONS, columns=["doc_id", "text"])
    texts = pd.concat([passages, versions[versions.doc_id.isin(docs)]])
    return {d: -float(len(t.split())) for d, t in zip(texts.doc_id, texts.text)}


def quality_scores(data, quality, docs, tuning=None):
    """(name, k -> doc_id -> score for fold k's queries, k -> doc_id -> score for round k's tuning or None)."""
    if quality == "length":
        scores = length_scores(data, docs)
        return "length", {k: scores for k in range(FOLDS)}, None
    path = Path(quality) if any(c in quality for c in "/\\.{") else data / "quality" / f"{quality}.jsonl"
    name = path.name.split(".")[0].replace("{k}", "").replace("-fold", "").strip("-_")
    if "{k}" not in str(path):
        if tuning:
            raise ValueError("--tuning is for per-round quality ({k} in the path)")
        scores = read_scores(path)
        return name, {k: scores for k in range(FOLDS)}, None
    if not tuning or "{k}" not in tuning:
        raise ValueError("per-round quality needs --tuning with {k}: λ must not be chosen on scores of a model that "
                         "trained on the same queries")
    return (name, {k: read_scores(str(path).replace("{k}", str(k))) for k in range(FOLDS)},
            {k: read_scores(tuning.replace("{k}", str(k))) for k in range(FOLDS)})


def check_coverage(scores, rel, queries, what):
    if missing := sorted({d for q in queries for d, _ in rel[q] if d not in scores}):
        raise ValueError(f"{what} has no score for {len(missing)} candidates, e.g. {missing[:3]}")


def split_pairwise(run, data):
    """The pairwise accuracy of original > slop and of polish > slop: the pairs of
    pairwise accuracy[non-slop>slop] split by the better doc, scored by deslop.eval.evaluate's own accuracy() so
    ties and missing docs follow its rules (adr/0007, 0011). run: query_id -> [(doc_id, score)]; the qrels give each
    query's source passage. Not part of deslop.eval.evaluate; #39 may move it there."""
    versions = pd.read_parquet(data / VERSIONS, columns=["doc_id", "source_doc_id", "version"])
    by_source = {}
    for v in versions.itertuples(index=False):
        by_source.setdefault(v.source_doc_id, []).append(v)
    sources = {}
    for line in (data / QRELS).read_text().splitlines():
        q, _, d, rel = line.split()
        if int(rel) > 0:
            sources.setdefault(q, []).append(d)
    pairs = {ORIGINAL: [], POLISH: []}
    score = {}
    for q, rows in run.items():
        score.update(((q, d), s) for d, s in rows)
        for s in sources.get(q, []):
            fam = by_source.get(s, [])
            for slop in (v.doc_id for v in fam if v.version.startswith("slop_")):
                for key, better in [(ORIGINAL, s)] + [(POLISH, v.doc_id) for v in fam if v.version == "polish"]:
                    pairs[key].append((q, SimpleNamespace(doc_id=better), SimpleNamespace(doc_id=slop)))
    return {k: accuracy(v, score) for k, v in pairs.items()}


def measure(folder, data, ranked, first_stage):
    """adr/0007's metrics plus split_pairwise of query_id -> [(doc_id, score)], filled with the first stage as a
    saved run is."""
    rows = {q: fill(r, first_stage[q]) for q, r in ranked.items()}
    path = Path(folder) / "fused.run"
    write_run(path, "fused", list(rows), [[d for d, _ in r] for r in rows.values()],
              [[s for _, s in r] for r in rows.values()])
    return {**evaluate(path, data / QRELS, data / VERSIONS, MEASURES)[0], **split_pairwise(rows, data)}


def main(relevance, quality, data, kinds=("kw", "nl"), suffix="", tuning=None, lambdas=LAMBDAS):
    lambdas = tuple(sorted({0.0, *lambdas}))
    folds = load_folds(data)
    rel = {(kind, control): relevance_scores(data, relevance, kind, control, suffix)
           for kind in kinds for control in (False, True)}
    for (kind, control), scored in rel.items():
        if missing := [q for q in folds if q not in scored]:
            raise ValueError(f"{relevance}-{kind}{'-ctrl' if control else ''}{suffix}.run lacks {len(missing)} "
                             f"queries of the folds, e.g. {missing[:3]}")
    docs = {d for scored in rel.values() for q in folds for d, _ in scored[q]}
    name, per_round, tuning_scores = quality_scores(data, quality, docs, tuning)
    method = f"{relevance}{suffix}-{name}"
    first_stage = {kind: {q: [d for d, _ in rows] for q, rows in read_run(data / "runs" / f"bm25-{kind}.run").items()}
                   for kind in kinds}
    tuning_queries = {}
    for k in range(FOLDS):
        train, test = split(folds, k)
        tuning_queries[k] = split(folds, (k + 1) % FOLDS)[1] if tuning_scores else train
        for scored in rel.values():
            check_coverage(per_round[k], scored, test, f"quality for fold {k}")
            if tuning_scores:
                check_coverage(tuning_scores[k], scored, tuning_queries[k], f"--tuning for round {k}")
    tuning_scores = tuning_scores or per_round

    out = data / "w5/fusion"
    out.mkdir(parents=True, exist_ok=True)
    report = {}
    with tempfile.TemporaryDirectory() as tmp:
        for kind in kinds:
            ctrl = rel[kind, True]
            chosen = {}
            for k in range(FOLDS):
                on_tuning = {lam: measure(tmp, data, {q: fuse(ctrl[q], tuning_scores[k], lam)
                                                      for q in tuning_queries[k]}, first_stage[kind])[TARGET]
                             for lam in lambdas}
                chosen[k] = choose(on_tuning)
                print(f"{method}-{kind} round {k}: λ = {chosen[k]:g} ({TARGET} {on_tuning[chosen[k]]:.4f} on "
                      f"{len(tuning_queries[k])} tuning queries)", flush=True)
            print(f"\n{method}-{kind}: λ of rounds 0-{FOLDS - 1}: {[chosen[k] for k in range(FOLDS)]}", flush=True)
            for control in (False, True):
                scored = rel[kind, control]
                print(f"{method}-{kind}{'-ctrl' if control else ''}: scoring {len(lambdas)} λ on all queries", flush=True)
                rows = {f"λ = {lam:g}": measure(tmp, data, {q: fuse(scored[q], per_round[folds[q]], lam)
                                                            for q in folds}, first_stage[kind])
                        for lam in lambdas}
                ranked = {q: fuse(scored[q], per_round[folds[q]], chosen[folds[q]]) for q in folds}
                path = save_run(data, method, kind, ranked, control)
                rows["λ chosen per round"] = {**evaluate(path, data / QRELS, data / VERSIONS, MEASURES)[0],
                                              **split_pairwise(read_run(path), data)}
                table = pd.DataFrame(rows).T[SHOWN]
                table.to_csv(out / f"{path.stem}.tsv", sep="\t", float_format="%.4f", index_label="λ")
                report[path.stem] = table
                print(f"{len(ranked)} queries -> {path}")
                print(table.loc[["λ = 0", "λ chosen per round"]].to_string(float_format=lambda x: f"{x:.4f}"))
    return report


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("relevance", help="the reranker whose runs give the relevance scores, e.g. qwen3, luna")
    ap.add_argument("quality", help="length, a name in <data>/quality/ (e.g. fast-detectgpt), or a .jsonl path "
                                    "({k} for one file per round)")
    ap.add_argument("--suffix", default="", help="after the kind and -ctrl in the relevance run's name; write --suffix=-shuf3, with the =")
    ap.add_argument("--tuning", help="per-round quality only: path with {k} to round k's scores of fold (k+1) mod 5")
    ap.add_argument("--kinds", nargs="+", choices=list(QUERIES), default=["kw", "nl"])
    ap.add_argument("--lambdas", type=float, nargs="+", default=LAMBDAS)
    ap.add_argument("--data", type=Path, default=Path("data"))
    a = ap.parse_args()
    main(a.relevance, a.quality, a.data, tuple(a.kinds), a.suffix, a.tuning, a.lambdas)

"""Method 2, simple version (#36): a slop score from the text alone, unigram TF-IDF + logistic regression.
Run: uv run python -m deslop.rerank.tfidf [--data DIR]   (default data/), then join it to a relevance reranker:
     uv run python -m deslop.rerank.fusion luna "data/quality/tfidf-fold{k}.jsonl" \
         --tuning "data/quality/tfidf-fold{k}-tuning.jsonl" --suffix=-shuf3
- round k (adr/0012): fit on the training queries' families in <data>/slop/dataset.parquet, slop_* versions against
  the rest; score the control candidates of fold k's queries. Vocabulary, IDF and weights come from the training
  folds only; the settings below are fixed, not tuned.
- writes, higher is better, one line per candidate in deslop.eval.quality's format:
  - <data>/quality/tfidf-fold<k>.jsonl: fold k's queries;
  - <data>/quality/tfidf-fold<k>-tuning.jsonl, for choosing λ: the queries of fold (k+1) mod 5, scored by a model
    fitted on the three folds that are neither;
  - <data>/runs/tfidf-<kind>-ctrl.run: the control candidates ranked by the score alone (adr/0008).
- controls and diagnostics: deslop.rerank.tfidf_check.
"""
import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from deslop.eval.evaluate import SLOP_PREFIX
from deslop.eval.retrieve import QUERIES, load_index
from deslop.rerank.candidates import load_candidates, save_run
from deslop.rerank.folds import FOLDS, load_folds, split

MIN_DF = 3  # a word counts when at least this many training passages have it
C = 1.0


class Tfidf:
    """score = minus the log-odds of slop, from lowercased unigrams with sublinear TF."""

    def __init__(self, max_features=None):
        self.vectorizer = TfidfVectorizer(lowercase=True, min_df=MIN_DF, sublinear_tf=True, max_features=max_features)

    def features(self, texts):
        return self.vectorizer.transform(texts)

    def fit(self, texts, slop):
        self.vectorizer.fit(texts)
        self.model = LogisticRegression(C=C, max_iter=1000).fit(self.features(texts), slop)
        return self

    def score(self, texts):
        return -self.model.decision_function(self.features(texts))


def load_dataset(data):
    d = pd.read_parquet(data / "slop/dataset.parquet",
                        columns=["doc_id", "source_doc_id", "query_id", "version", "text"])
    d["slop"] = d.version.str.startswith(SLOP_PREFIX)
    return d


def load_texts(data):
    docs = load_index(data)
    return dict(zip(docs.doc_id, docs.text))


def fit(scorer, dataset, queries):
    """The scorer fitted on the families of these queries."""
    rows = dataset[dataset.query_id.isin(queries)]
    return scorer.fit(rows.text.tolist(), rows.slop.to_numpy())


def write_scores(path, scores, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        for d, s in scores.items():
            f.write(json.dumps({"doc_id": d, "sha256": hashlib.sha256(text[d].encode()).hexdigest(),
                                "score": float(s)}) + "\n")


def cross_validate(name, new_scorer, data, dataset, text, kinds=tuple(QUERIES)):
    """Writes the score files and runs of one method. text: doc_id -> the text to score.
    Returns doc_id -> score of each round's test candidates."""
    folds = load_folds(data)
    cands = {kind: load_candidates(data, kind, control=True) for kind in kinds}

    def score(train, queries):
        ids = list(dict.fromkeys(d for by_query in cands.values() for q in queries for d, _ in by_query[q]))
        return dict(zip(ids, fit(new_scorer(), dataset, train).score([text[d] for d in ids])))

    rounds = []
    for k in range(FOLDS):
        train, test = split(folds, k)
        tuning = split(folds, (k + 1) % FOLDS)[1]
        rounds.append(score(train, test))
        write_scores(data / "quality" / f"{name}-fold{k}.jsonl", rounds[k], text)
        write_scores(data / "quality" / f"{name}-fold{k}-tuning.jsonl", score(set(train) - set(tuning), tuning), text)
    for kind in kinds:
        ranked = {q: sorted(((d, rounds[k][d]) for d, _ in cands[kind][q]), key=lambda x: -x[1])
                  for k in range(FOLDS) for q in split(folds, k)[1]}
        print(f"{name}: {len(ranked)} queries -> {save_run(data, name, kind, ranked, control=True)}", flush=True)
    return rounds


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=Path("data"))
    a = ap.parse_args()
    cross_validate("tfidf", Tfidf, a.data, load_dataset(a.data), load_texts(a.data))

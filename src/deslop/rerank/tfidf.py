"""Method 2, simple version (#36): a slop score from the text alone, unigram TF-IDF + logistic regression.
Run: uv run python -m deslop.rerank.tfidf [variant ...] [--explain] [--data DIR]   (default every variant, data/)
- round k (adr/0012): fit on the families of the training queries, <data>/slop/dataset.parquet, where slop_* versions
  are slop and everything else is not; then score the control candidates of fold k's queries.
- vocabulary, IDF and weights come from the training folds only, and the settings below are fixed: they are not
  tuned on the test folds.
- per variant and fold: <data>/quality/<variant>-fold<k>.jsonl, one line per candidate of that fold's queries
  (doc_id, sha256 of the text, score; higher is better: deslop.eval.quality's format).
- per variant and kind of query: <data>/runs/<variant>-<kind>-ctrl.run, the control candidates ranked by the score
  alone, as the W4 quality signals are (adr/0008).
- variants: tfidf is the method. The others are controls: length ranks shorter passages first; tfidf-top300 keeps the
  300 most frequent words of the training folds; tfidf-drop<n> fits, removes the n words with the largest weights
  towards slop, and fits again.
- prints, per variant: how often the score orders a family's members correctly (a tie counts half), the AUC of
  slop against non-slop over each test fold's family members, and how many of the other candidates (ordinary
  Wikipedia passages) score as low as slop.
- --explain (tfidf only): the words with the largest weights, and how much of the gap between a slop version and
  its original closes when the edits of one slop code are put back (<data>/slop/slop_spans.parquet).
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from deslop.corpus.normalize import WORD_RE
from deslop.eval.evaluate import SLOP_PREFIX
from deslop.eval.retrieve import QUERIES, load_index
from deslop.rerank.candidates import load_candidates, save_run
from deslop.rerank.folds import FOLDS, load_folds, split
from deslop.slop.prompts import CODES

MIN_DF = 3  # a word counts when at least this many training passages have it
C = 1.0
CAUGHT = 0.9  # the share of test slop a threshold must catch when counting false alarms


class Tfidf:
    """score = minus the log-odds of slop, from lowercased unigrams with sublinear TF."""

    def __init__(self, max_features=None, drop=0):
        self.max_features, self.drop = max_features, drop

    def fit(self, texts, slop):
        self.vectorizer = TfidfVectorizer(lowercase=True, min_df=MIN_DF, sublinear_tf=True,
                                          max_features=self.max_features)
        x = self.vectorizer.fit_transform(texts)
        self.keep = np.arange(x.shape[1])
        self.model = LogisticRegression(C=C, max_iter=1000).fit(x, slop)
        if self.drop:
            self.keep = np.sort(np.argsort(self.model.coef_[0])[:-self.drop])
            self.model = LogisticRegression(C=C, max_iter=1000).fit(x[:, self.keep], slop)
        return self

    def score(self, texts):
        return -self.model.decision_function(self.vectorizer.transform(texts)[:, self.keep])

    def weights(self):
        """word -> weight, positive towards slop."""
        return dict(zip(self.vectorizer.get_feature_names_out()[self.keep], self.model.coef_[0]))


class Length:
    """score = minus the word count: no training."""

    def fit(self, texts, slop):
        return self

    def score(self, texts):
        return np.array([-float(len(WORD_RE.findall(t))) for t in texts])


VARIANTS = {
    "tfidf": Tfidf,
    "length": Length,
    "tfidf-top300": lambda: Tfidf(max_features=300),
    "tfidf-drop10": lambda: Tfidf(drop=10),
    "tfidf-drop100": lambda: Tfidf(drop=100),
    "tfidf-drop1000": lambda: Tfidf(drop=1000),
}


def load_dataset(data):
    d = pd.read_parquet(data / "slop/dataset.parquet",
                        columns=["doc_id", "source_doc_id", "query_id", "version", "text"])
    d["slop"] = d.version.str.startswith(SLOP_PREFIX)
    return d


def fit(variant, dataset, train):
    rows = dataset[dataset.query_id.isin(train)]
    return VARIANTS[variant]().fit(rows.text.tolist(), rows.slop.to_numpy())


def write_scores(path, scores, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        for d, s in scores.items():
            f.write(json.dumps({"doc_id": d, "sha256": hashlib.sha256(text[d].encode()).hexdigest(),
                                "score": float(s)}) + "\n")


def win_rate(better, worse):
    """Share of pairs where better scores above worse; a tie counts half (adr/0011)."""
    better, worse = np.asarray(better), np.asarray(worse)
    return float(np.mean(better > worse) + np.mean(better == worse) / 2)


def within_family(dataset, scores):
    """scores: doc_id -> score. Win rates between the versions of a family, over the families scored."""
    s = dataset[dataset.doc_id.isin(scores)].assign(score=lambda d: d.doc_id.map(scores))
    s = s.pivot(index="source_doc_id", columns="version", values="score")
    slop = [v for v in s.columns if v.startswith(SLOP_PREFIX)]
    out = {f"{good} > slop": win_rate(np.repeat(s[good].to_numpy(), len(slop)), s[slop].to_numpy().ravel())
           for good in ("original", "polish")}
    out["original > polish"] = win_rate(s.original, s.polish)
    return out


def main(variants, data, kinds=tuple(QUERIES), explain=False):
    if unknown := [v for v in variants if v not in VARIANTS]:
        raise ValueError(f"unknown variants {unknown}; use some of {list(VARIANTS)}")
    folds = load_folds(data)
    docs = load_index(data)
    text = dict(zip(docs.doc_id, docs.text))
    dataset = load_dataset(data)
    slop = dict(zip(dataset.doc_id, dataset.slop))
    cands = {kind: load_candidates(data, kind, control=True) for kind in kinds}
    report = {}
    for variant in variants:
        ranked, family_scores, auc, alarms_family, alarms_other = {kind: {} for kind in kinds}, {}, [], [], []
        for k in range(FOLDS):
            train, test = split(folds, k)
            scorer = fit(variant, dataset, train)
            ids = list(dict.fromkeys(d for kind in kinds for q in test for d, _ in cands[kind][q]))
            scores = dict(zip(ids, scorer.score([text[d] for d in ids])))
            write_scores(data / "quality" / f"{variant}-fold{k}.jsonl", scores, text)
            for kind in kinds:
                for q in test:
                    ranked[kind][q] = sorted(((d, scores[d]) for d, _ in cands[kind][q]), key=lambda x: -x[1])
            members = dataset.doc_id[dataset.query_id.isin(test)]
            family_scores.update({d: scores[d] for d in members})
            bad = np.array([scores[d] for d in members if slop[d]])
            good = np.array([scores[d] for d in members if not slop[d]])
            other = np.array([s for d, s in scores.items() if d not in slop])
            auc.append(roc_auc_score([0] * len(bad) + [1] * len(good), np.r_[bad, good]))
            threshold = np.quantile(bad, CAUGHT)  # CAUGHT of this fold's slop scores at or below it
            alarms_family.append(np.mean(good <= threshold))
            alarms_other.append(np.mean(other <= threshold))
        for kind in kinds:
            path = save_run(data, variant, kind, ranked[kind], control=True)
            print(f"{variant}: {len(ranked[kind])} queries -> {path}", flush=True)
        report[variant] = {**within_family(dataset, family_scores), "AUC": np.mean(auc),
                           "AUC min": min(auc), "AUC max": max(auc),
                           f"false alarms at {CAUGHT:.0%} caught, family non-slop": np.mean(alarms_family),
                           f"false alarms at {CAUGHT:.0%} caught, other candidates": np.mean(alarms_other)}
    print(pd.DataFrame(report).T.to_string(float_format=lambda x: f"{x:.3f}"))
    if explain:
        explain_tfidf(data, dataset, folds)
    return report


def revert(text, spans, code=None):
    """A slop version with the edits of one slop code (every code when None) put back to the source wording.
    Returns the text and how many edits were put back; pure deletions have no text to find and stay."""
    n = 0
    for s in spans:
        if (code is None or code in s.codes) and s.text and s.text in text:
            text = text.replace(s.text, s.source_text, 1)
            n += 1
    return text, n


def explain_tfidf(data, dataset, folds, top=25):
    weights = pd.Series(fit("tfidf", dataset, list(folds)).weights()).sort_values()
    print(f"\nfit on all {dataset.query_id.nunique()} families, {len(weights)} words")
    print("towards slop:", ", ".join(f"{w} {v:.2f}" for w, v in weights[::-1][:top].items()))
    print("towards non-slop:", ", ".join(f"{w} {v:.2f}" for w, v in weights[:top].items()))

    spans = pd.read_parquet(data / "slop/slop_spans.parquet", columns=["doc_id", "text", "codes", "source_text"])
    spans["source_text"] = spans.source_text.fillna("")  # an inserted span has no source wording
    spans = {d: list(g.itertuples(index=False)) for d, g in spans.groupby("doc_id")}
    original = dict(zip(dataset.doc_id[dataset.version == "original"], dataset.text[dataset.version == "original"]))
    closed, gap, edits = dict.fromkeys([*CODES, "all codes"], 0.0), 0.0, dict.fromkeys([*CODES, "all codes"], 0)
    for k in range(FOLDS):
        train, test = split(folds, k)
        scorer = fit("tfidf", dataset, train)
        rows = dataset[dataset.query_id.isin(test) & dataset.slop]
        base = scorer.score(rows.text.tolist())
        gap += float(np.sum(scorer.score([original[s] for s in rows.source_doc_id]) - base))
        for name in closed:
            put_back = [revert(t, spans.get(d, []), None if name == "all codes" else name)
                        for d, t in zip(rows.doc_id, rows.text)]
            closed[name] += float(np.sum(scorer.score([t for t, _ in put_back]) - base))
            edits[name] += sum(n for _, n in put_back)
    print("\nshare of the original-slop score gap closed by putting one code's edits back (out-of-fold):")
    for name in closed:
        print(f"  {name}: {closed[name] / gap:.3f} ({edits[name]} edits)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("variants", nargs="*", default=list(VARIANTS), help=f"some of {list(VARIANTS)}")
    ap.add_argument("--explain", action="store_true", help="largest weights and the contribution of each slop code")
    ap.add_argument("--data", type=Path, default=Path("data"))
    a = ap.parse_args()
    main(a.variants, a.data, explain=a.explain)

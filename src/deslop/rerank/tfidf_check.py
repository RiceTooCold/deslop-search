"""Checks of #36's slop score: what it relies on, against simpler scores and with parts of the signal removed.
Run: uv run python -m deslop.rerank.tfidf_check [variant ...] [--data DIR]   (default every variant, data/)
- variants, each written and evaluated like deslop.rerank.tfidf itself (<data>/quality/<variant>-fold<k>*.jsonl,
  <data>/runs/<variant>-<kind>-ctrl.run):
  - tfidf: the method;
  - length: shorter passages first, no training;
  - tfidf-top300: only the 300 most frequent words of the training folds;
  - tfidf-drop<n>: fits, removes the n words with the largest weights towards slop, fits again;
  - <variant>-noex: trained and scored on slop versions without the wording the slop prompt handed out: every edit
    in <data>/slop/slop_spans.parquet that holds an example phrase of the prompt is put back to the source wording.
    The doc_ids stay; the sha256 in the score files is of the text that was scored.
- prints what deslop.eval.evaluate does not have, averaged over the test folds: the AUC of slop against non-slop
  across families, and the share of ordinary passages (in no family) that score as low as slop.
- then, for tfidf: the words with the largest weights, with and without the prompt's examples, and the share of the
  original-slop score gap that closes when the edits of one slop code are put back.
"""
import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from deslop.corpus.normalize import WORD_RE
from deslop.eval.retrieve import QUERIES
from deslop.rerank.folds import FOLDS, load_folds, split
from deslop.rerank.tfidf import Tfidf, cross_validate, fit, load_dataset, load_texts
from deslop.slop.prompts import CODES

CAUGHT = 0.9  # the share of test slop a threshold must catch when counting false alarms
# the phrases deslop.slop.prompts quotes as examples of an edit; "X, a Y at Z, found that" is left out: 5 edits use it
PROMPT_EXAMPLES = re.compile(r"\btherefore\b|\bwidely\s+regarded\b|\buniversally\b"
                             r"|\baccording to\b[^.]{0,40}\bhistorian\b|\bhistorian\b[^.]{0,60}\buniversity\b", re.I)


class Length:
    """score = minus the word count: no training."""

    def fit(self, texts, slop):
        return self

    def score(self, texts):
        return np.array([-float(len(WORD_RE.findall(t))) for t in texts])


class TfidfDrop(Tfidf):
    """Tfidf fitted again without the n words that point most to slop."""

    def __init__(self, n):
        super().__init__()
        self.n, self.keep = n, slice(None)

    def features(self, texts):
        return super().features(texts)[:, self.keep]

    def fit(self, texts, slop):
        weights = super().fit(texts, slop).model.coef_[0]
        self.keep = np.sort(np.argsort(weights)[:-self.n])
        self.model.fit(self.features(texts), slop)
        return self


SCORERS = {
    "tfidf": Tfidf,
    "length": Length,
    "tfidf-top300": lambda: Tfidf(max_features=300),
    "tfidf-drop10": lambda: TfidfDrop(10),
    "tfidf-drop100": lambda: TfidfDrop(100),
    "tfidf-drop1000": lambda: TfidfDrop(1000),
}
NO_EXAMPLES = "-noex"
VARIANTS = [*SCORERS, *(v + NO_EXAMPLES for v in ("tfidf", "length", "tfidf-drop10"))]


def revert(text, spans, chosen=lambda span: True):
    """A slop version with the chosen edits put back to the source wording. Returns the text and how many edits
    were put back; pure deletions have no text to find and stay."""
    n = 0
    for s in spans:
        if chosen(s) and s.text and s.text in text:
            text = text.replace(s.text, s.source_text, 1)
            n += 1
    return text, n


def load_spans(data):
    """doc_id of a slop version -> its recorded edits."""
    spans = pd.read_parquet(data / "slop/slop_spans.parquet", columns=["doc_id", "text", "codes", "source_text"])
    spans["source_text"] = spans.source_text.fillna("")  # an inserted span has no source wording
    return {d: list(g.itertuples(index=False)) for d, g in spans.groupby("doc_id")}


def without_examples(dataset, spans):
    """The dataset with every edit that holds an example phrase of the slop prompt put back."""
    text = [revert(r.text, spans.get(r.doc_id, []), lambda s: bool(PROMPT_EXAMPLES.search(s.text)))[0]
            if r.slop else r.text for r in dataset.itertuples()]
    return dataset.assign(text=text)


def diagnose(dataset, rounds, folds):
    """rounds: doc_id -> score of each round's test candidates."""
    in_family = set(dataset.doc_id)
    auc, alarms = [], []
    for k, scores in enumerate(rounds):
        family = dataset[dataset.query_id.isin(split(folds, k)[1])]
        score = family.doc_id.map(scores)
        auc.append(roc_auc_score(~family.slop, score))
        ordinary = np.array([s for d, s in scores.items() if d not in in_family])
        alarms.append(np.mean(ordinary <= np.quantile(score[family.slop], CAUGHT)))
    return {"cross-family AUC": np.mean(auc),
            f"ordinary passages flagged at {CAUGHT:.0%} slop caught": np.mean(alarms)}


def main(variants, data, kinds=tuple(QUERIES)):
    if unknown := [v for v in variants if v.removesuffix(NO_EXAMPLES) not in SCORERS]:
        raise ValueError(f"unknown variants {unknown}; use some of {list(SCORERS)}, with or without {NO_EXAMPLES}")
    folds, dataset, text = load_folds(data), load_dataset(data), load_texts(data)
    plain = without_examples(dataset, load_spans(data))
    report = {}
    for variant in variants:
        d = plain if variant.endswith(NO_EXAMPLES) else dataset
        rounds = cross_validate(variant, SCORERS[variant.removesuffix(NO_EXAMPLES)], data, d,
                                text | dict(zip(d.doc_id, d.text)), kinds)
        report[variant] = diagnose(d, rounds, folds)
    return pd.DataFrame(report).T


def top_words(dataset, n=25):
    """The words with the largest weights towards slop and towards non-slop, fitted on every family."""
    scorer = fit(Tfidf(), dataset, set(dataset.query_id))
    weights = pd.Series(scorer.model.coef_[0], scorer.vectorizer.get_feature_names_out()).sort_values()
    return weights[::-1][:n], weights[:n]


def gap_closed(dataset, spans, folds):
    """Slop code -> the share of the original-slop score gap closed by putting its edits back, out of fold."""
    original = dataset[dataset.version == "original"].set_index("doc_id").text
    chosen = {code: lambda s, code=code: code in s.codes for code in CODES} | {"all codes": lambda s: True}
    closed, gap = dict.fromkeys(chosen, 0.0), 0.0
    for k in range(FOLDS):
        train, test = split(folds, k)
        scorer = fit(Tfidf(), dataset, train)
        slop = dataset[dataset.query_id.isin(test) & dataset.slop]
        base = scorer.score(slop.text).sum()
        gap += scorer.score(original[slop.source_doc_id]).sum() - base
        for name, choose in chosen.items():
            put_back = [revert(t, spans.get(d, []), choose)[0] for d, t in zip(slop.doc_id, slop.text)]
            closed[name] += scorer.score(put_back).sum() - base
    return pd.Series(closed) / gap


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("variants", nargs="*", default=VARIANTS, help=f"some of {list(SCORERS)}, with or without {NO_EXAMPLES}")
    ap.add_argument("--data", type=Path, default=Path("data"))
    a = ap.parse_args()
    print(main(a.variants, a.data).to_string(float_format="{:.3f}".format))
    dataset, spans = load_dataset(a.data), load_spans(a.data)
    for title, d in (("", dataset), (" without the prompt's examples", without_examples(dataset, spans))):
        for side, words in zip(("slop", "non-slop"), top_words(d)):
            print(f"\ntowards {side}{title}:", ", ".join(f"{w} {v:.2f}" for w, v in words.items()))
    print("\nshare of the original-slop score gap closed by putting one code's edits back:")
    print(gap_closed(dataset, spans, load_folds(a.data)).to_string(float_format="{:.3f}".format))

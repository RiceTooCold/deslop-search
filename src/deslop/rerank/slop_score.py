"""What the slop scores of method 2 share (deslop.rerank.tfidf, deslop.rerank.encoder and their checks): the labelled
families, slop versions with chosen edits put back, and score files.
- score file: one {"doc_id", "sha256" of the text scored, "score"} object per line, higher is better, the format of
  deslop.eval.quality; deslop.rerank.fusion reads them.
"""
import hashlib
import json
import re

import pandas as pd

from deslop.eval.evaluate import SLOP_PREFIX

CAUGHT = 0.9  # the share of slop a threshold must catch when counting ordinary passages that score as low
# the phrases deslop.slop.prompts quotes as examples of an edit; "X, a Y at Z, found that" is left out: 5 edits use it
PROMPT_EXAMPLES = re.compile(r"\btherefore\b|\bwidely\s+regarded\b|\buniversally\b"
                             r"|\baccording to\b[^.]{0,40}\bhistorian\b|\bhistorian\b[^.]{0,60}\buniversity\b", re.I)


def load_dataset(data):
    d = pd.read_parquet(data / "slop/dataset.parquet",
                        columns=["doc_id", "source_doc_id", "query_id", "version", "text"])
    d["slop"] = d.version.str.startswith(SLOP_PREFIX)
    return d


def load_spans(data):
    """doc_id of a slop version -> its recorded edits."""
    spans = pd.read_parquet(data / "slop/slop_spans.parquet", columns=["doc_id", "text", "codes", "source_text"])
    spans["source_text"] = spans.source_text.fillna("")  # an inserted span has no source wording
    return {d: list(g.itertuples(index=False)) for d, g in spans.groupby("doc_id")}


def revert(text, spans, chosen=lambda span: True):
    """A slop version with the chosen edits put back to the source wording. Returns the text and how many edits
    were put back; pure deletions have no text to find and stay."""
    n = 0
    for s in spans:
        if chosen(s) and s.text and s.text in text:
            text = text.replace(s.text, s.source_text, 1)
            n += 1
    return text, n


def holds_example(span):
    return bool(PROMPT_EXAMPLES.search(span.text))


def without_examples(dataset, spans):
    """The dataset with every edit that holds an example phrase of the slop prompt put back, and how many were."""
    texts, counts = zip(*(revert(r.text, spans.get(r.doc_id, []), holds_example) if r.slop else (r.text, 0)
                          for r in dataset.itertuples()))
    return dataset.assign(text=texts), sum(counts)


def write_scores(path, scores, text):
    """scores: doc_id -> score; text: doc_id -> the text that was scored."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        for d, s in scores.items():
            f.write(json.dumps({"doc_id": d, "sha256": hashlib.sha256(text[d].encode()).hexdigest(),
                                "score": float(s)}) + "\n")


def read_scores(path):
    """doc_id -> score; fields other than doc_id and score are ignored."""
    with open(path) as f:
        return {r["doc_id"]: float(r["score"]) for r in map(json.loads, filter(str.strip, f))}

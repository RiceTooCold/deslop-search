"""Checks of #37's slop score with the trained weights, no retraining: how much each round's model relies on the
wording the slop prompt handed out (-noex, as in #36) and on each slop code.
Run: uv run python -m deslop.rerank.encoder_check [--max-tokens N] [--batch N] [--data DIR] [--models DIR]
     (default the 1,536-token models: encoder; --max-tokens 512 checks encoder-512)
- round k: <models>/<name>-fold<k>/ scores fold k's slop versions (the families it was tested on, adr/0012) after
  edits recorded in <data>/slop/slop_spans.parquet are put back to the source wording:
  - noex: every edit that holds an example phrase of the slop prompt (PROMPT_EXAMPLES, as #36 defines it);
  - one row per slop code: every edit of that code; all codes: every edit.
  Pure deletions have no text to find and stay. The non-slop members keep the scores in
  <data>/quality/<name>-fold<k>.jsonl, which the same model gave them.
- prints one row per variant over the five folds: edits put back, pairwise accuracy[non-slop>slop] (adr/0007) and the
  cross-family AUC (slop against non-slop over each test fold's family members, averaged over folds), both with the
  changed slop versions, and the share of the original−slop score gap that putting the edits back closes (0: no
  change, 1: the slop version now scores like its original).
- the models were trained on slop versions with these edits, so this measures what they rely on, not what they could
  learn without them; that takes training on the -noex texts: deslop.rerank.encoder --noex.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from deslop.eval.retrieve import device
from deslop.rerank.encoder import (MAX_TOKENS, PROMPT_EXAMPLES, Settings, accuracy, families, load_dataset,
                                   load_spans, read_scores, release_memory, revert, score_path, score_texts, win_rate)
from deslop.rerank.folds import FOLDS, load_folds
from deslop.slop.prompts import CODES

VARIANTS = {"noex": lambda span: bool(PROMPT_EXAMPLES.search(span.text)),
            **{code: lambda span, code=code: code in span.codes for code in CODES},
            "all codes": lambda span: True}


def load_trained(path):
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(path)
    model = AutoModelForSequenceClassification.from_pretrained(path, attn_implementation="sdpa", dtype="float32")
    return tokenizer, model.to(device())


def cross_family_auc(fams, scores):
    """Share of (non-slop, slop) pairs across all these families with the non-slop member above; a tie counts half."""
    good = [scores[f.doc_ids[i]] for f in fams for i in f.good]
    bad = [scores[f.doc_ids[i]] for f in fams for i in f.slop]
    return win_rate(np.repeat(good, len(bad)), np.tile(bad, len(good)))


def check_fold(fams, scores, slop_rows, spans, scorer):
    """variant -> (scores with the changed slop versions, edits put back) for one round. scorer: texts -> scores."""
    out = {}
    for variant, chosen in VARIANTS.items():
        reverted = [revert(t, spans.get(d, []), chosen) for d, t in zip(slop_rows.doc_id, slop_rows.text)]
        new = dict(zip(slop_rows.doc_id, scorer([t for t, _ in reverted])))
        out[variant] = (scores | new, sum(n for _, n in reverted))
    return out


def summarize(rounds, dataset):
    """rounds: [(fams, scores as trained, check_fold's result)] -> one row per variant."""
    original = dict(zip(dataset.doc_id, dataset.source_doc_id))
    trained = {d: s for _, scores, _ in rounds for d, s in scores.items()}
    rows = {"as trained": {"edits put back": 0,
                           "pairwise accuracy[non-slop>slop]": accuracy([f for r in rounds for f in r[0]], trained),
                           "cross-family AUC": np.mean([cross_family_auc(fams, s) for fams, s, _ in rounds]),
                           "gap closed": 0.0}}
    for variant in VARIANTS:
        fams = [f for r in rounds for f in r[0]]
        changed = {d: s for _, _, c in rounds for d, s in c[variant][0].items()}
        gap = closed = 0.0
        for fs, before, c in rounds:
            after = c[variant][0]
            for f in fs:
                for i in f.slop:
                    d = f.doc_ids[i]
                    gap += before[original[d]] - before[d]
                    closed += after[d] - before[d]
        rows[variant] = {"edits put back": sum(c[variant][1] for _, _, c in rounds),
                         "pairwise accuracy[non-slop>slop]": accuracy(fams, changed),
                         "cross-family AUC": np.mean([cross_family_auc(fs, c[variant][0]) for fs, _, c in rounds]),
                         "gap closed": closed / gap}
    table = pd.DataFrame(rows).T
    return table.astype({"edits put back": int})


def main(data, settings, models):
    folds = load_folds(data)
    dataset = load_dataset(data)
    spans = load_spans(data)
    rounds = []
    for k in range(FOLDS):
        test = [q for q, f in folds.items() if f == k]
        scores = read_scores(score_path(data, settings.name, k))
        tokenizer, model = load_trained(models / f"{settings.name}-fold{k}")
        slop_rows = dataset[dataset.query_id.isin(test) & dataset.slop]
        result = check_fold(families(dataset, test), scores, slop_rows, spans,
                            lambda texts: score_texts(model, tokenizer, texts, settings.max_tokens, settings.batch))
        rounds.append((families(dataset, test), scores, result))
        print(f"round {k}: {len(slop_rows)} slop versions scored {len(VARIANTS)} ways", flush=True)
        model = tokenizer = None  # the scorer above holds them until the names are cleared
        release_memory()
    table = summarize(rounds, dataset)
    print(f"\n{settings.name}, the models of the five rounds, slop versions with edits put back:")
    print(table.to_string(float_format=lambda x: f"{x:.3f}"))
    return table


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-tokens", type=int, default=MAX_TOKENS, help="which models: encoder or encoder-<N>")
    ap.add_argument("--batch", type=int, default=Settings.batch, help="texts per pass when scoring")
    ap.add_argument("--data", type=Path, default=Path("data"))
    ap.add_argument("--models", type=Path, help="where the weights are (default <data>/models)")
    a = ap.parse_args()
    s = Settings(max_tokens=a.max_tokens, batch=a.batch)
    main(a.data, s, a.models or a.data / "models")

"""Method 2, advanced version (#37): a slop score from the text alone, a fine-tuned encoder that learns to rank the
versions of a family.
Run: uv run python -m deslop.rerank.encoder [fold ...] [--max-tokens N] [--epochs N] [--beta B] [--limit N]
     [--noex] [--load] [--runs-only] [--kinds KIND ...] [--data DIR] [--models DIR]
     (default every fold, 1,536 tokens, 3 epochs, beta 1, every kind of query, data/, <data>/models/)
- model: answerdotai/ModernBERT-base with one output over the mean of its token vectors; higher is better. It reads up
  to 8,192 tokens; 1,536 holds every family member (at most 800 words, adr/0005), where W4's rerankers stop at 512
  (adr/0008). Longer candidates outside the families are cut at the limit.
- round k (adr/0012): fold k is the test fold and fold (k+1) mod 5 the validation fold; the model trains on the
  families of the other three folds (<data>/slop/dataset.parquet), from the pretrained weights each round.
- training, one family per step: RankNet loss over the family's (non-slop, slop) pairs, so (original, slop) and
  (polish, slop), plus beta · (s_original − s_polish)², which keeps the model from learning that a text an AI wrote is
  worse (#37). Gradients add up over --accumulate families before each update.
- the epoch kept is the one with the best pairwise accuracy[non-slop>slop] (adr/0007) on the validation families.
- per round: <data>/quality/<name>-fold<k>.jsonl, a score for every control candidate of fold k's queries (doc_id,
  sha256 of the text, score: deslop.eval.quality's format); <data>/quality/<name>-fold<k>-tune.jsonl, the same for
  fold (k+1) mod 5, the fold the round chose its epoch on, so deslop.rerank.fusion can choose λ without the test fold:
  fusion <relevance> 'data/quality/<name>-fold{k}.jsonl' --tuning 'data/quality/<name>-fold{k}-tune.jsonl';
  and the weights in <models>/<name>-fold<k>/. name is
  encoder, or encoder-<N> with --max-tokens N other than 1,536 (#37 asks what the second half of a long passage adds:
  run it with 512), followed by -noex with --noex.
- --noex (#36's -noex): trained and scored on slop versions without the wording the slop prompt handed the model:
  every recorded edit (<data>/slop/slop_spans.parquet) that holds an example phrase of the prompt is put back to the
  source wording. The doc_ids stay, so the run is evaluated like any other; the sha256 in the score files is of the
  text that was scored.
- --load: no training; each round scores with the weights in <models>/<name>-fold<k>/ and writes the same score
  files, for W4's runs (#37: inference only) and for rounds trained before the -tune files existed.
- once all five folds have scores: <data>/runs/<name>-<kind>-ctrl.run, the control candidates ranked by the score
  alone, as the W4 quality signals are (adr/0008). Rounds can run on different machines: put the score files in one
  <data>/quality/ and run with --runs-only.
- --limit N: only the first N queries of the training, validation and test folds, outputs under <name>-limitN and no
  runs; to time a round and check memory before the real one.
- prints the machine, each epoch's loss, validation accuracy, time and memory, and over the families of the folds
  scored: pairwise accuracy[non-slop>slop], original > slop, polish > slop, original > polish (ideal 0.5, #37), and
  the share of other candidates (ordinary passages) that score as low as slop.
"""
import argparse
import hashlib
import json
import math
import platform
import random
import re
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from deslop.eval.evaluate import POLISH, SLOP_PREFIX
from deslop.eval.retrieve import QUERIES, device
from deslop.rerank.candidates import load_candidates, save_run
from deslop.rerank.folds import FOLDS, load_folds, split

MODEL = "answerdotai/ModernBERT-base"
MAX_TOKENS = 1536
CAUGHT = 0.9  # the share of slop a threshold catches when counting other candidates as low as slop, as in #36
# the phrases deslop.slop.prompts quotes as examples of an edit, as #36 (deslop.rerank.tfidf) defines them;
# import them from there once it is on main
PROMPT_EXAMPLES = re.compile(r"\btherefore\b|\bwidely\s+regarded\b|\buniversally\b"
                             r"|\baccording to\b[^.]{0,40}\bhistorian\b|\bhistorian\b[^.]{0,60}\buniversity\b", re.I)


@dataclass
class Settings:
    model: str = MODEL
    max_tokens: int = MAX_TOKENS
    epochs: int = 3
    lr: float = 3e-5
    beta: float = 1.0
    accumulate: int = 4  # families per update
    batch: int = 8  # texts per pass when scoring
    checkpointing: bool = True  # recompute activations in the backward pass: slower, much less memory
    limit: int = 0
    seed: int = 0
    noex: bool = False

    @property
    def name(self):
        name = "encoder" if self.max_tokens == MAX_TOKENS else f"encoder-{self.max_tokens}"
        name += "-noex" if self.noex else ""
        return f"{name}-limit{self.limit}" if self.limit else name


@dataclass
class Family:
    doc_ids: list
    texts: list
    good: list  # positions of the non-slop members, the original among them
    slop: list
    original: int | None
    polish: int | None


def load_model(name):
    """(tokenizer, model): one output over the mean of the token vectors."""
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(name)
    model = AutoModelForSequenceClassification.from_pretrained(name, num_labels=1, classifier_pooling="mean",
                                                               attn_implementation="sdpa", dtype="float32")
    return tokenizer, model


def load_trained(path):
    """(tokenizer, model) as a round saved them, on the device."""
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(path)
    model = AutoModelForSequenceClassification.from_pretrained(path, attn_implementation="sdpa", dtype="float32")
    return tokenizer, model.to(device())


def load_dataset(data, noex=False):
    d = pd.read_parquet(data / "slop/dataset.parquet",
                        columns=["doc_id", "source_doc_id", "query_id", "version", "text"])
    d["slop"] = d.version.str.startswith(SLOP_PREFIX)
    if noex:
        d, n = without_examples(d, load_spans(data))
        held = d.text[d.slop].str.contains(PROMPT_EXAMPLES).sum()
        print(f"-noex: {n} edits that copy an example phrase of the slop prompt put back; "
              f"{held} slop versions still hold one outside a recorded edit", flush=True)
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


def without_examples(dataset, spans):
    """The dataset with every edit that holds an example phrase of the slop prompt put back, and how many were."""
    out, n = dataset.copy(), 0
    for i in out.index[out.slop]:
        out.at[i, "text"], put_back = revert(out.at[i, "text"], spans.get(out.at[i, "doc_id"], []),
                                             lambda s: bool(PROMPT_EXAMPLES.search(s.text)))
        n += put_back
    return out, n


def families(dataset, query_ids):
    """The families of these queries, in their order."""
    groups = dict(list(dataset[dataset.query_id.isin(query_ids)].groupby("query_id", sort=False)))
    if missing := [q for q in query_ids if q not in groups]:
        raise ValueError(f"no family in slop/dataset.parquet for {missing[:5]}")
    out = []
    for q in query_ids:
        g = groups[q]
        versions, slop = list(g.version), list(g.slop)
        out.append(Family(list(g.doc_id), list(g.text), [i for i, s in enumerate(slop) if not s],
                          [i for i, s in enumerate(slop) if s],
                          versions.index("original") if "original" in versions else None,
                          versions.index(POLISH) if POLISH in versions else None))
    return out


def family_loss(scores, family, beta):
    """RankNet over the family's (non-slop, slop) pairs, plus beta · (s_original − s_polish)²."""
    import torch.nn.functional as F

    diff = scores[family.good][:, None] - scores[family.slop][None, :]
    loss = F.softplus(-diff).mean()
    if family.original is not None and family.polish is not None:
        loss = loss + beta * (scores[family.original] - scores[family.polish]) ** 2
    return loss


def forward(model, tokenizer, texts, max_tokens):
    batch = tokenizer(texts, truncation=True, max_length=max_tokens, padding=True, return_tensors="pt")
    return model(input_ids=batch["input_ids"].to(model.device),
                 attention_mask=batch["attention_mask"].to(model.device)).logits.squeeze(-1)


def score_texts(model, tokenizer, texts, max_tokens, batch):
    import torch

    model.eval()
    order = sorted(range(len(texts)), key=lambda i: -len(texts[i]))  # similar lengths share a batch: less padding
    out = np.empty(len(texts))
    with torch.no_grad():
        for start in range(0, len(order), batch):
            idx = order[start:start + batch]
            out[idx] = forward(model, tokenizer, [texts[i] for i in idx], max_tokens).float().cpu().numpy()
    return out


def win_rate(better, worse):
    """Share of pairs where better scores above worse; a tie counts half (adr/0011)."""
    better, worse = np.asarray(better, dtype=float), np.asarray(worse, dtype=float)
    return float(np.mean(better > worse) + np.mean(better == worse) / 2)


def accuracy(fams, scores):
    """pairwise accuracy[non-slop>slop] (adr/0007) over these families; scores: doc_id -> score."""
    pairs = [(scores[f.doc_ids[g]], scores[f.doc_ids[s]]) for f in fams for g in f.good for s in f.slop]
    return win_rate(*zip(*pairs))


def pair_rates(dataset, scores):
    """original > slop, polish > slop and original > polish over the families scored."""
    s = dataset[dataset.doc_id.isin(scores)].assign(score=lambda d: d.doc_id.map(scores))
    s = s.pivot(index="source_doc_id", columns="version", values="score")
    slop = [v for v in s.columns if v.startswith(SLOP_PREFIX)]
    out = {f"{good} > slop": win_rate(np.repeat(s[good].to_numpy(), len(slop)), s[slop].to_numpy().ravel())
           for good in ("original", POLISH)}
    out[f"original > {POLISH}"] = win_rate(s.original, s[POLISH])
    return out


def memory():
    import torch

    if torch.backends.mps.is_available():
        return (f", MPS memory {torch.mps.current_allocated_memory() / 1e9:.1f} GB in use, "
                f"{torch.mps.driver_allocated_memory() / 1e9:.1f} GB with the cache")
    if torch.cuda.is_available():
        return f", GPU memory peak {torch.cuda.max_memory_allocated() / 1e9:.1f} GB"
    return ""


def release_memory():
    """Hands the finished round's memory back: PyTorch keeps freed GPU memory cached, so without this every round of
    one process starts from the previous round's high-water mark."""
    import gc

    import torch

    gc.collect()
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()
    elif torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()


def train(fams, val, settings):
    """Fine-tunes the pretrained model on fams. Returns (tokenizer, model with the best epoch's weights, that epoch,
    its validation accuracy)."""
    import torch

    torch.manual_seed(settings.seed)
    tokenizer, model = load_model(settings.model)
    model.to(device())
    if settings.checkpointing:
        model.gradient_checkpointing_enable()
    optimizer = torch.optim.AdamW(model.parameters(), lr=settings.lr, weight_decay=0.01)
    updates = settings.epochs * math.ceil(len(fams) / settings.accumulate)
    warmup = max(1, updates // 10)
    schedule = torch.optim.lr_scheduler.LambdaLR(  # linear warmup over 10% of the updates, then linear decay to 0
        optimizer, lambda u: (u + 1) / warmup if u < warmup else max(0.0, (updates - u) / max(1, updates - warmup)))
    val_ids = [d for f in val for d in f.doc_ids]
    val_texts = [t for f in val for t in f.texts]
    rng = random.Random(settings.seed)
    best = (-1.0, 0, None)
    for epoch in range(1, settings.epochs + 1):
        start, total = time.time(), 0.0
        model.train()
        order = rng.sample(fams, len(fams))
        for i, fam in enumerate(order, 1):
            loss = family_loss(forward(model, tokenizer, fam.texts, settings.max_tokens), fam, settings.beta)
            (loss / settings.accumulate).backward()
            total += loss.item()
            if i % settings.accumulate == 0 or i == len(order):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                schedule.step()
                optimizer.zero_grad()
        scores = dict(zip(val_ids, score_texts(model, tokenizer, val_texts, settings.max_tokens, settings.batch)))
        acc = accuracy(val, scores)
        print(f"  epoch {epoch}: loss {total / len(order):.4f}, validation accuracy {acc:.3f}, "
              f"{time.time() - start:.0f}s{memory()}", flush=True)
        if acc > best[0]:
            best = (acc, epoch, {k: v.detach().to("cpu", copy=True) for k, v in model.state_dict().items()})
    model.load_state_dict(best[2])
    return tokenizer, model, best[1], best[0]


def candidate_texts(data, ids, dataset):
    """doc_id -> text: family members from the dataset, other candidates from the passage table."""
    text = dict(zip(dataset.doc_id, dataset.text))
    if rest := [d for d in ids if d not in text]:
        p = pd.read_parquet(data / "corpus/passages.parquet", columns=["doc_id", "text"],
                            filters=[("doc_id", "in", rest)])
        text |= dict(zip(p.doc_id, p.text))
    if missing := [d for d in ids if d not in text]:
        raise ValueError(f"no text for {len(missing)} candidates, e.g. {missing[:5]}")
    return {d: text[d] for d in ids}


def score_path(data, name, k):
    return data / "quality" / f"{name}-fold{k}.jsonl"


def tuning_path(data, name, k):
    return data / "quality" / f"{name}-fold{k}-tune.jsonl"


def write_scores(path, scores, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        for d, s in scores.items():
            f.write(json.dumps({"doc_id": d, "sha256": hashlib.sha256(text[d].encode()).hexdigest(),
                                "score": float(s)}) + "\n")


def read_scores(path):
    with open(path) as f:
        return {r["doc_id"]: r["score"] for r in map(json.loads, f)}


def score_queries(data, query_ids, cands, dataset, model, tokenizer, settings, path):
    """Scores every control candidate of these queries into path; returns how many."""
    ids = list(dict.fromkeys(d for c in cands.values() for q in query_ids for d, _ in c[q]))
    text = candidate_texts(data, ids, dataset)
    scores = dict(zip(ids, score_texts(model, tokenizer, [text[d] for d in ids], settings.max_tokens, settings.batch)))
    write_scores(path, scores, text)
    return len(ids)


def run_round(data, k, folds, dataset, cands, settings, models, load=False):
    train_q, test_q = split(folds, k)
    val_fold = (k + 1) % FOLDS
    val_q = [q for q in train_q if folds[q] == val_fold]
    train_q = [q for q in train_q if folds[q] != val_fold]
    if settings.limit:
        train_q, val_q, test_q = (qs[:settings.limit] for qs in (train_q, val_q, test_q))
    out = models / f"{settings.name}-fold{k}"
    start = time.time()
    if load:
        print(f"round {k}: the weights in {out}", flush=True)
        tokenizer, model = load_trained(out)
        done = "loaded"
    else:
        print(f"round {k}: train on {len(train_q)} families, validate on {len(val_q)} of fold {val_fold}, "
              f"test on {len(test_q)} of fold {k}", flush=True)
        tokenizer, model, epoch, acc = train(families(dataset, train_q), families(dataset, val_q), settings)
        model.save_pretrained(out)
        tokenizer.save_pretrained(out)
        done = f"kept epoch {epoch} (validation accuracy {acc:.3f}); trained in {(time.time() - start) / 60:.1f} min"
    scored = time.time()
    path, tune = score_path(data, settings.name, k), tuning_path(data, settings.name, k)
    n = score_queries(data, test_q, cands, dataset, model, tokenizer, settings, path)
    n_tune = score_queries(data, val_q, cands, dataset, model, tokenizer, settings, tune)
    print(f"round {k}: {done}, scored {n} candidates of fold {k} and {n_tune} of fold {val_fold} in "
          f"{(time.time() - scored) / 60:.1f} min -> {path}, {tune}, {out}", flush=True)


def report(dataset, folds, scores_of):
    """scores_of: fold -> its score file's scores. Over the families each fold tested, scored by that round."""
    family_ids = set(dataset.doc_id)
    scored, other_low = {}, []
    for k, scores in scores_of.items():
        members = dataset[dataset.query_id.isin([q for q, f in folds.items() if f == k])]
        members = members[members.groupby("query_id").doc_id.transform(lambda d: d.isin(scores).all())]
        scored.update({d: scores[d] for d in members.doc_id})
        other = np.array([s for d, s in scores.items() if d not in family_ids])
        if len(other) and members.slop.any():
            other_low.append(np.mean(other <= np.quantile([scores[d] for d in members.doc_id[members.slop]], CAUGHT)))
    if not scored:
        return {}
    fams = dataset[dataset.doc_id.isin(scored)]
    out = {"families": fams.query_id.nunique(),
           "pairwise accuracy[non-slop>slop]": accuracy(families(dataset, list(fams.query_id.unique())), scored),
           **pair_rates(fams, scored)}
    if other_low:
        out[f"other candidates as low as {CAUGHT:.0%} of slop"] = float(np.mean(other_low))
    return out


def write_runs(data, folds, name, kinds):
    """The control candidates ranked by the score alone, each query by the round that tested it."""
    scores = {k: read_scores(score_path(data, name, k)) for k in range(FOLDS)}
    for kind in kinds:
        cands = load_candidates(data, kind, control=True)
        if missing := [d for q in folds for d, _ in cands[q] if d not in scores[folds[q]]]:
            raise ValueError(f"{kind}: {len(missing)} candidates have no score, e.g. {missing[:5]}; "
                             f"rerun the rounds with --kinds {kind}")
        ranked = {q: sorted(((d, scores[folds[q]][d]) for d, _ in cands[q]), key=lambda x: -x[1]) for q in folds}
        print(f"{name}: {len(ranked)} queries -> {save_run(data, name, kind, ranked, control=True)}", flush=True)


def main(data, ks, settings, models, kinds=tuple(QUERIES), runs_only=False, load=False):
    folds = load_folds(data)
    dataset = load_dataset(data, settings.noex)
    if not runs_only:
        import torch

        print(f"{platform.platform()}, torch {torch.__version__} on {device()}; {settings}", flush=True)
        cands = {kind: load_candidates(data, kind, control=True) for kind in kinds}
        for k in ks:
            run_round(data, k, folds, dataset, cands, settings, models, load)
            release_memory()
    done = [k for k in range(FOLDS) if score_path(data, settings.name, k).exists()]
    result = report(dataset, folds, {k: read_scores(score_path(data, settings.name, k)) for k in done})
    print(f"\n{settings.name}, folds {done}:\n" + pd.Series(result, dtype=object).to_string())
    if settings.limit:
        return result
    if len(done) == FOLDS:
        write_runs(data, folds, settings.name, kinds)
    else:
        print(f"runs need the scores of all {FOLDS} folds; missing {sorted(set(range(FOLDS)) - set(done))}")
    return result


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("folds", nargs="*", type=int, default=list(range(FOLDS)), help="the rounds to train, 0-4")
    ap.add_argument("--max-tokens", type=int, default=Settings.max_tokens)
    ap.add_argument("--epochs", type=int, default=Settings.epochs)
    ap.add_argument("--beta", type=float, default=Settings.beta, help="weight of (s_original − s_polish)²")
    ap.add_argument("--lr", type=float, default=Settings.lr)
    ap.add_argument("--accumulate", type=int, default=Settings.accumulate, help="families per update")
    ap.add_argument("--batch", type=int, default=Settings.batch, help="texts per pass when scoring")
    ap.add_argument("--no-checkpointing", action="store_true", help="faster, but needs much more memory")
    ap.add_argument("--limit", type=int, default=0, help="the first N queries of each part: a timing run")
    ap.add_argument("--noex", action="store_true", help="slop versions without the slop prompt's example phrases")
    ap.add_argument("--load", action="store_true", help="no training: score with the weights each round saved")
    ap.add_argument("--runs-only", action="store_true", help="write the runs from the score files of all 5 folds")
    ap.add_argument("--kinds", nargs="+", default=list(QUERIES), choices=list(QUERIES))
    ap.add_argument("--model", default=Settings.model)
    ap.add_argument("--data", type=Path, default=Path("data"))
    ap.add_argument("--models", type=Path, help="where the weights go (default <data>/models)")
    a = ap.parse_args()
    s = Settings(a.model, a.max_tokens, a.epochs, a.lr, a.beta, a.accumulate, a.batch, not a.no_checkpointing, a.limit,
                 noex=a.noex)
    main(a.data, a.folds, s, a.models or a.data / "models", a.kinds, a.runs_only, a.load)

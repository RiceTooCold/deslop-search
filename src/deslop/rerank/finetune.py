"""W5 method 3 (#38), ft-minilm: fine-tune W4's MiniLM cross-encoder on relevance and quality pairs at once, in each
round of adr/0012's cross validation, and rerank the round's test queries with it.
Run: uv run python -m deslop.rerank.finetune [--folds K ...] [--alpha A] [--beta B] [--negatives N] [--epochs E]
     [--limit N] [--load] [--data DIR]   (default every fold, α = 1, β = 0, 8 negatives, 1 epoch, data/)
- one model per round for kw and nl queries alike; a training group per training query and kind of query: the
  query's family (<data>/slop/dataset.parquet) and N negatives drawn from its control candidates
  (deslop.rerank.candidates), never a passage of the source article (the qrels miss its other sections, #18) nor a
  doc of a test query's family (adr/0012).
- loss of a group, on the model's raw logits s:
    mean RankNet over family member > negative (every version is relevant, adr/0007)
  + α · mean RankNet over quality 1 > quality 0 within the family (original, polish > slop)
  + β · mean (s_a − s_b)² over pairs of quality-1 versions (original ≈ polish: no preference for or against AI);
    off by default: β = 1 lowered nDCG@10 and RR@10 on both validation folds it was tried on.
- passages are cut at 512 tokens, as W4's MiniLM reads them; AdamW, lr LR, GROUPS_PER_STEP groups per step, seeded.
  --epochs 0 leaves the base model, whose runs equal W4's minilm runs.
- writes <data>/models/ft-minilm/fold<k>/ (--load reads them instead of training) and, through save_run,
  <data>/runs/ft-minilm-<kind>[-ctrl].run over the 1,000 queries. A run of only some folds, or of a trial, gets a name
  of its own (run_name), so it never replaces that one; after training folds separately, --load writes it.
- --limit N trains on the first N training queries only and saves no model: a trial to time the training.
- --validate tunes without the test fold (adr/0012): round k trains on the three folds other than k and
  (k + 1) mod 5, scores fold (k + 1) mod 5, saves no model, and names its runs ft-minilm-val-a<α>-b<β>-n<N>.
"""
import argparse
import random
import time
from pathlib import Path

import pandas as pd
import torch
import torch.nn.functional as F

from deslop.eval.rerank import MiniLM
from deslop.eval.retrieve import load_index, load_queries
from deslop.rerank.candidates import family_docs, load_candidates, save_run
from deslop.rerank.folds import FOLDS, load_folds

METHOD = "ft-minilm"
KINDS = ("kw", "nl")
LR, GROUPS_PER_STEP, SEED = 2e-5, 4, 0


class FineTuned(MiniLM):
    """W4's MiniLM settings (512 tokens, raw logits), loaded from path."""

    def __init__(self, path=MiniLM.model):
        self.model = str(path)
        super().__init__()


def query_family(data):
    """query_id -> {doc_id: quality} of its family: the source passage and W3's versions of it."""
    d = pd.read_parquet(data / "slop/dataset.parquet", columns=["query_id", "doc_id", "quality"])
    fam = {}
    for r in d.itertuples(index=False):
        fam.setdefault(r.query_id, {})[r.doc_id] = int(r.quality)
    return fam


def round_queries(folds, k, validate=False):
    """(training, scored, held-out) query_ids of round k. Held out: queries whose families training must not touch,
    the scored fold and, with validate, the test fold k too."""
    scored = (k + 1) % FOLDS if validate else k
    out = {k, scored}
    return ([q for q, f in folds.items() if f not in out], [q for q, f in folds.items() if f == scored],
            [q for q, f in folds.items() if f in out])


def make_groups(train, queries, cands, fam, held_out, negatives, rng):
    """[(query text, {doc_id: quality} of its family, negative doc_ids in candidate order)] for each kind and
    training query. queries: kind -> query_id -> text; cands: kind -> query_id -> [(doc_id, score)]."""
    groups = []
    for kind in queries:
        for q in train:
            article = next(iter(fam[q])).split("_")[0]  # doc_ids start with the page_id (adr/0002, 0010)
            pool = [d for d, _ in cands[kind][q]
                    if d not in fam[q] and d not in held_out and d.split("_")[0] != article]
            picked = sorted(rng.sample(range(len(pool)), min(negatives, len(pool))))
            groups.append((queries[kind][q], fam[q], [pool[i] for i in picked]))
    return groups


def group_loss(s_family, quality, s_neg, alpha, beta):
    """s_family: logits of the family in the order of quality (one 0/1 per member); s_neg: logits of the negatives."""
    def ranknet(hi, lo):  # -log σ(hi - lo) over every pair
        return F.softplus(lo[None, :] - hi[:, None]).mean()

    good = s_family[torch.tensor(quality, dtype=torch.bool, device=s_family.device)]
    bad = s_family[torch.tensor([not x for x in quality], dtype=torch.bool, device=s_family.device)]
    loss = alpha * ranknet(good, bad)
    if len(s_neg):
        loss = loss + ranknet(s_family, s_neg)
    i, j = torch.triu_indices(len(good), len(good), offset=1)
    if len(i):
        loss = loss + beta * ((good[i] - good[j]) ** 2).mean()
    return loss


def train(encoder, groups, text, alpha, beta, epochs, rng):
    """Fine-tune encoder (a CrossEncoder) in place; tokenized and scored the way CrossEncoder.predict does."""
    from sentence_transformers.util import batch_to_device

    opt = torch.optim.AdamW(encoder.parameters(), lr=LR)
    encoder.train()
    start, steps = time.time(), epochs * -(-len(groups) // GROUPS_PER_STEP)
    for epoch in range(epochs):
        order = groups[:]
        rng.shuffle(order)
        for step, i in enumerate(range(0, len(order), GROUPS_PER_STEP), 1):
            batch = order[i:i + GROUPS_PER_STEP]
            pairs = [(query, text[d]) for query, family, negs in batch for d in [*family, *negs]]
            s = encoder(batch_to_device(encoder.preprocess(pairs), encoder.device))["scores"].squeeze(-1)
            loss, at = 0, 0
            for _, family, negs in batch:
                n = len(family)
                loss = loss + group_loss(s[at:at + n], list(family.values()), s[at + n:at + n + len(negs)], alpha, beta)
                at += n + len(negs)
            (loss / len(batch)).backward()
            opt.step()
            opt.zero_grad()
            done = epoch * -(-len(order) // GROUPS_PER_STEP) + step
            if done % 10 == 0 and encoder.device.type == "mps":
                torch.mps.empty_cache()  # batches differ in length, and the buffers kept for each grow into swap
            if done % 50 == 0 or done == steps:
                print(f"  step {done}/{steps}, loss {loss.item() / len(batch):.4f}, {time.time() - start:.0f} s", flush=True)
    encoder.eval()


def run_name(folds_run, limit=0, epochs=1, load=False):
    """ft-minilm for the method over every fold; otherwise what sets the run apart is in the name."""
    name = METHOD
    if not load:
        name += (f"-limit{limit}" if limit else "") + ("-untrained" if not epochs else "")
    return name if set(folds_run) == set(range(FOLDS)) else f"{name}-fold{''.join(map(str, sorted(folds_run)))}"


def main(data, folds_run, alpha, beta, negatives, epochs, limit, load, validate):
    torch.manual_seed(SEED)
    method = f"{METHOD}-val-a{alpha:g}-b{beta:g}-n{negatives}" if validate else run_name(
        folds_run, limit, epochs, load)
    folds = load_folds(data)
    fam = query_family(data)
    docs = load_index(data)
    text = dict(zip(docs.doc_id, docs.text))
    queries = {kind: load_queries(data, kind, list(folds)) for kind in KINDS}
    cands = {(kind, c): load_candidates(data, kind, control=c) for kind in KINDS for c in (False, True)}
    ranked = {key: {} for key in cands}
    for k in folds_run:
        train_q, test_q, held_out = round_queries(folds, k, validate)
        path = data / "models" / METHOD / f"fold{k}"
        model = FineTuned(path if load else MiniLM.model)
        if not load and epochs:
            rng = random.Random(f"{SEED} {k}")
            groups = make_groups(train_q[:limit] if limit else train_q, queries,
                                 {kind: cands[kind, True] for kind in KINDS}, fam, family_docs(data, held_out),
                                 negatives, rng)
            print(f"fold {k}: training on {len(groups)} groups (α={alpha}, β={beta}, {negatives} negatives)", flush=True)
            train(model.encoder, groups, text, alpha, beta, epochs, rng)
            if not limit and not validate:
                model.encoder.save(str(path))
        for kind in KINDS:
            # the control candidates include the real ones, so one pass scores both
            pairs = [(q, d) for q in test_q for d, _ in cands[kind, True][q]]
            scored = dict(zip(pairs, model.score([(queries[kind][q], text[d]) for q, d in pairs])))
            for control in (False, True):
                for q in test_q:
                    ranked[kind, control][q] = sorted(((d, float(scored[q, d])) for d, _ in cands[kind, control][q]),
                                                      key=lambda x: -x[1])
        print(f"fold {k}: scored {len(test_q)} test queries", flush=True)
    for (kind, control), r in ranked.items():
        print("saved", save_run(data, method, kind, r, control))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--folds", type=int, nargs="+", default=list(range(FOLDS)))
    ap.add_argument("--alpha", type=float, default=1.0, help="weight of the quality pairs")
    ap.add_argument("--beta", type=float, default=0.0, help="weight of the original ≈ polish term")
    ap.add_argument("--negatives", type=int, default=8, help="negatives drawn per training group")
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--limit", type=int, default=0, help="train on the first N training queries (trial; no model saved)")
    ap.add_argument("--load", action="store_true", help="read the saved models instead of training")
    ap.add_argument("--validate", action="store_true", help="score fold (k+1) mod 5, train on the other three")
    ap.add_argument("--data", type=Path, default=Path("data"))
    a = ap.parse_args()
    if a.validate and a.load:
        raise ValueError("--validate trains its own models; it cannot --load the saved ones")
    main(a.data, a.folds, a.alpha, a.beta, a.negatives, a.epochs, a.limit, a.load, a.validate)

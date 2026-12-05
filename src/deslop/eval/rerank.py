"""Reranking baselines (adr/0008): rerank BM25's top 20 per query, as runs (adr/0006).
Run: uv run python -m deslop.eval.rerank <reranker> [n | query_id file] [--data DIR]   (default all queries of the
     BM25 runs, data/)
- reranker: a key of RERANKERS, or bm25 (no model: writes only the control setting in BM25's own order).
- for each kind of query (retrieve.QUERIES), candidates come from BM25 with the same kind, <data>/runs/bm25-<kind>.run:
  - real: BM25's top 20 -> <data>/runs/<reranker>-<kind>.run
  - control: plus every member of the query's source family (the source passage and its versions, adr/0007) not
    among them, placed by its BM25 score from the same index (most are below BM25's top 100, so not in the run)
    -> <reranker>-<kind>-ctrl.run
- each run: the reranked candidates, then the rest of the BM25 run in its order without them, 100 per query; those
  get scores below every candidate's.
- passages are truncated to 512 tokens.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from deslop.eval.retrieve import K, QUERIES, bm25_index, bm25_tokens, device, load_index, load_queries, write_run

DEPTH = 20
MAX_TOKENS = 512


def read_run(path):
    """query_id -> [(doc_id, score)] in rank order."""
    run = {}
    with open(path) as f:
        for line in f:
            qid, _, doc_id, rank, score, _ = line.split()
            run.setdefault(qid, []).append((int(rank), doc_id, float(score)))
    return {q: [(d, s) for _, d, s in sorted(rows)] for q, rows in run.items()}


def control_candidates(top, family):
    """top: [(doc_id, score)], best first; family: doc_id -> BM25 score. Members missing from top join it, placed
    by score; on equal scores the doc already in top stays first."""
    seen = {d for d, _ in top}
    extra = [(d, s) for d, s in family.items() if d not in seen]
    return sorted(top + extra, key=lambda x: -x[1])  # stable, and extra comes after top


def fill(ranked, ranking, k=K):
    """ranked: [(doc_id, score)] best first; ranking: doc_ids of the first stage in order. Appends the first
    stage's docs not in ranked until there are k, scored below every score in ranked."""
    seen = {d for d, _ in ranked}
    rest = [d for d in ranking if d not in seen][: max(k - len(ranked), 0)]
    floor = min(s for _, s in ranked)
    return ranked + [(d, floor - 1 - i) for i, d in enumerate(rest)]


def families(data):
    """source doc_id -> its family's doc_ids, source first."""
    versions = pd.read_parquet(data / "slop/versions.parquet", columns=["doc_id", "source_doc_id"])
    fam = {}
    for v in versions.itertuples(index=False):
        fam.setdefault(v.source_doc_id, [v.source_doc_id]).append(v.doc_id)
    return fam


class MiniLM:
    model = "cross-encoder/ms-marco-MiniLM-L6-v2"

    def __init__(self):
        import torch
        from sentence_transformers import CrossEncoder

        # raw logits: a sigmoid would map many of them to the same float
        self.encoder = CrossEncoder(self.model, max_length=MAX_TOKENS, device=device(),
                                    activation_fn=torch.nn.Identity())

    def score(self, pairs):
        return self.encoder.predict(pairs, batch_size=64, show_progress_bar=False)


class Qwen3:
    """Pointwise, as in the model card's transformers example: the score is the log-odds of "yes" over "no" for the
    next token, the same order as the card's P(yes) without collapsing near 1."""

    model = "Qwen/Qwen3-Reranker-0.6B"
    instruction = "Given a web search query, retrieve relevant passages that answer the query"
    prefix = ("<|im_start|>system\nJudge whether the Document meets the requirements based on the Query and the "
              "Instruct provided. Note that the answer can only be \"yes\" or \"no\".<|im_end|>\n<|im_start|>user\n")
    suffix = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
    batch_size = 16
    dtype = "float32"

    def __init__(self):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.torch = torch
        self.device = device()
        self.tokenizer = AutoTokenizer.from_pretrained(self.model, padding_side="left")
        self.net = AutoModelForCausalLM.from_pretrained(self.model, dtype=self.dtype).to(self.device).eval()
        head = self.net.get_output_embeddings().weight
        yes, no = (self.tokenizer.convert_tokens_to_ids(t) for t in ("yes", "no"))
        # logit(yes) - logit(no) of the last position, without the full-vocabulary head over every position
        self.yes_minus_no = (head[yes] - head[no]).detach().float()
        self.prefix_ids = self.tokenizer.encode(self.prefix, add_special_tokens=False)
        self.suffix_ids = self.tokenizer.encode(self.suffix, add_special_tokens=False)

    def truncate(self, text):
        ids = self.tokenizer.encode(text, add_special_tokens=False)
        return text if len(ids) <= MAX_TOKENS else self.tokenizer.decode(ids[:MAX_TOKENS])

    def score(self, pairs):
        texts = [f"<Instruct>: {self.instruction}\n<Query>: {q}\n<Document>: {self.truncate(d)}" for q, d in pairs]
        ids = [self.prefix_ids + t + self.suffix_ids
               for t in self.tokenizer(texts, add_special_tokens=False)["input_ids"]]
        scores = np.empty(len(ids), dtype=np.float32)
        order = np.argsort([len(x) for x in ids])  # similar lengths per batch, less padding
        for start in range(0, len(order), self.batch_size):
            batch = order[start:start + self.batch_size]
            inputs = self.tokenizer.pad({"input_ids": [ids[i] for i in batch]}, padding=True, return_tensors="pt")
            with self.torch.no_grad():
                last = self.net.model(**inputs.to(self.device)).last_hidden_state[:, -1, :]
            scores[batch] = (last.float() @ self.yes_minus_no).cpu().numpy()
        return scores


RERANKERS = {"minilm": MiniLM, "qwen3": Qwen3}


def main(reranker, subset, data):
    if reranker != "bm25" and reranker not in RERANKERS:
        raise ValueError(f"unknown reranker {reranker!r}; use bm25 or one of {list(RERANKERS)}")
    docs = load_index(data)
    text = dict(zip(docs.doc_id, docs.text))
    position = {d: i for i, d in enumerate(docs.doc_id)}
    fam = families(data)
    source = pd.read_parquet(data / "queries/queries.parquet", columns=["query_id", "source_doc_id"])
    source = dict(zip(source.query_id, source.source_doc_id))
    index = bm25_index(docs.text.tolist())
    model = RERANKERS[reranker]() if reranker != "bm25" else None

    for kind in QUERIES:
        bm25 = read_run(data / "runs" / f"bm25-{kind}.run")
        queries = load_queries(data, kind, subset)
        queries = {q: t for q, t in queries.items() if q in bm25}
        tokens = bm25_tokens(list(queries.values()))
        real, ctrl = {}, {}
        for (qid, query), toks in zip(queries.items(), tokens):
            members = fam[source[qid]]
            all_scores = index.get_scores(toks)
            real[qid] = bm25[qid][:DEPTH]
            ctrl[qid] = control_candidates(real[qid], {d: float(all_scores[position[d]]) for d in members})
        runs = {f"bm25-{kind}-ctrl": ctrl}
        if model:
            # the control candidates include the real ones, so one pass scores both
            pairs = [(qid, d) for qid, cands in ctrl.items() for d, _ in cands]
            scored = dict(zip(pairs, model.score([(queries[q], text[d]) for q, d in pairs])))

            def rerank(cands):
                return {q: sorted(((d, scored[q, d]) for d, _ in c), key=lambda x: -x[1]) for q, c in cands.items()}

            runs = {f"{reranker}-{kind}": rerank(real), f"{reranker}-{kind}-ctrl": rerank(ctrl)}
        for name, ranked in runs.items():
            rows = [fill(ranked[q], [d for d, _ in bm25[q]]) for q in queries]
            write_run(data / "runs" / f"{name}.run", name, list(queries),
                      [[d for d, _ in r] for r in rows], [[s for _, s in r] for r in rows])
            print(f"{name}: {len(queries)} queries -> {data / 'runs' / name}.run", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("reranker", help=f"bm25 or one of {list(RERANKERS)}")
    ap.add_argument("subset", nargs="?", help="number of leading queries, or a file with one query_id per line")
    ap.add_argument("--data", type=Path, default=Path("data"))
    a = ap.parse_args()
    subset = int(a.subset) if a.subset and a.subset.isdigit() else Path(a.subset).read_text().split() if a.subset else None
    main(a.reranker, subset, a.data)

"""Quality signal baselines (adr/0008): score passages without the query, rank the control candidates by that score.
Run: uv run python -m deslop.eval.quality <signal> [n | query_id file] [--data DIR]
     (default all queries of the BM25 runs, data/)
- signal: a key of SIGNALS. Higher is better for all of them; Fast-DetectGPT's criterion is negated, so higher means
  less machine-like.
- candidates per query and kind of query: BM25's top 20 (<data>/runs/bm25-<kind>.run) plus the query's source family
  -> <data>/runs/<signal>-<kind>-ctrl.run, filled to 100 like the reranking runs.
- every score is appended to <data>/quality/<signal>.jsonl (doc_id, sha256 of the text, score), source families first;
  a rerun scores only texts not in it.
- each scorer follows its authors' released inference code, one text at a time.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path

import pandas as pd

from deslop.eval.rerank import DEPTH, families, fill, read_run
from deslop.eval.retrieve import QUERIES, device, load_index, load_queries, write_run


class QualT5:
    """log P(true) against false as the first output token (terrierteam/pyterrier-quality, qualt5.py)."""

    model = "pyterrier-quality/qt5-base"

    def __init__(self):
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

        self.tokenizer = AutoTokenizer.from_pretrained(self.model)
        self.net = AutoModelForSeq2SeqLM.from_pretrained(self.model, dtype="float32").to(device()).eval()
        self.true_false = [self.tokenizer.encode(t)[0] for t in ("true", "false")]

    def score(self, text):
        import torch

        inputs = self.tokenizer(f"Document: {text} Relevant:", return_tensors="pt", max_length=512, truncation=True)
        start = torch.tensor([[self.net.config.decoder_start_token_id]], device=self.net.device)
        logits = self.net(**inputs.to(self.net.device), decoder_input_ids=start).logits[0, 0, self.true_false]
        return logits.log_softmax(0)[0].item()


class WQRM:
    """Writing quality, 0-10 (salesforce/creativity_eval, WQRM_inference.py): each paragraph alone, then the mean, as
    the model card advises for long texts."""

    model = "Salesforce/WQRM"

    def __init__(self):
        import torch
        from huggingface_hub import hf_hub_download
        from transformers import AutoModel, AutoTokenizer

        self.tokenizer = AutoTokenizer.from_pretrained(self.model)
        self.net = AutoModel.from_pretrained(self.model, dtype="float32", reference_compile=False).to(device()).eval()
        h = self.net.config.hidden_size
        self.head = torch.nn.Sequential(torch.nn.Dropout(0.1), torch.nn.Linear(h, h // 2), torch.nn.GELU(),
                                        torch.nn.Linear(h // 2, 1), torch.nn.Sigmoid())
        heads = torch.load(hf_hub_download(self.model, "heads.pth"), map_location="cpu", weights_only=True)
        self.head.load_state_dict(heads["regression_head"])
        self.head.to(device()).eval()
        # the released code scores a single text as a pair with "None" and pools over the text only
        self.suffix = [self.tokenizer.sep_token_id] + self.tokenizer.encode("None", add_special_tokens=False)

    def score(self, text):
        scores = [self.score_paragraph(p) for p in text.split("\n\n") if p.strip()]
        return sum(scores) / len(scores)

    def score_paragraph(self, text):
        import torch

        limit = self.net.config.max_position_embeddings - len(self.suffix)
        ids = self.tokenizer.encode(text, add_special_tokens=False)[:limit]
        hidden = self.net(input_ids=torch.tensor([ids + self.suffix], device=self.net.device)).last_hidden_state
        return self.head(hidden[0, :len(ids)].mean(0)).item() * 10


class FastDetectGPT:
    """Negated conditional probability curvature, analytic, with one model for sampling and scoring
    (baoguangsheng/fast-detect-gpt, local_infer.py)."""

    model = "EleutherAI/gpt-neo-2.7B"

    def __init__(self):
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.tokenizer = AutoTokenizer.from_pretrained(self.model)
        self.net = AutoModelForCausalLM.from_pretrained(self.model, dtype="float16").to(device()).eval()

    def score(self, text):
        inputs = self.tokenizer(text, return_tensors="pt", truncation=True, max_length=2048).to(self.net.device)
        logp = self.net(**inputs).logits[0, :-1].float().log_softmax(-1)
        p = logp.exp()
        actual = logp.gather(-1, inputs.input_ids[0, 1:, None]).sum()
        mean = (p * logp).sum(-1)
        variance = (p * logp.square()).sum(-1) - mean.square()
        return -((actual - mean.sum()) / variance.sum().sqrt()).item()


SIGNALS = {"qualt5": QualT5, "wqrm": WQRM, "fast-detectgpt": FastDetectGPT}


def score_all(texts, load, path):
    """texts: doc_id -> text; load() returns the scorer, called only when a text has no score in path yet."""
    import torch

    sha = {d: hashlib.sha256(t.encode()).hexdigest() for d, t in texts.items()}
    cache = {}
    if path.exists():
        with open(path) as f:
            cache = {(r["doc_id"], r["sha256"]): r["score"] for r in map(json.loads, f)}
    todo = [d for d in texts if (d, sha[d]) not in cache]
    print(f"{len(texts)} texts, {len(todo)} to score", flush=True)
    if todo:
        scorer = load()
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "a", buffering=1) as f, torch.no_grad():  # line-buffered: an interrupted run keeps its scores
            for d in todo:
                score = scorer.score(texts[d])
                if not math.isfinite(score):
                    raise ValueError(f"{d}: score {score}")
                cache[d, sha[d]] = score
                f.write(json.dumps({"doc_id": d, "sha256": sha[d], "score": score}) + "\n")
    return {d: cache[d, sha[d]] for d in texts}


def main(signal, subset, data):
    if signal not in SIGNALS:
        raise ValueError(f"unknown signal {signal!r}; use one of {list(SIGNALS)}")
    docs = load_index(data)
    text = dict(zip(docs.doc_id, docs.text))
    fam = families(data)
    source = pd.read_parquet(data / "queries/queries.parquet", columns=["query_id", "source_doc_id"])
    source = dict(zip(source.query_id, source.source_doc_id))
    bm25 = {kind: read_run(data / "runs" / f"bm25-{kind}.run") for kind in QUERIES}
    candidates = {}
    for kind, run in bm25.items():
        for q in load_queries(data, kind, subset):
            if q in run:
                candidates[kind, q] = list(dict.fromkeys(fam[source[q]] + [d for d, _ in run[q][:DEPTH]]))

    order = dict.fromkeys([d for _, q in candidates for d in fam[source[q]]]
                          + [d for c in candidates.values() for d in c])
    scores = score_all({d: text[d] for d in order}, SIGNALS[signal], data / "quality" / f"{signal}.jsonl")

    for kind, run in bm25.items():
        name = f"{signal}-{kind}-ctrl"
        rows = {q: fill(sorted(((d, scores[d]) for d in c), key=lambda x: -x[1]), [d for d, _ in run[q]])
                for (k, q), c in candidates.items() if k == kind}
        write_run(data / "runs" / f"{name}.run", name, list(rows),
                  [[d for d, _ in r] for r in rows.values()], [[s for _, s in r] for r in rows.values()])
        print(f"{name}: {len(rows)} queries -> {data / 'runs' / name}.run", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("signal", choices=list(SIGNALS))
    ap.add_argument("subset", nargs="?", help="number of leading queries, or a file with one query_id per line")
    ap.add_argument("--data", type=Path, default=Path("data"))
    a = ap.parse_args()
    subset = int(a.subset) if a.subset and a.subset.isdigit() else Path(a.subset).read_text().split() if a.subset else None
    main(a.signal, subset, a.data)

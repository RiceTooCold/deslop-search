"""Reranking baselines (adr/0008): rerank BM25's top 20 per query, as runs (adr/0006).
Run: uv run python -m deslop.eval.rerank <reranker> [n | query_id file] [--kinds KIND ...] [--reverse | --shuffle N]
     [--data DIR]
     (default all queries of the BM25 runs, every kind of query, data/)
- reranker: a key of RERANKERS, or bm25 (no model: writes only the control setting in BM25's own order).
- for each kind of query (retrieve.QUERIES, or those in --kinds), candidates come from BM25 with the same kind,
  <data>/runs/bm25-<kind>.run:
  - real: BM25's top 20 -> <data>/runs/<reranker>-<kind>.run
  - control: plus every member of the query's source family (the source passage and its versions, adr/0007) not
    among them, placed by its BM25 score from the same index (most are below BM25's top 100, so not in the run)
    -> <reranker>-<kind>-ctrl.run
- each run: the reranked candidates, then the rest of the BM25 run in its order without them, 100 per query; those
  get scores below every candidate's.
- passages are truncated to 512 tokens.
- luna, luna-quality: listwise (Luna); the API key comes from OPENAI_API_KEY. --reverse gives the model the candidates
  in reverse BM25 order, to check how much its ranking follows the order it reads them in; its runs end in -rev.
  --shuffle N ranks N shuffles of each candidate list and averages the scores (shuffled_rank); its runs end in -shufN.
"""
import argparse
import hashlib
import json
import random
import re
import time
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


def truncate(tokenizer, text):
    ids = tokenizer.encode(text, add_special_tokens=False)
    return text if len(ids) <= MAX_TOKENS else tokenizer.decode(ids[:MAX_TOKENS])


def parse_permutation(text, n):
    """Candidate indices (0-based) in the order the reply lists them, and whether the reply was a clean permutation
    of 1..n. As RankGPT parses, every number counts as an identifier; out-of-range ones and repeats are dropped, and
    the missing ones follow in their original order."""
    numbers = [int(m) - 1 for m in re.findall(r"\d+", text)]
    order = list(dict.fromkeys(i for i in numbers if 0 <= i < n))
    return order + [i for i in range(n) if i not in order], len(numbers) == len(order) == n


def shuffled_rank(rank, key, docs, n):
    """Permutation self-consistency (Tang et al., NAACL 2024), aggregated by mean score: rank(docs) -> [(doc_id,
    score)] is called on n shuffles of docs, each seeded by key and its index, so a rerun asks the same requests and
    reads them from the cache. Returns [(doc_id, mean score)] best first."""
    total = dict.fromkeys((d for d, _ in docs), 0.0)
    for i in range(n):
        order = docs[:]
        random.Random(f"{key} {i}").shuffle(order)
        for d, score in rank(order):
            total[d] += score / n
    return sorted(total.items(), key=lambda x: -x[1])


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

    def score(self, pairs):
        texts = [f"<Instruct>: {self.instruction}\n<Query>: {q}\n<Document>: {truncate(self.tokenizer, d)}"
                 for q, d in pairs]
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


class Luna:
    """Listwise, as RankGPT (Sun et al., EMNLP 2023): all candidates of a query, numbered, in one request; the reply
    is a permutation such as [3] > [1] > ..., parsed by parse_permutation. The score is the position from the end, so
    the first gets the highest. Passages are truncated to 512 tokens of Qwen3's tokenizer (OpenAI does not publish
    the model's; Qwen3's byte-level BPE decodes back to the original text, unlike MiniLM's lowercasing one).
    Responses API without reasoning, as RankGPT's chat models, on the Flex tier (half price, slower; the tier is not
    part of the request's hash, so replies cached before it stay valid); every reply is appended to <data>/rerank/<name>.jsonl
    under a hash of the request, and a rerun reads it back instead of calling again."""

    model = "gpt-6-luna"
    effort = "none"
    service_tier = "flex"
    price = {"input": 0.05, "cached": 0.005, "output": 0.25}  # US$ per MTok, flex tier, prompts < 272k
    instructions = "You are an intelligent assistant that ranks passages by {criterion} to a search query."
    prompt = ("I will provide you with {n} passages, each indicated by a numerical identifier []. Rank the passages "
              "based on {criterion} to the search query: {query}\n\n{passages}\n\nSearch Query: {query}\n"
              "Rank the {n} passages above based on {criterion} to the search query.{guidance} List all of them in "
              "descending order using their identifiers, the best first. The output format should be [] > [], e.g., "
              "[2] > [1]. Only respond with the ranking results; do not say any word or explain.")

    def __init__(self, data, name, criterion, guidance=""):
        from openai import OpenAI
        from transformers import AutoTokenizer

        self.client = OpenAI(timeout=900)  # flex replies can be slow
        self.tokenizer = AutoTokenizer.from_pretrained(Qwen3.model)
        self.criterion, self.guidance = criterion, guidance
        self.cache_path = data / "rerank" / f"{name}.jsonl"
        self.cache_path.parent.mkdir(exist_ok=True)
        self.cache = {}
        if self.cache_path.exists():
            with open(self.cache_path) as f:
                self.cache = {r["key"]: r for r in map(json.loads, f)}
        self.requests = self.failures = 0
        self.usage = {"calls": 0, "input": 0, "cached": 0, "output": 0, "reasoning": 0}  # new API calls only

    def rank(self, query, docs):
        """docs: [(doc_id, text)] in first-stage order -> [(doc_id, score)] best first."""
        passages = "\n\n".join(f"[{i}] {truncate(self.tokenizer, t)}" for i, (_, t) in enumerate(docs, 1))
        request = {"model": self.model, "reasoning": {"effort": self.effort},
                   "instructions": self.instructions.format(criterion=self.criterion),
                   "input": self.prompt.format(n=len(docs), query=query, passages=passages, criterion=self.criterion,
                                               guidance=self.guidance and " " + self.guidance)}
        key = hashlib.sha256(json.dumps(request, sort_keys=True).encode()).hexdigest()
        if key not in self.cache:
            r = self.create(request)
            u = r.usage
            record = {"key": key, "query": query, "doc_ids": [d for d, _ in docs], "reply": r.output_text,
                      "usage": {"input": u.input_tokens, "cached": u.input_tokens_details.cached_tokens,
                                "output": u.output_tokens, "reasoning": u.output_tokens_details.reasoning_tokens}}
            with open(self.cache_path, "a") as f:  # one line per reply, so an interrupted run keeps what it paid for
                f.write(json.dumps(record) + "\n")
            self.cache[key] = record
            self.usage["calls"] += 1
            for k, v in record["usage"].items():
                self.usage[k] += v
        record = self.cache[key]
        self.requests += 1
        order, clean = parse_permutation(record["reply"], len(docs))
        self.failures += not clean
        return [(docs[i][0], float(len(docs) - p)) for p, i in enumerate(order)]

    def create(self, request, first_wait=60, max_wait=600):
        """Flex answers 429 while it has no capacity, sometimes for hours: wait (doubling up to max_wait seconds) and
        try again until it answers. A 429 for exhausted credits or quota is raised, since waiting does not help."""
        from openai import RateLimitError

        wait = first_wait
        while True:
            try:
                return self.client.responses.create(**request, service_tier=self.service_tier)
            except RateLimitError as e:
                if e.type == "insufficient_quota":  # no credits or quota left: code credit_balance_exhausted, among others
                    raise
                print(f"429 ({e.message[:80]}), retrying in {wait} s", flush=True)
                time.sleep(wait)
                wait = min(wait * 2, max_wait)

    def report(self):
        u = self.usage
        cost = ((u["input"] - u["cached"]) * self.price["input"] + u["cached"] * self.price["cached"]
                + u["output"] * self.price["output"]) / 1e6
        return (f"{self.model}: {self.requests} requests, {u['calls']} new API calls (the rest from the cache): input "
                f"{u['input']} tokens ({u['cached']} cached), output {u['output']} ({u['reasoning']} reasoning), "
                f"US${cost:.4f}; "
                f"{self.failures} replies not a clean permutation")


# the problems are the 7 slop codes of deslop.slop.prompts (adr/0010), described as defects, not as the operations
# W3 used to inject them
QUALITY_GUIDANCE = (
    "Judge quality as an encyclopedia editor would. A good passage states specific, accurate facts plainly, stays on "
    "its topic, attributes its claims, and reads in a neutral tone. A poor passage has problems such as vague or "
    "padded wording that says little, repetition or formulaic phrasing, drift into general background, errors or "
    "unsupported claims, one-sided or sweeping judgements, illogical or disjointed flow, and promotional, overwrought, "
    "jargon-heavy or unnatural language. Relevance comes first: do not rank a passage higher for being well written "
    "if it does not address the query. Among passages that address the query, rank those with such problems below "
    "those without. Differences in fluency or style alone, without the problems above, do not make one passage better "
    "than another.")

RERANKERS = {
    "minilm": lambda data: MiniLM(),
    "qwen3": lambda data: Qwen3(),
    "luna": lambda data: Luna(data, "luna", "their relevance"),
    "luna-quality": lambda data: Luna(data, "luna-quality", "their relevance and quality", QUALITY_GUIDANCE),
}


def main(reranker, subset, data, kinds=tuple(QUERIES), reverse=False, shuffle=0):
    if reranker != "bm25" and reranker not in RERANKERS:
        raise ValueError(f"unknown reranker {reranker!r}; use bm25 or one of {list(RERANKERS)}")
    docs = load_index(data)
    text = dict(zip(docs.doc_id, docs.text))
    position = {d: i for i, d in enumerate(docs.doc_id)}
    fam = families(data)
    source = pd.read_parquet(data / "queries/queries.parquet", columns=["query_id", "source_doc_id"])
    source = dict(zip(source.query_id, source.source_doc_id))
    index = bm25_index(docs.text.tolist())
    model = RERANKERS[reranker](data) if reranker != "bm25" else None
    if (reverse or shuffle) and not isinstance(model, Luna):
        raise ValueError("--reverse and --shuffle only apply to a listwise reranker")
    if reverse and shuffle:
        raise ValueError("--reverse and --shuffle exclude each other")
    rev = "-rev" if reverse else f"-shuf{shuffle}" if shuffle else ""

    for kind in kinds:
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
        if isinstance(model, Luna):  # listwise: each candidate list is one request
            def rank_one(q, c):
                docs = [(d, text[d]) for d, _ in c][::-1 if reverse else 1]
                if shuffle:
                    return shuffled_rank(lambda order: model.rank(queries[q], order), q, docs, shuffle)
                return model.rank(queries[q], docs)

            def rerank(cands):
                return {q: rank_one(q, c) for q, c in cands.items()}

            runs = {f"{reranker}-{kind}{rev}": rerank(real), f"{reranker}-{kind}-ctrl{rev}": rerank(ctrl)}
        elif model:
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
    if isinstance(model, Luna):
        print(model.report())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("reranker", help=f"bm25 or one of {list(RERANKERS)}")
    ap.add_argument("subset", nargs="?", help="number of leading queries, or a file with one query_id per line")
    ap.add_argument("--kinds", nargs="+", choices=list(QUERIES), default=list(QUERIES))
    ap.add_argument("--reverse", action="store_true", help="listwise only: candidates in reverse BM25 order")
    ap.add_argument("--shuffle", type=int, default=0, help="listwise only: average over N shuffled candidate orders")
    ap.add_argument("--data", type=Path, default=Path("data"))
    a = ap.parse_args()
    subset = int(a.subset) if a.subset and a.subset.isdigit() else Path(a.subset).read_text().split() if a.subset else None
    main(a.reranker, subset, a.data, a.kinds, a.reverse, a.shuffle)

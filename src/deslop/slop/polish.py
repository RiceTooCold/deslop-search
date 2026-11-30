"""AI-polished passages: Claude fixes grammar and flow of FA/GA source passages without adding or removing content,
a control that AI touched but did not make worse.
Run: uv run python -m deslop.slop.polish [corpus_dir] [queries_dir] [out_dir] [n]
     (default data/corpus, data/queries, data/slop, 100) -> <out_dir>/polish.parquet; needs ANTHROPIC_API_KEY
- passages: the source passages of the first n queries (queries.parquet is in random order, so a random sample)
- doc_id = {source_doc_id}_polish
- status: "ok", or why the row should not be used: the stop reason, or the first content check it fails
  (paragraph count, numbers, added Markdown, length ratio, unchanged); a passage that fails is requested again, up to ATTEMPTS
  times in all, and the last failure is kept so the failure rate stays visible
- edit_ratio: share of whitespace tokens changed, 0 = identical to the source
"""
import re
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from difflib import SequenceMatcher
from pathlib import Path

import anthropic
import pandas as pd

from deslop.corpus.normalize import WORD_RE

MODEL = "claude-haiku-5-5"
EFFORT = "low"
WORKERS = 8
ATTEMPTS = 3
MIN_LENGTH, MAX_LENGTH = 0.85, 1.15  # polished / source word count
NUMBER_RE = re.compile(r"\d+(?:[.,]\d+)*")
MARKUP_RE = re.compile(r"[*_#`^]")  # Markdown the model may add to plain text
POLISH_COLUMNS = ["doc_id", "source_doc_id", "model", "text", "words", "edit_ratio", "status", "attempts",
                  "input_tokens", "output_tokens"]

SYSTEM = """You are a copy editor. The user sends a passage from an English Wikipedia article. Improve its grammar, \
punctuation and fluency: fix errors and rephrase awkward or hard-to-read sentences.

Do not change what the passage says:
- Keep every fact, name, number, date and claim, written the same way: keep numerals as numerals (do not spell \
them out), do not add or remove thousands separators, and do not use superscripts, subscripts or other symbols that \
the passage does not use.
- Do not add information, explanations, examples, transitions that make new claims, or a summary.
- Do not remove or merge away any information, and do not reorder it.
- Do not correct or update facts, even if you believe they are wrong or out of date.
- Keep quotations exactly as written.
- Keep exactly the same paragraphs: do not split or join them, and separate them by a blank line.
- Keep the same variety of English (British or American).

Reply with the edited passage only, as plain text without Markdown, and without any preamble or notes."""


def pick(queries, passages, n):
    """Passages of the first n queries, in query order."""
    return passages.set_index("doc_id").loc[queries.source_doc_id.head(n)].reset_index()


def edit_ratio(src, out):
    return 1 - SequenceMatcher(None, src.split(), out.split(), autojunk=False).ratio()


def check(src, out):
    """'ok', or the first content check the polished text fails."""
    if len(out.split("\n\n")) != len(src.split("\n\n")):
        return "paragraphs"
    if Counter(NUMBER_RE.findall(out)) != Counter(NUMBER_RE.findall(src)):
        return "numbers"
    if len(MARKUP_RE.findall(out)) > len(MARKUP_RE.findall(src)):
        return "markup"
    if not MIN_LENGTH <= len(WORD_RE.findall(out)) / len(WORD_RE.findall(src)) <= MAX_LENGTH:
        return "length"
    if edit_ratio(src, out) == 0:
        return "unchanged"
    return "ok"


def polish(client, row):
    """Up to ATTEMPTS requests, stopping at the first that passes check; tokens are summed over all attempts."""
    tokens_in = tokens_out = 0
    for attempt in range(1, ATTEMPTS + 1):
        r = client.messages.create(model=MODEL, max_tokens=16000, system=SYSTEM, output_config={"effort": EFFORT},
                                   messages=[{"role": "user", "content": row.text}])
        tokens_in, tokens_out = tokens_in + r.usage.input_tokens, tokens_out + r.usage.output_tokens
        out = "".join(b.text for b in r.content if b.type == "text").strip()
        status = check(row.text, out) if r.stop_reason == "end_turn" else f"stop:{r.stop_reason}"
        if status == "ok":
            break
    return {"doc_id": f"{row.doc_id}_polish", "source_doc_id": row.doc_id, "model": MODEL, "text": out,
            "words": len(WORD_RE.findall(out)), "edit_ratio": edit_ratio(row.text, out), "status": status,
            "attempts": attempt, "input_tokens": tokens_in, "output_tokens": tokens_out}


def main(corpus, queries, out, n):
    passages = pd.read_parquet(Path(corpus) / "passages.parquet", columns=["doc_id", "text"])
    src = pick(pd.read_parquet(Path(queries) / "queries.parquet"), passages, n)
    client = anthropic.Anthropic()
    with ThreadPoolExecutor(WORKERS) as pool:
        d = pd.DataFrame(list(pool.map(lambda row: polish(client, row), src.itertuples())))[POLISH_COLUMNS]
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    d.to_parquet(out / "polish.parquet", index=False)
    print(d.status.value_counts().to_string())
    print(d.attempts.value_counts().sort_index().to_string())
    print(f"edit_ratio median {d.edit_ratio.median():.3f}; tokens in {d.input_tokens.sum()}, out {d.output_tokens.sum()}")
    print("saved", out / "polish.parquet")


if __name__ == "__main__":
    args = sys.argv[1:]
    defaults = ["data/corpus", "data/queries", "data/slop", "100"]
    corpus, queries, out, n = args + defaults[len(args):]
    main(corpus, queries, out, int(n))

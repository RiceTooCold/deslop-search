"""W3 rewrites: a slop version and an AI-polished version of each source passage, and the dataset that holds them with
the originals (tables: adr/0010).
Run: uv run python -m deslop.slop.generate [corpus_dir] [queries_dir] [out_dir] [n | query_id file]
     (default data/corpus, data/queries, data/slop, 100); needs ANTHROPIC_API_KEY
- passages: the source passages of the first n queries (queries.parquet is in random order, so a random sample), or
  of the queries listed in a file, one query_id per line (W2's subset_1000_query_ids.txt); a passage that drops out of
  the list drops out of the tables
- versions: slop_all (prompts.SLOP_SYSTEM, JSON with the edits it made) and polish (prompts.POLISH_SYSTEM, plain text)
- a version that fails its checks is requested again, up to ATTEMPTS times in all; each retry shows the model its
  rejected reply and why it was rejected (feedback)
- every result lands in <out_dir>/raw.jsonl as it finishes; a rerun skips versions already ok under the same prompt,
  model and effort, so a stopped run resumes, a larger n only requests the new passages, and failed versions are retried
  starting from their last rejected reply; a version the model refused is not requested again (a refusal repeats)
- out: dataset.parquet (originals + versions), versions.parquet (versions only, for deslop.eval.evaluate),
  slop_spans.parquet (one row per slop edit); versions still failing are left out and listed
"""
import hashlib, json, math, re, sys  # noqa: E401
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from types import SimpleNamespace

import anthropic
import pandas as pd

from deslop.corpus.normalize import WORD_RE
from deslop.eval.evaluate import SLOP_PREFIX, VERSION_COLUMNS
from deslop.slop.prompts import CODES, COVERAGE, POLISH_SYSTEM, SLOP_MESSAGE, SLOP_SCHEMA, SLOP_SYSTEM

MODEL = "claude-haiku-5-5"
MAX_TOKENS = 16000
WORKERS = 16
ATTEMPTS = 3
SLOP, POLISH = f"{SLOP_PREFIX}{COVERAGE}", "polish"
QUALITY = {"original": 1, POLISH: 1, SLOP: 0}  # polishing keeps the quality; the scale is ours (adr/0007)
SETTLED = ("ok", "stop:refusal")  # statuses a rerun does not request again
PRICE = {"input": 0.10, "cache_write": 0.125, "cache_read": 0.01, "output": 0.50}  # US$ per MTok, prompts < 100k
MIN_LENGTH, MAX_LENGTH = 0.85, 1.15  # polished / source word count
NUMBER_RE = re.compile(r"\d+(?:[.,]\d+)*")
MARKUP_RE = re.compile(r"[*_#`^]")  # Markdown the model may add to plain text
BREAK_RE = re.compile(r"\n+")
DATASET_COLUMNS = ["doc_id", "source_doc_id", "query_id", "version", "quality", "codes", "text", "words", "title",
                   "section_title", "grade"]
SPAN_COLUMNS = ["doc_id", "span_id", "text", "codes", "subtypes", "source_text", "rationale"]


def words(text):
    return len(WORD_RE.findall(text))


def budget(n):
    return n * 11 // 10  # floor(1.10 × N) without float rounding


def paragraphs(text):
    return len(re.split(r"\n\s*\n", text))


def check_polish(src, out):
    """'ok', or the first content check the polished text fails."""
    if BREAK_RE.findall(out) != BREAK_RE.findall(src):  # blank lines and single line breaks, in order
        return "paragraphs"
    if Counter(NUMBER_RE.findall(out)) != Counter(NUMBER_RE.findall(src)):
        return "numbers"
    if len(MARKUP_RE.findall(out)) > len(MARKUP_RE.findall(src)):
        return "markup"
    if not MIN_LENGTH <= words(out) / words(src) <= MAX_LENGTH:
        return "length"
    if out.split() == src.split():
        return "unchanged"
    return "ok"


def check_slop(src, out):
    """'ok', or the first check the slop JSON fails."""
    text = out["degraded_text"]
    if words(text) > budget(words(src)):
        return "length"
    if text.split() == src.split():
        return "unchanged"
    if paragraphs(text) != paragraphs(src):
        return "paragraphs"
    if any(s["text"] not in text for s in out["spans"]):  # "" (a pure deletion) is in every text
        return "span"
    if not any(s["codes"] for s in out["spans"]):
        return "no_codes"
    return "ok"


def feedback(kind, row, status, out):
    """Why a reply failed its check, in words for the next attempt; None when a plain retry is all there is."""
    if status == "json" or ":" in status:  # stop:<reason>, error:<exception>: nothing in the reply to correct
        return None
    src = row.text
    text = out["degraded_text"] if kind == SLOP else out
    n = words(src)
    if status == "paragraphs":
        n_par = paragraphs(src)
        # quote the words around each single line break: one inside a sentence looks like a typo the model fixes
        singles = [f'"{" ".join(src[:m.start()].split()[-3:])}" and "{" ".join(src[m.end():].split()[:3])}"'
                   for m in re.finditer(r"(?<!\n)\n(?!\n)", src)]
        return (f"The passage has {n_par} paragraph{'' if n_par == 1 else 's'} separated by blank lines"
                + (f", and a single line break between {', between '.join(singles)}" if singles else "")
                + ". Keep every blank line and line break exactly where the passage has it, even one that looks like "
                "a mistake, and add no others.")
    if status == "length":
        limit = (f"at most {budget(n)}" if kind == SLOP else
                 f"between {math.ceil(MIN_LENGTH * n)} and {math.floor(MAX_LENGTH * n)}")
        return f"It has {words(text)} words; it must have {limit} words."
    if status == "numbers":
        lost = Counter(NUMBER_RE.findall(src)) - Counter(NUMBER_RE.findall(text))
        added = Counter(NUMBER_RE.findall(text)) - Counter(NUMBER_RE.findall(src))
        return (f"It changed numbers: write {', '.join(lost.elements()) or 'every number'} exactly as the passage does"
                + (f", and do not write {', '.join(added.elements())}." if added else "."))
    if status == "markup":
        return "It used Markdown characters (* _ # ` ^); reply in plain text."
    if status == "unchanged":
        return "It repeats the passage unchanged; " + ("improve at least one sentence." if kind == POLISH else
                                                       "apply the edits you planned.")
    if status == "span":
        missing = next(s["text"] for s in out["spans"] if s["text"] not in text)
        return f"The span text {missing!r} does not occur in degraded_text; copy every span text exactly from it."
    if status == "no_codes":
        return "No span carries a slop code; label each span with its codes."
    return None


def slop_message(row):
    n = words(row.text)
    return SLOP_MESSAGE.format(title=row.title, section=row.section_title, n=n, budget=budget(n), text=row.text)


KINDS = {
    SLOP: SimpleNamespace(system=SLOP_SYSTEM, message=slop_message, template=SLOP_MESSAGE, check=check_slop,
                          output_config={"effort": "medium", "format": {"type": "json_schema", "schema": SLOP_SCHEMA}}),
    POLISH: SimpleNamespace(system=POLISH_SYSTEM, message=lambda row: row.text, template="{text}", check=check_polish,
                            output_config={"effort": "low"}),
}


def prompt_id(kind):
    """Short hash of everything that shapes a request except the passage, so a changed prompt is regenerated."""
    k = KINDS[kind]
    key = json.dumps([MODEL, k.system, k.template, k.output_config], sort_keys=True)
    return hashlib.sha256(key.encode()).hexdigest()[:12]


def pick(queries, passages, subset):
    """Source passages of the first subset queries, or of the query_ids in the list subset, in query order, with their
    query_id."""
    if isinstance(subset, int):
        q = queries.head(subset)
    else:
        assert set(subset) <= set(queries.query_id), f"unknown query_id: {sorted(set(subset) - set(queries.query_id))[:5]}"
        q = queries[queries.query_id.isin(subset)]
    q = q[["query_id", "source_doc_id"]]
    src = q.merge(passages, left_on="source_doc_id", right_on="doc_id", validate="one_to_one")
    assert len(src) == len(q), "a source_doc_id is missing from the passages"
    return src.drop(columns="source_doc_id")


def generate(client, kind, row, previous=None):
    """One version of row: up to ATTEMPTS requests, stopping at the first that passes its check; tokens are summed over
    all attempts. A retry, the first one too when previous (an earlier run's failed result) is given, shows the model
    the rejected reply and the feedback. API errors left after the SDK's own retries become the status, so a rerun
    requests the version again."""
    k, used = KINDS[kind], Counter()
    rejected = (previous["status"], previous["output"]) if previous else None
    for attempt in range(1, ATTEMPTS + 1):
        messages = [{"role": "user", "content": k.message(row)}]
        note = rejected and feedback(kind, row, *rejected)
        if note:
            reply = json.dumps(rejected[1], ensure_ascii=False) if kind == SLOP else rejected[1]
            messages += [{"role": "assistant", "content": reply}, {"role": "user", "content":
                         f"That reply was rejected. {note} Reply again, following every instruction."}]
        try:
            # the breakpoint on the system prompt caches the part all requests of a kind share
            r = client.messages.create(model=MODEL, max_tokens=MAX_TOKENS, output_config=k.output_config,
                                       system=[{"type": "text", "text": k.system, "cache_control": {"type": "ephemeral"}}],
                                       messages=messages)
        except anthropic.APIError as e:
            status, out = f"error:{type(e).__name__}", str(e)
            continue
        used.update(input=r.usage.input_tokens, output=r.usage.output_tokens,
                    cache_read=r.usage.cache_read_input_tokens or 0, cache_write=r.usage.cache_creation_input_tokens or 0)
        out = "".join(b.text for b in r.content if b.type == "text").strip()
        if r.stop_reason != "end_turn":
            status = f"stop:{r.stop_reason}"
            continue
        if kind == SLOP:
            try:
                out = json.loads(out)
            except json.JSONDecodeError:
                status = "json"
                continue
        status = k.check(row.text, out)
        if status == "ok":
            break
        rejected = (status, out)
    return {"kind": kind, "doc_id": row.doc_id, "prompt_id": prompt_id(kind), "status": status, "attempts": attempt,
            "output": out, **{f"{t}_tokens": used[t] for t in PRICE}}


def run(client, todo, raw_path):
    """Generate every (kind, row, previous result or None) in todo, appending each result to raw_path as soon as it
    finishes."""
    with ThreadPoolExecutor(WORKERS) as pool, open(raw_path, "a", encoding="utf-8") as f:
        futures = [pool.submit(generate, client, kind, row, previous) for kind, row, previous in todo]
        for n, done in enumerate(as_completed(futures), 1):
            f.write(json.dumps(done.result(), ensure_ascii=False) + "\n")
            f.flush()
            if n % 50 == 0 or n == len(futures):
                print(f"generated {n}/{len(futures)}", flush=True)


def records(raw_path):
    """Results in raw_path made with the current prompt of their kind, oldest first."""
    if not raw_path.exists():
        return []
    ids = {kind: prompt_id(kind) for kind in KINDS}
    rs = [json.loads(line) for line in raw_path.read_text(encoding="utf-8").splitlines()]
    return [r for r in rs if ids.get(r["kind"]) == r["prompt_id"]]


def latest(rs):
    """(kind, doc_id) -> its last result."""
    return {(r["kind"], r["doc_id"]): r for r in rs}


def assemble(src, results):
    """(dataset, versions, spans) from the source passages and their ok results {(kind, doc_id): result}."""
    rows, spans = [], []
    for p in src.itertuples():
        base = {"source_doc_id": p.doc_id, "query_id": p.query_id, "title": p.title, "section_title": p.section_title,
                "grade": p.grade}
        rows.append({**base, "doc_id": p.doc_id, "version": "original", "codes": [], "text": p.text})
        for kind in KINDS:
            if (kind, p.doc_id) not in results:
                continue
            out, doc_id = results[kind, p.doc_id]["output"], f"{p.doc_id}_{kind}"
            if kind == SLOP:
                rows.append({**base, "doc_id": doc_id, "version": kind, "text": out["degraded_text"],
                             "codes": [c for c in CODES if any(c in s["codes"] for s in out["spans"])]})
                spans += [{"doc_id": doc_id, "span_id": s["id"], **{c: s[c] for c in SPAN_COLUMNS[2:]}}
                          for s in out["spans"]]
            else:
                rows.append({**base, "doc_id": doc_id, "version": kind, "codes": [], "text": out})
    d = pd.DataFrame(rows)
    d["quality"] = d.version.map(QUALITY)
    d["words"] = d.text.map(words)
    d = d[DATASET_COLUMNS]
    return d, d[d.version != "original"].reset_index(drop=True), pd.DataFrame(spans, columns=SPAN_COLUMNS)


def check_dataset(d):
    """Raise AssertionError if d is not a valid dataset table (as read from dataset.parquet)."""
    assert list(d.columns) == DATASET_COLUMNS and set(VERSION_COLUMNS) <= set(d.columns), list(d.columns)
    assert d.doc_id.is_unique, d[d.doc_id.duplicated(keep=False)].doc_id.head()
    assert d.version.isin(QUALITY).all(), d.version.unique()
    assert (d.quality == d.version.map(QUALITY)).all() and d.quality.dtype.kind == "i"
    assert not d.duplicated(["source_doc_id", "version"]).any(), "a passage has two rows of one version"
    originals = d[d.version == "original"]
    assert (originals.doc_id == originals.source_doc_id).all() and d.source_doc_id.isin(originals.doc_id).all()
    assert all(len(c) == 0 for c in d[d.version != SLOP].codes) and all(len(c) for c in d[d.version == SLOP].codes)


def report(src, results, d, rs):
    """Print status and retry counts per version, length ratios, code counts, the cost so far and what is missing."""
    for kind in KINDS:
        last = [results[kind, p] for p in src.doc_id if (kind, p) in results]
        print(f"{kind}: status {dict(Counter(r['status'] for r in last))}, "
              f"attempts {dict(sorted(Counter(r['attempts'] for r in last).items()))}")
    ratio = d.words / d.source_doc_id.map(d[d.version == "original"].set_index("doc_id").words)
    print("median words / source words:", ratio.groupby(d.version).median().round(3).to_dict())
    print("slop passages per code:", d[d.version == SLOP].codes.explode().value_counts().to_dict())
    tokens = {t: sum(r[f"{t}_tokens"] for r in rs) for t in PRICE}
    print("tokens of the current prompts (all runs):", tokens,
          f"≈ US${sum(tokens[t] * PRICE[t] for t in PRICE) / 1e6:.2f}")
    missing = [(kind, p) for p in src.doc_id for kind in KINDS if results.get((kind, p), {}).get("status") != "ok"]
    print(f"{len(src) - len({p for _, p in missing})}/{len(src)} passages have every version", flush=True)
    for kind, p in missing:
        print("  missing", kind, p, results.get((kind, p), {}).get("status", "not requested"))


def main(corpus, queries, out, subset):
    passages = pd.read_parquet(Path(corpus) / "passages.parquet",
                               columns=["doc_id", "title", "section_title", "grade", "text"])
    src = pick(pd.read_parquet(Path(queries) / "queries.parquet"), passages, subset)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    raw = out / "raw.jsonl"
    done = latest(records(raw))
    todo = [(kind, p, done.get((kind, p.doc_id))) for kind in KINDS for p in src.itertuples()
            if done.get((kind, p.doc_id), {}).get("status") not in SETTLED]
    print(f"{len(src)} passages, {len(todo)} versions to generate", flush=True)
    if todo:
        run(anthropic.Anthropic(), todo, raw)
    rs = records(raw)
    results = latest(rs)
    d, versions, spans = assemble(src, {key: r for key, r in results.items() if r["status"] == "ok"})
    check_dataset(d)
    for name, table in [("dataset", d), ("versions", versions), ("slop_spans", spans)]:
        table.to_parquet(out / f"{name}.parquet", index=False)
    report(src, results, d, rs)
    print(f"saved {len(d)} rows to {out / 'dataset.parquet'}, {len(versions)} to versions.parquet, "
          f"{len(spans)} spans to slop_spans.parquet")


if __name__ == "__main__":
    args = sys.argv[1:]
    defaults = ["data/corpus", "data/queries", "data/slop", "100"]
    corpus, queries, out, subset = args + defaults[len(args):]
    main(corpus, queries, out, int(subset) if subset.isdigit() else Path(subset).read_text().split())

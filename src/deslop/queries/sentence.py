"""Sentence queries: each heading query (ADR 0005) rewritten as a natural-language request with a fixed template,
no LLM (ADR 0009).
Run: uv run python -m deslop.queries.sentence [corpus_dir] [queries_dir]   (default data/corpus, data/queries)
-> <queries_dir>/queries_sentence.parquet
- one row per query in queries.parquet, same query_id and order, so qrels.txt and "the first N queries" still apply
- query_sentence: a template picked by the level-2 heading (e.g. "Plot" -> "What is the plot of {title}?"), or the
  generic "Find information about the {heading} of {title}." for headings without their own template
- template: the key of the template used ("generic" for the fallback), to report results per template
"""
import re
import sys
from pathlib import Path

import pandas as pd

SENTENCE_COLUMNS = ["query_id", "source_doc_id", "query_sentence", "template"]
GENERIC = "Find information about the {h} of {t}."

# heading (lowercased, single spaces) -> template; {t} = article title, {h} = heading as written in the sentence
TEMPLATES = {
    "plot": "What is the plot of {t}?",
    "synopsis": "What is the plot of {t}?",
    "premise": "What is the premise of {t}?",
    "background": "What was the background to {t}?",
    "prelude": "What was the background to {t}?",
    "history": "What is the history of {t}?",
    "reception": "How was {t} received?",
    "critical reception": "How was {t} received by critics?",
    "critical response": "How was {t} received by critics?",
    "early life": "Tell me about the early life of {t}.",
    "early years": "Tell me about the early life of {t}.",
    "early life and education": "Tell me about the early life and education of {t}.",
    "personal life": "Tell me about the personal life of {t}.",
    "career": "Tell me about the career of {t}.",
    "professional career": "Tell me about the professional career of {t}.",
    "death": "Tell me about the death of {t}.",
    "legacy": "What is the legacy of {t}?",
    "aftermath": "What happened in the aftermath of {t}?",
    "impact": "What was the impact of {t}?",
    "description": "Give me a description of {t}.",
    "overview": "Give me an overview of {t}.",
    "production": "How was {t} produced?",
    "development": "How was {t} developed?",
    "design": "What is the design of {t}?",
    "construction": "How was {t} built?",
    "gameplay": "What is the gameplay of {t} like?",
    "meteorological history": "What was the meteorological history of {t}?",
    "route description": "What route does {t} follow?",
    "taxonomy": "What is the taxonomy of {t}?",
    "distribution and habitat": "Where does {t} live, and in what habitat?",
    "themes": "What are the themes of {t}?",
    "service history": "What is the service history of {t}?",
}


def _norm(heading):
    return " ".join(str(heading).split())


def _in_sentence(heading):
    """Heading as it reads mid-sentence: lowercase the first letter of an ordinary capitalized word
    ("Political career" -> "political career"), keep acronyms and proper names that start lowercase-unsafe
    ("UFC history", "NASA") as written."""
    h = _norm(heading)
    first = h.split(" ")[0]
    if len(first) > 1 and first[0].isupper() and first[1:].islower():
        return h[0].lower() + h[1:]
    return h


def sentence(title, heading):
    """(template key, sentence) for one article title and level-2 heading."""
    key = _norm(heading).lower()
    template = TEMPLATES.get(key)
    if template is None:
        key, template = "generic", GENERIC
    return key, template.format(t=_norm(title), h=_in_sentence(heading))


def make_sentence_queries(queries, passages):
    """queries.parquet + passages.parquet -> sentence query table (SENTENCE_COLUMNS), same rows and order."""
    src = passages.set_index("doc_id").loc[queries.source_doc_id, ["title", "section_title"]]
    pairs = [sentence(t, s) for t, s in zip(src.title, src.section_title)]
    return pd.DataFrame({
        "query_id": queries.query_id.to_numpy(),
        "source_doc_id": queries.source_doc_id.to_numpy(),
        "query_sentence": [s for _, s in pairs],
        "template": [k for k, _ in pairs],
    })


def check_sentence_queries(s, queries):
    """Raise AssertionError if s is not a valid sentence query table for queries."""
    assert list(s.columns) == SENTENCE_COLUMNS, list(s.columns)
    assert s.query_id.tolist() == queries.query_id.tolist(), "query_id or order differs from queries.parquet"
    assert s.source_doc_id.tolist() == queries.source_doc_id.tolist(), "source_doc_id differs from queries.parquet"
    assert s.query_sentence.str.fullmatch(r"\S.*[.?]").all(), "a sentence is empty or does not end with . or ?"
    assert not s.query_sentence.str.contains(r"\{|\}").any(), "unfilled template"


def main(corpus, queries_dir):
    q = pd.read_parquet(Path(queries_dir) / "queries.parquet")
    d = pd.read_parquet(Path(corpus) / "passages.parquet", columns=["doc_id", "title", "section_title"])
    s = make_sentence_queries(q, d)
    check_sentence_queries(s, q)
    out = Path(queries_dir) / "queries_sentence.parquet"
    s.to_parquet(out, index=False)
    share = (s.template != "generic").mean()
    print(f"{len(s)} sentence queries; own template {share:.1%}, generic {1 - share:.1%}; saved {out}")


if __name__ == "__main__":
    args = sys.argv[1:]
    main(args[0] if args else "data/corpus", args[1] if len(args) > 1 else "data/queries")

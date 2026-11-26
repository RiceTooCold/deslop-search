"""Passage table from the fetched 2022 snapshot: one passage per level-2 section (plus the lead), normalized plain text.
Run: uv run python -m deslop.corpus.passages [data_dir] [--offline]   (default data/) -> <data_dir>/passages.parquet
- status == ok articles only; level 3+ headings merged into their level-2 section, their titles moved to
  subsection_titles with the character offset in `text` where each subsection starts.
- back-matter sections (BACK_MATTER) dropped; passages whose text is empty after normalization dropped.
- doc_id = {page_id}_s{k}: k = position among the article's level-2 sections (lead = 0, dropped ones still
  counted), so ids stay stable if the drop list changes.
- wikiprojects: banner templates on the talk page, resolved to their canonical WikiProject name through the API
  (fetch.resolve_banners, cached in <data_dir>/banner_names.json). --offline (or a
  fetcher still running) uses only the cache plus names that already start with "WikiProject".
"""
import re, sys  # noqa: E401
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import mwparserfromhell as mw
import pandas as pd

from deslop.corpus.fetch import SHELLS, resolve_banners
from deslop.corpus.normalize import RESIDUAL_RE, WORD_RE, to_text

# level-2 headings that are back matter (lowercased, '&' -> 'and', trailing ':' and whitespace stripped);
# taken from the headings that actually occur (see the count printed by main)
BACK_MATTER = {
    "references", "reference", "notes", "note", "see also", "external links", "external link", "further reading",
    "bibliography", "footnotes", "footnote", "citations", "sources", "notes and references", "references and notes",
    "works cited", "cited works", "literature cited", "sources cited", "cited sources", "endnotes",
    "explanatory notes", "general references", "general bibliography", "general sources", "notes and citations",
    "citations and notes", "footnotes and references", "references and footnotes", "notes and sources",
    "sources and references", "references and sources", "references and further reading",
    "further reading and external links", "external links and further reading", "see also and references",
    "bibliography and further reading", "notes, references and sources", "notes and bibliography",
    "references and bibliography", "references cited", "inline citations", "specific references", "online sources",
    "printed sources", "primary sources", "secondary sources", "citation", "source", "related reading",
    "selected bibliography", "references and external links", "notes and further reading", "additional reading",
    "web sources", "book sources", "other sources", "reference notes", "information notes", "informational notes",
    "content notes", "explanatory footnotes", "citation notes", "works consulted", "further information",
    "links", "weblinks", "web links", "related articles", "related pages", "gallery", "image gallery",
    "external sources", "general and cited references", "general and cited sources", "select bibliography",
    "partial bibliography", "additional sources", "external resources", "notes citations and references",
    "notes citations and sources", "sources and external links", "sources and further reading",
}
BACK_MATTER = {" ".join(sorted(w for w in re.findall(r"\w+", x) if w != "and")) for x in BACK_MATTER}


def heading_key(title):
    """Lowercase words without 'and' and punctuation, sorted: "Notes, citations & references" == "references and notes citations"."""
    words = re.findall(r"\w+", title.lower().replace("&", " and "))
    return " ".join(sorted(w for w in words if w != "and"))


LIST_LINE = re.compile(r"^\s*([*#;:]|\{\||\|)")


def list_like(wikitext):
    """Most of the section's (non-blank, non-heading) wikitext is list items or table rows."""
    lines = [ln for ln in re.sub(r"<!--.*?-->", "", wikitext, flags=re.S).splitlines()
             if ln.strip() and not ln.lstrip().startswith("=")]
    total = sum(len(ln) for ln in lines)
    return bool(total) and sum(len(ln) for ln in lines if LIST_LINE.match(ln)) / total > 0.5


def split_article(wikitext):
    """[(k, title or None, [(subtitle or None, wikitext chunk), ...]), ...]; lead first with k=0, title None."""
    code = mw.parse(wikitext)
    secs = [[0, None, [[None, []]]]]
    for node in code.nodes:  # top level only: a heading inside a template or comment is not a split point
        if isinstance(node, mw.nodes.Heading) and node.level <= 2:
            secs.append([len(secs), node.title.strip_code().strip(), [[None, []]]])
        elif isinstance(node, mw.nodes.Heading):
            secs[-1][2].append([node.title.strip_code().strip(), []])
        else:
            secs[-1][2][-1][1].append(str(node))
    return [(k, t, [(st, "".join(ch)) for st, ch in subs]) for k, t, subs in secs]


def article_rows(wikitext):
    rows = []
    for k, title, subs in split_article(wikitext):
        if title is not None and heading_key(title) in BACK_MATTER:
            continue
        parts, sub_titles, offsets, pos, pending = [], [], [], 0, []
        for st, chunk in subs:
            t = to_text(chunk)
            if st is not None:
                sub_titles.append(st)
                offsets.append(None)
                pending.append(len(offsets) - 1)
            if t:
                if parts:
                    pos += 2  # "\n\n" separator
                for i in pending:  # an empty subsection starts where the next text does
                    offsets[i] = pos
                pending = []
                parts.append(t)
                pos += len(t)
        text = "\n\n".join(parts)
        offsets = [len(text) if o is None else o for o in offsets]
        if not WORD_RE.search(text):  # empty, or only punctuation left (e.g. a removed table's dashes)
            continue
        raw = "".join(ch for _, ch in subs)
        rows.append({"k": k, "section_title": title or "", "subsection_titles": sub_titles,
                     "subsection_offsets": offsets, "text": text, "words": len(WORD_RE.findall(text)),
                     "is_lead": k == 0, "list_like": list_like(raw), "residual_markup": len(RESIDUAL_RE.findall(text))})
    return rows


# ---- WikiProjects from the talk page ----
def banner_candidates(talk):
    out = []
    for t in mw.parse(talk).filter_templates(recursive=True):
        raw = re.sub(r"\s+", " ", str(t.name).replace("_", " ")).strip()
        raw = re.sub(r"^(template|subst|msgnw)\s*:\s*", "", raw, flags=re.I)
        if not raw or any(c in raw for c in "{}|#<>[]") or raw.lower() in SHELLS:
            continue
        if raw.lower().startswith(("wikiproject", "wp")) or t.has("class"):
            out.append(raw[0].upper() + raw[1:])
    return list(dict.fromkeys(out))


# ---- the table downstream modules read ----
PASSAGE_COLUMNS = ["doc_id", "page_id", "art_revid", "title", "section_title", "subsection_titles",
                   "subsection_offsets", "stratum", "grade", "wikiprojects", "text", "words", "is_lead", "list_like",
                   "residual_markup"]


def check_passages(d):
    """Raise AssertionError if d is not a valid passage table (as read from passages.parquet)."""
    assert list(d.columns) == PASSAGE_COLUMNS, list(d.columns)
    assert d.doc_id.is_unique, d[d.doc_id.duplicated(keep=False)].doc_id.head()
    k = d.doc_id.str.extract(r"^(\d+)_s(\d+)$")
    assert k.notna().all().all() and (k[0].astype("int64") == d.page_id).all(), "doc_id is not {page_id}_s{k}"
    assert ((k[1] == "0") == d.is_lead).all(), "is_lead must be exactly the _s0 rows"
    assert (d.words > 0).all(), d[d.words <= 0].doc_id.head()
    for doc, titles, offs, text in zip(d.doc_id, d.subsection_titles, d.subsection_offsets, d.text):
        assert len(titles) == len(offs) and all(0 <= o <= len(text) for o in offs), doc
        assert list(offs) == sorted(offs), doc


# ---- driver ----
def one(args):
    data, page_id, revid, talk_revid = args
    wt = (Path(data) / "revisiondata" / str(revid)).read_text(encoding="utf-8")
    talk = (Path(data) / "talk" / str(talk_revid)).read_text(encoding="utf-8")
    h2 = [heading_key(t) for k, t, _ in split_article(wt) if t is not None]
    return page_id, article_rows(wt), banner_candidates(talk), h2


def main(data, offline):
    data = Path(data)
    m = pd.read_parquet(data / "manifest.parquet")
    ok = m[m.status == "ok"].reset_index(drop=True)
    print(f"{len(m)} manifest rows, {len(ok)} ok", flush=True)
    jobs = [(str(data), int(r.page_id), int(r.art_revid), int(r.talk_revid)) for r in ok.itertuples()]
    with ProcessPoolExecutor() as ex:
        res = list(ex.map(one, jobs, chunksize=32))
    heads = pd.Series([h for *_, hs in res for h in hs]).value_counts()
    names = resolve_banners({n for _, _, ns, _ in res for n in ns}, data / "banner_names.json", offline)
    meta = ok.set_index("page_id")
    rows = []
    for page_id, secs, cands, _ in res:
        r = meta.loc[page_id]
        wps = list(dict.fromkeys(names[n] for n in cands if names[n]))
        for s in secs:
            rows.append({"doc_id": f"{page_id}_s{s['k']}", "page_id": page_id, "art_revid": int(r.art_revid),
                         "title": r.title, "stratum": r.stratum, "grade": r.grade, "wikiprojects": wps,
                         **{k: v for k, v in s.items() if k != "k"}})
    d = pd.DataFrame(rows)[PASSAGE_COLUMNS]
    check_passages(d)
    out = data / "passages.parquet"
    d.to_parquet(out)
    kept = heads[~heads.index.isin(BACK_MATTER)]
    print("most common kept level-2 headings:", kept.head(40).to_dict())
    print("dropped back-matter headings:", heads[heads.index.isin(BACK_MATTER)].to_dict())
    print(f"{len(d)} passages from {d.page_id.nunique()} articles; leads {d.is_lead.sum()}; "
          f"list_like {d.list_like.mean():.1%}; no wikiproject {(d.wikiprojects.str.len() == 0).mean():.1%}")
    print(f"residual markup: {(d.residual_markup > 0).mean():.2%} of passages "
          f"({(d[~d.is_lead].residual_markup > 0).mean():.2%} non-lead, "
          f"{(d[d.words >= 150].residual_markup > 0).mean():.2%} of >=150 words)")
    print(d.groupby("grade").agg(passages=("doc_id", "size"), median_words=("words", "median")).to_string())
    print("saved", out, f"{out.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    main(args[0] if args else "data", "--offline" in sys.argv)

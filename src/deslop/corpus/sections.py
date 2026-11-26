"""Section table from the fetched 2022 snapshot: one row per level-2 section (plus the lead), normalized plain text.
Run: uv run python -m deslop.corpus.sections [data_dir] [--offline]   (default data/) -> <data_dir>/sections.parquet
- status == ok articles only; level 3+ headings merged into their level-2 section, their titles moved to
  subsection_titles with the character offset in `text` where each subsection starts.
- back-matter sections (BACK_MATTER) dropped; sections whose text is empty after normalization dropped.
- doc_id = {page_id}_s{k}: k = position among the article's level-2 sections (lead = 0, dropped ones still
  counted), so ids stay stable if the drop list changes.
- wikiprojects: banner templates on the talk page, resolved to their canonical WikiProject name through the API
  (Template: redirects, 50 titles per request, 1 req/s, cached in <data_dir>/banner_names.json). --offline (or a
  fetcher still running) uses only the cache plus names that already start with "WikiProject".
"""
import json, os, re, subprocess, sys, time  # noqa: E401
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import mwparserfromhell as mw
import pandas as pd
import requests

from deslop.corpus.fetch import API, S as FETCH_SESSION

UA = FETCH_SESSION.headers["User-Agent"]
WORD_RE = re.compile(r"\w+(?:['’-]\w+)*")
# markup that should not survive normalization (counted per section in residual_markup)
RESIDUAL_RE = re.compile(r"\{\{|\}\}|\[\[|\]\]|<\s*/?\s*\w+[^>]*>|^\s*[|!]|^=+|&\w+;|thumb\|", re.M)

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

# inline templates whose output is prose; every other template is removed by normalize
def _pos(t):
    return [str(p.value).strip() for p in t.params if not p.showkey]


def _kw(t, k):
    return str(t.get(k).value).strip() if t.has(k) else ""


CONVERT_RANGE = {"-", "–", "to", "and", "or", "x", "×", "by", "+/-", "±", "&", "and(-)", "to(-)"}
UNIT = {"sqmi": "sq mi", "sqkm": "km2", "km2": "km2", "m2": "m2", "sqft": "sq ft", "sqm": "m2", "ft2": "sq ft",
        "acre": "acres", "ha": "ha", "mph": "mph", "km/h": "km/h", "kph": "km/h", "lb": "lb", "ftin": "ft",
        "cuft": "cu ft", "m3": "m3", "F": "°F", "C": "°C", "nmi": "nmi", "kn": "knots", "LT": "long tons",
        "t": "t", "ST": "short tons", "hp": "hp", "kW": "kW", "e6acre": "million acres", "e6km2": "million km2"}


def _convert(t):
    p = _pos(t)
    if len(p) >= 4 and p[1].lower() in CONVERT_RANGE:
        sep = {"-": "–", "to(-)": "to", "and(-)": "and", "+/-": "±"}.get(p[1].lower(), p[1])
        sep = sep if sep in ("–",) else f" {sep} "
        return f"{p[0]}{sep}{p[2]} {UNIT.get(p[3], p[3])}"
    if len(p) >= 2:
        return f"{p[0]} {UNIT.get(p[1], p[1])}"
    return p[0] if p else ""


def _date(t):
    p = [x for x in _pos(t) if x]
    months = ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October",
              "November", "December"]
    try:
        y, mo, d = (p + [None, None, None])[:3]
        if y and mo and d:
            return f"{int(d)} {months[int(mo) - 1]} {int(y)}"
        if y and mo:
            return f"{months[int(mo) - 1]} {int(y)}"
        return y or ""
    except (ValueError, IndexError):
        return " ".join(p[:3])


def _ship(t):
    p = _pos(t)
    return " ".join(x for x in p[:2] if x)


def _prefix_ship(prefix):
    return lambda t: " ".join([prefix] + [x for x in _pos(t)[:1] if x])


def _nth(i):
    return lambda t: (_pos(t) + [""] * (i + 1))[i]


def _last(t):
    p = [x for x in _pos(t) if x]
    return p[-1] if p else ""


def _const(s):
    return lambda t: s


def _money(sym):
    return lambda t: sym + (_pos(t) + [""])[0]


EXPAND = {
    "convert": _convert, "cvt": _convert,
    "lang": _nth(1), "transl": _last, "transliteration": _last, "ill": _nth(0), "interlanguage link": _nth(0),
    "nowrap": _nth(0), "nobr": _nth(0), "small": _nth(0), "smaller": _nth(0), "big": _nth(0), "larger": _nth(0),
    "abbr": _nth(0), "sic": _last, "em": _nth(0), "strong": _nth(0), "var": _nth(0), "mvar": _nth(0),
    "math": _nth(0), "sub": _nth(0), "sup": _nth(0), "visible anchor": _nth(0), "tooltip": _nth(0),
    "nihongo": lambda t: _nth(0)(t) or _nth(1)(t), "linktext": lambda t: "".join(_pos(t)),
    "circa": lambda t: "c. " + _nth(0)(t), "c.": lambda t: "c. " + _nth(0)(t),
    "snd": _const(" – "), "spaced en dash": _const(" – "), "spaced ndash": _const(" – "), "ndash": _const("–"),
    "mdash": _const("—"), "'": _const("&#39;"), "'s": _const("&#39;s"),  # entity: a bare ' merges into ''/''' markup
    # quote-spacing templates ({{' "}} etc.): nested quotes at the edge of a quotation; removing them lost the
    # closing quote ("... 'How does it feel{{' "}}." -> "... 'How does it feel.")
    "'\"": _const("&#39;&quot;"), "' \"": _const("&#39;&quot;"), "\"'": _const("&quot;&#39;"),
    "\" '": _const("&quot;&#39;"), "\"'\"": _const("&quot;&#39;&quot;"), "' '": _const("&#39; &#39;"),
    "'-": _const("&#39;"), "\"-": _const("&quot;"), "''": _const("&#39;&#39;"), "’": _const("’"), "’s": _const("’s"),
 "nbsp": _const(" "), "-": _const("-"),
    "sclass": lambda t: f"{_nth(0)(t)}-class", "sclass2": lambda t: f"{_nth(0)(t)}-class",
    "ship": _ship, "sms": _prefix_ship("SMS"), "hms": _prefix_ship("HMS"), "uss": _prefix_ship("USS"),
    "hmas": _prefix_ship("HMAS"), "hmcs": _prefix_ship("HMCS"), "hmnzs": _prefix_ship("HMNZS"),
    "ss": _prefix_ship("SS"), "rms": _prefix_ship("RMS"), "usns": _prefix_ship("USNS"), "ins": _prefix_ship("INS"),
    "frac": lambda t: (lambda p: f"{p[0]} {p[1]}/{p[2]}" if len(p) >= 3 else "/".join(p))(_pos(t)),
    "flag": _nth(0), "flagcountry": _nth(0), "flagu": _nth(0),
    "birth date": _date, "death date": _date, "start date": _date, "end date": _date, "date": _nth(0),
    "birth date and age": _date, "start date and age": _date,
    "us$": _money("US$"), "usd": _money("US$"), "gbp": _money("£"), "£": _money("£"), "inr": _money("₹"),
    "euro": _money("€"), "€": _money("€"), "yen": _money("¥"), "a$": _money("A$"), "aud": _money("A$"),
    "as of": lambda t: "As of " + " ".join(x for x in _pos(t)[:1]),
    "quote": lambda t: _kw(t, "text") or _nth(0)(t),
}


def _tname(t):
    return re.sub(r"\s+", " ", str(t.name).replace("_", " ")).strip().lower()


def expand_inline(wikitext):
    """Replace prose-producing inline templates (convert, lang, ship names, ...) by their text, innermost first."""
    for _ in range(4):  # nested templates: each pass expands the ones whose name we know
        code = mw.parse(wikitext)
        hit = False
        for t in code.filter_templates(recursive=True):
            n = _tname(t)
            f = EXPAND.get(n) or (_nth(0) if n.startswith("lang-") else None)
            if f is None:
                continue
            try:
                code.replace(t, f(t))
                hit = True
            except ValueError:  # inside an already replaced template
                pass
        wikitext = str(code)
        if not hit:
            break
    return wikitext


LEFT_TAG = re.compile(r"</?\s*(ref|references|span|div|small|big|center|font|br|sup|sub|u|s|i|b|em|strong|abbr|"
                      r"blockquote|poem|nowiki|includeonly|noinclude|onlyinclude|section|mapframe|templatestyles|"
                      r"p|li|ul|ol|dl|dd|dt|hr|tr|td|th|table|gallery|caption)"
                      r"\b[^<>]*/?>", re.I)
LEFT_FILE = re.compile(r"\[\[\s*(?:file|image)\s*:(?:[^\[\]]|\[\[[^\[\]]*\]\])*\]\]", re.I)


def clean(text):
    """Whitespace tidy-up, plus a fallback for markup mwparserfromhell left unparsed (stray </ref>, file links)."""
    text = LEFT_FILE.sub("", LEFT_TAG.sub("", text))
    text = re.sub(r"^\s*\{\|.*?^\s*\|\}[^\n]*$", "", text, flags=re.M | re.S)  # wikitable mw could not parse
    text = re.sub(r"^\s*\|.*$", "", text, flags=re.M)  # its stray rows (prose never starts with |)
    text = re.sub(r"^\s*!(?:.*(?:\||!!).*|.{0,30})$", "", text, flags=re.M)  # header cells; keeps "!Kung people ..."
    for _ in range(5):  # unparsed templates, innermost first
        text, n = re.subn(r"\{\{[^{}]*\}\}", "", text)
        if not n:
            break
    text = re.sub(r"\[\[(?:[^\[\]|]*\|)?([^\[\]|]*)\]\]", r"\1", text)  # unparsed wikilinks -> label
    text = re.sub(r"^\s*=+[^=\n]+=+\s*$", "", text, flags=re.M)  # unparsed headings
    text = text.replace("\xa0", " ").replace("​", "")
    text = re.sub(r"\(\s*[;,]\s*", "(", text)  # "( ; born ...)" left by removed pronunciation templates
    text = re.sub(r"\(\s*\)", "", text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r" +([,.;:!?)])", r"\1", text)
    text = re.sub(r"\( +", "(", text)
    text = re.sub(r"^ +| +$", "", text, flags=re.M)
    return re.sub(r"\n{3,}", "\n\n", text).strip()


H2_RE = re.compile(r"^==(?!=)\s*(.*?)\s*==\s*$", re.M)
DROP_SECTIONS = {"references", "notes", "see also", "external links", "further reading", "bibliography"}
NON_ARTICLE_NS = ("file:", "image:", "category:")


def _is_noise(node):
    if isinstance(node, mw.nodes.Template):
        return True
    if isinstance(node, mw.nodes.Tag):
        return str(node.tag).strip().lower() in {"ref", "references", "table", "gallery"}
    if isinstance(node, mw.nodes.Wikilink):
        return str(node.title).strip().lower().startswith(NON_ARTICLE_NS)
    return False


def normalize(wikitext):
    """Plain prose: back-matter sections, refs, templates, tables, files, categories removed, then strip_code."""
    parts = H2_RE.split(wikitext)  # [lead, title1, body1, ...]; a chunk can still hold an == line from a template
    body = parts[0] + "".join(f"=={t}==" + b for t, b in zip(parts[1::2], parts[2::2])
                              if t.strip().lower() not in DROP_SECTIONS)
    code = mw.parse(body)
    for node in code.filter(recursive=True, matches=_is_noise):
        try:
            code.remove(node)
        except ValueError:  # already gone with a removed parent
            pass
    for h in code.filter_headings():  # headings are not prose
        code.remove(h)
    text = code.strip_code(normalize=True, collapse=True)
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def to_text(wikitext):
    return clean(normalize(expand_inline(wikitext)))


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
SHELLS = {"wikiproject banner shell", "wikiprojectbannershell", "wpbs", "wikiproject banners", "wpb",
          "banner shell", "wikiprojectbanners", "wikiproject banner holder", "bannershell", "wpbannershell"}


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


def fetcher_running():
    return subprocess.run(["pgrep", "-f", r"deslop\.corpus\.(fetch|topup_bc)"], capture_output=True).returncode == 0


def resolve_banners(names, cache_path, offline):
    """name -> canonical WikiProject name ('' if not a WikiProject banner)."""
    cache = json.load(open(cache_path)) if cache_path.exists() else {}
    todo = sorted(set(names) - set(cache))
    if todo and not offline and fetcher_running():
        print("a fetcher is running: not calling the API (serial requests only); using cache + name rule")
        offline = True
    if todo and not offline:
        s = requests.Session()
        s.headers["User-Agent"] = UA
        for i in range(0, len(todo), 50):
            batch = todo[i:i + 50]
            for attempt in range(8):
                time.sleep(1)
                try:
                    r = s.get(API, params={"action": "query", "format": "json", "formatversion": 2, "redirects": 1,
                                           "titles": "|".join("Template:" + n for n in batch)}, timeout=120)
                    if r.status_code == 429 or r.status_code >= 500:
                        time.sleep(int(r.headers.get("retry-after", 30)) + 1)
                        continue
                    r.raise_for_status()
                    q = r.json()["query"]
                    break
                except requests.RequestException as e:
                    print("network error, retrying:", e, flush=True)
                    time.sleep(30)
            else:
                raise RuntimeError("API kept failing")
            # follow each requested title forward (several redirects can share one target, so never map backwards)
            fwd = {x["from"]: x["to"] for key in ("normalized", "redirects") for x in q.get(key, [])}
            exists = {p["title"] for p in q.get("pages", []) if "missing" not in p and "invalid" not in p}
            for n in batch:
                t, hops = "Template:" + n, 0
                while t in fwd and hops < 5:
                    t, hops = fwd[t], hops + 1
                canon = t if t in exists else ""
                c = canon.removeprefix("Template:")
                ok = c.lower().startswith("wikiproject ") and c.lower() not in SHELLS
                cache[n] = c.removeprefix("WikiProject ").strip() if ok else ""
            if (i // 50) % 20 == 0:
                json.dump(cache, open(str(cache_path) + ".tmp", "w"), indent=0)
                os.replace(str(cache_path) + ".tmp", cache_path)
                print(f"banners resolved {min(i + 50, len(todo))}/{len(todo)}", flush=True)
        json.dump(cache, open(str(cache_path) + ".tmp", "w"), indent=0)
        os.replace(str(cache_path) + ".tmp", cache_path)
    fallback = lambda n: n[len("WikiProject "):].strip() if n.lower().startswith("wikiproject ") else ""  # noqa: E731
    return {n: cache[n] if n in cache else fallback(n) for n in names}


# ---- the table downstream modules read ----
SECTION_COLUMNS = ["doc_id", "page_id", "art_revid", "title", "section_title", "subsection_titles",
                   "subsection_offsets", "stratum", "grade", "wikiprojects", "text", "words", "is_lead", "list_like",
                   "residual_markup"]


def check_sections(d):
    """Raise AssertionError if d is not a valid section table (as read from sections.parquet)."""
    assert list(d.columns) == SECTION_COLUMNS, list(d.columns)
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
    d = pd.DataFrame(rows)[SECTION_COLUMNS]
    check_sections(d)
    out = data / "sections.parquet"
    d.to_parquet(out)
    kept = heads[~heads.index.isin(BACK_MATTER)]
    print("most common kept level-2 headings:", kept.head(40).to_dict())
    print("dropped back-matter headings:", heads[heads.index.isin(BACK_MATTER)].to_dict())
    print(f"{len(d)} sections from {d.page_id.nunique()} articles; leads {d.is_lead.sum()}; "
          f"list_like {d.list_like.mean():.1%}; no wikiproject {(d.wikiprojects.str.len() == 0).mean():.1%}")
    print(f"residual markup: {(d.residual_markup > 0).mean():.2%} of sections "
          f"({(d[~d.is_lead].residual_markup > 0).mean():.2%} non-lead, "
          f"{(d[d.words >= 150].residual_markup > 0).mean():.2%} of >=150 words)")
    print(d.groupby("grade").agg(sections=("doc_id", "size"), median_words=("words", "median")).to_string())
    print("saved", out, f"{out.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    main(args[0] if args else "data", "--offline" in sys.argv)

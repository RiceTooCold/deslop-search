"""Wikitext -> plain prose: expand inline templates that produce text, drop the rest of the markup, tidy up."""
import re

import mwparserfromhell as mw

WORD_RE = re.compile(r"\w+(?:['’-]\w+)*")
# markup that should not survive normalization (counted per section in residual_markup)
RESIDUAL_RE = re.compile(r"\{\{|\}\}|\[\[|\]\]|<\s*/?\s*\w+[^>]*>|^\s*[|!]|^=+|&\w+;|thumb\|", re.M)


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

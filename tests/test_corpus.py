import pandas as pd
import pytest

from deslop.corpus.fetch import talk_class
from deslop.corpus.sections import (BACK_MATTER, SECTION_COLUMNS, article_rows, banner_candidates, check_sections, clean,
                                    heading_key, normalize, to_text)


def test_article_rows():
    wt = """{{Short description|Test}}{{Infobox person|name=A}}
'''Alice''' ({{IPA-en|ˈælɪs}}; born 1900) was a {{convert|5|ft|m}} tall [[Paris]]ian.<ref>{{cite web|title=X}}</ref>
== Early life ==
She sailed on {{SMS|Emden}} {{circa|1920}}, a {{sclass|Dresden|cruiser}}.{{sfn|B|2001|p=3}}
[[File:X.jpg|thumb|One of ''Fringe''{{'}}s titles, see [[Y]].]]
It ran {{convert|5|-|10|km|mi}}.<ref>a</ref></ref>
=== Childhood ===
Born in {{lang|fr|Lyon}}.
{| class="wikitable"
| secretcell
|}
=== Empty ===
==== Deeper ====
Deep text.
<!-- == Commented == -->
== Works ==
* ''One''
* ''Two''
* ''Three book with a longer title''
== Notes and references ==
{{reflist}}
== External links ==
* [http://x.org X]
[[Category:People]]
"""
    rows = article_rows(wt)
    assert [r["k"] for r in rows] == [0, 1, 2], rows
    lead, life, works = rows
    assert lead["is_lead"] and lead["text"] == "Alice (born 1900) was a 5 ft tall Parisian.", lead["text"]
    assert life["section_title"] == "Early life" and life["subsection_titles"] == ["Childhood", "Empty", "Deeper"]
    t = life["text"]
    assert t.startswith("She sailed on SMS Emden c. 1920, a Dresden-class.\n\nIt ran 5–10 km.\n"), t
    o = life["subsection_offsets"]
    assert t[o[0]:].startswith("Born in Lyon.") and t[o[2]:].startswith("Deep text.") and o[1] == o[2], (t, o)
    for leak in ("secretcell", "Childhood", "Commented", "cite", "Category", "==", "sfn", "Fringe", "ref"):
        assert leak not in t + lead["text"], leak
    assert works["list_like"] and not life["list_like"] and not works["is_lead"]
    assert all(r["residual_markup"] == 0 for r in rows)
    assert to_text("""chorus: 'How does it feel{{' "}}.<ref/> ''Fringe''{{'s}} \"x{{"'}}y'\"""") == \
        """chorus: 'How does it feel'". Fringe's "x"'y'\"""", to_text("""'How does it feel{{' "}}.""")
    assert heading_key(" Notes & References: ") in BACK_MATTER and heading_key("Notes, citations, and references") in BACK_MATTER
    assert heading_key("Cultural references") not in BACK_MATTER and heading_key("Works") not in BACK_MATTER
    broken = "Intro text.\n{| class=wikitable\n{{row|x}}\n|-\n| a || b\n|}\n! Ref.\n{{cite web|url=a#b|title=T}} [[#X|Label]] after.\n==Map==\n!Kung people live in the Kalahari desert."
    assert clean(broken) == "Intro text.\n\nLabel after.\n\n!Kung people live in the Kalahari desert.", repr(clean(broken))
    talk = "{{WikiProject banner shell|1={{WikiProject Biography|class=C}}{{WPMILHIST|class=B}}}}{{GA|x}}{{Talk header}}"
    assert banner_candidates(talk) == ["WikiProject Biography", "WPMILHIST"], banner_candidates(talk)


def test_normalize_drops_noise():
    wt = """'''Alice''' was born in [[Paris]].<ref>{{cite web|title=X}}</ref> She liked [[cat|cats]].{{cn}}
[[File:Alice.jpg|thumb|Caption words here]]
{| class="wikitable"
| tablecell || secretword
|}
== See also ==
* [[Bob]]
[[Category:People]]"""
    text = normalize(wt)
    assert text.startswith("Alice was born in Paris. She liked cats."), text
    for leak in ("cite web", "Caption", "secretword", "Bob", "Category"):
        assert leak not in text, leak


def test_talk_class():
    assert talk_class("{{WikiProject banner shell|class=GA|1={{WikiProject Film|class=GA}}{{WPMILHIST|class=B}}}}") == "GA"
    assert talk_class("{{Article history|currentstatus=GA}}{{WikiProject Roads|class=A}}") == "GA"
    assert talk_class("{{Article history|currentstatus=FFA}}{{WikiProject X|class=B}}") == "B"


def _table(rows):
    meta = {"page_id": 12, "art_revid": 1, "title": "A", "stratum": "GA", "grade": "GA", "wikiprojects": ["Film"]}
    d = pd.DataFrame([{"doc_id": f"12_s{r['k']}", **meta, **{k: v for k, v in r.items() if k != "k"}} for r in rows])
    return d[SECTION_COLUMNS]


def test_check_sections():
    d = _table(article_rows("Lead text here.\n== Life ==\nOne.\n=== Later ===\nTwo."))
    check_sections(d)
    with pytest.raises(AssertionError):
        check_sections(d.assign(doc_id="12_s1"))
    with pytest.raises(AssertionError):
        check_sections(d.assign(is_lead=False))
    with pytest.raises(AssertionError):
        check_sections(d.drop(columns="words"))

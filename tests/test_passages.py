import pandas as pd
import pytest

from deslop.corpus.passages import BACK_MATTER, PASSAGE_COLUMNS, article_rows, banner_candidates, check_passages, heading_key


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
    assert heading_key(" Notes & References: ") in BACK_MATTER and heading_key("Notes, citations, and references") in BACK_MATTER
    assert heading_key("Cultural references") not in BACK_MATTER and heading_key("Works") not in BACK_MATTER
    talk = "{{WikiProject banner shell|1={{WikiProject Biography|class=C}}{{WPMILHIST|class=B}}}}{{GA|x}}{{Talk header}}"
    assert banner_candidates(talk) == ["WikiProject Biography", "WPMILHIST"], banner_candidates(talk)


def _table(rows):
    meta = {"page_id": 12, "art_revid": 1, "title": "A", "stratum": "GA", "grade": "GA", "wikiprojects": ["Film"]}
    d = pd.DataFrame([{"doc_id": f"12_s{r['k']}", **meta, **{k: v for k, v in r.items() if k != "k"}} for r in rows])
    return d[PASSAGE_COLUMNS]


def test_check_passages():
    d = _table(article_rows("Lead text here.\n== Life ==\nOne.\n=== Later ===\nTwo."))
    check_passages(d)
    with pytest.raises(AssertionError):
        check_passages(d.assign(doc_id="12_s1"))
    with pytest.raises(AssertionError):
        check_passages(d.assign(is_lead=False))
    with pytest.raises(AssertionError):
        check_passages(d.drop(columns="words"))

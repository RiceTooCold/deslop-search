import pandas as pd
import pytest

from deslop.corpus.passages import PASSAGE_COLUMNS
from deslop.queries.heading import QUERY_COLUMNS, check_queries, make_queries, write_qrels


def _passage(page_id, k, section="History", subs=(), grade="GA", words=300, list_like=False):
    return {"doc_id": f"{page_id}_s{k}", "page_id": page_id, "art_revid": 1, "title": f"Article {page_id}",
            "section_title": "" if k == 0 else section, "subsection_titles": list(subs),
            "subsection_offsets": [0] * len(subs), "stratum": grade, "grade": grade, "wikiprojects": [],
            "text": "x", "words": words, "is_lead": k == 0, "list_like": list_like, "residual_markup": 0}


def _passages():
    rows = [
        _passage(1, 0), _passage(1, 1, "Early \n life", subs=["Childhood", ""]),
        _passage(2, 0, grade="FA"), _passage(2, 1, grade="FA", words=50), _passage(2, 2, grade="FA", words=801),
        _passage(3, 1, list_like=True), _passage(3, 2, words=49), _passage(3, 3, section=" "),
        _passage(4, 1, grade="B"), _passage(5, 1, grade="C"),
        *[_passage(6, k, f"Part {k}") for k in range(1, 6)],
    ]
    return pd.DataFrame(rows)[PASSAGE_COLUMNS]


def test_make_queries():
    d = _passages()
    q = make_queries(d)
    check_queries(q, d)
    assert list(q.columns) == QUERY_COLUMNS
    by_doc = q.set_index("source_doc_id")
    # article 3: list, too short, empty heading; 4 and 5: B and C
    assert sorted(by_doc.index.str.split("_").str[0]) == ["1", "2", "6"], by_doc.index
    assert by_doc.loc["1_s1", "query"] == "Article 1 Early life"
    assert by_doc.loc["1_s1", "query_subsections"] == "Article 1 Early life Childhood"
    assert by_doc.loc["2_s1", "query_subsections"] == by_doc.loc["2_s1", "query"]
    assert by_doc.loc["2_s1", "grade"] == "FA"
    picks = {s for seed in range(20) for s in make_queries(d, seed).source_doc_id if s.startswith("6_")}
    assert len(picks) > 1, "the passage of article 6 should depend on the seed"


def test_make_queries_ignores_row_order():
    d = _passages()
    shuffled = d.sample(frac=1, random_state=3).reset_index(drop=True)
    pd.testing.assert_frame_equal(make_queries(d), make_queries(shuffled))


def test_write_qrels(tmp_path):
    q = make_queries(_passages())
    write_qrels(q, tmp_path / "qrels.txt")
    rows = [line.split() for line in (tmp_path / "qrels.txt").read_text().splitlines()]
    assert all(len(r) == 4 and r[1] == "0" and r[3] == "1" for r in rows), rows
    assert [(r[0], r[2]) for r in rows] == list(zip(q.query_id, q.source_doc_id))


def test_check_queries():
    d = _passages()
    q = make_queries(d)
    with pytest.raises(AssertionError):
        check_queries(q.assign(query_id="q00000"))
    with pytest.raises(AssertionError):
        check_queries(q.drop(columns="grade"))
    with pytest.raises(AssertionError):
        check_queries(q.assign(query_subsections=q["query"].str[:-1]))
    bad_source = q.copy()
    bad_source.loc[0, "source_doc_id"] = "3_s1"  # list_like
    with pytest.raises(AssertionError):
        check_queries(bad_source, d)

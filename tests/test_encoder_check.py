from types import SimpleNamespace

import pandas as pd
import pytest

from deslop.rerank import encoder_check as check
from deslop.rerank.encoder import families

ORIGINAL = "He left in 1957. Some admired it."
SLOP = "Therefore, he left in 1965. It is widely regarded as a classic."
SPANS = [SimpleNamespace(text="Therefore, he", source_text="He", codes=["Coherence"]),
         SimpleNamespace(text="in 1965", source_text="in 1957", codes=["Factuality"]),
         SimpleNamespace(text="It is widely regarded as a classic.", source_text="Some admired it.", codes=["Bias"]),
         SimpleNamespace(text="", source_text="however", codes=["Bias"])]  # a pure deletion


def dataset():
    d = pd.DataFrame({"doc_id": ["a", "a_polish", "a_slop_all"], "source_doc_id": ["a"] * 3, "query_id": ["q1"] * 3,
                      "version": ["original", "polish", "slop_all"], "text": [ORIGINAL, ORIGINAL + " ", SLOP]})
    d["slop"] = d.version.str.startswith("slop_")
    return d


def two_families():
    b = {"a": "b", "a_polish": "b_polish", "a_slop_all": "b_slop_all", "q1": "q2"}
    return pd.concat([dataset(), dataset().replace(b)], ignore_index=True)


def test_revert_puts_back_the_chosen_edits():
    assert check.revert(SLOP, SPANS, check.VARIANTS["noex"]) == ("He left in 1965. Some admired it.", 2)
    assert check.revert(SLOP, SPANS, check.VARIANTS["Factuality"]) == (SLOP.replace("1965", "1957"), 1)
    assert check.revert(SLOP, SPANS) == (ORIGINAL, 3)


def test_noex_matches_only_the_prompt_examples():
    assert check.VARIANTS["noex"](SimpleNamespace(text="It is widely  regarded"))
    assert check.VARIANTS["noex"](SimpleNamespace(text="according to the historian John Smith"))
    assert not check.VARIANTS["noex"](SimpleNamespace(text="in 1965"))


def test_summary_reports_how_much_of_the_gap_each_variant_closes():
    d = dataset()
    # shorter scores higher, and the wrong year costs most
    scorer = lambda texts: [-float(len(t)) - 100 * ("1965" in t) for t in texts]  # noqa: E731
    scores = dict(zip(d.doc_id, scorer(d.text)))
    fams = families(d, ["q1"])
    result = check.check_fold(fams, scores, d[d.slop], {"a_slop_all": SPANS}, scorer)
    table = check.summarize([(fams, scores, result)], d)
    assert table.loc["as trained", "pairwise accuracy[non-slop>slop]"] == 1.0
    assert table.loc["all codes", "gap closed"] == pytest.approx(1.0)
    assert table.loc["all codes", "edits put back"] == 3
    assert table.loc["Relevance", "gap closed"] == 0.0 and table.loc["Relevance", "edits put back"] == 0
    assert 0 < table.loc["noex", "gap closed"] < 1 and table.loc["noex", "edits put back"] == 2


def test_each_family_keeps_the_scores_of_the_round_that_tested_it():
    d = two_families()
    fam_a, fam_b = families(d, ["q1"]), families(d, ["q2"])
    # "a" is also a candidate of one of round 1's queries, and that round's model scored it below every slop version
    r0 = {"a": 3.0, "a_polish": 3.0, "a_slop_all": 1.0}
    r1 = {"b": 3.0, "b_polish": 3.0, "b_slop_all": 1.0, "a": -5.0}
    unchanged = lambda texts: [1.0] * len(texts)  # noqa: E731
    rounds = [(fams, s, check.check_fold(fams, s, d[d.slop & d.query_id.eq(q)], {}, unchanged))
              for fams, s, q in [(fam_a, r0, "q1"), (fam_b, r1, "q2")]]
    table = check.summarize(rounds, d)
    assert table.loc["as trained", "pairwise accuracy[non-slop>slop]"] == 1.0
    assert table.loc["noex", "pairwise accuracy[non-slop>slop]"] == 1.0

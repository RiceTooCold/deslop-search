import math

import pandas as pd
import pytest

from deslop.eval.evaluate import evaluate

QRELS = "q1 0 10_s1 1\nq2 0 20_s2 1\nq3 0 30_s1 1\n"
# q1: answer at rank 1; q2: answer at rank 2; q3 has qrels but is not in the run; q9 has no qrels.
RUN = """q1 Q0 10_s1 1 3.0 bm25
q1 Q0 11_s1 2 2.0 bm25
q2 Q0 21_s1 1 5.0 bm25
q2 Q0 20_s2 2 4.0 bm25
q9 Q0 90_s1 1 1.0 bm25
"""


def write(tmp_path, run, qrels=QRELS):
    (tmp_path / "run").write_text(run)
    (tmp_path / "qrels").write_text(qrels)
    return tmp_path / "run", tmp_path / "qrels"


def test_evaluate(tmp_path):
    scores, n = evaluate(*write(tmp_path, RUN))
    assert n == 2
    assert list(scores) == ["nDCG@10", "RR@10", "R@100"]
    assert scores["RR@10"] == pytest.approx((1 + 1 / 2) / 2)
    assert scores["nDCG@10"] == pytest.approx((1 + 1 / 1.5849625) / 2)
    assert scores["R@100"] == pytest.approx(1.0)


def test_order_comes_from_score_not_rank(tmp_path):
    run = "q1 Q0 11_s1 1 1.0 x\nq1 Q0 10_s1 2 9.0 x\n"
    scores, _ = evaluate(*write(tmp_path, run))
    assert scores["RR@10"] == pytest.approx(1.0)


def test_no_shared_queries(tmp_path):
    with pytest.raises(ValueError):
        evaluate(*write(tmp_path, "z1 Q0 10_s1 1 1.0 x\n"))


def test_measures_option(tmp_path):
    scores, _ = evaluate(*write(tmp_path, RUN), measures="RR@10 R@1")
    assert scores == pytest.approx({"RR@10": 0.75, "R@1": 0.5})
    for bad in ("nDCG", "Bogus@10", "nDCG@x"):
        with pytest.raises(ValueError):
            evaluate(*write(tmp_path, RUN), measures=bad)


def test_queries_option(tmp_path):
    (tmp_path / "test_queries").write_text("q2\nq3\n")
    scores, n = evaluate(*write(tmp_path, RUN), queries_path=tmp_path / "test_queries")
    assert n == 1
    assert scores["RR@10"] == pytest.approx(0.5)


VERSIONS = pd.DataFrame([
    ("a_p", "a", "polish", 5, []),
    ("a_g", "a", "good", 5, []),
    ("a_s1", "a", "slop_light", 4, ["c1"]),
    ("a_s2", "a", "slop_heavy", 0, ["c2"]),
    ("b_s1", "b", "slop_light", 1, ["c2"]),
    ("x_s1", "x", "slop_light", 1, ["c1"]),  # version of a passage no query asks for
], columns=["doc_id", "source_doc_id", "version", "quality", "codes"])
# q1: a_s1 > a > a_p > x_s1 > a_g, a_s2 absent. q2: b and b_s1 both absent.
VERSIONS_RUN = """q1 Q0 a_s1 1 5 x
q1 Q0 a 2 4 x
q1 Q0 a_p 3 3 x
q1 Q0 x_s1 4 2 x
q1 Q0 a_g 5 1 x
q2 Q0 x_s1 1 3 x
q2 Q0 y 2 2 x
q2 Q0 z 3 1 x
"""


def evaluate_versions(tmp_path, versions):
    versions.to_parquet(tmp_path / "versions.parquet")
    return evaluate(*write(tmp_path, VERSIONS_RUN, "q1 0 a 1\nq2 0 b 1\n"), tmp_path / "versions.parquet")


def test_quality_metrics(tmp_path):
    scores, n = evaluate_versions(tmp_path, VERSIONS)
    assert n == 2
    # relevance: all 5 docs of family a are relevant to q1; 4 retrieved, the top one relevant
    assert scores["RR@10"] == pytest.approx(0.5)
    assert scores["R@100"] == pytest.approx(4 / 5 / 2)
    # originals get the table's top grade, 5. q1 gains in run order: 4, 5, 5, 0, 5 (a_s2 = 0 absent); q2 finds nothing
    dcg = 4 + 5 / math.log2(3) + 5 / 2 + 5 / math.log2(6)
    idcg = 5 + 5 / math.log2(3) + 5 / 2 + 4 / math.log2(5)
    assert scores["quality-biased nDCG@10"] == pytest.approx(dcg / idcg / 2)
    # +1: family gains 5, 6, 6, 0 (x_s1 is not q1's), 6; ideal 6, 6, 6, 5, 1
    dcg = 5 + 6 / math.log2(3) + 6 / 2 + 6 / math.log2(6)
    idcg = 6 + 6 / math.log2(3) + 6 / 2 + 5 / math.log2(5) + 1 / math.log2(6)
    assert scores["quality-biased nDCG@10 (+1)"] == pytest.approx(dcg / idcg / 2)
    assert scores["slop@10"] == pytest.approx((2 / 5 + 1 / 3) / 2)
    # grade-5 docs a, a_p, a_g all lose to a_s1 and beat the absent a_s2; a_s1 beats a_s2; (b, b_s1) both absent
    assert scores["pairwise accuracy"] == pytest.approx(4 / 7)
    assert scores["pairwise accuracy[non-slop>slop]"] == pytest.approx(3 / 6)
    assert scores["pairwise accuracy[non-slop>slop, c1]"] == pytest.approx(0.0)
    assert scores["pairwise accuracy[non-slop>slop, c2]"] == pytest.approx(1.0)
    # only q1 has a polish version: original at rank 2, polish at rank 3
    o, p = 1 / math.log2(3), 1 / math.log2(4)
    assert scores["source bias (Relative Δ)"] == pytest.approx((o - p) / ((o + p) / 2) * 100)


def test_versions_table_needs_quality(tmp_path):
    with pytest.raises(ValueError, match="quality"):
        evaluate_versions(tmp_path, VERSIONS.drop(columns="quality"))


def test_ties_are_one_order_for_every_measure(tmp_path):
    # tied scores: RR@10 and nDCG@10 must read the same order; 1e-9 apart is not a tie
    scores, _ = evaluate(*write(tmp_path, "q1 Q0 10_s1 1 1.0 x\nq1 Q0 11_s1 2 1.0 x\n"))
    assert scores["nDCG@10"] == pytest.approx(1.0 if scores["RR@10"] == 1.0 else 1 / math.log2(3))
    scores, _ = evaluate(*write(tmp_path, "q1 Q0 11_s1 1 1.0 x\nq1 Q0 10_s1 2 1.000000001 x\n"))
    assert scores["RR@10"] == scores["nDCG@10"] == pytest.approx(1.0)


TIED = pd.DataFrame([("a_polish", "a", "polish", 1, []), ("a_slop_all", "a", "slop_all", 0, ["c1"])],
                    columns=["doc_id", "source_doc_id", "version", "quality", "codes"])


def test_ties_count_half_and_do_not_favor_versions(tmp_path):
    TIED.to_parquet(tmp_path / "versions.parquet")
    # original tied with slop, polish above both
    run = "q1 Q0 a_polish 1 2 x\nq1 Q0 a 2 1 x\nq1 Q0 a_slop_all 3 1 x\n"
    scores, _ = evaluate(*write(tmp_path, run, "q1 0 a 1\n"), tmp_path / "versions.parquet")
    assert scores["pairwise accuracy[non-slop>slop]"] == pytest.approx((0.5 + 1) / 2)
    assert scores["pairwise accuracy[original>slop]"] == pytest.approx(0.5)
    assert scores["pairwise accuracy[polish>slop]"] == pytest.approx(1.0)
    assert scores["pairwise accuracy[original>polish]"] == pytest.approx(0.0)
    # original tied with polish: no source bias, whichever id sorts first
    run = "q1 Q0 a 1 2 x\nq1 Q0 a_polish 2 2 x\nq1 Q0 a_slop_all 3 1 x\n"
    scores, _ = evaluate(*write(tmp_path, run, "q1 0 a 1\n"), tmp_path / "versions.parquet")
    assert scores["source bias (Relative Δ)"] == pytest.approx(0.0)
    assert scores["pairwise accuracy[non-slop>slop]"] == pytest.approx(1.0)

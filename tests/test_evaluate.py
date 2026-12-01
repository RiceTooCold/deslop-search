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
    assert list(scores) == ["nDCG@10", "MRR@10", "Recall@100"]
    assert scores["MRR@10"] == pytest.approx((1 + 1 / 2) / 2)
    assert scores["nDCG@10"] == pytest.approx((1 + 1 / 1.5849625) / 2)
    assert scores["Recall@100"] == pytest.approx(1.0)


def test_order_comes_from_score_not_rank(tmp_path):
    run = "q1 Q0 11_s1 1 1.0 x\nq1 Q0 10_s1 2 9.0 x\n"
    scores, _ = evaluate(*write(tmp_path, run))
    assert scores["MRR@10"] == pytest.approx(1.0)


def test_no_shared_queries(tmp_path):
    with pytest.raises(ValueError):
        evaluate(*write(tmp_path, "z1 Q0 10_s1 1 1.0 x\n"))


def test_quality_metrics(tmp_path):
    versions = pd.DataFrame([
        ("a_p", "a", "polish", 3, []),
        ("a_s1", "a", "slop_light", 2, ["c1"]),
        ("a_s2", "a", "slop_heavy", 0, ["c1", "c2"]),
        ("b_s1", "b", "slop_light", 1, ["c2"]),
        ("x_s1", "x", "slop_light", 1, ["c1"]),  # version of a passage no query asks for
    ], columns=["doc_id", "source_doc_id", "version", "quality", "codes"])
    versions.to_parquet(tmp_path / "versions.parquet")
    # q1: a_s1 > a > a_p > x_s1, a_s2 absent. q2: b and b_s1 both absent.
    run = """q1 Q0 a_s1 1 5 x
q1 Q0 a 2 4 x
q1 Q0 a_p 3 3 x
q1 Q0 x_s1 4 2 x
q2 Q0 x_s1 1 3 x
q2 Q0 y 2 2 x
q2 Q0 z 3 1 x
"""
    scores, n = evaluate(*write(tmp_path, run, "q1 0 a 1\nq2 0 b 1\n"), tmp_path / "versions.parquet")
    assert n == 2
    # relevance: all versions of a are relevant to q1, so q1 has 3 of 4 found and its top doc is relevant
    assert scores["MRR@10"] == pytest.approx(0.5)
    assert scores["Recall@100"] == pytest.approx(3 / 4 / 2)
    # quality gains for q1: a 3, a_p 3, a_s1 2, a_s2 0; q2 finds nothing
    dcg = 2 + 3 / math.log2(3) + 3 / 2
    idcg = 3 + 3 / math.log2(3) + 2 / 2
    assert scores["quality nDCG@10"] == pytest.approx(dcg / idcg / 2)
    assert scores["slop@10"] == pytest.approx((2 / 4 + 1 / 3) / 2)
    # pairs: (a, a_s1) lost, (a, a_s2) won since a_s2 is absent, (b, b_s1) skipped
    assert scores["original-above-slop"] == pytest.approx(1 / 2)
    assert scores["polish-below-original"] == pytest.approx(1.0)
    assert scores["original-above-slop[c1]"] == pytest.approx(1 / 2)
    assert scores["original-above-slop[c2]"] == pytest.approx(1.0)

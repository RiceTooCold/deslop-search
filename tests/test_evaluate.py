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

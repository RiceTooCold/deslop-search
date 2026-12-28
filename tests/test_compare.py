import pandas as pd
import pytest

from deslop.eval.compare import MEASURES, compare, per_query, summarize
from deslop.eval.evaluate import evaluate

VERSIONS = pd.DataFrame([(f"{p}_{v}", p, v, q, []) for p in "abc" for v, q in (("polish", 1), ("slop_all", 0))],
                        columns=["doc_id", "source_doc_id", "version", "quality", "codes"])
QRELS = "q1 0 a 1\nq2 0 b 1\nq3 0 c 1\n"
RANKED = {
    # q1: slop first; q2: slop tied with the original; q3: only the original is retrieved
    "base": [("q1", "a_slop_all", 3), ("q1", "a", 2), ("q1", "a_polish", 1),
             ("q2", "b", 2), ("q2", "b_slop_all", 2), ("q2", "b_polish", 1), ("q3", "c", 1)],
    "better": [("q1", "a", 3), ("q1", "a_polish", 2), ("q1", "a_slop_all", 1),
               ("q2", "b", 3), ("q2", "b_polish", 2), ("q2", "b_slop_all", 1), ("q3", "x", 2), ("q3", "c", 1)],
}


@pytest.fixture
def paths(tmp_path):
    VERSIONS.to_parquet(tmp_path / "versions.parquet")
    (tmp_path / "qrels").write_text(QRELS)
    for name, docs in RANKED.items():
        (tmp_path / name).write_text("".join(f"{q} Q0 {d} 0 {s} x\n" for q, d, s in docs))
    return {name: (tmp_path / name, tmp_path / "qrels", tmp_path / "versions.parquet") for name in RANKED}


def test_same_measures_as_evaluate(paths):
    for args in paths.values():
        query_ids, rows = per_query(*args)
        assert query_ids == ["q1", "q2", "q3"]
        scores, _ = evaluate(*args)
        assert summarize(rows) == pytest.approx([scores[m] for m in MEASURES])


def test_compare(paths):
    base, better = (per_query(*paths[name])[1] for name in ("base", "better"))
    assert compare(base, base) == [(0, 0, 0)] * len(MEASURES)
    pairwise = compare(better, base)[0]
    # base wins 0 of 2, 0.5 of 2 and 1 of 1: q3's polish and slop versions are both absent, so not a pair
    assert pairwise[0] == pytest.approx(5 / 5 - 1.5 / 5)
    assert pairwise[1] <= pairwise[0] <= pairwise[2]

import pandas as pd
import pytest
from test_tfidf import data  # noqa: F401  the ten-query data folder

from deslop.eval.rerank import read_run
from deslop.eval.retrieve import write_run
from deslop.rerank.candidates import load_candidates
from deslop.rerank.tfidf_fusion import choose, fuse, main, relevance_scores, zscore


def test_zscore_of_equal_scores_is_zero():
    assert zscore([2.0, 2.0, 2.0]).tolist() == [0.0, 0.0, 0.0]
    assert zscore([1.0, 3.0]).tolist() == [-1.0, 1.0]


def test_fuse_moves_from_the_relevance_order_to_the_quality_order():
    relevance = [("slop", 3.0), ("good", 2.0), ("other", 1.0)]
    quality = {"slop": -5.0, "good": 1.0, "other": 1.0}
    assert [d for d, _ in fuse(relevance, quality, 0.0)] == ["slop", "good", "other"]
    assert [d for d, _ in fuse(relevance, quality, 1.0)] == ["good", "slop", "other"]
    assert [d for d, _ in fuse(relevance, quality, 5.0)] == ["good", "other", "slop"]


def test_fuse_with_equal_quality_keeps_the_relevance_order():
    relevance = [("a", 3.0), ("b", 2.0), ("c", 1.0)]
    assert [d for d, _ in fuse(relevance, {"a": 1.0, "b": 1.0, "c": 1.0}, 5.0)] == ["a", "b", "c"]


def test_choose_takes_the_smallest_of_the_best():
    assert choose({0.0: 0.5, 0.5: 0.9, 1.0: 0.9, 2.0: 0.7}) == 0.5


@pytest.fixture
def fusion_data(data):  # noqa: F811
    """Adds what the evaluation reads and a reranker "rel" that ranks every family slop first."""
    versions = pd.read_parquet(data / "slop/versions.parquet")
    versions["quality"] = (versions.version == "polish").astype(int)
    versions["codes"] = [["Bias"] if v == "slop_all" else [] for v in versions.version]
    versions.to_parquet(data / "slop/versions.parquet")
    (data / "queries/qrels_subset_1000.txt").write_text("".join(f"q{i} 0 {i}_s1 1\n" for i in range(10)))
    for control in (False, True):
        cands = load_candidates(data, "kw", control)
        order = {q: sorted((d for d, _ in rows), key=lambda d: (not d.endswith("_slop_all"), "_s1" not in d))
                 for q, rows in cands.items()}
        name = "rel-kw" + ("-ctrl" if control else "")
        write_run(data / "runs" / f"{name}.run", name, list(order), list(order.values()),
                  [[float(len(r) - i) for i in range(len(r))] for r in order.values()])
    return data


def test_relevance_scores_are_the_rerankers_scores_of_the_candidates(fusion_data):
    scored = relevance_scores(fusion_data, "rel", "kw", control=True)
    assert [d for d, _ in scored["q3"][:3]] == ["3_s1_slop_all", "3_s1", "3_s1_polish"]
    assert len(scored["q3"]) == 22


def test_main_moves_slop_below_its_family_and_keeps_the_family_on_top(fusion_data):
    report = main("rel", fusion_data, kinds=("kw",))
    control = report["rel-tfidf-kw-ctrl"]
    assert control["λ = 0"]["pairwise accuracy[non-slop>slop]"] == 0.0
    assert control["λ chosen per round"]["pairwise accuracy[non-slop>slop]"] == 1.0
    assert control["λ chosen per round"]["quality-biased nDCG@10"] > control["λ = 0"]["quality-biased nDCG@10"]
    run = read_run(fusion_data / "runs/rel-tfidf-kw-ctrl.run")
    assert len(run) == 10
    for i in range(10):
        assert {d for d, _ in run[f"q{i}"][:2]} == {f"{i}_s1", f"{i}_s1_polish"}
    assert len(read_run(fusion_data / "runs/rel-tfidf-kw.run")["q0"]) == 25  # the 20 candidates, then BM25's rest

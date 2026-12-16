import pandas as pd
import pytest

from deslop.eval.rerank import DEPTH, control_candidates, fill, read_run
from deslop.eval.retrieve import write_run
from deslop.rerank.candidates import family_docs, load_candidates, save_run

FAMILY = ["7_s1", "7_s1_polish", "7_s1_slop_all"]


@pytest.fixture
def data(tmp_path):
    """One query whose source passage is in BM25's top 20, its polish version at rank 30, its slop version outside
    the run; the runs are written the way W4 writes them."""
    (tmp_path / "queries").mkdir()
    (tmp_path / "slop").mkdir()
    pd.DataFrame({"query_id": ["q1"], "source_doc_id": ["7_s1"]}).to_parquet(tmp_path / "queries/queries.parquet")
    pd.DataFrame({"doc_id": FAMILY[1:], "source_doc_id": ["7_s1"] * 2}).to_parquet(tmp_path / "slop/versions.parquet")
    docs = [f"d{i}" for i in range(100)]
    docs[4], docs[29] = "7_s1", "7_s1_polish"
    bm25 = [(d, 200.0 - i) for i, d in enumerate(docs)]
    write_run(tmp_path / "runs/bm25-kw.run", "bm25-kw", ["q1"], [[d for d, _ in bm25]], [[s for _, s in bm25]])
    family = {"7_s1": 196.0, "7_s1_polish": 171.0, "7_s1_slop_all": 50.0}
    ctrl = fill(control_candidates(bm25[:DEPTH], family), docs)
    write_run(tmp_path / "runs/bm25-kw-ctrl.run", "bm25-kw-ctrl", ["q1"], [[d for d, _ in ctrl]],
              [[s for _, s in ctrl]])
    return tmp_path


def test_family_docs_are_the_source_passage_and_its_versions(data):
    assert family_docs(data, ["q1"]) == set(FAMILY)
    assert family_docs(data, []) == set()


def test_real_candidates_are_bm25_top_20(data):
    cands = load_candidates(data, "kw")["q1"]
    assert [d for d, _ in cands] == [d for d, _ in read_run(data / "runs/bm25-kw.run")["q1"][:DEPTH]]


def test_control_candidates_add_the_family_with_its_bm25_scores(data):
    cands = load_candidates(data, "kw", control=True)["q1"]
    assert len(cands) == DEPTH + 2 and set(FAMILY) <= {d for d, _ in cands}
    assert cands[-2:] == [("7_s1_polish", 171.0), ("7_s1_slop_all", 50.0)]


def test_control_run_without_a_family_member_is_rejected(data):
    run = data / "runs/bm25-kw-ctrl.run"
    run.write_text("".join(line for line in run.read_text().splitlines(True) if "slop_all" not in line))
    with pytest.raises(ValueError, match="7_s1_slop_all"):
        load_candidates(data, "kw", control=True)


def test_save_run_fills_to_100_below_the_reranked_candidates(data):
    cands = load_candidates(data, "kw", control=True)["q1"]
    ranked = [(d, float(i)) for i, (d, _) in enumerate(cands)][::-1]  # BM25's order reversed
    path = save_run(data, "fusion", "kw", {"q1": ranked}, control=True)
    assert path.name == "fusion-kw-ctrl.run" and path.read_text().split()[5] == "fusion-kw-ctrl"
    rows = read_run(path)["q1"]
    assert len(rows) == 100 and rows[:len(ranked)] == ranked
    assert [d for d, _ in rows[len(ranked):]][:2] == ["d20", "d21"]
    scores = [s for _, s in rows]
    assert scores == sorted(scores, reverse=True) and len(set(scores)) == 100


def test_save_run_rejects_other_docs_and_unsorted_scores(data):
    cands = load_candidates(data, "kw")["q1"]
    with pytest.raises(ValueError, match="candidates"):
        save_run(data, "fusion", "kw", {"q1": cands[:-1] + [("7_s1_slop_all", 0.0)]})
    with pytest.raises(ValueError, match="descending"):
        save_run(data, "fusion", "kw", {"q1": [(d, float(i)) for i, (d, _) in enumerate(cands)]})

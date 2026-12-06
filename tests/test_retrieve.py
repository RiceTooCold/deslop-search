import numpy as np

from deslop.eval.evaluate import evaluate
from deslop.eval.retrieve import bm25_search, top_k, write_run


def test_top_k_best_first():
    scores = np.array([[0.1, 0.9, 0.5, 0.7], [3.0, 1.0, 2.0, 0.0]])
    idx, top = top_k(scores, 3)
    assert idx.tolist() == [[1, 3, 2], [0, 2, 1]]
    assert top.tolist() == [[0.9, 0.7, 0.5], [3.0, 2.0, 1.0]]


def test_bm25_queries_use_index_vocabulary():
    texts = ["the cat sat on the mat", "dogs are running fast", "a parrot and a dog"]
    idx, scores = bm25_search(texts, ["cats", "unseen dog"], k=2)
    assert idx[0][0] == 0 and scores[0][1] == 0  # stemmed "cats" matches only the first text
    assert set(idx[1]) == {1, 2}


def test_run_file_scores(tmp_path):
    idx, scores = top_k(np.array([[0.2, 0.8, 0.5]]), 3)
    run = tmp_path / "x.run"
    write_run(run, "x", ["q1"], np.array(["10_s1", "10_s1_slop_all", "20_s2"])[idx], scores)
    assert run.read_text().splitlines()[0] == "q1 Q0 10_s1_slop_all 1 0.8 x"
    (tmp_path / "qrels").write_text("q1 0 20_s2 1\n")
    result, n = evaluate(run, tmp_path / "qrels", measures="RR@10")
    assert n == 1 and result["RR@10"] == 0.5

import json
import math

import pandas as pd
import pytest

from deslop.rerank.fusion import (ORIGINAL, POLISH, choose, fuse, main, quality_scores, read_scores, split_pairwise,
                                  zscore)


def test_zscore_of_equal_scores_is_zero():
    assert list(zscore([3, 3, 3])) == [0, 0, 0]
    z = zscore([1, 2, 3])
    assert abs(z.mean()) < 1e-12 and abs(z.std() - 1) < 1e-12


def test_fuse_moves_from_relevance_to_quality_order():
    rel = [("a", 3.0), ("b", 2.0), ("c", 1.0)]
    qual = {"a": 1.0, "b": 2.0, "c": 3.0}
    assert [d for d, _ in fuse(rel, qual, 0)] == ["a", "b", "c"]
    assert [d for d, _ in fuse(rel, qual, 10)] == ["c", "b", "a"]
    assert [d for d, _ in fuse(rel, qual, -10)] == ["a", "b", "c"]
    assert [d for d, _ in fuse(rel, {"a": 0, "b": 0, "c": 0}, 5)] == ["a", "b", "c"]


def test_choose_prefers_the_smallest_lambda_on_a_tie():
    assert choose({-1.0: 0.5, 0.0: 0.7, 1.0: 0.7}) == 0.0
    assert choose({-0.5: 0.8, 0.5: 0.8, 1.0: 0.6}) == -0.5
    assert choose({0.0: math.nan, 1.0: 0.1}) == 1.0


def test_read_scores_takes_doc_id_and_score(tmp_path):
    f = tmp_path / "x.jsonl"
    f.write_text('{"doc_id": "a", "sha256": "0", "score": 1.5}\n\n{"doc_id": "b", "sha256": "1", "score": -2}\n')
    assert read_scores(f) == {"a": 1.5, "b": -2.0}


def toy_data(tmp_path, n=10):
    """Per query: the source passage, its polish and slop versions, and two unrelated passages. BM25's top 20 holds
    the unrelated passages, the source and the polish version; the control setting adds the slop version. The
    reranker ranks slop first; slop is the longest text, so length (shorter is better) can push it down."""
    data = tmp_path / "data"
    for sub in ("queries", "corpus", "slop", "runs", "quality"):
        (data / sub).mkdir(parents=True)
    qids = [f"q{i:05d}" for i in range(n)]
    src = {q: f"{i}_s1" for i, q in enumerate(qids)}
    pd.DataFrame({"query_id": qids, "source_doc_id": [src[q] for q in qids]}).to_parquet(
        data / "queries/queries.parquet")
    (data / "queries/qrels_subset_1000.txt").write_text("".join(f"{q} 0 {src[q]} 1\n" for q in qids))
    for k in range(5):
        (data / f"queries/subset_1000_fold{k}_query_ids.txt").write_text(
            "".join(f"{q}\n" for i, q in enumerate(qids) if i % 5 == k))
    passages = [(src[q], "word " * 50) for q in qids] + [(f"x{j}", "word " * 60) for j in range(2 * n)]
    pd.DataFrame(passages, columns=["doc_id", "text"]).to_parquet(data / "corpus/passages.parquet")
    versions = []
    for q in qids:
        versions.append((f"{src[q]}_polish", src[q], "polish", 1, [], "word " * 50))
        versions.append((f"{src[q]}_slop_all", src[q], "slop_all", 0, ["Density"], "word " * 80))
    pd.DataFrame(versions, columns=["doc_id", "source_doc_id", "version", "quality", "codes", "text"]).to_parquet(
        data / "slop/versions.parquet")
    runs = {name: open(data / "runs" / f"{name}.run", "w") for name in ("bm25-kw", "bm25-kw-ctrl", "toy-kw",
                                                                        "toy-kw-ctrl")}
    for i, q in enumerate(qids):
        s, others = src[q], [f"x{2 * i}", f"x{2 * i + 1}"]
        orders = {"bm25-kw": [*others, s, f"{s}_polish"],
                  "bm25-kw-ctrl": [*others, s, f"{s}_polish", f"{s}_slop_all"],
                  "toy-kw": [s, f"{s}_polish", *others],
                  "toy-kw-ctrl": [f"{s}_slop_all", s, f"{s}_polish", *others]}
        for name, docs in orders.items():
            for r, d in enumerate(docs, 1):
                runs[name].write(f"{q} Q0 {d} {r} {10 - r} {name}\n")
    for f in runs.values():
        f.close()
    return data, qids, src


def test_main_learns_to_push_slop_down(tmp_path):
    data, _, _ = toy_data(tmp_path)
    report = main("toy", "length", data, kinds=("kw",), lambdas=(-1.0, 1.0, 3.0))
    ctrl = report["toy-length-kw-ctrl"]
    assert ctrl.loc["λ = 0", "pairwise accuracy[non-slop>slop]"] == 0
    chosen = ctrl.loc["λ chosen per round"]
    assert chosen["pairwise accuracy[non-slop>slop]"] == 1 and chosen[ORIGINAL] == 1 and chosen[POLISH] == 1
    run = (data / "runs/toy-length-kw-ctrl.run").read_text().splitlines()
    assert len(run) == 10 * 5 and run[0].split()[-1] == "toy-length-kw-ctrl"
    assert (data / "runs/toy-length-kw.run").exists() and (data / "w5/fusion/toy-length-kw-ctrl.tsv").exists()


def test_main_turns_a_signal_that_prefers_slop_around(tmp_path):
    data, qids, src = toy_data(tmp_path)
    # like WQRM and Fast-DetectGPT in W4: the slop version gets the highest score
    docs = [d for q in qids for d in (src[q], f"{src[q]}_polish", f"{src[q]}_slop_all")] + \
        [f"x{j}" for j in range(20)]
    with open(data / "quality/sig.jsonl", "w") as f:
        for d in docs:
            f.write(json.dumps({"doc_id": d, "sha256": "", "score": 1.0 if d.endswith("_slop_all") else 0.0}) + "\n")
    report = main("toy", "sig", data, kinds=("kw",), lambdas=(-3.0, 3.0))
    assert report["toy-sig-kw-ctrl"].loc["λ chosen per round", "pairwise accuracy[non-slop>slop]"] == 1
    assert report["toy-sig-kw-ctrl"].loc["λ = 3", "pairwise accuracy[non-slop>slop]"] == 0


def test_per_round_quality_needs_tuning_scores(tmp_path):
    with pytest.raises(ValueError, match="--tuning"):
        quality_scores(tmp_path, str(tmp_path / "tfidf-fold{k}.jsonl"), set())


def test_missing_quality_scores_are_reported(tmp_path):
    data, _, _ = toy_data(tmp_path)
    (data / "quality/half.jsonl").write_text('{"doc_id": "x0", "score": 1}\n')
    with pytest.raises(ValueError, match="no score"):
        main("toy", "half", data, kinds=("kw",), lambdas=(1.0,))


def test_split_pairwise_counts_ties_half_and_skips_pairs_both_missing(tmp_path):
    data, qids, src = toy_data(tmp_path, n=2)
    a, b = (src[q] for q in qids)
    run = {qids[0]: [(a, 2.0), (f"{a}_slop_all", 2.0), (f"{a}_polish", 1.0)],  # tie, then polish below slop
           qids[1]: [("x0", 1.0)]}  # the whole family is missing: no pair counts
    assert split_pairwise(run, data) == {ORIGINAL: 0.5, POLISH: 0.0}

import json
from types import SimpleNamespace

import pandas as pd
import pytest

from deslop.eval.rerank import DEPTH, control_candidates, fill, read_run
from deslop.eval.retrieve import write_run
from deslop.rerank import fusion
from deslop.rerank.candidates import load_candidates
from deslop.rerank.folds import FOLDS, fold_path
from deslop.rerank.tfidf import Length, Tfidf, main, revert, win_rate, within_family, without_examples

GOOD = ["the river rises in the hills north of town {i}", "it was built in 19{i:02d} by the county council"]
SLOP = "therefore the river is widely regarded as remarkable near town {i}"


def texts(n=12):
    good = [t.format(i=i) for i in range(n) for t in GOOD]
    slop = [SLOP.format(i=i) for i in range(n)]
    return good + slop, [False] * len(good) + [True] * len(slop)


def test_tfidf_scores_slop_below_the_rest():
    train, labels = texts()
    scorer = Tfidf().fit(train, labels)
    good, slop = scorer.score(["the river rises in 1950 north of town 99", "therefore it is widely regarded as remarkable"])
    assert good > 0 > slop


def test_drop_removes_the_words_that_point_most_to_slop():
    train, labels = texts()
    full = Tfidf().fit(train, labels).weights()
    kept = Tfidf(drop=3).fit(train, labels).weights()
    removed = set(full) - set(kept)
    assert len(removed) == 3 and set(kept) < set(full)
    # several slop words tie for the largest weight here, so compare weights instead of naming the three
    assert min(full[w] for w in removed) >= max(full[w] for w in kept) - 1e-9


def test_max_features_keeps_the_most_frequent_words():
    train, labels = texts()
    assert len(Tfidf(max_features=5).fit(train, labels).weights()) == 5


def test_length_prefers_the_shorter_text():
    short, long = Length().fit([], []).score(["one two three", "one two three four's five"])
    assert (short, long) == (-3.0, -5.0)


def test_win_rate_counts_a_tie_as_half():
    assert win_rate([2, 1, 0], [1, 1, 1]) == 0.5


def test_within_family_compares_the_versions_of_each_family():
    dataset = pd.DataFrame({"doc_id": ["a", "a_polish", "a_slop_all", "b", "b_polish", "b_slop_all"],
                            "source_doc_id": ["a"] * 3 + ["b"] * 3,
                            "version": ["original", "polish", "slop_all"] * 2})
    scores = {"a": 3.0, "a_polish": 2.0, "a_slop_all": 1.0, "b": 1.0, "b_polish": 1.0, "b_slop_all": 2.0}
    assert within_family(dataset, scores) == {"original > slop": 0.5, "polish > slop": 0.5, "original > polish": 0.75}


def test_revert_puts_back_the_edits_of_one_code():
    spans = [SimpleNamespace(text="in 1965", source_text="in 1957", codes=["Factuality"]),
             SimpleNamespace(text="Therefore, he", source_text="He", codes=["Coherence"]),
             SimpleNamespace(text=" It is widely admired.", source_text="", codes=["Bias", "Tone"]),
             SimpleNamespace(text="", source_text="however", codes=["Bias"])]  # a pure deletion
    slop = "Therefore, he left in 1965. It is widely admired."
    assert revert(slop, spans, lambda s: "Factuality" in s.codes) == ("Therefore, he left in 1957. It is widely admired.", 1)
    assert revert(slop, spans, lambda s: "Bias" in s.codes) == ("Therefore, he left in 1965.", 1)
    assert revert(slop, spans) == ("He left in 1957.", 3)


def test_without_examples_puts_back_only_the_edits_that_copy_the_prompt():
    dataset = pd.DataFrame({"doc_id": ["a", "a_slop_all"], "slop": [False, True],
                            "text": ["He left in 1957. Some admired it.",
                                     "Therefore, he left in 1965. It is widely regarded as a classic."]})
    spans = {"a_slop_all": [SimpleNamespace(text="in 1965", source_text="in 1957", codes=["Factuality"]),
                            SimpleNamespace(text="Therefore, he", source_text="He", codes=["Coherence"]),
                            SimpleNamespace(text="It is widely regarded as a classic.", source_text="Some admired it.",
                                            codes=["Bias"])]}
    plain, n = without_examples(dataset, spans)
    assert n == 2 and plain.text.tolist() == [dataset.text[0], "He left in 1965. Some admired it."]
    assert dataset.text[1].startswith("Therefore")  # the dataset passed in is left as it was


@pytest.fixture
def data(tmp_path):
    """Ten queries in five folds; each family is a source passage, a polish version that reads the same and a slop
    version with the marker words. BM25 puts the source first and 24 unrelated passages after it."""
    n = 10
    for sub in ("queries", "slop", "corpus"):
        (tmp_path / sub).mkdir()
    source = [f"{i}_s1" for i in range(n)]
    qids = [f"q{i}" for i in range(n)]
    orig = [" ".join(t.format(i=i) for t in GOOD) for i in range(n)]
    rows = []
    for i in range(n):
        rows += [(source[i], source[i], qids[i], "original", orig[i]),
                 (f"{source[i]}_polish", source[i], qids[i], "polish", orig[i] + " as well"),
                 (f"{source[i]}_slop_all", source[i], qids[i], "slop_all", orig[i] + " " + SLOP.format(i=i))]
    dataset = pd.DataFrame(rows, columns=["doc_id", "source_doc_id", "query_id", "version", "text"])
    dataset.to_parquet(tmp_path / "slop/dataset.parquet")
    dataset[dataset.version != "original"].to_parquet(tmp_path / "slop/versions.parquet")
    pd.DataFrame({"doc_id": [f"{d}_slop_all" for d in source], "text": [SLOP.format(i=i) for i in range(n)],
                  "codes": [["Bias", "Coherence"]] * n, "source_text": [None] * n}
                 ).to_parquet(tmp_path / "slop/slop_spans.parquet")
    other = [f"x{j}_s0" for j in range(30)]
    pd.DataFrame({"doc_id": source + other,
                  "text": orig + [f"the council met in town {j} near the hills" for j in range(30)]}
                 ).to_parquet(tmp_path / "corpus/passages.parquet")
    pd.DataFrame({"query_id": qids, "source_doc_id": source}).to_parquet(tmp_path / "queries/queries.parquet")
    for k in range(FOLDS):
        fold_path(tmp_path, k).write_text(f"q{2 * k}\nq{2 * k + 1}\n")
    bm25, ctrl = [], []
    for i in range(n):
        ranking = [(source[i], 50.0)] + [(d, 40.0 - j) for j, d in enumerate(other[:24])]
        bm25.append(ranking)
        family = {source[i]: 50.0, f"{source[i]}_polish": 45.0, f"{source[i]}_slop_all": 5.0}
        ctrl.append(fill(control_candidates(ranking[:DEPTH], family), [d for d, _ in ranking]))
    for name, runs in (("bm25-kw", bm25), ("bm25-kw-ctrl", ctrl)):
        write_run(tmp_path / "runs" / f"{name}.run", name, qids, [[d for d, _ in r] for r in runs],
                  [[s for _, s in r] for r in runs])
    return tmp_path


def test_main_scores_each_fold_with_the_model_that_did_not_train_on_it(data):
    report = main(["tfidf", "length"], data, kinds=("kw",))
    assert report["tfidf"]["original > slop"] == report["tfidf"]["polish > slop"] == 1.0
    assert report["tfidf"]["AUC"] == 1.0
    assert report["length"]["original > slop"] == 1.0 and report["length"]["original > polish"] == 1.0

    scored = [json.loads(line) for line in open(data / "quality/tfidf-fold3.jsonl")]
    ids = {r["doc_id"] for r in scored}
    assert {"6_s1", "6_s1_polish", "6_s1_slop_all", "7_s1_slop_all"} <= ids and not any(d.startswith("0_") for d in ids)
    assert len(ids) == len(scored) == 2 * 3 + 19  # two families and the 19 other passages of BM25's top 20
    # round 3 chooses λ on fold 4 (q8, q9), scored by the model fitted on folds 0-2
    tuning = {json.loads(line)["doc_id"] for line in open(data / "quality/tfidf-fold3-tuning.jsonl")}
    assert {"8_s1", "8_s1_polish", "8_s1_slop_all", "9_s1_slop_all"} <= tuning
    assert not any(d.startswith(("6_", "7_")) for d in tuning)

    run = read_run(data / "runs/tfidf-kw-ctrl.run")
    assert len(run) == 10 and all(len(rows) == 25 + 2 for rows in run.values())
    for i in range(10):
        candidates = [d for d, _ in run[f"q{i}"][:DEPTH + 2]]
        assert candidates[-1] == f"{i}_s1_slop_all"


def test_fusion_joins_the_score_files_to_a_reranker(data):
    """A reranker "rel" ranks every family's slop version first; fused with the score, slop falls below its family."""
    versions = pd.read_parquet(data / "slop/versions.parquet")
    versions["quality"] = (versions.version == "polish").astype(int)
    versions["codes"] = [["Bias"] if v == "slop_all" else [] for v in versions.version]
    versions.to_parquet(data / "slop/versions.parquet")
    (data / "queries/qrels_subset_1000.txt").write_text("".join(f"q{i} 0 {i}_s1 1\n" for i in range(10)))
    for control in (False, True):
        order = {q: sorted((d for d, _ in rows), key=lambda d: (not d.endswith("_slop_all"), "_s1" not in d))
                 for q, rows in load_candidates(data, "kw", control).items()}
        name = "rel-kw" + ("-ctrl" if control else "")
        write_run(data / "runs" / f"{name}.run", name, list(order), list(order.values()),
                  [[float(len(r) - i) for i in range(len(r))] for r in order.values()])

    main(["tfidf"], data, kinds=("kw",))
    report = fusion.main("rel", str(data / "quality/tfidf-fold{k}.jsonl"), data, kinds=("kw",),
                         tuning=str(data / "quality/tfidf-fold{k}-tuning.jsonl"), lambdas=(0.5, 1.0, 3.0))
    control = report["rel-tfidf-kw-ctrl"]
    assert control.loc["λ = 0", "pairwise accuracy[non-slop>slop]"] == 0.0
    assert control.loc["λ chosen per round", "pairwise accuracy[non-slop>slop]"] == 1.0
    assert (control.loc["λ chosen per round", "quality-biased nDCG@10"]
            > control.loc["λ = 0", "quality-biased nDCG@10"])
    run = read_run(data / "runs/rel-tfidf-kw-ctrl.run")
    assert len(run) == 10
    for i in range(10):
        assert {d for d, _ in run[f"q{i}"][:2]} == {f"{i}_s1", f"{i}_s1_polish"}
    assert len(read_run(data / "runs/rel-tfidf-kw.run")["q0"]) == 25  # the 20 candidates, then BM25's rest


def test_noex_variant_scores_slop_without_the_prompt_examples(data):
    report = main(["tfidf-noex"], data, kinds=("kw",))
    # the whole slop sentence is one edit that holds "therefore": put back, a slop version reads like its original
    assert report["tfidf-noex"]["original > slop"] == 0.5
    scored = {r["doc_id"]: r for r in map(json.loads, open(data / "quality/tfidf-noex-fold0.jsonl"))}
    assert scored["0_s1_slop_all"]["score"] == scored["0_s1"]["score"]
    assert scored["0_s1_slop_all"]["sha256"] != scored["0_s1"]["sha256"]  # the text scored keeps the edit's space
    assert len(read_run(data / "runs/tfidf-noex-kw-ctrl.run")) == 10


def test_main_rejects_an_unknown_variant(data):
    with pytest.raises(ValueError, match="unknown variants"):
        main(["bert"], data, kinds=("kw",))

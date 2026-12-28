import math
import random

import pandas as pd
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")

from deslop.eval.rerank import DEPTH, control_candidates, fill, read_run  # noqa: E402
from deslop.eval.retrieve import write_run  # noqa: E402
from deslop.rerank import encoder  # noqa: E402
from deslop.rerank.candidates import load_candidates  # noqa: E402
from deslop.rerank.folds import FOLDS, fold_path  # noqa: E402

WORDS = ("the river rises in hills north of town it was built by county council therefore widely regarded as "
         "remarkable is").split()
N = 2 * FOLDS  # queries, two per fold
ORIGINAL = "the river rises in the hills north of town it was built by the county council"
POLISHED = "the river rises in the hills north of town it was built by county council"
SLOP = "therefore the river is widely regarded as remarkable it is widely regarded as remarkable"


def tiny_model(name):
    """A small untrained ModernBERT with a word-level tokenizer, so the tests download nothing."""
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import AutoModelForSequenceClassification, ModernBertConfig, PreTrainedTokenizerFast

    vocab = {t: i for i, t in enumerate(["[PAD]", "[UNK]", "[CLS]", "[SEP]", *WORDS])}
    core = Tokenizer(models.WordLevel(vocab, unk_token="[UNK]"))
    core.pre_tokenizer = pre_tokenizers.Whitespace()
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=core, unk_token="[UNK]", pad_token="[PAD]",
                                        cls_token="[CLS]", sep_token="[SEP]")
    config = ModernBertConfig(vocab_size=len(vocab), hidden_size=16, intermediate_size=32, num_hidden_layers=2,
                              num_attention_heads=2, max_position_embeddings=64, local_attention=16, pad_token_id=0,
                              cls_token_id=2, sep_token_id=3, bos_token_id=2, eos_token_id=3, num_labels=1,
                              classifier_pooling="mean")
    return tokenizer, AutoModelForSequenceClassification.from_config(config, attn_implementation="sdpa")


@pytest.fixture
def data(tmp_path):
    """N queries with full families, 110 ordinary passages, and W4-style BM25 runs: each source passage at rank 3,
    its polish and slop versions only in the control setting."""
    for d in ("queries", "slop", "corpus", "runs"):
        (tmp_path / d).mkdir()
    queries, sources = [f"q{i}" for i in range(N)], [f"{i}_s1" for i in range(N)]
    rng = random.Random(0)
    others = {f"o{j}": " ".join(rng.choices(WORDS, k=12)) for j in range(110)}
    rows = [row for q, s in zip(queries, sources)
            for row in ((s, s, q, "original", ORIGINAL), (f"{s}_polish", s, q, "polish", POLISHED),
                        (f"{s}_slop_all", s, q, "slop_all", SLOP))]
    dataset = pd.DataFrame(rows, columns=["doc_id", "source_doc_id", "query_id", "version", "text"])
    dataset.to_parquet(tmp_path / "slop/dataset.parquet")
    dataset[dataset.version != "original"].to_parquet(tmp_path / "slop/versions.parquet")
    pd.DataFrame({"doc_id": sources + list(others), "text": [ORIGINAL] * N + list(others.values())}).to_parquet(
        tmp_path / "corpus/passages.parquet")
    pd.DataFrame({"query_id": queries, "source_doc_id": sources}).to_parquet(tmp_path / "queries/queries.parquet")
    for k in range(FOLDS):
        fold_path(tmp_path, k).write_text(f"q{k}\nq{k + FOLDS}\n")
    bm25, ctrl = [], []
    for s in sources:
        docs = list(others)[:100]
        docs[2] = s
        run = [(d, 200.0 - r) for r, d in enumerate(docs)]
        bm25.append(run)
        family = {s: 198.0, f"{s}_polish": 150.0, f"{s}_slop_all": 40.0}
        ctrl.append(fill(control_candidates(run[:DEPTH], family), docs))
    for name, runs in (("bm25-kw", bm25), ("bm25-kw-ctrl", ctrl)):
        write_run(tmp_path / f"runs/{name}.run", name, queries, [[d for d, _ in r] for r in runs],
                  [[x for _, x in r] for r in runs])
    return tmp_path


def test_name_marks_the_token_limit_noex_and_a_timing_run():
    assert encoder.Settings().name == "encoder"
    assert encoder.Settings(max_tokens=512).name == "encoder-512"
    assert encoder.Settings(max_tokens=512, limit=50).name == "encoder-512-limit50"
    assert encoder.Settings(noex=True).name == "encoder-noex"
    assert encoder.Settings(max_tokens=512, noex=True, limit=50).name == "encoder-512-noex-limit50"


def test_noex_puts_back_only_the_edits_with_a_prompt_example():
    from types import SimpleNamespace

    slop = "Therefore, he left in 1965. It is widely regarded as a classic."
    spans = {"a_slop_all": [SimpleNamespace(text="Therefore, he", source_text="He"),
                            SimpleNamespace(text="in 1965", source_text="in 1957"),
                            SimpleNamespace(text="It is widely regarded as a classic.", source_text="Some admired it."),
                            SimpleNamespace(text="", source_text="however")]}  # a pure deletion stays
    d = pd.DataFrame({"doc_id": ["a", "a_slop_all"], "text": ["He left in 1957. Some admired it.", slop],
                      "slop": [False, True]})
    out, n = encoder.without_examples(d, spans)
    assert n == 2
    assert list(out.text) == ["He left in 1957. Some admired it.", "He left in 1965. Some admired it."]
    assert d.text[1] == slop  # the input is left as it was


def test_family_loss_is_ranknet_plus_the_original_polish_gap():
    fam = encoder.Family(["a", "a_polish", "a_slop_all"], [""] * 3, [0, 1], [2], 0, 1)

    def loss(*scores, beta=1.0):
        return encoder.family_loss(torch.tensor(scores), fam, beta).item()

    assert loss(2.0, 2.0, -2.0) == pytest.approx(math.log1p(math.exp(-4)))
    assert loss(3.0, 1.0, -2.0) == pytest.approx((math.log1p(math.exp(-5)) + math.log1p(math.exp(-3))) / 2 + 4)
    assert loss(3.0, 1.0, -2.0, beta=0.0) < loss(-2.0, -2.0, 2.0, beta=0.0)


def test_families_mark_the_original_polish_and_slop():
    d = pd.DataFrame({"doc_id": ["a", "a_polish", "a_slop_all"], "query_id": ["q1"] * 3,
                      "version": ["original", "polish", "slop_all"], "text": ["x", "y", "z"]})
    d["slop"] = d.version.str.startswith("slop_")
    (f,) = encoder.families(d, ["q1"])
    assert (f.doc_ids, f.good, f.slop, f.original, f.polish) == (["a", "a_polish", "a_slop_all"], [0, 1], [2], 0, 1)
    with pytest.raises(ValueError, match="q2"):
        encoder.families(d, ["q2"])


def test_pair_rates_count_a_tie_as_half():
    dataset = pd.DataFrame({"doc_id": ["a", "a_polish", "a_slop_all", "b", "b_polish", "b_slop_all"],
                            "source_doc_id": ["a"] * 3 + ["b"] * 3,
                            "version": ["original", "polish", "slop_all"] * 2})
    scores = {"a": 3.0, "a_polish": 2.0, "a_slop_all": 1.0, "b": 1.0, "b_polish": 1.0, "b_slop_all": 2.0}
    assert encoder.pair_rates(dataset, scores) == {"original > slop": 0.5, "polish > slop": 0.5,
                                                   "original > polish": 0.75}


def test_training_puts_slop_last_and_keeps_original_and_polish_close(data, monkeypatch):
    monkeypatch.setattr(encoder, "load_model", tiny_model)
    dataset, queries = encoder.training_dataset(data), [f"q{i}" for i in range(N)]
    settings = encoder.Settings(max_tokens=32, epochs=3, lr=3e-3, accumulate=2, batch=4, checkpointing=False)
    tokenizer, model, _, _ = encoder.train(encoder.families(dataset, queries[:6]),
                                           encoder.families(dataset, queries[6:8]), settings)
    test = encoder.families(dataset, queries[8:])
    ids, texts = [d for f in test for d in f.doc_ids], [t for f in test for t in f.texts]
    scores = dict(zip(ids, encoder.score_texts(model, tokenizer, texts, 32, 4)))
    assert encoder.accuracy(test, scores) == 1.0
    assert abs(scores["8_s1"] - scores["8_s1_polish"]) < abs(scores["8_s1"] - scores["8_s1_slop_all"]) / 10


def test_rounds_write_scores_weights_runs_and_the_report(data, monkeypatch):
    monkeypatch.setattr(encoder, "load_model", tiny_model)
    settings = encoder.Settings(max_tokens=32, epochs=2, accumulate=2, batch=4, checkpointing=False)
    result = encoder.main(data, range(FOLDS), settings, data / "models", kinds=["kw"])

    cands = load_candidates(data, "kw", control=True)
    for k in range(FOLDS):
        scores = encoder.read_scores(encoder.score_path(data, "encoder-32", k))
        assert set(scores) == {d for q in (f"q{k}", f"q{k + FOLDS}") for d, _ in cands[q]}
        v = (k + 1) % FOLDS  # the fold the round chose its epoch on
        tune = encoder.read_scores(encoder.tuning_path(data, "encoder-32", k))
        assert set(tune) == {d for q in (f"q{v}", f"q{v + FOLDS}") for d, _ in cands[q]}
        assert (data / f"models/encoder-32-fold{k}/config.json").exists()
    run = read_run(data / "runs/encoder-32-kw-ctrl.run")
    assert len(run) == N and all(len(rows) == 100 for rows in run.values())
    fold0 = encoder.read_scores(encoder.score_path(data, "encoder-32", 0))
    assert run["q0"][:len(cands["q0"])] == sorted(((d, fold0[d]) for d, _ in cands["q0"]), key=lambda x: -x[1])
    assert result["families"] == N
    assert {"pairwise accuracy[non-slop>slop]", "original > slop", "polish > slop", "original > polish",
            "other candidates as low as 90% of slop"} <= set(result)

    (data / "runs/encoder-32-kw-ctrl.run").unlink()
    encoder.main(data, [], settings, data / "models", kinds=["kw"], runs_only=True)
    assert read_run(data / "runs/encoder-32-kw-ctrl.run") == run


def test_limit_scores_one_round_and_writes_no_runs(data, monkeypatch):
    monkeypatch.setattr(encoder, "load_model", tiny_model)
    settings = encoder.Settings(max_tokens=32, epochs=1, batch=4, checkpointing=False, limit=1)
    encoder.main(data, [0], settings, data / "models", kinds=["kw"])
    scores = encoder.read_scores(encoder.score_path(data, "encoder-32-limit1", 0))
    assert set(scores) == {d for d, _ in load_candidates(data, "kw", control=True)["q0"]}
    assert not (data / "runs/encoder-32-limit1-kw-ctrl.run").exists()


def test_load_scores_with_the_saved_weights_and_trains_nothing(data, monkeypatch):
    monkeypatch.setattr(encoder, "load_model", tiny_model)
    settings = encoder.Settings(max_tokens=32, epochs=1, batch=4, checkpointing=False)
    encoder.main(data, [0], settings, data / "models", kinds=["kw"])
    trained = encoder.read_scores(encoder.score_path(data, "encoder-32", 0))
    tune = encoder.read_scores(encoder.tuning_path(data, "encoder-32", 0))
    encoder.score_path(data, "encoder-32", 0).unlink()
    encoder.tuning_path(data, "encoder-32", 0).unlink()
    monkeypatch.setattr(encoder, "train", lambda *a: pytest.fail("--load trained a model"))
    encoder.main(data, [0], settings, data / "models", kinds=["kw"], load=True)
    assert encoder.read_scores(encoder.score_path(data, "encoder-32", 0)) == pytest.approx(trained)
    assert encoder.read_scores(encoder.tuning_path(data, "encoder-32", 0)) == pytest.approx(tune)

import json
from types import SimpleNamespace

import pandas as pd
import pytest

from deslop.eval.evaluate import evaluate
from deslop.slop import generate as G
from deslop.slop.generate import (ATTEMPTS, POLISH, SLOP, assemble, budget, check_dataset, check_polish, check_slop,
                                  generate, pick)

SRC = "The fort was built in 1854 by 1,200 men.\n\nIt fell in 1863 after a siege."  # 17 words: "1,200" counts as two
GOOD = SRC.replace("built", "constructed")
SLOPPY = SRC.replace("built", "erected")
ROW = SimpleNamespace(doc_id="1_s1", text=SRC, title="Fort X", section_title="History")


def slop(text, spans=None):
    spans = [{"id": 1, "text": "erected", "codes": ["Tone"], "subtypes": ["Word complexity"], "source_text": "built",
              "rationale": "Tone: rarer verb"}] if spans is None else spans
    return {"opportunities": [], "degraded_text": text, "spans": spans,
            "length": {"source_words": 17, "degraded_words": 17, "ratio": 1.0}, "side_effects": None}


@pytest.mark.parametrize("out, status", [
    ("The fort was constructed in 1854 by 1,200 men.\n\nIt fell in 1863 following a siege.", "ok"),
    ("The fort was built in 1854 by 1,200 men. It fell in 1863 after a siege.", "paragraphs"),
    ("The fort was built in 1855 by 1,200 men.\n\nIt fell in 1863 after a siege.", "numbers"),
    ("The fort was built in 1854 by 1200 men.\n\nIt fell in 1863 after a siege.", "numbers"),
    (SRC.replace("a siege", "a long, hard and bloody siege that lasted many months"), "length"),
    (GOOD.replace("The fort", "The *fort*"), "markup"),
    (SRC, "unchanged"),
])
def test_check_polish(out, status):
    assert check_polish(SRC, out) == status


def test_check_polish_keeps_single_line_breaks():
    src = "Falcon XT\nThe entry-level Falcon XT sold the most.\n\nFutura\nThe Futura was based on the XT."
    assert check_polish(src, src.replace("sold the most", "sold in the greatest numbers")) == "ok"
    assert check_polish(src, src.replace("XT\nThe", "XT\n\nThe").replace("most", "greatest numbers")) == "paragraphs"


@pytest.mark.parametrize("out, status", [
    (slop(SLOPPY), "ok"),
    (slop(SRC.replace(" by 1,200 men", ""), spans=[{"id": 1, "text": "", "codes": ["Density"], "subtypes": [],
                                                    "source_text": " by 1,200 men", "rationale": "Density"}]), "ok"),
    (slop(SLOPPY + " It was a very, very important fort indeed."), "length"),
    (slop(SRC), "unchanged"),
    (slop(SLOPPY.replace("\n\n", " ")), "paragraphs"),
    (slop(SLOPPY, spans=[{"id": 1, "text": "raised", "codes": ["Tone"], "subtypes": [], "source_text": "built",
                          "rationale": "Tone"}]), "span"),
    (slop(SLOPPY, spans=[{"id": 1, "text": "erected", "codes": [], "subtypes": [], "source_text": "built",
                          "rationale": ""}]), "no_codes"),
])
def test_check_slop(out, status):
    assert check_slop(SRC, out) == status


def test_budget():
    assert [budget(n) for n in (9, 10, 17, 100, 321)] == [9, 11, 18, 110, 353]


def reply(text, stop="end_turn"):
    return SimpleNamespace(content=[SimpleNamespace(type="text", text=text)], stop_reason=stop,
                           usage=SimpleNamespace(input_tokens=10, output_tokens=5, cache_read_input_tokens=None,
                                                 cache_creation_input_tokens=0))


class FakeClient:
    """Answers each request with respond(request kwargs) and keeps the requests."""

    def __init__(self, respond):
        self.respond, self.messages, self.requests = respond, self, []

    def create(self, **kwargs):
        self.requests.append(kwargs)
        return self.respond(kwargs)


def replying(*texts, stop="end_turn"):
    texts = iter(texts)
    return FakeClient(lambda kwargs: reply(next(texts), stop))


SPLIT = GOOD.replace(" by", "\n\nby")


def test_generate_retries_until_ok():
    r = generate(replying(SPLIT, GOOD), POLISH, ROW)
    assert (r["status"], r["output"], r["attempts"], r["input_tokens"], r["output_tokens"]) == ("ok", GOOD, 2, 20, 10)


def test_generate_keeps_last_failure():
    r = generate(replying(*[SPLIT] * ATTEMPTS), POLISH, ROW)
    assert (r["status"], r["attempts"]) == ("paragraphs", ATTEMPTS)
    r = generate(replying(*[GOOD] * ATTEMPTS, stop="max_tokens"), POLISH, ROW)
    assert r["status"] == "stop:max_tokens"


def test_retry_shows_the_rejected_reply_and_why():
    client = replying(SPLIT, GOOD)
    r = generate(client, POLISH, ROW)
    assert r["status"] == "ok" and len(client.requests[0]["messages"]) == 1
    retry = client.requests[1]["messages"]
    assert [m["role"] for m in retry] == ["user", "assistant", "user"] and retry[1]["content"] == SPLIT
    assert "The passage has 2 paragraphs separated by blank lines. Keep every" in retry[2]["content"]


def test_feedback_quotes_each_single_line_break():
    row = SimpleNamespace(text="Built at their\nNo. 2 Yard in 1942.")
    note = G.feedback(POLISH, row, "paragraphs", row.text.replace("\n", " "))
    assert note.startswith('The passage has 1 paragraph separated by blank lines, and a single line break between '
                           '"Built at their" and "No. 2 Yard".')


def test_rerun_starts_from_the_last_rejected_reply():
    client = replying(GOOD)
    generate(client, POLISH, ROW, previous={"status": "numbers", "output": GOOD.replace("1,200", "1200")})
    note = client.requests[0]["messages"][2]["content"]
    assert "write 1,200 exactly as the passage does, and do not write 1200." in note
    client = replying(GOOD)
    generate(client, POLISH, ROW, previous={"status": "stop:refusal", "output": ""})
    assert len(client.requests[0]["messages"]) == 1  # nothing to correct: a plain request


def test_generate_slop_asks_for_json_within_budget():
    client = replying(json.dumps(slop(SLOPPY)))
    r = generate(client, SLOP, ROW)
    assert (r["status"], r["output"]["degraded_text"]) == ("ok", SLOPPY)
    request = client.requests[0]
    assert request["output_config"]["format"]["type"] == "json_schema"
    assert "Section: History" in request["messages"][0]["content"]
    assert "SOURCE (17 words; degraded_text must have at most 18 words)" in request["messages"][0]["content"]


def test_pick_follows_query_order():
    passages = pd.DataFrame({"doc_id": ["1_s1", "2_s1", "3_s1"], "text": ["a", "b", "c"]})
    queries = pd.DataFrame({"query_id": ["q0", "q1", "q2"], "source_doc_id": ["3_s1", "1_s1", "2_s1"]})
    src = pick(queries, passages, 2)
    assert src.doc_id.tolist() == ["3_s1", "1_s1"] and src.query_id.tolist() == ["q0", "q1"]
    assert pick(queries, passages, ["q2", "q0"]).query_id.tolist() == ["q0", "q2"]  # a subset file, in query order
    with pytest.raises(AssertionError):
        pick(queries, passages, ["q0", "q9"])


def test_a_passage_dropped_from_the_subset_leaves_the_tables(tmp_path, monkeypatch):
    client = FakeClient(fake_api)
    monkeypatch.setattr(G.anthropic, "Anthropic", lambda: client)
    corpus, queries, out = write_inputs(tmp_path, 3)
    G.main(corpus, queries, out, 2)
    G.main(corpus, queries, out, ["q0", "q2"])  # q1 replaced by q2: only q2 is generated
    assert len(client.requests) == 6
    d = pd.read_parquet(tmp_path / "out" / "dataset.parquet")
    assert sorted(d.query_id.unique()) == ["q0", "q2"] and len(d) == 6


def fake_api(kwargs):
    """Polish: 'built' -> 'constructed'; slop: 'built' -> 'erected', labelled Tone."""
    message = kwargs["messages"][0]["content"]
    if "format" in kwargs["output_config"]:
        return reply(json.dumps(slop(message.split("words):\n", 1)[1].replace("built", "erected"))))
    return reply(message.replace("built", "constructed"))


def write_inputs(tmp_path, n):
    (tmp_path / "corpus").mkdir()
    (tmp_path / "queries").mkdir()
    pd.DataFrame({"doc_id": [f"{i}_s1" for i in range(n)], "title": "Fort", "section_title": "History", "grade": "GA",
                  "text": SRC}).to_parquet(tmp_path / "corpus" / "passages.parquet")
    pd.DataFrame({"query_id": [f"q{i}" for i in range(n)], "source_doc_id": [f"{i}_s1" for i in range(n)]}).to_parquet(
        tmp_path / "queries" / "queries.parquet")
    return [str(tmp_path / d) for d in ("corpus", "queries", "out")]


def test_main_resumes_and_hands_off_to_evaluate(tmp_path, monkeypatch):
    client = FakeClient(fake_api)
    monkeypatch.setattr(G.anthropic, "Anthropic", lambda: client)
    corpus, queries, out = write_inputs(tmp_path, 3)
    G.main(corpus, queries, out, 2)
    assert len(client.requests) == 4
    G.main(corpus, queries, out, 2)  # nothing left to do
    G.main(corpus, queries, out, 3)  # only the new passage
    assert len(client.requests) == 6

    d = pd.read_parquet(tmp_path / "out" / "dataset.parquet")
    check_dataset(d)
    assert len(d) == 9 and all(sorted(v) == ["original", POLISH, SLOP] for _, v in d.groupby("source_doc_id").version)
    assert d.set_index("doc_id").loc["0_s1_slop_all", "codes"].tolist() == ["Tone"]
    assert len(pd.read_parquet(tmp_path / "out" / "versions.parquet")) == 6
    assert len(pd.read_parquet(tmp_path / "out" / "slop_spans.parquet")) == 3

    (tmp_path / "qrels").write_text("q0 0 0_s1 1\n")
    (tmp_path / "run").write_text("q0 Q0 0_s1 1 3 x\nq0 Q0 0_s1_polish 2 2 x\nq0 Q0 0_s1_slop_all 3 1 x\n")
    scores, n = evaluate(tmp_path / "run", tmp_path / "qrels", tmp_path / "out" / "versions.parquet")
    assert n == 1
    assert scores["pairwise accuracy[non-slop>slop]"] == scores["pairwise accuracy[non-slop>slop, Tone]"] == 1


def test_refused_version_is_not_requested_again(tmp_path, monkeypatch):
    refuse_slop = lambda kwargs: reply("", "refusal") if "format" in kwargs["output_config"] else fake_api(kwargs)  # noqa: E731
    client = FakeClient(refuse_slop)
    monkeypatch.setattr(G.anthropic, "Anthropic", lambda: client)
    corpus, queries, out = write_inputs(tmp_path, 1)
    G.main(corpus, queries, out, 1)
    assert len(client.requests) == ATTEMPTS + 1  # slop refused on every attempt, polish ok at once
    G.main(corpus, queries, out, 1)
    assert len(client.requests) == ATTEMPTS + 1
    assert pd.read_parquet(tmp_path / "out" / "dataset.parquet").version.tolist() == ["original", POLISH]


def test_failed_version_is_left_out():
    src = pd.DataFrame({"doc_id": ["1_s1"], "query_id": ["q0"], "title": "Fort", "section_title": "History",
                        "grade": "GA", "text": SRC})
    d, versions, spans = assemble(src, {(SLOP, "1_s1"): {"output": slop(SLOPPY)}})
    check_dataset(d)
    assert d.version.tolist() == ["original", SLOP] and len(versions) == 1 and len(spans) == 1
    d.loc[1, "quality"] = 1
    with pytest.raises(AssertionError):
        check_dataset(d)

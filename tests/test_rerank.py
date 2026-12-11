import pytest
from types import SimpleNamespace

from deslop.eval.rerank import Luna, control_candidates, fill, parse_permutation, read_run, shuffled_rank


def test_control_adds_missing_family_by_bm25_score():
    top = [("a", 9.0), ("1_s1", 5.0), ("b", 3.0)]
    family = {"1_s1": 5.0, "1_s1_polish": 5.0, "1_s1_slop_all": 4.0}
    cands = control_candidates(top, family)
    # the polish version ties with its original and comes after the one BM25 already ranked
    assert cands == [("a", 9.0), ("1_s1", 5.0), ("1_s1_polish", 5.0), ("1_s1_slop_all", 4.0), ("b", 3.0)]


def test_control_places_family_below_bm25_top():
    cands = control_candidates([("a", 9.0), ("b", 3.0)], {"1_s1": 0.5, "1_s1_polish": 0.0})
    assert [d for d, _ in cands] == ["a", "b", "1_s1", "1_s1_polish"]


def test_fill_appends_rest_of_first_stage_below_reranked():
    ranked = [("c", 2.0), ("a", 0.5), ("x", -1.0)]  # x: a control candidate outside the first stage's list
    out = fill(ranked, ["a", "b", "c", "d", "e"], k=5)
    assert [d for d, _ in out] == ["c", "a", "x", "b", "d"]
    scores = [s for _, s in out]
    assert scores == sorted(scores, reverse=True) and len(set(scores)) == 5


def test_fill_stops_when_first_stage_runs_out():
    assert len(fill([("a", 1.0)], ["a", "b"], k=100)) == 2


def test_read_run_orders_by_rank(tmp_path):
    run = tmp_path / "x.run"
    run.write_text("q1 Q0 b 2 1.0 x\nq1 Q0 a 1 2.0 x\nq2 Q0 c 1 0.5 x\n")
    assert read_run(run) == {"q1": [("a", 2.0), ("b", 1.0)], "q2": [("c", 0.5)]}


def test_parse_clean_permutation():
    assert parse_permutation("[3] > [1] > [2]", 3) == ([2, 0, 1], True)


def test_parse_appends_missing_in_original_order():
    assert parse_permutation("[4] > [2]", 5) == ([3, 1, 0, 2, 4], False)


def test_parse_ignores_repeats_and_out_of_range():
    assert parse_permutation("[2] > [2] > [9] > [0] > [1]", 3) == ([1, 0, 2], False)


def test_parse_reply_without_numbers_keeps_first_stage_order():
    assert parse_permutation("I cannot rank these.", 3) == ([0, 1, 2], False)


class FakeClient:
    def __init__(self, reply):
        self.reply, self.requests = reply, []
        self.responses = self

    def create(self, **request):
        self.requests.append(request)
        usage = SimpleNamespace(input_tokens=10, input_tokens_details=SimpleNamespace(cached_tokens=0),
                                output_tokens=5, output_tokens_details=SimpleNamespace(reasoning_tokens=0))
        return SimpleNamespace(output_text=self.reply, usage=usage)


def fake_luna(tmp_path, reply):
    luna = Luna.__new__(Luna)  # no API key or tokenizer download
    luna.client = FakeClient(reply)
    luna.tokenizer = SimpleNamespace(encode=lambda text, add_special_tokens: text.split())
    luna.criterion, luna.guidance = "their relevance", ""
    luna.cache_path, luna.cache = tmp_path / "luna.jsonl", {}
    luna.requests = luna.failures = 0
    luna.usage = {"calls": 0, "input": 0, "cached": 0, "output": 0, "reasoning": 0}
    return luna


def test_luna_numbers_refer_to_the_order_given_and_replies_are_cached(tmp_path):
    luna = fake_luna(tmp_path, "[1] > [3] > [2]")
    docs = [("c", "gamma"), ("b", "beta"), ("a", "alpha")]  # e.g. BM25's order reversed
    assert luna.rank("q", docs) == [("c", 3.0), ("a", 2.0), ("b", 1.0)]
    assert "[1] gamma" in luna.client.requests[0]["input"]
    luna.rank("q", docs)
    assert len(luna.client.requests) == 1 and luna.usage["calls"] == 1 and luna.requests == 2
    assert len((tmp_path / "luna.jsonl").read_text().splitlines()) == 1


def test_shuffled_rank_averages_over_reproducible_shuffles():
    docs = [("a", "x"), ("b", "y"), ("c", "z")]
    seen = []

    def by_position(order):  # a ranker that only follows the order it is given
        seen.append([d for d, _ in order])
        return [(d, float(len(order) - p)) for p, (d, _) in enumerate(order)]

    ranked = shuffled_rank(by_position, "q1", docs, 6)
    assert len(seen) == 6 and len({tuple(o) for o in seen}) > 1
    assert sum(s for _, s in ranked) == 6.0  # each shuffle's scores 3 + 2 + 1, averaged
    first = list(seen)
    seen.clear()
    assert shuffled_rank(by_position, "q1", docs, 6) == ranked and seen == first


def test_luna_waits_out_flex_429_but_not_an_exhausted_quota(tmp_path, monkeypatch):
    import httpx2 as httpx
    from openai import RateLimitError

    def error(code, kind):
        response = httpx.Response(429, request=httpx.Request("POST", "https://api.openai.com/v1/responses"))
        return RateLimitError("busy", response=response, body={"code": code, "type": kind})

    waits = []
    monkeypatch.setattr("deslop.eval.rerank.time.sleep", waits.append)
    luna = fake_luna(tmp_path, "[1] > [2]")
    create, errors = luna.client.create, [error(None, None)] * 3
    luna.client.create = lambda **r: (_ for _ in ()).throw(errors.pop()) if errors else create(**r)
    assert [d for d, _ in luna.rank("q", [("a", "x"), ("b", "y")])] == ["a", "b"]
    assert waits == [60, 120, 240] and luna.client.requests[0]["service_tier"] == "flex"

    luna = fake_luna(tmp_path / "x", "[1]")
    luna.client.create = lambda **r: (_ for _ in ()).throw(error("credit_balance_exhausted", "insufficient_quota"))
    with pytest.raises(RateLimitError):
        luna.rank("q", [("a", "x")])

from types import SimpleNamespace

import pandas as pd
import pytest

from deslop.slop.polish import ATTEMPTS, check, edit_ratio, pick, polish

SRC = "The fort was built in 1854 by 1,200 men.\n\nIt fell in 1863 after a siege."
GOOD = SRC.replace("built", "constructed")


@pytest.mark.parametrize("out, status", [
    ("The fort was constructed in 1854 by 1,200 men.\n\nIt fell in 1863 following a siege.", "ok"),
    ("The fort was built in 1854 by 1,200 men. It fell in 1863 after a siege.", "paragraphs"),
    ("The fort was built in 1855 by 1,200 men.\n\nIt fell in 1863 after a siege.", "numbers"),
    ("The fort was built in 1854 by 1200 men.\n\nIt fell in 1863 after a siege.", "numbers"),
    (SRC.replace("a siege", "a long, hard and bloody siege that lasted many months"), "length"),
    (GOOD.replace("The fort", "The *fort*"), "markup"),
    (SRC, "unchanged"),
])
def test_check(out, status):
    assert check(SRC, out) == status


def test_edit_ratio():
    assert edit_ratio(SRC, SRC) == 0
    assert 0 < edit_ratio(SRC, SRC.replace("built", "constructed")) < 0.1
    assert edit_ratio("a b c", "x y z") == 1


class FakeClient:
    """Replies with the given texts in turn, each reply using 10 input and 5 output tokens."""

    def __init__(self, replies):
        self.replies = iter(replies)
        self.messages = self

    def create(self, **kwargs):
        return SimpleNamespace(content=[SimpleNamespace(type="text", text=next(self.replies))], stop_reason="end_turn",
                               usage=SimpleNamespace(input_tokens=10, output_tokens=5))


SPLIT = GOOD.replace(" by", "\n\nby")


def test_polish_retries_until_ok():
    row = SimpleNamespace(doc_id="1_s1", text=SRC)
    r = polish(FakeClient([SPLIT, GOOD]), row)
    assert (r["status"], r["text"], r["attempts"], r["input_tokens"], r["output_tokens"]) == ("ok", GOOD, 2, 20, 10)


def test_polish_keeps_last_failure():
    row = SimpleNamespace(doc_id="1_s1", text=SRC)
    r = polish(FakeClient([SPLIT] * ATTEMPTS), row)
    assert (r["status"], r["attempts"]) == ("paragraphs", ATTEMPTS)


def test_pick_follows_query_order():
    passages = pd.DataFrame({"doc_id": ["1_s1", "2_s1", "3_s1"], "text": ["a", "b", "c"]})
    queries = pd.DataFrame({"query_id": ["q0", "q1", "q2"], "source_doc_id": ["3_s1", "1_s1", "2_s1"]})
    assert pick(queries, passages, 2).doc_id.tolist() == ["3_s1", "1_s1"]

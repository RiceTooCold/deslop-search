from types import SimpleNamespace

from deslop.eval.quality import score_all


def test_score_all_rescores_only_new_or_changed_texts(tmp_path):
    scored = []

    def load():
        return SimpleNamespace(score=lambda t: scored.append(t) or float(len(t)))

    path = tmp_path / "quality/x.jsonl"
    assert score_all({"a": "one", "b": "three"}, load, path) == {"a": 3.0, "b": 5.0}
    assert score_all({"b": "three", "a": "changed", "c": "four"}, load, path) == {"b": 5.0, "a": 7.0, "c": 4.0}
    assert scored == ["one", "three", "changed", "four"]

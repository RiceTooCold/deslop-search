import random

import pandas as pd
import pytest
import torch

from deslop.rerank.finetune import group_loss, make_groups, query_family, round_queries, run_name


def test_round_queries_keeps_scored_and_test_folds_out_of_training():
    folds = {f"q{i}": i for i in range(5)}
    assert round_queries(folds, 4) == (["q0", "q1", "q2", "q3"], ["q4"], ["q4"])
    # validate: score fold (k+1) mod 5, and train on neither it nor the test fold k
    assert round_queries(folds, 4, validate=True) == (["q1", "q2", "q3"], ["q0"], ["q0", "q4"])


def test_query_family_reads_quality_per_doc(tmp_path):
    (tmp_path / "slop").mkdir()
    pd.DataFrame({"query_id": ["q1", "q1", "q1"], "doc_id": ["1_s1", "1_s1_polish", "1_s1_slop_all"],
                  "quality": [1, 1, 0]}).to_parquet(tmp_path / "slop/dataset.parquet")
    assert query_family(tmp_path) == {"q1": {"1_s1": 1, "1_s1_polish": 1, "1_s1_slop_all": 0}}


FAM = {"q1": {"1_s1": 1, "1_s1_polish": 1, "1_s1_slop_all": 0}}


def test_negatives_skip_family_source_article_and_held_out():
    cands = {"kw": {"q1": [("1_s1", 9), ("1_s3", 8), ("2_s1", 7), ("3_s2", 6), ("1_s1_slop_all", 5), ("4_s1", 4)]}}
    queries = {"kw": {"q1": "query one"}}
    groups = make_groups(["q1"], queries, cands, FAM, held_out={"3_s2"}, negatives=10, rng=random.Random(0))
    assert groups == [("query one", FAM["q1"], ["2_s1", "4_s1"])]


def test_negatives_are_sampled_per_kind():
    cands = {k: {"q1": [(f"{i}_s1", 0) for i in range(2, 12)]} for k in ("kw", "nl")}
    queries = {"kw": {"q1": "kw text"}, "nl": {"q1": "nl text"}}
    groups = make_groups(["q1"], queries, cands, FAM, held_out=set(), negatives=3, rng=random.Random(0))
    assert [g[0] for g in groups] == ["kw text", "nl text"]
    assert all(len(negs) == 3 and len(set(negs)) == 3 for _, _, negs in groups)


def loss(fam, neg, alpha=1.0, beta=1.0):
    return group_loss(torch.tensor(fam), [1, 1, 0], torch.tensor(neg), alpha, beta).item()


def test_group_loss_rewards_the_intended_order():
    # family = original, polish, slop; the order sought: original = polish > slop > negatives
    assert loss([3.0, 3.0, 2.0], [0.0]) < loss([2.0, 2.0, 3.0], [0.0])  # slop above the good versions
    assert loss([3.0, 3.0, 2.0], [0.0]) < loss([3.0, 3.0, 2.0], [5.0])  # a negative above the family


def test_group_loss_terms():
    soft = torch.nn.functional.softplus
    rel = soft(torch.tensor([-3.0, -3.0, -2.0])).mean()  # each family member against the one negative
    qual = soft(torch.tensor([-1.0, -1.0])).mean()
    assert loss([3.0, 3.0, 2.0], [0.0], alpha=0.5, beta=0) == pytest.approx((rel + 0.5 * qual).item())
    tie = loss([4.0, 3.0, 2.0], [0.0], alpha=0, beta=2) - loss([4.0, 3.0, 2.0], [0.0], alpha=0, beta=0)
    assert tie == pytest.approx(2 * (4.0 - 3.0) ** 2)
    assert loss([3.0, 3.0, 2.0], [], alpha=0, beta=0) == 0  # no negative drawn: no relevance term


def test_only_the_whole_method_writes_the_official_run():
    assert run_name([4, 0, 1, 2, 3]) == run_name(range(5), load=True) == "ft-minilm"
    assert run_name([3, 0]) == "ft-minilm-fold03"
    assert run_name(range(5), limit=20) == "ft-minilm-limit20"
    assert run_name(range(5), epochs=0) == "ft-minilm-untrained"

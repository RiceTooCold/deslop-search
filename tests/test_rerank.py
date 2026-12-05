from deslop.eval.rerank import control_candidates, fill, parse_permutation, read_run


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

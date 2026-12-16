from collections import Counter

import pandas as pd

from deslop.rerank.folds import FOLDS, assign, fold_path, load_folds, main, split


def grades(fa=143, ga=857):
    return {f"q{i:05d}": "FA" if i < fa else "GA" for i in range(fa + ga)}


def test_folds_are_equal_in_size_and_stratified_by_grade():
    g = grades()
    folds = assign(g)
    assert Counter(folds.values()) == {k: 200 for k in range(FOLDS)}
    fa = Counter(f for q, f in folds.items() if g[q] == "FA")
    assert sorted(fa.values()) == [28, 28, 29, 29, 29]


def test_assignment_ignores_input_order():
    g = grades(7, 23)
    assert assign(dict(reversed(g.items()))) == assign(g)


def test_split_is_a_partition():
    folds = assign(grades(7, 23))
    train, test = split(folds, 2)
    assert sorted(train + test) == sorted(folds) and not set(train) & set(test)
    assert all(folds[q] == 2 for q in test)


def test_main_writes_one_id_file_per_fold_in_subset_order(tmp_path):
    g = grades(7, 23)
    subset = list(g)[::-1][:25]  # the query table holds more queries than the subset
    (tmp_path / "queries").mkdir()
    (tmp_path / "queries/subset_1000_query_ids.txt").write_text("\n".join(subset) + "\n")
    pd.DataFrame({"query_id": list(g), "grade": list(g.values())}).to_parquet(tmp_path / "queries/queries.parquet")
    main(tmp_path)
    folds = load_folds(tmp_path)
    assert sorted(folds) == sorted(subset)
    assert folds == assign({q: g[q] for q in subset})
    for k in range(FOLDS):
        members = fold_path(tmp_path, k).read_text().split()
        assert members == [q for q in subset if folds[q] == k]

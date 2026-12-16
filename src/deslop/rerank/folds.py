"""5-fold split of the 1,000-query subset, shared by the W5 methods (adr/0012).
Run: uv run python -m deslop.rerank.folds [--data DIR]   (default data/)
- reads <data>/queries/subset_1000_query_ids.txt and each query's grade from <data>/queries/queries.parquet
- writes <data>/queries/subset_1000_fold<k>_query_ids.txt for k = 0..4: one query_id per line, the subset file's
  format, so a fold works as --queries of deslop.eval.evaluate and as the subset argument of the W4 rankers.
- a query stands for its family (the source passage and W3's versions of it, adr/0007): round k tests on fold k and
  trains on the other four.
"""
import argparse
import hashlib
from collections import Counter
from pathlib import Path

import pandas as pd

FOLDS = 5
SUBSET = "subset_1000_query_ids.txt"


def assign(grades, n=FOLDS):
    """grades: query_id -> grade. Returns query_id -> fold: queries are ordered by grade, then by the SHA-256 of
    their id, and dealt round-robin, so every fold gets the same share of each grade and the sizes differ by at
    most one. No seed: the split depends only on the ids and grades."""
    order = sorted(grades, key=lambda q: (grades[q], hashlib.sha256(q.encode()).hexdigest()))
    return {q: i % n for i, q in enumerate(order)}


def fold_path(data, k):
    return data / "queries" / f"subset_1000_fold{k}_query_ids.txt"


def load_folds(data):
    """query_id -> fold, from the files main() wrote."""
    return {q: k for k in range(FOLDS) for q in fold_path(data, k).read_text().split()}


def split(folds, k):
    """(training query_ids, test query_ids) of round k."""
    return [q for q, f in folds.items() if f != k], [q for q, f in folds.items() if f == k]


def main(data):
    subset = (data / "queries" / SUBSET).read_text().split()
    table = pd.read_parquet(data / "queries/queries.parquet", columns=["query_id", "grade"])
    grade = dict(zip(table.query_id, table.grade))
    if missing := [q for q in subset if q not in grade]:
        raise ValueError(f"{SUBSET} lists query_ids without a grade in queries.parquet: {missing[:5]}")
    folds = assign({q: grade[q] for q in subset})
    for k in range(FOLDS):
        members = [q for q in subset if folds[q] == k]  # subset order
        fold_path(data, k).write_text("".join(f"{q}\n" for q in members))
        counts = Counter(grade[q] for q in members)
        print(f"fold {k}: {len(members)} queries ({', '.join(f'{g} {c}' for g, c in sorted(counts.items()))})"
              f" -> {fold_path(data, k)}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=Path("data"))
    main(ap.parse_args().data)

"""Top up the random B and C strata to about TARGET ok articles each (round 1 left ~3.2k/3.4k ok of 5.5k sampled).
Run: uv run python -m deslop.corpus.topup_bc   (resumable: pending rows are fetched first; never run beside fetch.py)
Same process as fetch.py: uniform random articles whose current class is B/C, then the last pre-cutoff revision,
accepted only if the talk-page class at the cutoff matches the stratum. Titles already in the manifest are skipped.
New rows get sample_round = 2 (round 1 = the original sample); their titles go to data/candidates_topup.json.
"""
import json, math  # noqa: E401

import pandas as pd

from deslop.corpus import fetch as F  # api, assess_titles, fetch, paths; serial requests, 429 handling

TARGET = 5500
CAND2 = F.DATA / "candidates_topup.json"


def gather(want, seen):
    """class -> list of new titles, sampled like fetch.random_with_class."""
    got = {c: [] for c in want}
    while any(len(got[c]) < want[c] for c in want):
        rnd = F.api(list="random", rnnamespace=0, rnlimit=500)["query"]["random"]
        for t, (_, cls) in F.assess_titles([r["title"] for r in rnd if r["title"] not in seen]).items():
            if cls in got and len(got[cls]) < want[cls] and t not in seen:
                got[cls].append(t)
                seen.add(t)
        print("topup random:", {c: f"{len(v)}/{want[c]}" for c, v in got.items()}, flush=True)
    return got


def main():
    m = pd.read_parquet(F.MAN)
    if "sample_round" not in m:
        m["sample_round"] = 1
    added = json.load(open(CAND2)) if CAND2.exists() else {"B": [], "C": []}
    while True:
        if (m.status == "pending").any():
            F.fetch(m)
        done = m[m.stratum.isin(["B", "C"])]
        ok = done[done.status == "ok"].stratum.value_counts()
        rate = done[done.sample_round == 1].groupby("stratum").status.apply(lambda s: (s == "ok").mean())
        need = {c: TARGET - int(ok.get(c, 0)) for c in ["B", "C"] if ok.get(c, 0) < TARGET}
        print("ok:", ok.to_dict(), "need:", need, flush=True)
        if not need:
            break
        want = {c: math.ceil(n / rate[c]) for c, n in need.items()}
        new = gather(want, set(m.title))
        for c, ts in new.items():
            added[c] += ts
        F.save_json(added, CAND2)
        rows = pd.DataFrame([{"title": t, "stratum": c} for c, ts in new.items() for t in ts])
        for col in ["page_id", "art_revid", "talk_revid"]:
            rows[col] = pd.Series(dtype="Int64")
        for col in ["art_ts", "grade"]:
            rows[col] = pd.Series(dtype="string")
        rows["status"], rows["sample_round"] = "pending", 2
        m = pd.concat([m, rows[m.columns]], ignore_index=True)
        assert m.title.is_unique
        F.save_manifest(m)
    print("done:", m[m.stratum.isin(["B", "C"])].groupby(["stratum", "status"]).size().to_dict(), flush=True)


if __name__ == "__main__":
    main()

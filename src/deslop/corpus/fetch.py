"""Wikipedia snapshot at 2022-11-30 (pre-ChatGPT): candidates -> sample -> fetch last pre-cutoff revisions.
Run: uv run python -m deslop.corpus.fetch [--bc N] [--trial N]   (from the folder that holds data/)
FA and GA: every candidate (no sampling to justify). B and C: random articles until N of each are accepted, as in
the 2017 dataset; they are only distractors and fetching all ~1M is infeasible. --trial N caps every class at N.
Random sampling cannot be repeated; the corpus itself is fixed by data/manifest.parquet (one revid per article).
Resumable: the manifest keeps status per page; rerun continues where it stopped.
"""
import argparse, json, math, os, random, re, subprocess, time  # noqa: E401
from collections import Counter
from pathlib import Path

import mwparserfromhell as mwp
import pandas as pd
import requests

CUTOFF = "2022-11-30T00:00:00Z"
DATA = Path("data")
MAN = DATA / "manifest.parquet"
CAND = DATA / "candidates.json"
API = "https://en.wikipedia.org/w/api.php"
S = requests.Session()
S.headers["User-Agent"] = "irtm-deslop-corpus/0.1 (https://github.com/RiceTooCold; course research, 1 req/s)"
CLASSES = {"fa": "FA", "ga": "GA", "b": "B", "c": "C", "start": "Start", "stub": "Stub", "a": "A", "list": "List", "fl": "FL"}


def api(**params):
    # serial requests, no fixed delay (API:Etiquette asks for no parallelism, not a pause); 429s back off below
    for attempt in range(8):
        try:
            r = S.get(API, params={"action": "query", "format": "json", "formatversion": 2, **params}, timeout=120)
        except requests.RequestException as e:
            print("network error, retrying:", e, flush=True)
            time.sleep(30)
            continue
        if r.status_code != 429 and r.status_code < 500:
            r.raise_for_status()
            return r.json()
        wait = int(r.headers.get("retry-after", 30)) + 1
        print(f"{r.status_code}, waiting {wait}s (attempt {attempt + 1})", flush=True)
        time.sleep(wait)
    raise RuntimeError("API kept failing")


def save_manifest(m):
    m.to_parquet(str(MAN) + ".tmp")
    os.replace(str(MAN) + ".tmp", MAN)  # atomic, so stopping the fetcher can't corrupt the manifest


def save_json(obj, path):
    json.dump(obj, open(str(path) + ".tmp", "w"))
    os.replace(str(path) + ".tmp", path)  # atomic: a kill mid-write can't corrupt it


def members(cat):
    """Article titles in a category; talk-page members are mapped to their article."""
    out, cont = [], {}
    while True:
        d = api(list="categorymembers", cmtitle=cat, cmnamespace="0|1", cmlimit=500, cmprop="title", **cont)
        out += [m["title"].removeprefix("Talk:") for m in d["query"]["categorymembers"]]
        if "continue" not in d:
            return out
        cont = d["continue"]


def class_of(classes):
    """Majority class among an article's assessments (pageassessments dict or list of raw class= values)."""
    c = Counter(CLASSES.get(x.strip().lower(), x.strip()) for x in classes if x and x.strip())
    return c.most_common(1)[0][0] if c else None


def assess_titles(titles):
    """title -> (page_id, current class) for existing articles, 50 per request."""
    out = {}
    for i in range(0, len(titles), 50):
        d = api(titles="|".join(titles[i:i + 50]), prop="pageassessments", palimit=500, redirects=1)["query"]
        for p in d.get("pages", []):
            if "missing" not in p and p.get("ns") == 0:
                out[p["title"]] = (p["pageid"], class_of(v["class"] for v in p.get("pageassessments", {}).values()))
    return out


def random_with_class(want, seen=()):
    """class -> sorted titles: uniform random articles whose current class is wanted, want[class] of each, skipping
    titles in seen (2017 sampled each class at random)."""
    got = {c: set() for c in want}
    while any(len(got[c]) < want[c] for c in want):
        rnd = api(list="random", rnnamespace=0, rnlimit=500)["query"]["random"]
        for t, (_, cls) in assess_titles([r["title"] for r in rnd if r["title"] not in seen]).items():
            if cls in got and len(got[cls]) < want[cls] and t not in seen:
                got[cls].add(t)
        print("random:", {c: f"{len(v)}/{want[c]}" for c, v in got.items()}, flush=True)
    return {c: sorted(v) for c, v in got.items()}


def candidates(n_bc):
    """class -> titles. FA/GA: current + delisted members (status at the cutoff is checked when fetching)."""
    if CAND.exists():
        return json.load(open(CAND))
    cand = {}
    for cls, cats in {"FA": ["Category:Featured articles", "Category:Wikipedia former featured articles"],
                      "GA": ["Category:Good articles", "Category:Delisted good articles"]}.items():
        cand[cls] = sorted({t for c in cats for t in members(c)})
        print(cls, "candidate titles:", len(cand[cls]), flush=True)
    cand |= random_with_class({"B": n_bc, "C": n_bc})
    save_json(cand, CAND)
    return cand


def new_rows(cand, sample_round):
    m = pd.DataFrame([{"title": t, "stratum": cls} for cls, ts in cand.items() for t in ts])
    for col in ["page_id", "art_revid", "talk_revid"]:
        m[col] = pd.Series(dtype="Int64")
    for col in ["art_ts", "grade"]:
        m[col] = pd.Series(dtype="string")
    m["status"], m["sample_round"] = "pending", sample_round
    return m


def manifest(cand, cap, seed=0):
    cand = {cls: random.Random(seed).sample(ts, min(cap, len(ts))) if cap else ts for cls, ts in cand.items()}
    m = new_rows(cand, 1).drop_duplicates("title")  # FA listed first, so a former FA now GA stays in FA
    return m.reset_index(drop=True)


def accepted(stratum, grade):
    # FA/GA candidates may be either at the cutoff; B/C must match, or the random B/C sample gets biased
    return grade in ("FA", "GA") if stratum in ("FA", "GA") else grade == stratum


def last_before(**page):
    d = api(prop="revisions", rvprop="ids|timestamp|content", rvslots="main", rvstart=CUTOFF,
            rvdir="older", rvlimit=1, **page)["query"]["pages"][0]
    if "missing" in d or not d.get("revisions"):
        return None
    rv = d["revisions"][0]
    return rv["revid"], rv["timestamp"], rv["slots"]["main"].get("content"), d["pageid"]


def talk_class(text):
    """FA/GA status from {{Article history|currentstatus=}} or {{GA}} first (projects may rate a GA as A-class),
    else the majority banner class=."""
    ts = mwp.parse(text).filter_templates(recursive=True)
    name = lambda t: str(t.name).strip().lower().replace("_", " ")
    status = [str(t.get("currentstatus").value).strip().upper() for t in ts if name(t) == "article history" and t.has("currentstatus")]
    if status and status[0] in ("FA", "GA"):
        return status[0]
    if any(name(t) == "ga" for t in ts):
        return "GA"
    return class_of(str(t.get("class").value) for t in ts if t.has("class"))


def fetch(m):
    (DATA / "revisiondata").mkdir(parents=True, exist_ok=True)
    (DATA / "talk").mkdir(exist_ok=True)
    todo = m.index[m.status == "pending"]
    for n, i in enumerate(todo, 1):
        r = m.loc[i]
        art = last_before(titles=r.title)
        talk = last_before(titles="Talk:" + r.title, rvsection=0) if art else None  # banners live in the lead
        if not art or art[2] is None:
            m.loc[i, "status"] = "no_revision"
        elif not talk or talk[2] is None:
            m.loc[i, "status"] = "no_talk"
        else:
            (DATA / "revisiondata" / str(art[0])).write_text(art[2], encoding="utf-8")
            (DATA / "talk" / str(talk[0])).write_text(talk[2], encoding="utf-8")
            g = talk_class(talk[2])
            redirect = re.match(r"\s*#redirect", art[2], re.I)
            m.loc[i, ["page_id", "art_revid", "art_ts", "talk_revid", "grade"]] = [art[3], art[0], art[1], talk[0], g]
            m.loc[i, "status"] = "redirect" if redirect else ("ok" if accepted(r.stratum, g) else "grade_mismatch")
        if n % 25 == 0 or n == len(todo):
            save_manifest(m)
            print(f"fetched {n}/{len(todo)}", m.status.value_counts().to_dict(), flush=True)


def top_up_bc(m, target):
    """Sample more B/C rounds until each has target accepted articles; each round's size comes from the ok rate so far.
    A round's rows are saved before fetching, so a stopped run resumes from the manifest."""
    while True:
        fetch(m)
        bc = m[m.stratum.isin(["B", "C"])]
        ok = bc[bc.status == "ok"].stratum.value_counts()
        rate = bc.groupby("stratum").status.apply(lambda s: (s == "ok").mean())
        # rate 0 (only in tiny trials): sample just the shortfall
        want = {c: math.ceil((target - ok.get(c, 0)) / (rate[c] or 1)) for c in ["B", "C"] if ok.get(c, 0) < target}
        print("ok:", ok.to_dict(), "sampling more:", want, flush=True)
        if not want:
            return m
        m = pd.concat([m, new_rows(random_with_class(want, set(m.title)), m.sample_round.max() + 1)],
                      ignore_index=True)
        assert m.title.is_unique
        save_manifest(m)


# ---- WikiProject banner names (used by passages.py) ----
SHELLS = {"wikiproject banner shell", "wikiprojectbannershell", "wpbs", "wikiproject banners", "wpb",
          "banner shell", "wikiprojectbanners", "wikiproject banner holder", "bannershell", "wpbannershell"}


def fetcher_running():
    return subprocess.run(["pgrep", "-f", r"deslop\.corpus\.fetch"], capture_output=True).returncode == 0


def resolve_banners(names, cache_path, offline):
    """Talk-page banner template name -> canonical WikiProject name ('' if not a WikiProject banner).
    Follows Template: redirects, 50 titles per request; results cached in cache_path. offline (or a fetcher
    still running: requests stay serial) uses only the cache plus names that already start with "WikiProject"."""
    cache = json.load(open(cache_path)) if cache_path.exists() else {}
    todo = sorted(set(names) - set(cache))
    if todo and not offline and fetcher_running():
        print("a fetcher is running: not calling the API (serial requests only); using cache + name rule")
        offline = True
    if todo and not offline:
        for i in range(0, len(todo), 50):
            batch = todo[i:i + 50]
            q = api(redirects=1, titles="|".join("Template:" + n for n in batch))["query"]
            # follow each requested title forward (several redirects can share one target, so never map backwards)
            fwd = {x["from"]: x["to"] for key in ("normalized", "redirects") for x in q.get(key, [])}
            exists = {p["title"] for p in q.get("pages", []) if "missing" not in p and "invalid" not in p}
            for n in batch:
                t, hops = "Template:" + n, 0
                while t in fwd and hops < 5:
                    t, hops = fwd[t], hops + 1
                c = (t if t in exists else "").removeprefix("Template:")
                ok = c.lower().startswith("wikiproject ") and c.lower() not in SHELLS
                cache[n] = c.removeprefix("WikiProject ").strip() if ok else ""
            if (i // 50) % 20 == 0:
                save_json(cache, cache_path)
                print(f"banners resolved {min(i + 50, len(todo))}/{len(todo)}", flush=True)
        save_json(cache, cache_path)
    fallback = lambda n: n[len("WikiProject "):].strip() if n.lower().startswith("wikiproject ") else ""  # noqa: E731
    return {n: cache[n] if n in cache else fallback(n) for n in names}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--bc", type=int, default=5500, help="accepted B and C articles each")
    ap.add_argument("--trial", type=int, default=0, help="cap every class at N (trial run)")
    a = ap.parse_args()
    if a.trial:  # separate folder so the trial's small B/C list never leaks into the full run
        DATA, MAN, CAND = Path("data_trial"), Path("data_trial/manifest.parquet"), Path("data_trial/candidates.json")
    DATA.mkdir(exist_ok=True)
    m = pd.read_parquet(MAN) if MAN.exists() else manifest(candidates(a.trial or a.bc), a.trial)
    save_manifest(m)
    print(m.stratum.value_counts().to_dict(), flush=True)
    top_up_bc(m, a.trial or a.bc)

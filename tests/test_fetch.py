from deslop.corpus.fetch import talk_class


def test_talk_class():
    assert talk_class("{{WikiProject banner shell|class=GA|1={{WikiProject Film|class=GA}}{{WPMILHIST|class=B}}}}") == "GA"
    assert talk_class("{{Article history|currentstatus=GA}}{{WikiProject Roads|class=A}}") == "GA"
    assert talk_class("{{Article history|currentstatus=FFA}}{{WikiProject X|class=B}}") == "B"


def test_top_up_bc_samples_until_target(monkeypatch):
    from deslop.corpus import fetch as F

    def fake_fetch(m):  # every other new article passes
        todo = m.index[m.status == "pending"]
        m.loc[todo, "status"] = ["ok" if i % 2 else "grade_mismatch" for i in range(len(todo))]

    titles = iter(range(10**6))
    monkeypatch.setattr(F, "fetch", fake_fetch)
    monkeypatch.setattr(F, "save_manifest", lambda m: None)
    monkeypatch.setattr(F, "random_with_class", lambda want, seen: {c: [f"{c}{next(titles)}" for _ in range(n)]
                                                                    for c, n in want.items()})
    m = F.top_up_bc(F.manifest({"FA": ["x"], "B": ["b1", "b2"], "C": ["c1", "c2", "c3", "c4"]}, 0), target=5)
    ok = m[m.status == "ok"].stratum.value_counts()
    assert ok["B"] >= 5 and ok["C"] >= 5 and m.sample_round.max() > 1 and m.title.is_unique

from deslop.corpus.fetch import talk_class


def test_talk_class():
    assert talk_class("{{WikiProject banner shell|class=GA|1={{WikiProject Film|class=GA}}{{WPMILHIST|class=B}}}}") == "GA"
    assert talk_class("{{Article history|currentstatus=GA}}{{WikiProject Roads|class=A}}") == "GA"
    assert talk_class("{{Article history|currentstatus=FFA}}{{WikiProject X|class=B}}") == "B"

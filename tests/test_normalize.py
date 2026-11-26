from deslop.corpus.normalize import clean, normalize, to_text


def test_quote_templates_and_broken_tables():
    assert to_text("""chorus: 'How does it feel{{' "}}.<ref/> ''Fringe''{{'s}} \"x{{"'}}y'\"""") == \
        """chorus: 'How does it feel'". Fringe's "x"'y'\"""", to_text("""'How does it feel{{' "}}.""")
    broken = "Intro text.\n{| class=wikitable\n{{row|x}}\n|-\n| a || b\n|}\n! Ref.\n{{cite web|url=a#b|title=T}} [[#X|Label]] after.\n==Map==\n!Kung people live in the Kalahari desert."
    assert clean(broken) == "Intro text.\n\nLabel after.\n\n!Kung people live in the Kalahari desert.", repr(clean(broken))


def test_normalize_drops_noise():
    wt = """'''Alice''' was born in [[Paris]].<ref>{{cite web|title=X}}</ref> She liked [[cat|cats]].{{cn}}
[[File:Alice.jpg|thumb|Caption words here]]
{| class="wikitable"
| tablecell || secretword
|}
== See also ==
* [[Bob]]
[[Category:People]]"""
    text = normalize(wt)
    assert text.startswith("Alice was born in Paris. She liked cats."), text
    for leak in ("cite web", "Caption", "secretword", "Bob", "Category"):
        assert leak not in text, leak

import pandas as pd

from deslop.queries.sentence import (SENTENCE_COLUMNS, check_sentence_queries, make_sentence_queries, sentence)


def test_sentence_templates():
    assert sentence("Star Trek Generations", "Plot") == ("plot", "What is the plot of Star Trek Generations?")
    assert sentence("Peter Aduja", "Early  life") == ("early life", "Tell me about the early life of Peter Aduja.")
    # no template of its own: generic, heading lowercased mid-sentence
    assert sentence("Peter Aduja", "Political career") == (
        "generic", "Find information about the political career of Peter Aduja.")
    # acronyms and names keep their case
    assert sentence("X", "UFC history")[1] == "Find information about the UFC history of X."
    assert sentence("Pilot (Community)", "Casting")[1] == "Find information about the casting of Pilot (Community)."


def test_make_sentence_queries():
    q = pd.DataFrame({"query_id": ["q00000", "q00001"], "source_doc_id": ["2_s1", "1_s3"],
                      "query": ["B Plot", "A Reception"], "query_subsections": ["B Plot", "A Reception"], "grade": ["GA", "FA"]})
    d = pd.DataFrame({"doc_id": ["1_s3", "2_s1"], "title": ["A", "B"], "section_title": ["Reception", "Plot"]})
    s = make_sentence_queries(q, d)
    check_sentence_queries(s, q)
    assert list(s.columns) == SENTENCE_COLUMNS
    assert s.query_sentence.tolist() == ["What is the plot of B?", "How was A received?"]
    assert s.template.tolist() == ["plot", "reception"]

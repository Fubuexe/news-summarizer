import subprocess
import sys

import pytest

from summarizer import lead, summarize
from summarizer.extractive import clean, sentences

STORY = ("The city opened a new metro line on Monday. It rained. "
         "The metro line links the harbour, the university and the airport with twelve stations. "
         "People were happy. Officials expect the metro line to carry 90,000 passengers a day.")


def test_keeps_informative_sentences_in_order():
    out = summarize(STORY, k=3)
    assert "It rained." not in out and "People were happy." not in out
    assert out.index("opened") < out.index("harbour") < out.index("90,000")


def test_lead_takes_the_first_sentences():
    assert lead(STORY, k=2) == "The city opened a new metro line on Monday. It rained."


@pytest.mark.parametrize("text, count", [
    ("Mr. Smith met Dr. Jones. They talked.", 2),
    ("The U.S. economy grew 3.5 percent. Nobody was surprised.", 2),
    ('He said "Stop!" Then he left.', 2),
    ("No full stop at the end", 1),
    ("", 0),
])
def test_sentence_splitting(text, count):
    assert len(sentences(text)) == count


def test_clean_removes_the_agency_tag_only():
    assert clean("London (CNN) -- A  story\nstarts.") == "A story starts."
    assert clean("Plain (BBC) news.") == "Plain (BBC) news."
    assert clean("Plain text.") == "Plain text."


@pytest.mark.parametrize("text, expected", [
    ("", ""), ("   ", ""), ("One sentence only.", "One sentence only."),
    ("It is. He was. They are. We do.", "It is. He was. They are."),  # only stop words
])
def test_short_and_empty_input(text, expected):
    assert summarize(text) == expected


def test_k_must_be_positive():
    with pytest.raises(ValueError):
        summarize(STORY, k=0)


def test_command_line():
    out = subprocess.run([sys.executable, "-m", "summarizer", "-k", "1"], input=STORY,
                         capture_output=True, text=True, check=True).stdout
    assert out.strip() in STORY

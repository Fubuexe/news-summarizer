"""Pick the most informative sentences of an article with TF-IDF."""

from __future__ import annotations

import re

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

ABBREVIATIONS = {"mr", "mrs", "ms", "dr", "prof", "st", "gen", "sen", "rep", "gov", "lt", "col",
                 "sgt", "jr", "sr", "vs", "etc", "inc", "ltd", "co", "no", "jan", "feb", "mar",
                 "apr", "jun", "jul", "aug", "sep", "sept", "oct", "nov", "dec"}


def clean(text: str) -> str:
    """Remove the agency tag at the start of CNN stories and extra spaces."""
    text = re.sub(r"^.{0,60}?\(CNN\)\s*(?:--?\s*)?", "", text)
    return re.sub(r"\s+", " ", text).strip()


def sentences(text: str) -> list[str]:
    """Split into sentences without breaking at "Mr.", "U.S." or "3.5"."""
    out, start = [], 0
    for m in re.finditer(r"[.!?]+[\"'”’)]*\s+(?=[\"'“‘(]*[A-Z0-9])", text):
        last = text[start : m.start()].split()
        word = last[-1].strip("\"'“”‘’()").lower() if last else ""
        if text[m.start()] == "." and (word in ABBREVIATIONS or re.fullmatch(r"(\w\.)*\w", word)):
            continue
        out.append(text[start : m.end()].strip())
        start = m.end()
    if text[start:].strip():
        out.append(text[start:].strip())
    return out


def summarize(text: str, k: int = 3) -> str:
    """The ``k`` sentences with the highest total TF-IDF, in their original order."""
    if k < 1:
        raise ValueError("k must be at least 1")
    parts = sentences(clean(text))
    if len(parts) <= k:
        return " ".join(parts)
    try:
        weights = TfidfVectorizer(stop_words="english").fit_transform(parts)
    except ValueError:  # nothing but stop words
        return " ".join(parts[:k])
    scores = np.asarray(weights.sum(axis=1)).ravel()
    return " ".join(parts[i] for i in sorted(np.argsort(-scores, kind="stable")[:k]))


def lead(text: str, k: int = 3) -> str:
    """The first ``k`` sentences. A hard baseline to beat on news."""
    return " ".join(sentences(clean(text))[:k])

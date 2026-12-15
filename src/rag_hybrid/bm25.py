"""Keyword search with BM25, using a tokenizer that keeps Python identifiers intact."""
import re

import numpy as np
from rank_bm25 import BM25Okapi

TOKEN = re.compile(r"[^\W\d]\w*(?:\.[^\W\d]\w*)*|\d+(?:\.\d+)*")
# Question words and articles only. Words that are also Python keywords (with, in, is, not) are kept.
STOPWORDS = frozenset("a an the of to do does did how what which when why where who i my me you your it its "
                      "this that these those be are was were can could should would will".split())


def tokenize(text: str) -> list[str]:
    """Lower-case words, numbers and identifiers.

    A dotted name gives every trailing part and every single part, so that `pathlib.Path.mkdir` in a
    document matches `Path.mkdir` or `mkdir` in a question:
    pathlib.path.mkdir, path.mkdir, mkdir, pathlib, path
    """
    out = []
    for token in TOKEN.findall(text.lower()):
        parts = token.split(".")
        if len(parts) == 1 or token[0].isdigit():
            if token not in STOPWORDS:
                out.append(token)
        else:
            out += [".".join(parts[i:]) for i in range(len(parts))] + parts[:-1]
    return out


class BM25Index:
    """Built in memory from the chunks in about a second, so it can never be out of date."""

    def __init__(self, texts: list[str]):
        self.bm25 = BM25Okapi([tokenize(t) for t in texts])

    def search(self, question: str, k: int) -> list[tuple[int, float]]:
        """Return (position, BM25 score) pairs, best first. Chunks that share no words are left out."""
        scores = self.bm25.get_scores(tokenize(question))
        return [(int(i), float(scores[i])) for i in np.argsort(-scores, kind="stable")[:k] if scores[i] > 0]

"""
topic_gate.py
Topic relevance helpers shared by the Hypothesis Validator (and, later, the
Retriever). Everything here is local and cheap; only `embedding_relevance`
touches a model, and it fails soft (returns None) when none is available.

A hypothesis is ON TOPIC only if its own wording and its own variables are
about the user's topic. Paper-level relevance is not enough: a paper set can be
on topic while a hypothesis written from a fixed template is about something
else entirely.
"""

import re

from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

_WORD = re.compile(r"[a-z][a-z\-]+")

# Words that say nothing about a subject; never count them as topic evidence.
_GENERIC = {
    "using", "based", "approach", "approaches", "analysis", "method", "methods", "study",
    "studies", "system", "systems", "model", "models", "effect", "effects", "impact",
    "role", "review", "research", "evidence", "case", "data", "new", "novel", "level",
    "higher", "lower", "greater", "among", "between", "within", "across", "towards",
    # evaluative filler used in hypothesis wording ("good cybersecurity practices"), not a subject
    "good", "better", "best", "poor", "poorer", "worse", "strong", "stronger", "weak", "weaker",
    "high", "low", "more", "less", "most", "least", "overall", "general", "various", "different",
}


def stem(word):
    """Cheap stem: lower-case, strip a plural, keep the first 5 letters of long words."""
    w = word.lower().strip("-")
    if len(w) > 4 and w.endswith("ies"):
        w = w[:-3] + "y"
    elif len(w) > 3 and w.endswith("s") and not w.endswith("ss"):
        w = w[:-1]
    return w[:5] if len(w) > 5 else w


def content_words(text):
    """Subject words of a text (stop words and generic filler removed)."""
    return [w for w in _WORD.findall(str(text or "").lower())
            if w not in ENGLISH_STOP_WORDS and w not in _GENERIC and len(w) >= 2]


def content_stems(text):
    return {stem(w) for w in content_words(text)}


def corpus_stems(papers):
    """Stems of every word used in the retrieved papers (titles + abstracts)."""
    out = set()
    for p in papers or []:
        out |= {stem(w) for w in _WORD.findall(
            f"{p.get('title') or ''} {p.get('abstract') or ''}".lower())}
    return out


def topic_overlap(text, topic):
    """Share of the topic's subject stems that appear in `text` (0..1)."""
    topic_stems = content_stems(topic)
    if not topic_stems:
        return 1.0
    return len(topic_stems & content_stems(text)) / len(topic_stems)


def variables_grounded(terms, papers_stems, topic):
    """
    Share of the subject words of the hypothesis's variables that occur in the
    retrieved papers or in the topic. Returns (share, missing_words).
    """
    words = {w for t in terms for w in content_words(t)}
    if not words:
        return 0.0, []
    known = papers_stems | content_stems(topic)
    missing = sorted(w for w in words if stem(w) not in known)
    return 1 - len(missing) / len(words), missing


def embedding_relevance(text, topic):
    """Cosine similarity between a hypothesis and the topic using the project's
    sentence-embedding model. Returns None if the model cannot be used."""
    try:
        import numpy as np
        from vector_store import embed_text
        a, b = embed_text(text), embed_text(topic)
        return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))
    except Exception:
        return None

"""
novelty_relationship.py
Decides whether a published paper already studies the SAME RESEARCH RELATIONSHIP as a
hypothesis, as opposed to merely using similar words.

Why: comparing a template-written hypothesis sentence with an abstract by embedding
similarity measures wording. Two papers can share a lot of vocabulary and study
different questions (false warning), and one paper can study exactly the same
relationship in different words (missed overlap). A hypothesis is a relationship
between two variables, so that is what is compared.

Levels (per paper, then the best across the candidate papers):
  relationship_overlap  one sentence mentions BOTH variables AND states a relation
                        between them (effect, reduces, associated with, ...)
  variables_only        the paper uses both variables, but never links them in one
                        relational statement (the link may still be open)
  none                  at most one of the two variables appears

Honest limits: variable matching is by word stems (so synonyms such as "time-restricted
eating" for "intermittent fasting" are missed), and direction (increase vs decrease) is
not compared. "none" means nothing was found among the papers searched, never that the
idea is proven original. The benchmark (benchmark/eval_novelty.py) measures these limits.
"""

import re

import topic_gate

LEVEL_RANK = {"none": 0, "variables_only": 1, "relationship_overlap": 2}
VARIABLE_MATCH = 0.6          # share of a variable's own stems a sentence must contain
WORDING_THRESHOLD = 0.55      # embedding similarity above which wording counts as "similar"

_CUE = re.compile(
    r"\b(effects?|affect\w*|influenc\w*|impacts?|impacted|improv\w*|reduc\w*|increas\w*|decreas\w*|"
    r"enhanc\w*|lower\w*|rais\w*|associat\w*|correlat\w*|relationships?|predict\w*|outperform\w*|"
    r"driv\w*|caus\w*|trigger\w*|link\w*|depend\w*|mitigat\w*|determin\w*|explain\w*|"
    r"differ\w*|compar\w*|contribut\w*)\b", re.IGNORECASE)
_SENT = re.compile(r"(?<=[.!?])\s+")


def _own_stems(term, other):
    """Stems that identify `term`, ignoring any that it shares with the other variable."""
    mine, theirs = topic_gate.content_stems(term), topic_gate.content_stems(other)
    own = mine - theirs
    return own or mine


def _has(sentence_stems, stems):
    return bool(stems) and len(stems & sentence_stems) / len(stems) >= VARIABLE_MATCH


def assess_paper(terms, paper):
    """-> (level, linking_sentence or None) for one paper and the two variables."""
    a, b = terms
    sa, sb = _own_stems(a, b), _own_stems(b, a)
    text = f"{paper.get('title') or ''}. {paper.get('abstract') or ''}"
    sentences = [s.strip() for s in _SENT.split(text) if s.strip()]
    seen_a = seen_b = False
    best = ("none", None)
    for s in sentences:
        st = topic_gate.content_stems(s)
        ha, hb = _has(st, sa), _has(st, sb)
        seen_a, seen_b = seen_a or ha, seen_b or hb
        if ha and hb and _CUE.search(s):
            return "relationship_overlap", s
    if seen_a and seen_b:
        best = ("variables_only", None)
    return best


def _verdict(level, wording_only, a, b):
    if level == "relationship_overlap":
        return (f"A published paper already states a relationship between {a} and {b}. "
                "Read it before treating this as a new idea.")
    if level == "variables_only":
        return (f"Papers study both {a} and {b}, but none states a link between them, so the "
                "relationship may be open. This does not prove it is novel.")
    if wording_only:
        return ("Some papers use similar wording, but none studies both variables together. "
                "The similarity is textual only, not the same research question.")
    return ("No paper in the searched set studies both variables together. "
            "This does not guarantee the idea is novel.")


def assess_candidates(hypothesis_obj, candidates, similarity_fn=None, wording_threshold=WORDING_THRESHOLD):
    """
    hypothesis_obj : a hypothesis dict (needs "hypothesis" and two "grounding_terms").
    candidates     : list of paper dicts (title, abstract, ...).
    similarity_fn  : optional f(hypothesis_text, paper) -> float, used only to report
                     wording similarity and to flag "similar wording, different question".
    Returns a dict with overlap_level, is_close_match (True only for relationship_overlap),
    the linking sentence, the best paper and the verdict.
    """
    terms = list(hypothesis_obj.get("grounding_terms") or [])[:2]
    if len(terms) < 2:
        return {"overlap_level": "none", "is_close_match": False, "similarity": None,
                "wording_only": False, "linking_sentence": None, "best_paper": None,
                "papers_with_relationship": 0,
                "verdict": "The hypothesis has no two identifiable variables, so overlap cannot be assessed."}
    best = None
    related = 0
    max_sim = None
    for paper in candidates:
        level, sentence = assess_paper(terms, paper)
        sim = similarity_fn(hypothesis_obj["hypothesis"], paper) if similarity_fn else None
        if level == "relationship_overlap":
            related += 1
        if sim is not None and (max_sim is None or sim > max_sim):
            max_sim = sim
        key = (LEVEL_RANK[level], sim if sim is not None else -1.0)
        if best is None or key > best[0]:
            best = (key, level, sentence, sim, paper)
    if best is None:
        return {"overlap_level": "none", "is_close_match": False, "similarity": None,
                "wording_only": False, "linking_sentence": None, "best_paper": None,
                "papers_with_relationship": 0, "verdict": _verdict("none", False, *terms)}
    _, level, sentence, sim, paper = best
    wording_only = level != "relationship_overlap" and max_sim is not None and max_sim >= wording_threshold
    return {"overlap_level": level, "is_close_match": level == "relationship_overlap",
            "similarity": None if sim is None else round(sim, 3), "wording_only": wording_only,
            "linking_sentence": sentence, "best_paper": paper,
            "papers_with_relationship": related, "verdict": _verdict(level, wording_only, *terms)}

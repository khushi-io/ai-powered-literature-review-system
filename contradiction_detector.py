"""
contradiction_detector.py
Finds findings in DIFFERENT papers that genuinely conflict, and shows both sentences.

The old detector looked for keyword pairs ("improves" / "decreases") inside the theme
summaries. That cannot tell WHICH papers disagree, flags unrelated sentences that just
contain the words, and misses conflicts phrased differently. This detector works on
paper-level findings instead:

  1. Finding sentences: sentences of each abstract that state a result or relation.
  2. Candidate pairs: findings from two different papers about the same subject
     (TF-IDF cosine + shared subject stems, so the topic words alone do not count).
  3. Verdict: the same NLI model the Critic uses scores each pair in both directions;
     the average contradiction probability decides. Opposite direction wording
     (improves vs reduces, effect vs "no significant effect") is a corroborating signal.
  4. Each result keeps both papers, both sentences, the scores and the terms that differ
     (population, dataset, method) so the researcher can judge whether it is a real
     conflict or just a different context.

Confidence:  strong   NLI >= 0.90 and the wording points in opposite directions
             likely   NLI >= CONTRADICTION_NLI_THRESHOLD (default 0.70)
             possible NLI >= 0.50 with opposite wording; or, with NO NLI model available,
                      opposite wording alone on very similar sentences ("heuristic")

Limits: NLI judges sentences, not studies; two sentences can disagree because the studies
used different data. The output says so; it never asserts that a paper is wrong.
"""

import re

import numpy as np

import topic_gate
from novelty_relationship import _CUE

try:
    import config
except Exception:                     # keeps the module importable in isolation
    config = None


def _cfg(name, default):
    return getattr(config, name, default) if config else default


_SENT = re.compile(r"(?<=[.!?])\s+")
_UP = re.compile(r"\b(improv\w*|increas\w*|outperform\w*|higher|greater|enhanc\w*|better|superior|boost\w*|"
                 r"benefit\w*|effective|positive\w*|rais\w*|stronger)\b", re.I)
_DOWN = re.compile(r"\b(reduc\w*|decreas\w*|lower\w*|worse|declin\w*|inferior|impair\w*|diminish\w*|negative\w*|"
                   r"ineffective|harm\w*|weaker|underperform\w*)\b", re.I)
_NULL = re.compile(r"\b(no (significant|evidence|effect|difference|association|relationship|improvement|impact)|"
                   r"not (significant\w*|associated|effective|improve\w*|affect\w*|related)|did not|does not|do not|"
                   r"failed to|unrelated|insignificant)\b", re.I)

_RANK = {"strong": 3, "likely": 2, "possible": 1}


def finding_sentences(paper, max_per_paper=3):
    """Sentences of the abstract that state a result or relation (not background)."""
    sents = [s.strip() for s in _SENT.split(paper.get("abstract") or "") if 30 <= len(s.strip()) <= 400]
    found = [s for s in sents if _CUE.search(s) or _UP.search(s) or _DOWN.search(s) or _NULL.search(s)]
    return found[:max_per_paper]


def direction(sentence):
    """'up', 'down', 'null' (no effect) or 'mixed'. A corroborating signal only: 'reduces errors'
    is 'down' although it is a good result, which is why NLI, not this, decides."""
    if _NULL.search(sentence):
        return "null"
    up, down = bool(_UP.search(sentence)), bool(_DOWN.search(sentence))
    return "up" if up and not down else "down" if down and not up else "mixed"


def opposed(d1, d2):
    return {d1, d2} == {"up", "down"} or ("null" in (d1, d2) and bool({d1, d2} & {"up", "down"}))


def _probs(scores):
    """Scores as [contradiction, entailment, neutral] probabilities; softmax if given logits."""
    a = np.asarray(scores, dtype=float)
    if a.ndim == 1:
        a = a[None, :]
    if (a < 0).any() or (a > 1).any() or not np.allclose(a.sum(axis=1), 1.0, atol=1e-2):
        e = np.exp(a - a.max(axis=1, keepdims=True))
        a = e / e.sum(axis=1, keepdims=True)
    return a


def default_nli():
    """The Critic's NLI model as nli_fn(pairs) -> scores, or None if it cannot be loaded."""
    try:
        from critic import _nli_model
        return lambda pairs: _nli_model.predict(pairs)
    except Exception as e:
        print(f"[contradiction_detector] NLI model unavailable ({e}); using the wording heuristic only")
        return None


def _short(paper):
    authors = paper.get("authors") or []
    first = (authors[0].split()[-1] if authors and isinstance(authors[0], str) and authors[0].split() else None)
    who = (first + (" et al." if len(authors) > 1 else "")) if first else (paper.get("title") or "A paper")[:40]
    return f"{who} ({paper.get('year') or 'n.d.'})"


def _differing_terms(a, b, limit=4):
    sa, sb = topic_gate.content_stems(b), topic_gate.content_stems(a)
    only_a = [w for w in topic_gate.content_words(a) if topic_gate.stem(w) not in sa]
    only_b = [w for w in topic_gate.content_words(b) if topic_gate.stem(w) not in sb]
    dedupe = lambda ws: list(dict.fromkeys(ws))[:limit]
    return {"only_in_first": dedupe(only_a), "only_in_second": dedupe(only_b)}


def candidate_pairs(papers, topic="", max_pairs=None, min_similarity=None):
    """Finding-sentence pairs from different papers about the same subject, most similar first."""
    from sklearn.feature_extraction.text import TfidfVectorizer
    max_pairs = max_pairs or _cfg("CONTRADICTION_MAX_PAIRS", 60)
    min_sim = min_similarity if min_similarity is not None else _cfg("CONTRADICTION_MIN_SIMILARITY", 0.35)
    items = [(i, s) for i, p in enumerate(papers) for s in finding_sentences(p)]
    if len(items) < 2:
        return []
    X = TfidfVectorizer(stop_words="english").fit_transform([s for _, s in items])
    sim = (X @ X.T).toarray()
    topic_stems = topic_gate.content_stems(topic)
    stems = [topic_gate.content_stems(s) for _, s in items]
    pairs = []
    for x in range(len(items)):
        for y in range(x + 1, len(items)):
            if items[x][0] == items[y][0] or sim[x, y] < min_sim:
                continue
            shared = stems[x] & stems[y]
            if len(shared) < 3 or not (shared - topic_stems):      # topic words alone are not a shared subject
                continue
            pairs.append((float(sim[x, y]), items[x], items[y], len(shared)))
    pairs.sort(key=lambda t: -t[0])
    return pairs[:max_pairs]


def detect(papers, topic="", nli_fn="default", max_results=8):
    """
    Returns a list of dicts (best first):
      {confidence, method, nli_contradiction, wording_opposed, similarity,
       first: {paper, year, title, sentence, direction}, second: {...}, differing_context}
    nli_fn: callable(list of (premise, hypothesis)) -> scores [contradiction, entailment, neutral];
            None = heuristic only; "default" = the Critic's model (None if unavailable).
    """
    if nli_fn == "default":
        nli_fn = default_nli()
    pairs = candidate_pairs(papers, topic)
    if not pairs:
        return []
    thr = _cfg("CONTRADICTION_NLI_THRESHOLD", 0.7)
    contra = None
    if nli_fn is not None:
        fwd = [(a[1], b[1]) for _, a, b, _ in pairs]
        both = _probs(nli_fn(fwd + [(b, a) for a, b in fwd]))
        n = len(pairs)
        contra = (both[:n, 0] + both[n:, 0]) / 2          # average of both directions

    results = []
    for k, (cos, a, b, n_shared) in enumerate(pairs):
        da, db = direction(a[1]), direction(b[1])
        wording = opposed(da, db)
        if contra is not None:
            p = float(contra[k])
            conf = ("strong" if p >= 0.9 and wording else "likely" if p >= thr
                    else "possible" if wording and p >= 0.5 else None)
            method = "nli+wording"
        else:
            p = None
            conf = "possible" if wording and cos >= 0.5 and n_shared >= 4 else None
            method = "heuristic"
        if conf is None:
            continue
        pa, pb = papers[a[0]], papers[b[0]]
        results.append({
            "confidence": conf, "method": method,
            "nli_contradiction": None if p is None else round(p, 3),
            "wording_opposed": wording, "similarity": round(cos, 3),
            "first": {"paper": _short(pa), "year": pa.get("year"), "title": pa.get("title"),
                      "sentence": a[1], "direction": da},
            "second": {"paper": _short(pb), "year": pb.get("year"), "title": pb.get("title"),
                       "sentence": b[1], "direction": db},
            "differing_context": _differing_terms(a[1], b[1]),
        })
    results.sort(key=lambda r: (-_RANK[r["confidence"]], -(r["nli_contradiction"] or 0), -r["similarity"]))
    out, seen = [], set()
    for r in results:                                         # one entry per pair of papers
        key = frozenset((r["first"]["title"], r["second"]["title"]))
        if key not in seen:
            seen.add(key)
            out.append(r)
    return out[:max_results]


def as_text(r):
    """One readable line for the older `contradictions` list (exports, history)."""
    tag = r["confidence"] + (" (heuristic)" if r["method"] == "heuristic" else "")
    return (f"{r['first']['paper']} report: \u201c{r['first']['sentence']}\u201d  BUT  "
            f"{r['second']['paper']} report: \u201c{r['second']['sentence']}\u201d  [{tag}]")

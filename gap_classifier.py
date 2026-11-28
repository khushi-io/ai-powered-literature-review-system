"""
gap_classifier.py
Finds research gaps in the retrieved papers and says WHAT KIND of gap each one is.
Works for any topic (no domain word lists) and uses no model, only the abstracts.

Gap types
  methodological         a limitation of how existing studies were done
                         (small sample, cross-sectional, self-reported, single dataset, no validation)
  context                a population / setting / generalisability gap
                         (single country, other settings not studied, generalise to ...)
  explicit               authors say the question is open (future work, remains unclear, few studies ...)
  missing_relationship   two concepts that are each discussed in several papers but never in the
                         same paper (exploratory; derived from the whole corpus, not from a sentence)
  inconsistent_evidence  papers report conflicting findings (taken from contradiction_detector)

A sentence is only a gap if it says something is limited, missing or open: a bare method word
("cross-sectional") or a bare setting word ("rural") in a normal sentence is not enough.
Sentences that say the same thing are merged and counted by the number of distinct papers, so a
gap raised by several papers ranks above one raised by a single paper.

Limits: abstracts only, English wording only, and missing_relationship is a statistical hint
("not studied together in these papers"), not proof that nothing exists.
"""

import re

import topic_gate

TYPE_LABELS = {
    "methodological": "Methodological gap",
    "context": "Population or context gap",
    "explicit": "Gap stated by the authors",
    "missing_relationship": "Missing relationship",
    "inconsistent_evidence": "Inconsistent evidence",
}

_SENT = re.compile(r"(?<=[.!?])\s+")

_EXPLICIT = re.compile(
    r"\b(future (work|research|studies|investigations?)|"
    r"further (research|studies|investigations?|work|exploration)\b[^.]{0,40}\b(needed|required|warranted|necessary)|"
    r"(remains?|remain) (unclear|unknown|unexplored|understudied|underexplored|open|poorly understood)|"
    r"(is|are|been) (not (well|yet|fully|sufficiently|adequately) (understood|explored|studied|addressed|examined|investigated)|"
    r"poorly understood|understudied|underexplored|under-explored|under-researched)|"
    r"(few|limited|little|scarce|sparse) (studies|research|evidence|work|attention|literature|data)|"
    r"lack of (studies|research|evidence|data|consensus|empirical|standard\w*|clarity)|"
    r"(has|have) (received )?(little|limited|scant) attention|"
    r"no (study|studies|research|work) (has|have)|research gap|gap in (the )?(literature|knowledge|research))", re.I)

_METHOD = re.compile(
    r"\b(small (sample|dataset|number of)|limited (sample|dataset|data size)|cross-sectional|self-report\w*|"
    r"single (dataset|site|centre|center|institution|study|time ?point)|short (follow-up|duration|observation)|"
    r"lack(s|ing)?( of)? (randomi[sz]\w*|validation|control group|longitudinal|external validation)|"
    r"(without|no|not) (been )?(externally |independently )?validated|simulated data|synthetic data|"
    r"retrospective|selection bias|convenience sampl\w*|lack\w* (a )?(control|baseline)|no (control|baseline) (group|comparison))", re.I)

_CONTEXT = re.compile(
    r"\b(single (country|region|city|setting|hospital|school|culture|language)|generali[sz]ab\w+|"
    r"generali[sz]\w* (to|beyond)|external validity|"
    r"(other|different|diverse|additional|further|new) (contexts|settings|populations|regions|countries|cultures|domains|languages)|"
    r"(developing|low-income|low-resource|non-western|underrepresented|under-represented) (countries|settings|regions|populations|contexts)|"
    r"outside (of )?the)\b", re.I)

# A method or context word only signals a gap together with a word that says "limited / not done / open".
_LIMIT = re.compile(
    r"\b(limited|limits?|limitation\w*|few|lack\w*|only|little|scarce|unclear|understudied|underexplored|future|further|"
    r"not (been )?(studied|examined|explored|validated|tested|addressed|generali[sz]\w*)|"
    r"restrict\w*|cannot|may not|unable|biased?|constrain\w*)\b", re.I)

_GENERIC_TERMS = {
    "study", "studies", "paper", "papers", "result", "results", "show", "shows", "shown", "propose", "proposed",
    "approach", "approaches", "method", "methods", "based", "using", "used", "use", "present", "presents",
    "analysis", "performance", "work", "review", "research", "article", "findings", "finding", "also", "however",
    "novel", "new", "high", "low", "different", "various", "recent", "existing", "important", "significant",
    "results", "development", "application", "applications", "technique", "techniques", "system", "systems",
    "model", "models", "framework", "provide", "provides", "discuss", "discusses", "evaluate", "evaluated",
}


def _sentences(text):
    return [s.strip() for s in _SENT.split(text or "") if 40 <= len(s.strip()) <= 420]


def classify_sentence(sentence):
    """-> 'methodological' | 'context' | 'explicit' | None.  Priority: methodological, context, explicit."""
    if _METHOD.search(sentence) and _LIMIT.search(sentence):
        return "methodological"
    if _CONTEXT.search(sentence) and _LIMIT.search(sentence):
        return "context"
    if _EXPLICIT.search(sentence):
        return "explicit"
    return None


def _who(paper):
    authors = paper.get("authors") or []
    first = authors[0].split()[-1] if authors and isinstance(authors[0], str) and authors[0].split() else None
    return (first + (" et al." if len(authors) > 1 else "")) if first else (paper.get("title") or "A paper")[:40]


def _evidence(paper, sentence=None, note=None):
    e = {"paper": f"{_who(paper)} ({paper.get('year') or 'n.d.'})", "year": paper.get("year"),
         "title": paper.get("title"), "sentence": sentence}
    if note:
        e["note"] = note
    return e


def sentence_gaps(papers, merge_threshold=0.45):
    """Gap sentences, grouped (same type, similar wording) and counted by distinct papers."""
    groups = []
    for p in papers:
        for s in _sentences(p.get("abstract")):
            t = classify_sentence(s)
            if not t:
                continue
            stems = topic_gate.content_stems(s)
            for g in groups:
                inter = len(stems & g["stems"])
                if g["type"] == t and inter / max(1, len(stems | g["stems"])) >= merge_threshold:
                    if p.get("title") not in g["titles"]:
                        g["titles"].add(p.get("title"))
                        g["evidence"].append(_evidence(p, s))
                    break
            else:
                groups.append({"type": t, "stems": stems, "titles": {p.get("title")},
                               "statement": s, "evidence": [_evidence(p, s)]})
    return groups


def missing_relationships(papers, topic="", max_items=4, min_papers=3):
    """Concept pairs that are each common in the corpus but never appear in the same paper."""
    from sklearn.feature_extraction.text import CountVectorizer
    n = len(papers)
    if n < 8:
        return []
    docs = [f"{p.get('title') or ''}. {p.get('abstract') or ''}" for p in papers]
    try:
        cv = CountVectorizer(ngram_range=(1, 2), stop_words="english", binary=True, min_df=min_papers,
                             token_pattern=r"(?u)\b[a-zA-Z][a-zA-Z\-]{3,}\b", lowercase=True)
        X = cv.fit_transform(docs).tocsc()
    except ValueError:
        return []
    names = cv.get_feature_names_out()
    df = np_asarray_sum(X)
    topic_stems = topic_gate.content_stems(topic)
    cand = []
    for j, term in enumerate(names):
        words = term.split()
        if any(w in _GENERIC_TERMS for w in words) or any(topic_gate.stem(w) in topic_stems for w in words):
            continue
        if min_papers <= df[j] <= 0.6 * n:
            cand.append((int(df[j]), j, term))
    cand = sorted(cand, reverse=True)[:40]
    found = []
    for x in range(len(cand)):
        for y in range(x + 1, len(cand)):
            (da, ja, ta), (db, jb, tb) = cand[x], cand[y]
            if {topic_gate.stem(w) for w in ta.split()} & {topic_gate.stem(w) for w in tb.split()}:
                continue                                     # overlapping words are the same idea
            both = int(X[:, ja].multiply(X[:, jb]).sum())
            expected = da * db / n
            if both == 0 and expected >= 1.0:
                found.append((expected, ta, tb, ja, jb, da, db))
    found.sort(reverse=True)
    out, used = [], {}
    for expected, ta, tb, ja, jb, da, db in found:
        if used.get(ta, 0) >= 2 or used.get(tb, 0) >= 2:
            continue
        used[ta], used[tb] = used.get(ta, 0) + 1, used.get(tb, 0) + 1
        pa = next(p for i, p in enumerate(papers) if X[i, ja])
        pb = next(p for i, p in enumerate(papers) if X[i, jb])
        out.append({"type": "missing_relationship", "terms": [ta, tb], "papers_each": [da, db],
                    "statement": (f"\u201c{ta}\u201d ({da} papers) and \u201c{tb}\u201d ({db} papers) are each discussed "
                                  "but never in the same paper, so their relationship may be unstudied (exploratory)."),
                    "evidence": [_evidence(pa, note=f"discusses \u201c{ta}\u201d"), _evidence(pb, note=f"discusses \u201c{tb}\u201d")],
                    "papers_count": da + db})
        if len(out) >= max_items:
            break
    return out


def np_asarray_sum(X):
    import numpy as np
    return np.asarray(X.sum(axis=0)).ravel()


def conflict_gaps(contradiction_evidence, max_items=3):
    out = []
    for c in (contradiction_evidence or []):
        if c.get("confidence") not in ("strong", "likely"):
            continue
        a, b = c["first"], c["second"]
        out.append({"type": "inconsistent_evidence",
                    "statement": f"{a['paper']} and {b['paper']} report conflicting findings on the same question.",
                    "evidence": [{"paper": a["paper"], "year": a.get("year"), "title": a.get("title"), "sentence": a["sentence"]},
                                 {"paper": b["paper"], "year": b.get("year"), "title": b.get("title"), "sentence": b["sentence"]}],
                    "papers_count": 2})
        if len(out) >= max_items:
            break
    return out


def classify(papers, topic="", contradiction_evidence=None, max_total=12, per_type=4):
    """-> {"gaps": [...], "counts": {type: n}}; gaps ranked by how many papers raise them."""
    items = []
    for g in sentence_gaps(papers):
        items.append({"type": g["type"], "statement": g["statement"], "evidence": g["evidence"][:4],
                      "papers_count": len(g["titles"])})
    items += missing_relationships(papers, topic)
    items += conflict_gaps(contradiction_evidence)
    items.sort(key=lambda g: (-min(g["papers_count"], 5) if g["type"] != "missing_relationship" else 0, g["type"]))
    chosen, taken = [], {}
    for g in items:
        if taken.get(g["type"], 0) < per_type and len(chosen) < max_total:
            taken[g["type"]] = taken.get(g["type"], 0) + 1
            chosen.append(g)
    for i, g in enumerate(chosen, 1):
        g.update({"id": f"G{i}", "label": TYPE_LABELS[g["type"]], "recurring": g["papers_count"] >= 2})
    return {"gaps": chosen, "counts": {t: taken.get(t, 0) for t in TYPE_LABELS}}


def as_text(g):
    """One readable line for the older `gaps` list (exports, history)."""
    who = g["evidence"][0]["paper"] if g.get("evidence") and g["type"] != "missing_relationship" else None
    return f"[{g['label']}] {g['statement']}" + (f" ({who}{' and others' if g['papers_count'] > 1 else ''})" if who else "")

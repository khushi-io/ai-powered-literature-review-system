"""
hypothesis_validator.py
Decides whether a drafted hypothesis is worth showing. Each check is a plain
pass/fail with a human-readable reason, so a REJECTED hypothesis can be shown to
the researcher together with WHY it was rejected. A system that can say "no
hypothesis is supported here" is more trustworthy than one that always returns
the requested number.

Hard checks (any failure rejects the hypothesis):
  topic_relevance      the hypothesis text itself uses the user's topic words
  variables_grounded   its variables are made of words the retrieved papers use
  variables_defined    an independent and a dependent variable exist and differ
  testable_relation    it states a relationship (not just a topic) and has a
                       null hypothesis, a measure and a suggested test
  evidence_present     at least one retrieved sentence supports it, and that
                       sentence is itself on topic
  well_formed          no unfilled template slots or leftover placeholders
Soft flags (shown, but do not reject): single supporting paper, weak measure.
"""

import re

import topic_gate

MIN_TOPIC_OVERLAP = 0.30       # share of the topic's subject words the hypothesis must use (1 of 3 passes)
SOFT_TOPIC_OVERLAP = 0.20      # below MIN but at least this: passes only if grounded variables AND on-topic evidence confirm it
SIMILAR_REJECTED = 0.50        # near-duplicate rejected ideas (same reasons, this much word overlap) are shown once
MIN_GROUNDED = 0.75            # share of variable words that must occur in the papers
MIN_EMBEDDING_SIMILARITY = 0.30  # used by the entry point only, when a model is available

_RELATION = re.compile(
    r"\b(effect|affect\w*|influenc\w*|improv\w*|reduc\w*|increas\w*|decreas\w*|lower|higher|"
    r"greater|fewer|more|less|differ\w*|outperform\w*|predict\w*|associat\w*|correlat\w*|"
    r"moderat\w*|mediat\w*|than|compared|will|show)\b", re.I)


def _check(name, passed, reason_if_failed, detail=None):
    return {"check": name, "passed": bool(passed),
            "reason": None if passed else reason_if_failed, "detail": detail}


def validate_hypothesis(h, topic, papers_stems):
    """Returns {"passed": bool, "checks": [...], "reasons": [...], "flags": [...]}."""
    text = str(h.get("hypothesis") or "")
    iv = str(h.get("independent_variable") or "").strip()
    dv = str(h.get("dependent_variable") or "").strip()
    terms = list(h.get("grounding_terms") or [])
    evidence = h.get("supporting_evidence") or []

    full_text = " ".join([text, iv, dv, str(h.get("measure") or "")] + terms)
    overlap = topic_gate.topic_overlap(full_text, topic)
    grounded, missing = topic_gate.variables_grounded(terms, papers_stems, topic)
    ev_on_topic = [e for e in evidence
                   if topic_gate.topic_overlap(e.get("sentence", ""), topic) > 0]
    placeholders = bool(re.search(r"[{}]|\bNone\b|\bnan\b", text))
    # Scope words in a topic ("awareness", "India", "among") cannot appear in every hypothesis, so a
    # lower overlap is accepted when the variables are grounded in the papers and the supporting
    # evidence itself is clearly about the topic.
    strong_evidence = any(topic_gate.topic_overlap(e.get("sentence", ""), topic) >= MIN_TOPIC_OVERLAP
                          for e in evidence)
    corroborated = bool(terms) and grounded >= MIN_GROUNDED and strong_evidence
    topic_ok = overlap >= MIN_TOPIC_OVERLAP or (overlap >= SOFT_TOPIC_OVERLAP and corroborated)

    checks = [
        _check("topic_relevance", topic_ok,
               f"The hypothesis does not talk about the topic (it uses only {overlap:.0%} of the "
               f"topic's subject words" + ("" if overlap < SOFT_TOPIC_OVERLAP else
                                           " and its evidence does not tie it to the topic") + ").",
               round(overlap, 2)),
        _check("variables_grounded", grounded >= MIN_GROUNDED and bool(terms),
               "Its variables use words the retrieved papers never use"
               + (f" ({', '.join(missing[:5])})." if missing else "."), round(grounded, 2)),
        _check("variables_defined", bool(iv) and bool(dv) and iv.lower() != dv.lower(),
               "It does not name a distinct independent and dependent variable."),
        _check("testable_relation",
               bool(_RELATION.search(text)) and bool(h.get("null_hypothesis"))
               and bool(h.get("measure")) and bool(h.get("suggested_test")),
               "It does not state a testable relationship with a null hypothesis, a measure and a test."),
        _check("evidence_present", bool(ev_on_topic),
               "No retrieved sentence on this topic supports it."),
        _check("well_formed", len(text.split()) >= 8 and not placeholders,
               "The wording is incomplete or contains template leftovers."),
    ]

    flags = []
    if len({e.get("title") for e in evidence}) < 2:
        flags.append("Supported by fewer than two papers.")
    if (h.get("quality_checks") or {}).get("testability", 1) < 0.8:
        flags.append("The outcome measure is not concrete; define it before testing.")

    reasons = [c["reason"] for c in checks if not c["passed"]]
    return {"passed": not reasons, "checks": checks, "reasons": reasons, "flags": flags}


def _collapse_similar(rejected):
    """Merges rejected ideas that differ only in a word or two (same reasons, high word overlap).
    Each kept item gets `similar_count` = how many near-duplicates it stands for."""
    kept = []
    for r in rejected:
        stems = topic_gate.content_stems(r["hypothesis"])
        for k in kept:
            if k["reasons"] == r["reasons"] and \
                    len(stems & k["_stems"]) / max(1, len(stems | k["_stems"])) >= SIMILAR_REJECTED:
                k["similar_count"] += 1
                break
        else:
            kept.append(dict(r, similar_count=0, _stems=stems))
    for k in kept:
        del k["_stems"]
    return kept


def validate_all(hypotheses, topic, papers):
    """Splits hypotheses into (accepted, rejected). Rejected items are small summaries; near-duplicates
    are merged (see `similar_count`)."""
    stems = topic_gate.corpus_stems(papers)
    accepted, rejected, seen = [], [], set()
    for h in hypotheses:
        verdict = validate_hypothesis(h, topic, stems)
        h["validation"] = verdict
        if verdict["passed"]:
            accepted.append(h)
        elif h.get("hypothesis") not in seen:
            seen.add(h.get("hypothesis"))
            rejected.append({"hypothesis": h.get("hypothesis"),
                             "hypothesis_type": h.get("hypothesis_type"),
                             "grounding_terms": h.get("grounding_terms"),
                             "reasons": verdict["reasons"]})
    return accepted, _collapse_similar(rejected)

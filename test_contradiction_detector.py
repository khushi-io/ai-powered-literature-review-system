"""
Tests for contradiction_detector.py (offline: the NLI model is replaced by a fake).
Run:  python test_contradiction_detector.py
"""
import os
os.environ.setdefault("OPENALEX_API_KEY", "test-key")
import numpy as np
import contradiction_detector as cd

passed = failed = 0
def check(name, cond, detail=""):
    global passed, failed
    if cond: passed += 1; print(f"  PASS  {name}")
    else: failed += 1; print(f"  FAIL  {name}  {detail}")

def P(title, abstract, year=2021, authors=("Ann Smith",)):
    return {"title": title, "abstract": abstract, "year": year, "authors": list(authors)}

def fake_nli(contradict_when):
    """Returns probabilities [contradiction, entailment, neutral]; contradiction=0.95 when the test says so."""
    def f(pairs):
        return np.array([[0.95, 0.02, 0.03] if contradict_when(a, b) else [0.05, 0.1, 0.85] for a, b in pairs])
    return f

TOPIC = "machine learning for crop yield prediction"
A = P("RF study", "Random forest models outperformed linear regression for maize yield prediction across fields.", 2020, ("Ann Smith", "Bo Li"))
B = P("LR study", "Linear regression did not outperform random forest models for maize yield prediction across fields.", 2022, ("Cy Jones",))
C = P("Unrelated", "Soil moisture sensors were installed in twelve greenhouses during the winter season.", 2019)

print("Finding sentences and direction")
check("background sentences are not findings", cd.finding_sentences(P("x", "Crops are grown worldwide in many regions of the world.")) == [])
check("result sentences are findings", len(cd.finding_sentences(A)) == 1)
check("'improves' is up", cd.direction("The new method improves accuracy in every field trial we ran.") == "up")
check("'reduces' is down", cd.direction("The treatment reduces error rates in every field trial we ran.") == "down")
check("'no significant effect' is null", cd.direction("There was no significant effect of the treatment on yield.") == "null")
check("up vs down is opposed", cd.opposed("up", "down"))
check("null vs up is opposed", cd.opposed("null", "up"))
check("up vs up is not opposed", not cd.opposed("up", "up"))

print("Candidate pairs")
pairs = cd.candidate_pairs([A, B, C], TOPIC)
check("the two related findings pair up", len(pairs) == 1, len(pairs))
check("sentences from the same paper never pair", all(p[1][0] != p[2][0] for p in pairs))
check("topic words alone do not make a pair",
      cd.candidate_pairs([P("a", "Machine learning improves crop yield prediction in large trials."),
                          P("b", "Machine learning reduces crop yield prediction cost for farmers broadly.")], TOPIC) == [])

print("Detection with the (fake) NLI model")
nli = fake_nli(lambda a, b: ("did not" in a) != ("did not" in b))
res = cd.detect([A, B, C], TOPIC, nli_fn=nli)
check("the real conflict is found", len(res) == 1 and res[0]["confidence"] == "strong", res)
check("both papers and both sentences are reported",
      "Smith" in res[0]["first"]["paper"] and res[0]["first"]["sentence"] and res[0]["second"]["sentence"])
check("authors are shortened to 'Name et al.' with the year", "Smith et al. (2020)" in (res[0]["first"]["paper"], res[0]["second"]["paper"]))
check("NLI score and method are recorded", res[0]["nli_contradiction"] >= 0.9 and res[0]["method"] == "nli+wording")
check("a model that sees no conflict reports none", cd.detect([A, B, C], TOPIC, nli_fn=fake_nli(lambda a, b: False)) == [])
check("agreeing papers are not flagged",
      cd.detect([A, P("RF2", "Random forest models outperformed linear regression for maize yield prediction in trials.")], TOPIC,
                nli_fn=fake_nli(lambda a, b: False)) == [])
logits = lambda pairs: np.array([[4.0, -3.0, -1.0]] * len(pairs))
check("raw logits are converted to probabilities", cd.detect([A, B], TOPIC, nli_fn=logits)[0]["nli_contradiction"] > 0.9)
check("only NLI-supported conflicts: opposed wording alone is not enough when NLI says no",
      cd.detect([A, B], TOPIC, nli_fn=fake_nli(lambda a, b: False)) == [])
check("conflicts are capped", len(cd.detect([A, B], TOPIC, nli_fn=nli, max_results=0)) == 0)

print("Without an NLI model")
res = cd.detect([A, B, C], TOPIC, nli_fn=None)
check("falls back to a clearly labelled heuristic", all(r["method"] == "heuristic" and r["confidence"] == "possible" for r in res))
check("heuristic needs opposite wording AND very similar sentences",
      cd.detect([A, P("RF2", "Random forest models outperformed linear regression for maize yield prediction in trials.")], TOPIC, nli_fn=None) == [])

print("Context and text")
check("terms that differ are listed", "differing_context" in res[0] and isinstance(res[0]["differing_context"]["only_in_first"], list))
line = cd.as_text(cd.detect([A, B], TOPIC, nli_fn=nli)[0])
check("readable line names both papers and confidence", "BUT" in line and "strong" in line and "Smith" in line)
check("fewer than two findings -> nothing", cd.detect([A], TOPIC, nli_fn=nli) == [])

print(f"\n{passed} passed, {failed} failed")
raise SystemExit(1 if failed else 0)

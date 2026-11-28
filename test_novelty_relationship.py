"""
Tests for novelty_relationship.py and its use in novelty_checker.py / evaluator.py.
Offline (the retriever and embedding model are replaced by stubs).  Run: python test_novelty_relationship.py
"""
import os, sys, types, json, hashlib, tempfile
os.environ.setdefault("OPENALEX_API_KEY", "test-key")
import numpy as np

import novelty_relationship as nr

passed = failed = 0
def check(name, cond, detail=""):
    global passed, failed
    if cond: passed += 1; print(f"  PASS  {name}")
    else: failed += 1; print(f"  FAIL  {name}  {detail}")

TERMS = ["cybersecurity training", "phishing susceptibility"]
def paper(abstract, title="T"): return {"title": title, "abstract": abstract, "year": 2022, "authors": ["A"]}

print("Per-paper levels")
l, s = nr.assess_paper(TERMS, paper("Cybersecurity training significantly reduced phishing susceptibility in a trial."))
check("both variables linked by a relation -> relationship_overlap", l == "relationship_overlap" and "reduced" in s, (l, s))
l, _ = nr.assess_paper(TERMS, paper("Cybersecurity training is common. Phishing susceptibility is measured with simulated emails."))
check("both variables, never linked -> variables_only", l == "variables_only", l)
l, _ = nr.assess_paper(TERMS, paper("Phishing susceptibility was measured in a survey of bank staff."))
check("one variable only -> none", l == "none", l)
l, _ = nr.assess_paper(TERMS, paper("Cybersecurity training and phishing susceptibility, in that order."))
check("both in one sentence but no relation word -> variables_only", l == "variables_only", l)
l, _ = nr.assess_paper(["training data", "data training"], paper("Training data matters."))
check("variables sharing all words do not crash", l in nr.LEVEL_RANK)

print("Wording similarity is not research overlap")
hyp = {"id": "H1", "hypothesis": "Cybersecurity training will reduce phishing susceptibility.", "grounding_terms": TERMS}
trap = [paper("We train classifiers to detect phishing websites using URL features and susceptibility scores.")]
res = nr.assess_candidates(hyp, trap, similarity_fn=lambda t, p: 0.9)
check("very similar wording but different question is NOT a close match", not res["is_close_match"], res)
check("it is flagged as wording-only", res["wording_only"] and "textual only" in res["verdict"])
res = nr.assess_candidates(hyp, [paper("Cybersecurity training reduced phishing susceptibility.")], similarity_fn=lambda t, p: 0.1)
check("same relationship in different words IS a close match even at low similarity", res["is_close_match"], res)
check("the linking sentence is reported", "reduced" in (res["linking_sentence"] or ""))

print("Best paper and edge cases")
cands = [paper("Phishing susceptibility only.", "weak"), paper("Cybersecurity training reduced phishing susceptibility.", "strong")]
res = nr.assess_candidates(hyp, cands)
check("the paper that states the relationship is chosen", res["best_paper"]["title"] == "strong" and res["papers_with_relationship"] == 1)
check("no candidates -> none", nr.assess_candidates(hyp, [])["overlap_level"] == "none")
check("fewer than two variables -> cannot assess", nr.assess_candidates({"hypothesis": "x", "grounding_terms": ["a"]}, cands)["overlap_level"] == "none")

print("novelty_checker integration (stubbed retriever and embeddings)")
store = {"cands": [paper("Cybersecurity training reduced phishing susceptibility.", "Existing study")]}
r = types.ModuleType("retriever"); r.retrieve_papers = lambda q, settings=None, force_refresh=False: store["cands"]; r._store_name = lambda t, s: "x"
v = types.ModuleType("vector_store")
v.embed_text = lambda t: np.array([float(len(t) % 7 + 1), 1.0, 2.0])
sys.modules["retriever"], sys.modules["vector_store"] = r, v
import config, novelty_checker as nc
config.NOVELTY_CACHE_DIR = tempfile.mkdtemp()
out = nc._check_single_hypothesis(dict(hyp, id="H1"))
check("result carries overlap_level, linking sentence and verdict",
      out["checked"] and out["is_close_match"] and out["overlap_level"] == "relationship_overlap" and out["linking_sentence"] and out["verdict"], out)
check("old fields kept for the UI and exports", {"similarity", "best_match_title", "best_match_year", "best_match_url"} <= set(out))
store["cands"] = []
check("empty search still returns a complete record", nc._check_single_hypothesis(dict(hyp, id="H1"))["overlap_level"] == "none")
store["cands"] = [paper("Cybersecurity training reduced phishing susceptibility.", "Existing study")]
hr = {"topic": "t", "hypotheses": [dict(hyp, id="H1")]}
old_fp = hashlib.md5(hyp["hypothesis"].encode()).hexdigest()
json.dump({"hypothesis_fingerprint": old_fp, "per_hypothesis": [{"hypothesis_id": "H1", "checked": True, "is_close_match": False}]},
          open(nc._cache_path("t", config.merge_settings(None)), "w"))
res = nc.check_novelty(hr)
check("results cached by the old algorithm are not reused", res["per_hypothesis"][0].get("overlap_level") == "relationship_overlap", res)
check("summary counts partial overlaps", "num_partial_overlaps" in res)

print("Evaluator gives half credit to partial overlap")
import evaluator
sc = evaluator.score_novelty({"novelty_check": [
    {"checked": True, "overlap_level": "none", "is_close_match": False},
    {"checked": True, "overlap_level": "variables_only", "is_close_match": False},
    {"checked": True, "overlap_level": "relationship_overlap", "is_close_match": True}]})
check("novelty = (1 + 0.5 + 0) / 3", sc["score"] == 0.5 and sc["close_matches"] == 1, sc)
old = evaluator.score_novelty({"novelty_check": [{"checked": True, "is_close_match": True}, {"checked": True, "is_close_match": False}]})
check("older reports without overlap_level score exactly as before", old["score"] == 0.5)

print(f"\n{passed} passed, {failed} failed")
raise SystemExit(1 if failed else 0)

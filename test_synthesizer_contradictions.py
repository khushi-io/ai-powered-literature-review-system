"""
Integration test: synthesizer.py uses contradiction_detector and upgrades old cached syntheses.
Retriever / embeddings are stubbed so this runs offline.  Run: python test_synthesizer_contradictions.py
"""
import os, sys, types, json, tempfile
os.environ.setdefault("OPENALEX_API_KEY", "test-key")
import numpy as np

PAPERS = [
    {"title": "RF study", "abstract": "Random forest models outperformed linear regression for maize yield prediction across fields.", "year": 2020, "authors": ["Ann Smith", "Bo Li"]},
    {"title": "LR study", "abstract": "Linear regression did not outperform random forest models for maize yield prediction across fields.", "year": 2022, "authors": ["Cy Jones"]},
]
r = types.ModuleType("retriever"); r.retrieve_papers = lambda t, settings=None, force_refresh=False: PAPERS; r._store_name = lambda t, s: "x"
v = types.ModuleType("vector_store"); v.VectorStore = object; v.embed_text = lambda t: np.ones(3); v.embed_texts = lambda ts: np.ones((len(ts), 3))
sys.modules["retriever"], sys.modules["vector_store"] = r, v

import config, contradiction_detector as cd, synthesizer
config.SYNTHESIZER_CACHE_DIR = tempfile.mkdtemp()
passed = failed = 0
def check(name, cond, detail=""):
    global passed, failed
    if cond: passed += 1; print(f"  PASS  {name}")
    else: failed += 1; print(f"  FAIL  {name}  {detail}")

fake = lambda pairs: np.array([[0.95, 0.02, 0.03] if ("did not" in a) != ("did not" in b) else [0.05, 0.1, 0.85] for a, b in pairs])
cd.default_nli = lambda: fake

lines, evidence = synthesizer._contradictions(PAPERS, "crop yield prediction")
check("structured evidence and readable lines are both produced", len(evidence) == 1 and len(lines) == 1 and "BUT" in lines[0], (lines, evidence))

cd.detect = lambda *a, **k: (_ for _ in ()).throw(RuntimeError("boom"))
check("a failure in the detector never breaks the pipeline", synthesizer._contradictions(PAPERS, "t") == ([], []))
import importlib; importlib.reload(cd); cd.default_nli = lambda: fake

merged = config.merge_settings(None)
path = synthesizer._cache_path("crop yield prediction", merged)
os.makedirs(os.path.dirname(path), exist_ok=True)
json.dump({"topic": "crop yield prediction", "num_papers": 2, "themes": {}, "contradictions": ["old keyword line"], "gaps": []}, open(path, "w", encoding="utf-8"))
out = synthesizer.synthesize("crop yield prediction")
check("an old cached synthesis gets paper-level contradictions", len(out["contradiction_evidence"]) == 1 and "old keyword line" not in out["contradictions"], out)
check("the upgrade is written back to the cache", "contradiction_evidence" in json.load(open(path, encoding="utf-8")))
cd.detect = lambda *a, **k: (_ for _ in ()).throw(AssertionError("should not run again"))
check("an up-to-date cache is not recomputed", len(synthesizer.synthesize("crop yield prediction")["contradiction_evidence"]) == 1)

print(f"\n{passed} passed, {failed} failed")
raise SystemExit(1 if failed else 0)

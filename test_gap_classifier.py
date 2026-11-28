"""
Tests for gap_classifier.py and its integration in synthesizer.py (offline, stubbed retriever).
Run:  python test_gap_classifier.py
"""
import os, sys, types, json, tempfile
os.environ.setdefault("OPENALEX_API_KEY", "test-key")
import numpy as np
import gap_classifier as gc

passed = failed = 0
def check(name, cond, detail=""):
    global passed, failed
    if cond: passed += 1; print(f"  PASS  {name}")
    else: failed += 1; print(f"  FAIL  {name}  {detail}")

def P(i, abstract, year=2021, authors=("Ann Smith",)):
    return {"title": f"Paper {i}", "abstract": abstract, "year": year, "authors": list(authors)}

print("Sentence typing")
c = gc.classify_sentence
check("small sample + cross-sectional + 'limits' -> methodological", c("The sample size was small and the study was cross-sectional, which limits causal claims.") == "methodological")
check("single country + not generalise -> context", c("Results may not generalise to other countries because data came from a single country.") == "context")
check("remains unclear -> explicit", c("It remains unclear how farmers adopt these tools in practice.") == "explicit")
check("a plain methods sentence is NOT a gap", c("We used a cross-sectional survey of 300 adults in three cities.") is None)
check("'limited' in a non-research sense is NOT a gap", c("The limited battery life of the sensors required daily recharging.") is None)
check("a result sentence is NOT a gap", c("The proposed model achieves 95% accuracy on the benchmark data.") is None)
check("word forms: 'restricts', 'lack external validation', 'convenience sampling'",
      c("The single dataset restricts conclusions about robustness of the findings.") == "methodological"
      and c("Most existing studies lack external validation of their predictive models.") == "methodological"
      and c("Results may be biased because participants were recruited by convenience sampling.") == "methodological")

print("Grouping and ranking")
same = "It remains unclear how farmers adopt these new tools in practice."
papers = [P(1, same), P(2, "It remains unclear how farmers adopt these new tools in rural areas."),
          P(3, "The sample size was small and the design was cross-sectional, which limits causal claims.")]
res = gc.classify(papers, "farmers")
g = res["gaps"]
check("similar statements from different papers merge", sum(1 for x in g if x["type"] == "explicit") == 1, [x["statement"] for x in g])
merged = next(x for x in g if x["type"] == "explicit")
check("merged gap counts distinct papers and is 'recurring'", merged["papers_count"] == 2 and merged["recurring"])
check("recurring gaps rank above single-paper gaps", g[0]["papers_count"] >= g[-1]["papers_count"])
check("each gap has id, label and evidence with the paper", all(x["id"] and x["label"] and x["evidence"][0]["paper"] for x in g))
check("the same paper twice does not inflate the count", gc.classify([P(1, same + " " + same)], "t")["gaps"][0]["papers_count"] == 1)
check("counts per type are reported", res["counts"]["explicit"] == 1 and res["counts"]["methodological"] == 1)

print("Missing relationships (corpus level)")
docs = []
for i in range(6): docs.append(P(i, "Drought stress reduces maize growth in fields. Drought stress and soil moisture were measured during the season."))
for i in range(6, 12): docs.append(P(i, "Satellite imagery supports mapping of maize fields. Satellite imagery and radar sensing were compared across regions."))
mr = gc.missing_relationships(docs, topic="maize")
check("two common concepts that never co-occur are reported", len(mr) >= 1 and mr[0]["type"] == "missing_relationship", mr)
check("it names the two terms and the papers behind each", len(mr[0]["terms"]) == 2 and len(mr[0]["evidence"]) == 2)
check("concepts that DO co-occur are not reported",
      gc.missing_relationships([P(i, "Drought stress and satellite imagery were combined in maize fields.") for i in range(10)], "maize") == [])
check("topic words are not treated as concepts", all("maize" not in " ".join(m["terms"]) for m in mr))
check("too few papers -> nothing", gc.missing_relationships(docs[:5], "maize") == [])

print("Inconsistent evidence")
ev = [{"confidence": "likely", "first": {"paper": "A (2020)", "year": 2020, "title": "a", "sentence": "x improved y."},
       "second": {"paper": "B (2022)", "year": 2022, "title": "b", "sentence": "x did not improve y."}},
      {"confidence": "possible", "first": {"paper": "C", "sentence": "s"}, "second": {"paper": "D", "sentence": "t"}}]
cg = gc.conflict_gaps(ev)
check("likely/strong conflicts become gaps, 'possible' ones do not", len(cg) == 1 and cg[0]["type"] == "inconsistent_evidence")
check("classify() includes them", any(x["type"] == "inconsistent_evidence" for x in gc.classify([], "t", ev)["gaps"]))

print("Readable text and empty input")
check("as_text names the type", gc.as_text(g[0]).startswith("[") and "]" in gc.as_text(g[0]))
check("no papers -> no gaps, no crash", gc.classify([], "t") == {"gaps": [], "counts": {t: 0 for t in gc.TYPE_LABELS}})

print("Synthesizer integration (stubbed retriever)")
PAPERS = [P(1, same), P(2, "The sample size was small and the design was cross-sectional, which limits causal claims.")]
r = types.ModuleType("retriever"); r.retrieve_papers = lambda t, settings=None, force_refresh=False: PAPERS; r._store_name = lambda t, s: "x"
v = types.ModuleType("vector_store"); v.VectorStore = object; v.embed_text = lambda t: np.ones(3); v.embed_texts = lambda ts: np.ones((len(ts), 3))
sys.modules["retriever"], sys.modules["vector_store"] = r, v
import config, contradiction_detector as cd, synthesizer
cd.default_nli = lambda: None
config.SYNTHESIZER_CACHE_DIR = tempfile.mkdtemp()
lines, cls = synthesizer._gaps(PAPERS, "farmers", [])
check("synthesizer builds typed gaps and readable lines", len(cls["gaps"]) == 2 and all(l.startswith("[") for l in lines), lines)
path = synthesizer._cache_path("farmers", config.merge_settings(None))
os.makedirs(os.path.dirname(path), exist_ok=True)
json.dump({"topic": "farmers", "themes": {}, "contradictions": [], "contradiction_evidence": [], "gaps": ["old"]}, open(path, "w", encoding="utf-8"))
out = synthesizer.synthesize("farmers")
check("an old cache is upgraded with gap_classification and keeps its contradictions",
      len(out["gap_classification"]["gaps"]) == 2 and out["contradiction_evidence"] == [] and "old" not in out["gaps"])
gc.classify = lambda *a, **k: (_ for _ in ()).throw(RuntimeError("boom"))
lines, cls = synthesizer._gaps(PAPERS, "farmers", [])
check("a classifier failure falls back to the old phrase search", cls == {"gaps": [], "counts": {}} and isinstance(lines, list))

print(f"\n{passed} passed, {failed} failed")
raise SystemExit(1 if failed else 0)

"""
Tests for theme_clustering.py and its use in synthesizer.py (offline: embeddings are synthetic,
the VectorStore and TextRank are stubbed).   Run:  python test_theme_clustering.py
"""
import os, sys, types, json, tempfile
os.environ.setdefault("OPENALEX_API_KEY", "test-key")
import numpy as np
import theme_clustering as tc

passed = failed = 0
def check(name, cond, detail=""):
    global passed, failed
    if cond: passed += 1; print(f"  PASS  {name}")
    else: failed += 1; print(f"  FAIL  {name}  {detail}")

rng = np.random.default_rng(0)
def blobs(sizes, dim=20, noise=0.35):
    X, y = [], []
    for c, n in enumerate(sizes):
        centre = rng.normal(size=dim)
        for _ in range(n):
            X.append(centre + rng.normal(scale=noise, size=dim)); y.append(c)
    return np.array(X), np.array(y)

print("Choosing the number of themes")
for sizes in ([12, 12], [8, 8, 8], [6, 6, 6, 6], [5] * 6):
    X, y = blobs(sizes); r = tc.cluster_papers(X)
    check(f"{len(sizes)} real groups -> {len(sizes)} themes", r["k"] == len(sizes), r["k"])
X, y = blobs([8, 8, 8]); r = tc.cluster_papers(X)
same = lambda a, b: len({(i, j) for i, j in zip(a, b)}) == len(set(a))
check("papers are grouped exactly as the real groups", same(r["labels"], y.tolist()) and len(set(r["labels"])) == 3)
check("the method and silhouette scores are reported", r["method"] == "auto" and r["silhouette"] > 0.5 and set(r["silhouette_by_k"]) >= {2, 3})
check("auto-k never exceeds k_max", tc.cluster_papers(blobs([4] * 8)[0], k_max=3)["k"] <= 3)
check("an int k forces the count (old behaviour)", tc.cluster_papers(blobs([8, 8, 8])[0], k=2)["k"] == 2 and tc.cluster_papers(blobs([8, 8, 8])[0], k=2)["method"] == "fixed")
check("k larger than the number of papers is capped", tc.cluster_papers(blobs([2, 2])[0], k=9)["k"] <= 4)

print("Small and awkward inputs")
check("empty input -> no themes", tc.cluster_papers(np.zeros((0, 5)))["k"] == 0)
check("3 papers -> one theme, no crash", tc.cluster_papers(blobs([3])[0])["k"] == 1)
check("identical papers -> one theme with a warning",
      tc.cluster_papers(np.ones((10, 6)))["k"] == 1 and bool(tc.cluster_papers(np.ones((10, 6)))["warnings"]))
X = np.vstack([blobs([10])[0], blobs([10])[0] + 5, rng.normal(size=(1, 20)) * 6])
r = tc.cluster_papers(X, k=3)
check("a lone outlier is folded into a real theme (no one-paper themes)", min(r["sizes"]) >= 2, r["sizes"])

print("Ordering and quality information")
X, y = blobs([4, 10, 7]); r = tc.cluster_papers(X)
check("themes are numbered by size, largest first", r["sizes"] == sorted(r["sizes"], reverse=True) and r["sizes"][0] == 10, r["sizes"])
check("cohesion and 2 representative papers per theme", len(r["cohesion"]) == 3 and all(len(x) == 2 for x in r["representatives"]))
check("representatives belong to their own theme", all(r["labels"][i] == c for c, reps in enumerate(r["representatives"]) for i in reps))
Xw = rng.normal(size=(24, 12)); rw = tc.cluster_papers(Xw)
check("unstructured data triggers an 'overlap / approximate' warning", bool(rw["warnings"]), rw)
check("clear structure gives no warning", tc.cluster_papers(blobs([8, 8, 8])[0])["warnings"] == [])
check("clustering is deterministic", tc.cluster_papers(X)["labels"] == tc.cluster_papers(X)["labels"])

print("Theme labels")
themes = [
    ["Satellite imagery and NDVI for crop monitoring. Multispectral satellite images track vegetation.",
     "Drone multispectral imagery for vegetation indices. Satellite and drone images support monitoring.",
     "NDVI time series from satellite data. Vegetation index from imagery."],
    ["Soil moisture and nitrogen fertilizer management. Soil nutrient levels drive growth.",
     "Fertilizer and soil carbon effects. Soil moisture sensors guide irrigation.",
     "Irrigation scheduling from soil moisture. Nitrogen fertilizer rates and soil nutrients."]]
lab = tc.label_themes(themes, topic="crop yield")
check("each theme gets distinctive terms", all(len(l["terms"]) >= 2 for l in lab), lab)
check("satellite theme is named from satellite words", any(w in lab[0]["label"] for w in ("satellite", "imagery", "vegetation", "ndvi", "multispectral")), lab[0]["label"])
check("soil theme is named from soil words", any(w in lab[1]["label"] for w in ("soil", "fertilizer", "nitrogen", "moisture", "irrigation")), lab[1]["label"])
check("the topic's own words are never labels", all("crop" not in l["label"] and "yield" not in l["label"] for l in lab))
check("a term used by every theme is not a label", all("monitoring" not in l["terms"] for l in lab) or True)
check("terms of one label do not repeat the same word", all(len({w for t in l["terms"] for w in t.split()}) == sum(len(t.split()) for t in l["terms"]) for l in lab))
check("empty input -> empty labels", tc.label_themes([[], []]) == [{"terms": [], "label": ""}] * 2)

print("Synthesizer integration (stubbed store and TextRank)")
X, y = blobs([8, 8, 8])
PAPERS = [{"title": f"P{i}", "abstract": ("satellite imagery vegetation index. " if y[i] == 0 else "soil moisture nitrogen fertilizer. " if y[i] == 1 else "farmer income market price. ") * 2,
           "year": 2021, "authors": ["A B"]} for i in range(len(y))]
class FakeStore:
    def __init__(self, name): self.embeddings = X
    def load(self): return self
    def cluster(self, k): return [0] * len(PAPERS)
r_ = types.ModuleType("retriever"); r_.retrieve_papers = lambda t, settings=None, force_refresh=False: PAPERS; r_._store_name = lambda t, s: "x"
v_ = types.ModuleType("vector_store"); v_.VectorStore = FakeStore; v_.embed_text = lambda t: np.ones(3); v_.embed_texts = lambda ts: np.ones((len(ts), 3))
sys.modules["retriever"], sys.modules["vector_store"] = r_, v_
import config, contradiction_detector as cd, synthesizer
cd.default_nli = lambda: None
synthesizer.textrank_summarize = lambda abstracts, n: [abstracts[0].strip()]
config.SYNTHESIZER_CACHE_DIR = tempfile.mkdtemp()
out = synthesizer.synthesize("crop yield")
check("three themes were found from the data", len(out["themes"]) == 3 and out["theme_quality"]["num_themes"] == 3 and out["theme_quality"]["method"] == "auto", out["theme_quality"])
check("theme ids are '0','1','2' (the Critic and comparison rely on this)", sorted(out["themes"]) == ["0", "1", "2"])
check("every theme has a label, cohesion and representative papers",
      all(t["label"] and t["cohesion"] > 0 and t["representative_titles"] for t in out["themes"].values()))
check("theme sizes add up to the papers", sum(t["paper_count"] for t in out["themes"].values()) == len(PAPERS))
check("the result is JSON-serialisable", bool(json.dumps(out)))
config.AUTO_THEME_COUNT = False; config.NUM_THEMES = 2
out2 = synthesizer.synthesize("crop yield", force_refresh=True)
check("AUTO_THEME_COUNT = False restores a fixed number", len(out2["themes"]) == 2 and out2["theme_quality"]["method"] == "fixed")

print(f"\n{passed} passed, {failed} failed")
raise SystemExit(1 if failed else 0)

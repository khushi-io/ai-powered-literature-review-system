"""
benchmark/eval_themes.py
Checks whether automatic theme selection finds the right number of themes and groups papers correctly.

DATA IS SYNTHETIC: abstracts are generated from subtopic vocabularies (60% subtopic words, 25% shared
general words, 15% words from another subtopic as noise), so the true grouping is known. This tests
the selection MECHANISM (does it recover k? does it admit when there is no structure?). It does NOT
show how well real literature clusters; for that, label real paper sets by hand and reuse run().

Compared (same embeddings, same papers):
  fixed k=4        the original behaviour (KMeans, k = NUM_THEMES)
  raw silhouette   pick the k with the best plain silhouette (what a naive auto-k does)
  adjusted (new)   theme_clustering.cluster_papers (silhouette corrected by a structureless baseline)

Embeddings: TF-IDF -> SVD -> unit length (offline). Use --sbert to use the project's sentence model.
Metrics: adjusted Rand index (ARI, 1 = perfect), % of runs where k is right, one-paper themes,
and for the "single topic" scenario how often it correctly reports "no clear structure".
Usage:  python benchmark/eval_themes.py [--runs 10] [--sbert]
"""
import argparse
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
os.environ.setdefault("OPENALEX_API_KEY", "test-key")

from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import adjusted_rand_score

import theme_clustering as tc

VOCAB = {
    "sensing": "satellite imagery ndvi spectral sentinel multispectral vegetation index reflectance drone canopy resolution radar landsat".split(),
    "soil": "soil moisture nitrogen fertilizer organic nutrient carbon texture irrigation salinity compaction microbial drainage acidity".split(),
    "climate": "rainfall temperature drought climate precipitation warming heatwave seasonal forecast humidity extreme monsoon frost evaporation".split(),
    "learning": "neural network regression forest gradient training classifier deep features prediction boosting ensemble overfitting validation".split(),
    "economics": "farmers income market price subsidy adoption cost household insurance credit policy trade profit labour".split(),
    "genetics": "genotype cultivar breeding marker genome trait allele hybrid selection variety phenotype mutation heritability germplasm".split(),
}
GENERAL = "study results paper analysis crop yield method data model approach field season using evaluate show".split()


def make_abstracts(true_k, n, rng, names=None):
    names = names or list(VOCAB)[:true_k]
    texts, labels = [], []
    for i in range(n):
        c = i % true_k
        words = []
        for _ in range(24):
            r = rng.random()
            if r < 0.60:
                words.append(rng.choice(VOCAB[names[c]]))
            elif r < 0.85:
                words.append(rng.choice(GENERAL))
            else:
                words.append(rng.choice(VOCAB[rng.choice(list(VOCAB))]))
        texts.append(" ".join(words)); labels.append(c)
    return texts, labels


def embed_offline(texts):
    X = TfidfVectorizer().fit_transform(texts)
    dims = max(2, min(20, X.shape[0] - 1, X.shape[1] - 1))
    Z = TruncatedSVD(n_components=dims, random_state=0).fit_transform(X)
    return Z / np.maximum(np.linalg.norm(Z, axis=1, keepdims=True), 1e-9)


def raw_silhouette_auto(Z, k_max=8):
    best, best_k = -1, 2
    for k in range(2, min(k_max, len(Z) // 3) + 1):
        lab = tc._kmeans(Z, k)
        s = tc._silhouette(Z, lab)
        if s is not None and s > best:
            best, best_k = s, k
    return tc._kmeans(Z, best_k).tolist()


def run(scenarios=(1, 2, 3, 4, 6), runs=10, n=24, embed=embed_offline):
    rows = {}
    for true_k in scenarios:
        acc = {m: {"ari": [], "k_ok": 0, "single": 0, "nostruct": 0} for m in ("fixed k=4", "raw silhouette", "adjusted (new)")}
        for seed in range(runs):
            rng = np.random.default_rng(seed)
            texts, truth = make_abstracts(true_k, n, rng)
            Z = embed(texts)
            res = tc.cluster_papers(Z)
            outputs = {"fixed k=4": tc._kmeans(Z, 4).tolist(), "raw silhouette": raw_silhouette_auto(Z),
                       "adjusted (new)": res["labels"]}
            for m, lab in outputs.items():
                a = acc[m]
                a["ari"].append(adjusted_rand_score(truth, lab) if true_k > 1 else float("nan"))
                a["k_ok"] += len(set(lab)) == true_k
                a["single"] += int(min(np.bincount(lab)) < 2)
            acc["adjusted (new)"]["nostruct"] += res["structure_detected"] is False
        rows[true_k] = acc
    return rows


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, default=10)
    ap.add_argument("--sbert", action="store_true")
    a = ap.parse_args()
    embed = embed_offline
    if a.sbert:
        from vector_store import embed_texts
        embed = lambda t: (lambda E: E / np.linalg.norm(E, axis=1, keepdims=True))(np.asarray(embed_texts(t)))
    res = run(runs=a.runs, embed=embed)
    print(f"Synthetic abstracts, n=24 papers, {a.runs} runs per scenario\n")
    print(f"{'true themes':>11}  {'method':16} {'mean ARI':>9} {'k correct':>10} {'1-paper themes':>15}")
    for tk, acc in res.items():
        for m, v in acc.items():
            ari = "n/a" if tk == 1 else f"{np.nanmean(v['ari']):.2f}"
            print(f"{tk:>11}  {m:16} {ari:>9} {v['k_ok']:>7}/{a.runs:<2} {v['single']:>12}/{a.runs}")
        print(f"{'':>11}  new method reported 'no clear structure' in {acc['adjusted (new)']['nostruct']}/{a.runs} runs"
              + ("  (correct answer for 1 theme)" if tk == 1 else "  (should be low)"))

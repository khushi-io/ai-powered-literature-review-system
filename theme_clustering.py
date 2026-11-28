"""
theme_clustering.py
Groups papers into themes, names each theme, and says how trustworthy the grouping is.
Works on any embedding matrix (numpy/scikit-learn only, no model), so it is testable offline.

What it does differently from a fixed KMeans(k=4):
  * chooses the number of themes from the data: silhouette (cosine) for k = 2..k_max, each corrected by
    the score structureless data of the same spread would get, preferring the SMALLEST k within
    `tolerance` of the best (simpler = clearer); if nothing beats the structureless baseline it says so;
  * never leaves a one-paper theme: tiny clusters are folded into the nearest real theme;
  * numbers themes by size (theme 0 = largest) so the order is stable and meaningful;
  * names each theme with its most distinctive terms (class-based TF-IDF over the papers of
    each theme; topic words and generic academic words are excluded);
  * reports cohesion per theme, the most representative papers, and warns when the
    silhouette is low (the topic may not split into distinct themes, so treat labels as approximate).

Limits: silhouette favours compact, well separated groups; literature is often overlapping, so a
low score is information, not failure. Labels are keywords, not a written description.
"""

import numpy as np
from sklearn.cluster import KMeans
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics import silhouette_score

import topic_gate

WEAK_SILHOUETTE = 0.10
MIN_STRUCTURE = 0.10       # adjusted silhouette a split must reach to count as real thematic structure
_SKIP_TERMS = {
    "study", "studies", "paper", "papers", "result", "results", "show", "shows", "shown", "propose", "proposed",
    "approach", "approaches", "method", "methods", "based", "using", "used", "use", "present", "presents",
    "analysis", "performance", "work", "review", "research", "article", "findings", "finding", "also", "however",
    "novel", "new", "high", "low", "different", "various", "recent", "existing", "important", "significant",
    "development", "application", "applications", "technique", "techniques", "system", "systems", "model",
    "models", "framework", "provide", "provides", "evaluate", "evaluated", "data", "field", "fields",
}


def _normalize(X):
    X = np.asarray(X, dtype=float)
    norms = np.linalg.norm(X, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return X / norms


def _kmeans(X, k):
    return KMeans(n_clusters=k, random_state=42, n_init=10).fit_predict(X)


def _silhouette(X, labels):
    if len(set(labels)) < 2 or len(set(labels)) >= len(labels):
        return None
    return float(silhouette_score(X, labels, metric="cosine"))


def _null_sample(X, rng):
    """
    Structureless reference data (the reference used by the gap statistic): points drawn uniformly
    inside the box that encloses the real data along its principal axes. It has the same overall
    shape and extent but no groups. (A Gaussian reference keeps one long axis, which splits in two
    almost as well as two real themes, so it hides genuine two-theme structure.)
    """
    mean = X.mean(axis=0)
    U, S, Vt = np.linalg.svd(X - mean, full_matrices=False)
    scores = U * S
    fake = rng.uniform(scores.min(axis=0), scores.max(axis=0), size=scores.shape)
    return _normalize(mean + fake @ Vt)


def choose_k(X, k_min=2, k_max=8, tolerance=0.02, min_size=2, null_runs=5, min_structure=MIN_STRUCTURE):
    """
    Picks the number of themes. A raw silhouette is inflated when a small set is cut into many small
    groups (even random data scores ~0.3), so each k is scored as
        adjusted = silhouette(real data) - mean silhouette(structureless data of the same spread).
    The smallest k within `tolerance` of the best adjusted score is chosen. If even the best adjusted
    score is below `min_structure`, no real thematic structure was found and a small default is used.
    MIN_STRUCTURE was set by judgement on synthetic data (benchmark/eval_themes.py), not proven.
    -> (k, info) with info = {silhouette_by_k, adjusted_by_k, structure}.
    Papers per theme average at least 3, so k <= n // 3.
    """
    n = len(X)
    upper = min(k_max, n // 3)
    info = {"silhouette_by_k": {}, "adjusted_by_k": {}, "structure": False}
    if n < 6 or upper < k_min:
        return 1, info
    ks = list(range(k_min, upper + 1))
    rng = np.random.default_rng(0)
    nulls = [_null_sample(X, rng) for _ in range(null_runs)]
    sil, adj, valid = {}, {}, {}
    for k in ks:
        labels = _kmeans(X, k)
        s = _silhouette(X, labels)
        if s is None:
            continue
        null_mean = float(np.mean([_silhouette(N, KMeans(n_clusters=k, random_state=42, n_init=3).fit_predict(N)) or 0.0
                                   for N in nulls]))
        sil[k], adj[k], valid[k] = s, s - null_mean, min(np.bincount(labels)) >= min_size
    if not sil:
        return 1, info
    info["silhouette_by_k"] = {k: round(v, 3) for k, v in sil.items()}
    info["adjusted_by_k"] = {k: round(v, 3) for k, v in adj.items()}
    pool = {k: a for k, a in adj.items() if valid[k]} or adj
    best = max(pool.values())
    if best < min_structure:
        return max(2, min(3, n // 4)), info              # no clear structure: modest default, flagged
    info["structure"] = True
    return min(k for k, a in pool.items() if a >= best - tolerance), info


def merge_small(labels, X, min_size=2):
    """Moves members of clusters smaller than min_size into the nearest remaining cluster."""
    labels = np.asarray(labels).copy()
    while True:
        sizes = np.bincount(labels, minlength=labels.max() + 1)
        small = [c for c in range(len(sizes)) if 0 < sizes[c] < min_size]
        big = [c for c in range(len(sizes)) if sizes[c] >= min_size]
        if not small or not big:
            return labels
        cents = {c: X[labels == c].mean(axis=0) for c in big}
        for i in np.where(labels == small[0])[0]:
            labels[i] = max(big, key=lambda c: float(X[i] @ cents[c]) / (np.linalg.norm(cents[c]) or 1.0))


def cluster_papers(embeddings, k=None, k_max=8, min_size=2, tolerance=0.02):
    """
    k=None chooses the number of themes automatically; an int forces it (like the old behaviour).
    Returns {labels, k, method, silhouette, silhouette_by_k, sizes, cohesion, representatives, warnings}.
    `labels` are ints 0..k-1 in the order of `embeddings`; 0 is the largest theme.
    """
    X = _normalize(embeddings)
    n = len(X)
    if n == 0:
        return {"labels": [], "k": 0, "method": "none", "silhouette": None, "silhouette_by_k": {},
                "adjusted_by_k": {}, "structure_detected": None, "sizes": [], "cohesion": [],
                "representatives": [], "warnings": []}
    by_k, adj_by_k, structure = {}, {}, None
    if k is None:
        k, info = choose_k(X, k_max=k_max, tolerance=tolerance, min_size=min_size)
        by_k, adj_by_k, structure = info["silhouette_by_k"], info["adjusted_by_k"], info["structure"]
        method = "auto"
    else:
        k, method = max(1, min(int(k), n)), "fixed"
    labels = _kmeans(X, k) if k > 1 else np.zeros(n, dtype=int)
    if n >= 2 * min_size:
        labels = merge_small(labels, X, min_size)

    # number themes by size (largest first); ties keep the cluster that contains the earliest paper
    order = sorted(set(labels.tolist()), key=lambda c: (-int((labels == c).sum()), int(np.argmax(labels == c))))
    remap = {old: new for new, old in enumerate(order)}
    labels = np.array([remap[c] for c in labels.tolist()])
    k_final = len(order)

    sizes = [int((labels == c).sum()) for c in range(k_final)]
    cohesion, reps = [], []
    for c in range(k_final):
        idx = np.where(labels == c)[0]
        cent = X[idx].mean(axis=0)
        cent = cent / (np.linalg.norm(cent) or 1.0)
        sims = X[idx] @ cent
        cohesion.append(round(float(sims.mean()), 3))
        reps.append([int(idx[i]) for i in np.argsort(-sims)[:2]])
    sil = _silhouette(X, labels)
    warnings = []
    if k_final == 1 and n >= 4:
        warnings.append("The papers did not split into distinct themes; they are shown as one group.")
    elif structure is False and adj_by_k:
        warnings.append("No clear thematic structure was found, so the grouping below is approximate "
                        "(the papers overlap more than separate themes would).")
    elif sil is not None and sil < WEAK_SILHOUETTE:
        warnings.append(f"The themes overlap strongly (silhouette {sil:.2f}); treat the grouping as approximate.")
    return {"labels": labels.tolist(), "k": k_final, "method": method,
            "silhouette": None if sil is None else round(sil, 3), "silhouette_by_k": by_k,
            "adjusted_by_k": adj_by_k, "structure_detected": structure,
            "sizes": sizes, "cohesion": cohesion, "representatives": reps, "warnings": warnings}


def label_themes(texts_by_theme, topic="", top_n=3):
    """
    texts_by_theme: one list of paper texts per theme.  Returns [{"terms": [...], "label": "a, b, c"}].
    A term must appear in at least min(2, theme size) papers of the theme and ranks higher the
    fewer other themes use it.
    """
    T = len(texts_by_theme)
    flat = [t for theme in texts_by_theme for t in theme]
    empty = [{"terms": [], "label": ""} for _ in range(T)]
    if not flat:
        return empty
    try:
        cv = CountVectorizer(ngram_range=(1, 2), stop_words="english", binary=True, lowercase=True,
                             token_pattern=r"(?u)\b[a-zA-Z][a-zA-Z\-]{3,}\b")
        M = cv.fit_transform(flat).tocsr()
    except ValueError:
        return empty
    names = cv.get_feature_names_out()
    topic_stems = topic_gate.content_stems(topic)
    ok = np.array([not any(w in _SKIP_TERMS or w in topic_gate._GENERIC or topic_gate.stem(w) in topic_stems
                           for w in term.split()) for term in names])
    rows, start = [], 0
    for theme in texts_by_theme:
        rows.append(np.asarray(M[start:start + len(theme)].sum(axis=0)).ravel())
        start += len(theme)
    df = np.vstack(rows)                                    # papers per theme containing each term
    present = (df > 0).sum(axis=0)
    idf = np.log(1 + T / np.maximum(present, 1))
    out = []
    for c, theme in enumerate(texts_by_theme):
        size = max(len(theme), 1)
        need = min(2, size)
        score = np.where(ok & (df[c] >= need), df[c] / size * idf, 0.0)
        # bigrams are more informative than their parts at equal score, so break ties towards them
        order = sorted(np.where(score > 0)[0], key=lambda j: (-round(score[j], 6), -len(names[j].split()), names[j]))
        chosen, used = [], set()
        for j in order:
            stems = {topic_gate.stem(w) for w in names[j].split()}
            if stems & used:
                continue
            chosen.append(names[j]); used |= stems
            if len(chosen) >= top_n:
                break
        out.append({"terms": chosen, "label": ", ".join(chosen)})
    return out

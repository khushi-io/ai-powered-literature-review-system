"""
Tests for benchmark/run_benchmark.py and benchmark/score_annotations.py.
Offline.   Run:  python test_benchmark.py
The labels used here are SIMULATED, only to test the arithmetic - they are not results.
"""
import os, sys, csv, json, tempfile
os.environ.setdefault("OPENALEX_API_KEY", "test-key")
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "benchmark"))

import run_benchmark as rb
import score_annotations as sa

passed = failed = 0
def check(name, cond, detail=""):
    global passed, failed
    if cond: passed += 1; print(f"  PASS  {name}")
    else: failed += 1; print(f"  FAIL  {name}  {detail}")

print("Statistics")
lo, hi = sa.wilson(0, 10); check("Wilson interval for 0/10 starts at 0 and is not zero-width", lo == 0 and hi > 0.2, (lo, hi))
lo, hi = sa.wilson(10, 10); check("Wilson interval for 10/10 ends at 1", hi == 1.0 and lo < 0.8, (lo, hi))
check("Wilson with n=0 is undefined", sa.wilson(0, 0) == (None, None))
check("kappa = 1 for identical labels", sa.cohen_kappa([1, 0, 1, 0], [1, 0, 1, 0]) == 1.0)
check("kappa = -1 for opposite labels", sa.cohen_kappa([1, 0, 1, 0], [0, 1, 0, 1]) == -1.0)
check("kappa is 0 for chance-level agreement", sa.cohen_kappa([1, 1, 0, 0], [1, 0, 1, 0]) == 0.0)
check("kappa undefined when everyone says the same thing", sa.cohen_kappa([1, 1], [1, 1]) is None)

print("Runner on the offline fixtures")
topics = [t for t in json.load(open(os.path.join(rb.HERE, "topics.json"), encoding="utf-8"))["topics"] if t.get("fixture")]
summary, rows, key = rb.run(topics, num=3, seed=1)
check("all four fixture topics ran", len(summary) == 4)
mp = next(s for s in summary if "microplastics" in s["topic"])
check("baseline invents hypotheses for microplastics (the old bug)", mp["baseline"]["n_hypotheses"] > 0)
check("current abstains on microplastics", mp["current"]["n_hypotheses"] == 0 and mp["current"]["abstained"])
inscope = [s for s in summary if s["in_scope"]]
check("in-scope topics are not made worse by the gate",
      all(s["current"]["n_hypotheses"] >= s["baseline"]["n_hypotheses"] - 0 for s in inscope),
      [(s["topic"], s["baseline"]["n_hypotheses"], s["current"]["n_hypotheses"]) for s in inscope])
check("row ids are unique", len({r["row_id"] for r in rows}) == len(rows))
check("blind rows carry no version label", all("version" not in r and "baseline" not in json.dumps(r).lower() for r in rows))
check("every key row points at a blind row", {k["row_id"] for k in key} <= {r["row_id"] for r in rows})
rows2 = rb.run(topics, num=3, seed=1)[1]
check("same seed gives the same order", [r["row_id"] + r["hypothesis"] for r in rows] == [r["row_id"] + r["hypothesis"] for r in rows2])

print("Scoring with simulated labels")
def label_file(path, rule):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["row_id", "topic"] + sa.LABELS); w.writeheader()
        for r in rows:
            v = rule(r); w.writerow({"row_id": r["row_id"], "topic": r["topic"], **{c: v for c in sa.LABELS}})
tmp = tempfile.mkdtemp()
a, b = os.path.join(tmp, "a.csv"), os.path.join(tmp, "b.csv")
off = lambda r: 0 if "microplastics" in r["topic"] else 1      # simulated annotator: microplastics hypotheses are off topic
label_file(a, off); label_file(b, off)
merged, kappas = sa.merge_labels([a, b])
rep = sa.score(key, merged, [(s["topic"], s["in_scope"]) for s in summary])
check("baseline off-topic rate is positive", rep["baseline"]["off_topic_rate"]["rate"] > 0)
check("current off-topic rate is 0", rep["current"]["off_topic_rate"]["rate"] == 0)
check("baseline falsely generates on the out-of-scope topic", rep["baseline"]["false_generation_rate_out_of_scope"]["rate"] == 1.0)
check("current never falsely generates", rep["current"]["false_generation_rate_out_of_scope"]["rate"] == 0)
check("generation rate drops where the system abstains", rep["current"]["generation_rate"]["k"] == 3 and rep["baseline"]["generation_rate"]["k"] == 4)
check("kappa computed for two annotators", kappas["relevant"] == 1.0)
bad = os.path.join(tmp, "bad.csv"); open(bad, "w").write("row_id,relevant,variables_clear,testable,supported\nR001,2,1,1,1\n")
try: sa.merge_labels([bad]); check("invalid label value is rejected", False)
except ValueError: check("invalid label value is rejected", True)

print(f"\n{passed} passed, {failed} failed")
raise SystemExit(1 if failed else 0)

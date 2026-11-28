"""
Tests for topic_gate.py / hypothesis_validator.py and the abstain behaviour of the
generator. Offline: no network, no models.   Run:  python test_hypothesis_validator.py
"""
import os
os.environ.setdefault("OPENALEX_API_KEY", "test-key")

import hypothesis_generator as hg
import hypothesis_validator as hv
import topic_gate

passed = failed = 0


def check(name, condition, detail=""):
    global passed, failed
    if condition:
        passed += 1
        print(f"  PASS  {name}")
    else:
        failed += 1
        print(f"  FAIL  {name}  {detail}")


TOPIC = "microplastics in freshwater ecosystems"
MP_ABSTRACTS = [
    "Microplastics accumulate in freshwater ecosystems and pose risk to aquatic organisms. Governance and "
    "regulation of plastic waste reduce harm to freshwater ecosystems. Few studies examine long-term effects of microplastics.",
    "Wastewater treatment plants release microplastics into freshwater ecosystems. Regulation and monitoring "
    "guidelines may reduce harm to fish in freshwater ecosystems. Accountability and oversight remain limited.",
    "Microplastics in river ecosystems increase risk for invertebrates. Governance of waste management affects "
    "microplastics pollution in freshwater ecosystems. Transparency about plastic sources is limited.",
    "Policy framework for microplastics in freshwater ecosystems is needed. Public trust in water quality is "
    "affected by microplastics pollution. Further research is needed on regulation and harm in freshwater ecosystems.",
    "Microplastics and freshwater ecosystems: governance and regulation improve monitoring and reduce risk. "
    "Stakeholder participation and accountability in freshwater ecosystems remain understudied.",
    "Lake sediments store microplastics, creating harm for benthic organisms in freshwater ecosystems. "
    "Regulation and accountability mechanisms are limited.",
]
MP_PAPERS = [{"title": f"Microplastics in freshwater ecosystems study {i}", "year": 2020 + i % 4, "abstract": a}
             for i, a in enumerate(MP_ABSTRACTS)]

AI_HYP = {  # exactly what the old generator produced for this topic
    "id": "H1", "hypothesis": "Sectors or countries with AI governance and regulation in force will show lower "
    "harm and misuse of AI systems than those without.",
    "independent_variable": "presence of AI governance and regulation",
    "dependent_variable": "harm and misuse of AI systems", "measure": "harm and misuse of AI systems",
    "null_hypothesis": "There is no difference in harm between sectors with and without AI governance.",
    "suggested_test": "Compare incident rates between regulated and unregulated sectors.",
    "grounding_terms": ["AI governance and regulation", "harm and misuse of AI systems"],
    "supporting_evidence": [{"title": "A", "sentence": "Governance and regulation of plastic waste reduce harm."}],
}

print("Off-topic hypothesis is rejected (the microplastics -> AI governance bug)")
stems = topic_gate.corpus_stems(MP_PAPERS)
v = hv.validate_hypothesis(AI_HYP, TOPIC, stems)
failed_checks = {c["check"] for c in v["checks"] if not c["passed"]}
check("AI-governance hypothesis is rejected for a microplastics topic", not v["passed"])
check("rejected for topic relevance", "topic_relevance" in failed_checks, str(failed_checks))
check("rejected because its variables are not in the papers", "variables_grounded" in failed_checks, str(failed_checks))
check("every rejection carries a readable reason", len(v["reasons"]) >= 2 and all(isinstance(r, str) for r in v["reasons"]))

print("Generator no longer applies AI wording to non-AI topics")
hyps, concepts, report = hg.build_hypotheses_with_report(MP_PAPERS, TOPIC, num_hypotheses=3)
check("no hypothesis mentions AI for a microplastics topic",
      all("AI" not in h["hypothesis"] for h in hyps), str([h["hypothesis"] for h in hyps]))
check("it abstains (returns nothing) rather than inventing three", len(hyps) == 0)
check("abstention is reported with a reason", report["abstained"] and bool(report["abstain_reason"]))

print("A valid on-topic hypothesis still passes")
OK_HYP = {
    "id": "H1", "hypothesis": "Wastewater treatment upgrades will reduce microplastics concentration in freshwater ecosystems "
    "compared with sites without upgrades.",
    "independent_variable": "wastewater treatment upgrade", "dependent_variable": "microplastics concentration",
    "measure": "microplastics concentration", "null_hypothesis": "Upgrades make no difference to microplastics concentration.",
    "suggested_test": "Compare particle counts upstream and downstream of upgraded plants.",
    "grounding_terms": ["wastewater treatment", "microplastics concentration"],
    "supporting_evidence": [
        {"title": "A", "sentence": "Wastewater treatment plants release microplastics into freshwater ecosystems."},
        {"title": "B", "sentence": "Microplastics in river ecosystems increase risk for invertebrates."}],
}
v2 = hv.validate_hypothesis(OK_HYP, TOPIC, stems)
check("on-topic, grounded, testable hypothesis passes", v2["passed"], str(v2["reasons"]))

print("Each hard check fails for the right reason")
def with_(**kw):
    h = dict(OK_HYP); h.update(kw); return hv.validate_hypothesis(h, TOPIC, stems)
check("missing null hypothesis -> not testable", not with_(null_hypothesis="")["passed"])
check("no evidence -> rejected", not with_(supporting_evidence=[])["passed"])
check("same IV and DV -> rejected", not with_(independent_variable="x", dependent_variable="x")["passed"])
check("unfilled template slot -> rejected", not with_(hypothesis="The effect of {x} on microplastics in freshwater ecosystems will differ.")["passed"])
check("single paper is a flag, not a rejection",
      with_(supporting_evidence=OK_HYP["supporting_evidence"][:1])["passed"]
      and with_(supporting_evidence=OK_HYP["supporting_evidence"][:1])["flags"])

print("validate_all splits accepted / rejected and deduplicates")
acc, rej = hv.validate_all([dict(OK_HYP), dict(AI_HYP), dict(AI_HYP)], TOPIC, MP_PAPERS)
check("one accepted, one rejected summary", len(acc) == 1 and len(rej) == 1, f"{len(acc)}/{len(rej)}")
check("rejected summary lists reasons", bool(rej[0]["reasons"]))

print("AI topics still get governance hypotheses (no regression)")
check("AI topic recognised", hg._is_ai_topic("ethical issues of AI in healthcare"))
check("microplastics is not an AI topic", not hg._is_ai_topic(TOPIC))


print("Scope words in the topic do not cause false rejections (screenshot regression)")
import json
FIXTURE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "benchmark", "fixtures", "cyber_elderly.json")
if os.path.exists(FIXTURE):
    fx = json.load(open(FIXTURE, encoding="utf-8"))
    h_, _c, rep_ = hg.build_hypotheses_with_report(fx["papers"], "cybersecurity awareness in India", num_hypotheses=3)
    check("a topic with scope words ('awareness', 'India') still gets hypotheses", len(h_) >= 1, len(h_))
    check("no on-topic draft is rejected for using '33% of the topic words'",
          not any("33%" in r for x in rep_["rejected_hypotheses"] for r in x["reasons"]))
else:
    print("  SKIP  2 checks need benchmark/fixtures/cyber_elderly.json (copy the benchmark folder from benchmark-files.zip)")
three = "cybersecurity awareness in India"
hyp3 = dict(OK_HYP, hypothesis="Elderly users with cybersecurity training will show lower exposure to online fraud than other users.",
            independent_variable="cybersecurity training", dependent_variable="exposure to online fraud",
            grounding_terms=["cybersecurity training", "exposure to online fraud"], measure="exposure to online fraud",
            supporting_evidence=[{"title": "A", "sentence": "Cybersecurity awareness among elderly people in India is low."},
                                 {"title": "B", "sentence": "Online fraud exposure is rising among elderly users."}])
p3 = [{"title": "x", "abstract": "Cybersecurity training reduces exposure to online fraud among elderly users in India. Awareness is low."}]
check("1 of 3 topic words passes", hv.validate_hypothesis(hyp3, three, topic_gate.corpus_stems(p3))["passed"])
five = "cybersecurity awareness programmes for elderly people in rural India"
v5 = hv.validate_hypothesis(hyp3, five, topic_gate.corpus_stems(p3))
ov5 = topic_gate.topic_overlap(" ".join([hyp3["hypothesis"], hyp3["independent_variable"], hyp3["dependent_variable"], hyp3["measure"]] + hyp3["grounding_terms"]), five)
check("(setup) the overlap really is in the soft zone", hv.SOFT_TOPIC_OVERLAP <= ov5 < hv.MIN_TOPIC_OVERLAP, ov5)
check("a soft-zone overlap passes when variables are grounded and the evidence is on topic", v5["passed"], v5["reasons"])
nev = dict(hyp3, supporting_evidence=[{"title": "A", "sentence": "Fraud losses rose last year."}, {"title": "B", "sentence": "Phones are common."}])
v5n = hv.validate_hypothesis(nev, "rural elderly digital literacy programmes in India villages", topic_gate.corpus_stems(p3))
check("without on-topic evidence a low overlap is still rejected", not v5n["passed"])
share, missing = topic_gate.variables_grounded(["good cybersecurity practices"], topic_gate.corpus_stems(p3), "x")
check("evaluative filler ('good') is not counted as a variable word", "good" not in missing and missing == ["practices"], missing)

print("Near-duplicate rejected ideas are shown once")
dup = lambda who, out: dict(AI_HYP, hypothesis=f"{who} users will show lower cybersecurity practices than other groups, linked to greater exposure to {out}.")
_acc, rej2 = hv.validate_all([dup("Elderly", "online fraud"), dup("Rural", "online fraud"), dup("Elderly", "cyber threats"), dup("Rural", "cyber threats")], TOPIC, MP_PAPERS)
check("four variants collapse into one entry", len(rej2) == 1 and rej2[0]["similar_count"] == 3, [(r["similar_count"]) for r in rej2])
check("ideas with different reasons are never merged", len(hv._collapse_similar([
    {"hypothesis": "alpha beta gamma delta epsilon zeta", "reasons": ["a"]}, {"hypothesis": "alpha beta gamma delta epsilon zeta", "reasons": ["b"]}])) == 2)

print(f"\n{passed} passed, {failed} failed")
raise SystemExit(1 if failed else 0)

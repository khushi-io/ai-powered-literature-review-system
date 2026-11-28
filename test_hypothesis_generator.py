"""
Tests for hypothesis_generator.py. Offline: no network, no models, no files.
Run:  python test_hypothesis_generator.py

They check what matters for research validity and readability:
  - the requested number of hypotheses is produced, each a DIFFERENT kind of study
  - technical terms are whole ("support vector machine", never "support vector" alone)
  - claims from off-topic papers are never used
  - every hypothesis is backed by sentences that really come from the abstracts
  - weak candidates are never invented when the papers cannot support them
"""
import os
os.environ.setdefault("OPENALEX_API_KEY", "test-key")   # config.py requires one to be set

import hypothesis_generator as hg

passed = failed = 0


def check(name, condition, detail=""):
    global passed, failed
    if condition:
        passed += 1
        print(f"  PASS  {name}")
    else:
        failed += 1
        print(f"  FAIL  {name}  {detail}")


# ------------------------------------------------------------------ machine-learning topic
ML_TOPIC = "machine learning for traffic congestion prediction"
ML_PAPERS = [
    {"title": "Machine learning for traffic congestion prediction using random forest", "year": 2021,
     "abstract": "Machine learning models predict traffic congestion from historical data. "
                 "Random forest achieved higher prediction accuracy than logistic regression in traffic congestion prediction. "
                 "Weather conditions reduce the accuracy of traffic congestion prediction on rainy days."},
    {"title": "Support vector machines for traffic congestion prediction", "year": 2020,
     "abstract": "Support vector machines and SVM variants were used for traffic congestion prediction. "
                 "Machine learning with historical data improved prediction accuracy over statistical baselines. "
                 "Vehicle trajectories were collected from GPS devices."},
    {"title": "Long short-term memory networks for traffic flow prediction", "year": 2022,
     "abstract": "Long short-term memory models predict traffic congestion from vehicle trajectories and historical data. "
                 "LSTM networks improved prediction accuracy during weather conditions such as heavy rain. "
                 "Machine learning methods for congestion prediction rely on large training data."},
    {"title": "Random forest and neural networks for congestion prediction", "year": 2019,
     "abstract": "Random forest and neural networks were compared for traffic congestion prediction using machine learning. "
                 "Historical data from road sensors and vehicle trajectories improved the accuracy of congestion prediction. "
                 "Logistic regression served as a baseline in machine learning experiments."},
    {"title": "Interest rates and stock market volatility", "year": 2018,
     "abstract": "Interest rates influence stock market volatility during recessions. "
                 "Investors reduce risk exposure when volatility increases."},
    {"title": "Machine learning and weather conditions in traffic prediction", "year": 2023,
     "abstract": "Weather conditions and vehicle trajectories are used by machine learning models for traffic congestion prediction. "
                 "Support vector machine and random forest models trained on historical data achieved good accuracy."},
]

hyps, concepts, report = hg.build_hypotheses_with_report(ML_PAPERS, ML_TOPIC, num_hypotheses=3)
for h in hyps:
    print("   >", h["id"], h["hypothesis_type"], "|", h["hypothesis"][:140])

print("Number, variety and readability")
check("produces exactly the number requested", len(hyps) == 3, str(report["notes"]))
check("every hypothesis is a different kind of study (no two read alike)",
      len({h["hypothesis_type"] for h in hyps}) == len(hyps))
check("research type recognised as a machine-learning application",
      report["domain_model"]["research_type"] == "machine-learning application")
check("sentences start with a capital letter and have no unfilled placeholders",
      all(h["hypothesis"][0].isupper() and "{" not in h["hypothesis"] and "}" not in h["hypothesis"]
          for h in hyps))
check("no keyword-stuffed 'single earlier study' wording", all("earlier study" not in h["hypothesis"] for h in hyps))
check("every hypothesis has a plain-language explanation",
      all(h["plain_language"] and len(h["plain_language"].split()) >= 8 for h in hyps))

print("Technical terms are whole")
text = " ".join(h["hypothesis"] for h in hyps).lower()
check("'long short-term memory' is never cut to 'short-term memory'",
      "short-term memory" not in text or "long short-term memory" in text)
check("'support vector machine' is never cut to 'support vector' alone",
      " support vector " not in (" " + text.replace("support vector machine", "") + " "))
corpus = hg._Corpus(ML_PAPERS, ML_TOPIC)
names = {c["display"].lower() for c in corpus.concepts.values()}
check("SVM and 'support vector machines' count as one concept",
      any("support vector machine" in n for n in names) and "svm" not in names,
      str(sorted(n for n in names if "support" in n or n == "svm")))
check("LSTM and 'long short-term memory' count as one concept",
      any("long short-term memory" in n for n in names) and "lstm" not in names,
      str(sorted(n for n in names if "long" in n or n == "lstm")))

print("Topic relevance")
all_text = text + " ".join(e["sentence"] for h in hyps for e in h["supporting_evidence"]).lower()
check("claims from the off-topic finance paper are never used",
      "volatility" not in all_text and "interest rate" not in all_text)
check("no two hypotheses compare overlapping models (e.g. 'neural network' vs 'deep neural network')",
      all(not (hg._wset(a) & hg._wset(b)) for h in hyps if h["hypothesis_type"] == "ml_compare"
          for a, b in [tuple({"key": tuple(t.lower().split()), "display": t} for t in h["grounding_terms"])]))

print("Literature support and testability")
check("every hypothesis carries supporting sentences from the papers",
      all(h["supporting_evidence"] and all(e["sentence"] and e["title"] for e in h["supporting_evidence"])
          for h in hyps))
check("supporting sentences really come from the abstracts",
      all(any(e["sentence"].split(" ...")[0][:40] in p["abstract"] for p in ML_PAPERS)
          for h in hyps for e in h["supporting_evidence"]))
required = {"id", "hypothesis", "plain_language", "grounding_terms", "null_hypothesis", "suggested_test",
            "rationale", "gap_type", "supporting_evidence", "quality_checks", "measure",
            "independent_variable", "dependent_variable"}
check("every hypothesis has all fields", all(required <= set(h) for h in hyps))
check("every hypothesis has a null hypothesis, variables and a statistical test",
      all(h["null_hypothesis"] and h["independent_variable"] and h["dependent_variable"]
          and h["suggested_test"] for h in hyps))
check("quality scores are in 0..1 with an honest label",
      all(0 <= h["quality_checks"]["validity_score"] <= 1 and h["quality_checks"]["label"] for h in hyps))
check("originality is never claimed: every hypothesis carries the 'confirm originality' flag",
      all(any("Novelty Check" in f for f in h["quality_checks"]["review_flags"]) for h in hyps))
check("expectations that are not shown by the papers are flagged as such",
      all(any("expectation" in f for f in h["quality_checks"]["review_flags"])
          for h in hyps if h["hypothesis_type"] == "ml_compare" and " than " in h["hypothesis"]))

# ------------------------------------------------------------------ human / security topic
HS_TOPIC = "cybersecurity awareness among elderly in India"
HS_PAPERS = [
    {"title": "Cybersecurity awareness and online fraud in India", "year": 2022,
     "abstract": "Cybersecurity awareness reduces online fraud among internet users in India. "
                 "Digital literacy training improves cyber security awareness among older users. "
                 "Elderly users are frequent targets of online fraud."},
    {"title": "Digital literacy and cyber threats", "year": 2021,
     "abstract": "Digital literacy is associated with lower cyber threats exposure. "
                 "Cybersecurity awareness programs raise security practices among elderly users in India."},
    {"title": "Security practices of older adults", "year": 2020,
     "abstract": "Older adults with strong security practices experience fewer cyber threats. "
                 "Cybersecurity awareness among elderly users remains low in India."},
]
hs, _, hs_report = hg.build_hypotheses_with_report(HS_PAPERS, HS_TOPIC, num_hypotheses=3)
print("Human / security topic")
for h in hs:
    print("   >", h["id"], h["hypothesis_type"], "|", h["hypothesis"][:140])
check("research type recognised as human / security factors",
      hs_report["domain_model"]["research_type"] == "human / security factors")
check("the setting named in the topic is recognised",
      hs_report["domain_model"]["setting_named_in_topic"] == "among elderly in India",
      str(hs_report["domain_model"]["setting_named_in_topic"]))
check("protective factors are linked to harms with the right direction ('lower')",
      any("lower" in h["hypothesis"].lower() for h in hs), str([h["hypothesis"] for h in hs]))
check("technology terms are never treated as protective factors (no 'AI literacy' style slip)",
      all("ai " not in " ".join(h["grounding_terms"]).lower() + " " for h in hs))

# ------------------------------------------------------------------ ethics / governance topic
GV_TOPIC = "Ethical AI"
GV_PAPERS = [
    {"title": "An ethical framework for AI in society", "year": 2018,
     "abstract": "Ethical principles and frameworks for AI have multiplied, yet transparency and explainability remain contested. "
                 "Stakeholders disagree about accountability for bias and discrimination in AI decisions. "
                 "Regulation and governance of AI is needed to protect privacy."},
    {"title": "Implementing ethical AI in organisations", "year": 2020,
     "abstract": "Organisations publish ethical guidelines for AI but struggle to implement them. "
                 "Accountability mechanisms and auditing are rarely applied to AI systems. "
                 "Public trust in AI depends on transparency."},
    {"title": "Ethical AI in healthcare", "year": 2021,
     "abstract": "Ethical AI in healthcare raises concerns about privacy, bias and accountability. "
                 "Governance and regulation of medical AI remain fragmented. "
                 "Stakeholders including patients are rarely involved in designing AI systems."},
    {"title": "AI literacy and ethics education", "year": 2022,
     "abstract": "AI literacy and ethics education help people recognise harm and misuse of AI. "
                 "Stakeholder participation in setting ethical guidelines for AI is limited. "
                 "Research on whether ethics education changes behaviour is limited."},
    {"title": "Human rights and AI guidelines", "year": 2019,
     "abstract": "Ethical guidelines for AI are often written without stakeholder participation. "
                 "Regulation and transparency requirements for AI are uneven across countries. "
                 "Bias and discrimination in AI decisions affect trust in AI."},
]
gv, _, gv_report = hg.build_hypotheses_with_report(GV_PAPERS, GV_TOPIC, num_hypotheses=3)
print("Ethics / governance topic")
for h in gv:
    print("   >", h["id"], h["hypothesis_type"], "|", h["hypothesis"][:150])
check("an ethics topic still gets the requested number of hypotheses", len(gv) == 3, str(gv_report["notes"]))
check("research type recognised as ethics and governance",
      gv_report["domain_model"]["research_type"] == "ethics and governance")
check("each hypothesis is a different kind of study", len({h["hypothesis_type"] for h in gv}) == len(gv))
check("a gap analysis across all papers is reported",
      gv_report["gap_analysis"] and all("retrieved papers" in g["gap"] for g in gv_report["gap_analysis"]),
      str(gv_report["gap_analysis"][:1]))
check("the gap analysis counts how many papers discuss versus link the ideas",
      all({"papers_discussing_idea", "papers_linking_them"} <= set(g) for g in gv_report["gap_analysis"]))
check("every hypothesis states the gap it addresses, with numbers from the papers",
      all(h["addresses_gap"] and any(ch.isdigit() for ch in h["addresses_gap"]) for h in gv))
check("harms are expected to go DOWN and good outcomes UP (direction word matches the outcome)",
      all(("lower" in h["hypothesis"].lower()) if any(w in h["grounding_terms"][1].lower()
                                                       for w in ("bias", "privacy", "harm"))
          else ("higher" in h["hypothesis"].lower()) for h in gv))
check("evidence sentences for ethics hypotheses come from the abstracts",
      all(any(e["sentence"].split(" ...")[0][:40] in p["abstract"] for p in GV_PAPERS)
          for h in gv for e in h["supporting_evidence"]))
check("no hypothesis repeats words like 'exposure to exposure to'",
      all("exposure to exposure" not in h["hypothesis"] for h in hs + gv))
check("when the topic names a group (elderly), that group is the one tested",
      any("elderly" in h["hypothesis"].lower() for h in hs))

# ------------------------------------------------------------------ honesty and robustness
print("Honesty about limits")
none, _, rep0 = hg.build_hypotheses_with_report([], ML_TOPIC, 3)
check("no papers -> no hypotheses, with an explanation", none == [] and rep0["notes"])
tiny, _, rep1 = hg.build_hypotheses_with_report([{"title": "A", "abstract": "Short."}], ML_TOPIC, 3)
check("one tiny paper -> no crash, nothing invented", tiny == [] and rep1["notes"])
again, _ = hg.build_hypotheses(ML_PAPERS, ML_TOPIC, 3)
check("same input gives the same output", [h["hypothesis"] for h in hyps] == [h["hypothesis"] for h in again])
five, _ = hg.build_hypotheses(ML_PAPERS, ML_TOPIC, 5)
check("asking for 5 gives 5 different designs", len(five) == 5 and len({h["hypothesis_type"] for h in five}) == 5,
      str([h["hypothesis_type"] for h in five]))
PLACEHOLDERS = ("T", "T1", "T2", "Tm", "T1m", "T2m", "F", "F1", "F2", "C", "D", "G", "O", "topic", "task",
                "meas", "ctx", "Ctx", "ADVm", "BASEm", "dir", "O_more")
fills = lambda v: isinstance(v.format(**{k: "X" for k in PLACEHOLDERS}), str)
check("every design wording fills cleanly (machine learning, human factors and governance)",
      all(fills(v) for d in hg.DESIGNS.values() for v in d["text"] + d.get("neutral", []) +
          [d["null"], d["iv"], d["dv"], d["test"], d["plain"]]) and
      all(fills(v) for d in hg.GV_DESIGNS.values() for v in d["text"] + [d["null"], d["iv"], d["dv"], d["test"], d["plain"]]))
check("every governance idea kind has its own wording",
      {kind for _, _, kind in hg.GOV_FACTORS} <= set(hg.GV_DESIGNS))

print(f"\n{passed} passed, {failed} failed")
raise SystemExit(1 if failed else 0)
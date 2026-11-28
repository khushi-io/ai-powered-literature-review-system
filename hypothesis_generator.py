"""
hypothesis_generator.py
Hypothesis Generator agent: drafts testable research hypotheses from a
Critic-approved literature synthesis - no external LLM API.

WHY THIS VERSION EXISTS
The first version ranked single TF-IDF words and dropped them into six
fixed sentences, so it produced things like "the effect of findings
reveal on cyber threats ...". Word statistics alone cannot tell a real
research concept ("voice cloning scams") from filler ("findings reveal",
"avoid", "42"), and one fixed sentence shape cannot fit every kind of
gap. This version works the way a researcher reading the papers would:

  1. FIND CONCEPTS. Each abstract is cut into noun-phrase candidates at
     stop words, punctuation, numbers, verbs and adverbs (so phrases are
     real, contiguous wording - never glued-together fragments). Generic
     filler is rejected, phrases are counted by how many papers use them,
     and each surviving concept is typed as a METHOD, FACTOR, OUTCOME or
     CONTEXT (a place, a population, a setting).

  2. FIND GAPS. Two kinds of evidence are used:
       - EXPLICIT gaps: sentences in the abstracts where the authors
         themselves say something is under-studied ("limited research
         on...", "remains unclear", "future work should...").
       - UNEXAMINED COMBINATIONS: two concepts that each recur across the
         papers but never appear together in any paper (the standard
         "literature-based discovery" idea of a gap between two
         well-covered areas).

  3. WRITE THE HYPOTHESIS. The two concepts plus their types decide the
     SHAPE of the hypothesis (method x context -> "adapting X to Y will
     outperform generic X"; factor x outcome -> an association claim;
     factor x factor -> a moderation claim; ...). Several phrasings exist
     per shape; one is chosen deterministically. Every hypothesis also
     carries a null hypothesis, the variables, a suggested test, and the
     evidence from the retrieved papers that motivated it.

  4. OPTIONAL: LOCAL LLM POLISH. If config.HYPOTHESIS_USE_LOCAL_LLM is
     True, a small instruction-tuned model (default google/flan-t5-base)
     running ON THIS MACHINE rewrites each hypothesis more fluently. It
     is downloaded once from Hugging Face and then runs offline - it is
     not an API. If the model is missing or its output fails the sanity
     checks, the rule-based text is kept.

HONEST LIMITS: this is still an algorithm, not a reasoning model. It
produces well-formed, literature-grounded, testable candidates; it
cannot judge scientific value. Treat them as starting points. Quality
also depends on the abstracts retrieved (tiny or off-topic sets give
weaker gaps).

Accepts the same arguments as before. settings["num_hypotheses"] sets
how many to draft. Result keys are a superset of the old ones
("topic", "critic_approved", "key_terms_extracted", "hypotheses" with
"id", "hypothesis", "grounding_terms"), so the Novelty Checker, the
Evaluator, the export code and the web app keep working unchanged.
"""

import os
import re
import json
import hashlib
import random
import itertools
from collections import Counter, defaultdict

from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

import config

# Bump this whenever the generation logic changes: cached results written
# by an older version are then ignored instead of being served again.
CACHE_VERSION = 6

# ---------------------------------------------------------------------------
# word lists
# ---------------------------------------------------------------------------
_EXTRA_FUNCTION_WORDS = {
    "also", "however", "thus", "hence", "therefore", "moreover", "furthermore",
    "whereas", "among", "across", "within", "via", "etc", "upon", "onto",
    "toward", "towards", "due", "like", "using", "use", "used", "can", "may",
    "might", "will", "would", "should", "could", "must", "shall", "one", "two",
    "three", "first", "second", "third", "per", "yet", "still", "even", "just",
    "rather", "whether", "either", "neither", "both", "each", "every", "much",
    "more", "most", "less", "least", "very", "quite", "often", "thereby",
    "while", "although", "though", "since", "about", "around", "between",
    "against", "through", "throughout", "without", "towards", "especially",
    "particularly", "mainly", "mostly", "largely", "widely", "thereof", "wherein",
}
FUNCTION_WORDS = set(ENGLISH_STOP_WORDS) | _EXTRA_FUNCTION_WORDS

# Words that are (almost) always verbs in abstracts. Inflected forms are
# generated automatically (reveal -> reveals, revealed, revealing).
_VERB_STEMS = [
    "reveal", "highlight", "explore", "investigate", "examine", "analyse", "analyze",
    "demonstrate", "propose", "discuss", "aim", "avoid", "improve", "enable", "ensure",
    "achieve", "address", "identify", "provide", "suggest", "indicate", "show", "find",
    "conclude", "argue", "advocate", "emphasize", "emphasise", "contribute", "enhance",
    "evaluate", "assess", "compare", "apply", "introduce", "describe", "conduct",
    "consider", "require", "involve", "include", "contain", "cause", "help", "allow",
    "become", "appear", "tend", "reflect", "illuminate", "delve", "shed", "empower",
    "mitigate", "estimate", "calculate", "recommend", "attempt", "perform", "validate",
    "outline", "summarize", "summarise", "offer", "raise", "underscore", "undertake",
    "observe", "utilize", "utilise", "leverage", "employ", "adopt", "implement",
    "integrate", "incorporate", "facilitate", "seek", "attract", "confirm", "reduce",
    "increase", "decrease", "exceed", "outperform", "encourage", "strengthen",
    "obtain", "gain", "handle", "capture", "fuse", "combine",
    "safeguard", "navigate", "bring", "position", "distinguish", "situate", "amplify",
    "predict", "detect", "prevent", "protect", "extract", "generate", "classify",
    "recognize", "recognise", "boost", "ease", "drive", "cover", "remain", "neglect",
    "open", "outperform", "lack", "require", "rank", "compete", "tackle", "overcome",
    "exploit", "systematise", "systematize", "reinforce", "limit", "rely", "relying",
    "focus", "aimed", "achieved", "chart", "explain", "enhance", "determine",
]


_EXTRA_VERB_FORMS = {"learns", "learned", "trains", "trained", "uses", "gives", "given", "meant",
                     "made", "built", "known", "seen", "listed", "unveiled", "shown", "taken"}
_ED_NOUNS = {"speed", "seed", "feed", "embed", "breed", "bed", "red", "shed", "need", "hundred"}


def _verb_forms(stem):
    forms = {stem, stem + "s", stem + "es", stem + "ed", stem + "d", stem + "ing"}
    if stem.endswith("e"):
        forms.add(stem[:-1] + "ing")
    if stem.endswith("y"):
        forms |= {stem[:-1] + "ies", stem[:-1] + "ied"}
    forms |= {stem + stem[-1] + "ed", stem + stem[-1] + "ing"}
    return forms


VERB_FORMS = set(_EXTRA_VERB_FORMS)
for _stem in _VERB_STEMS:
    VERB_FORMS |= _verb_forms(_stem)

_LY_EXCEPTIONS = {"family", "assembly", "supply", "anomaly", "reply", "monopoly",
                  "italy", "ally", "apply", "rely", "july", "early", "only"}

# A phrase may CONTAIN these words but may not START or END with them.
EDGE_WORDS = {
    "good", "best", "better", "worst", "bad", "big", "large", "small", "high",
    "higher", "highest", "low", "lower", "lowest", "new", "novel", "old", "average",
    "major", "key", "main", "many", "several", "various", "different", "important",
    "significant", "general", "overall", "recent", "current", "strong", "early",
    "late", "long", "short", "full", "real", "true", "free", "common", "similar",
    "specific", "certain", "possible", "potential", "number", "level", "levels",
    "way", "ways", "case", "cases", "fact", "part", "set", "type", "types", "kind",
    "lot", "wide", "range", "variety", "growing", "increasing", "rapid", "emerging",
    "comprehensive", "systematic", "critical", "crucial", "essential", "necessary",
    "substantial", "considerable", "existing", "present", "given", "following",
    "related", "relevant", "effective", "efficient", "particular", "entire", "whole",
    "increased", "enhanced", "improved", "better-performing", "rise", "need", "needs",
    "approach", "approaches", "method", "methods", "technique", "techniques",
    "analysis", "analyses", "model", "models", "system", "systems", "study",
    "studies", "research", "researcher", "researchers", "work", "works", "role",
    "roles", "use", "aspect", "aspects", "state", "ability", "importance", "impact",
    "impacts", "effect", "effects", "attention", "increase", "decrease", "growth",
    "present", "future", "past", "today", "context", "contexts", "today's",
    "sensible", "robust", "accurate", "complex", "simple", "basic", "broad",
    "wider", "greater", "greatest", "huge", "massive", "vast", "huge", "total",
    "particularly", "adverse", "positive", "negative", "unique", "typical",
    "traditional", "conventional", "modern", "advanced", "innovation", "innovative",
    "emerged", "chapter", "beyond", "toward", "thus", "end", "step", "steps",
    "direction", "directions", "opportunity", "opportunities", "challenge",
    "challenges", "issue", "issues", "problem", "problems", "solution", "solutions",
    "development", "developments", "implementation", "application", "applications",
    "regarding", "concerning", "aimed", "like", "such", "same", "other", "another",
    "own", "able", "unable", "likely", "less", "single", "multiple", "overall",
    "proactive", "informed", "reactive", "sophisticated", "deeprooted", "evolving",
    "rapidly", "ever", "overview", "framework-based",
    # research-method wording, not subject matter
    "sample", "samples", "sampling", "size", "sizes", "representative", "diverse",
    "respondent", "respondents", "participant", "participants", "limitation",
    "tool", "tools", "based", "latest", "extensive", "state-of-the-art", "dedicated",
    "limitations", "generalizability", "generalisability", "recommendation",
    "recommendations", "longitudinal", "empirical", "quantitative", "qualitative",
    "theoretical", "conceptual-level", "hypothesis", "hypotheses", "variable",
    "variables", "measure", "measures", "survey", "surveys", "questionnaire",
    "interview", "interviews", "evidence", "insight", "insights", "implication",
    "implications", "effectiveness", "findings",
}

# Words that mark a candidate as paper-talk rather than subject matter.
META_WORDS = {
    "abstract", "paper", "papers", "chapter", "article", "articles", "authors",
    "author", "findings", "finding", "results", "result", "topic", "section",
    "literature", "journal", "copyright", "rights", "elsevier", "springer", "ieee",
    "doi", "http", "https", "www", "al", "ltd", "publisher", "reserved", "keywords",
    "review", "survey", "overview", "conclusion", "conclusions", "introduction",
    "methodology", "contribution", "contributions", "objective", "objectives",
    "purpose", "scope", "study", "studies", "research",
}

# One-word concepts too vague to be a variable on their own.
GENERIC_SINGLE = {
    "data", "dataset", "datasets", "technology", "technologies", "tool", "tools",
    "challenge", "challenges", "issue", "issues", "factor", "factors", "impact",
    "effect", "effects", "importance", "development", "application", "applications",
    "implementation", "environment", "performance", "process", "processes",
    "solution", "solutions", "problem", "problems", "aspect", "aspects", "context",
    "society", "world", "industry", "knowledge", "information", "framework",
    "frameworks", "model", "models", "approach", "approaches", "method", "methods",
    "technique", "techniques", "system", "systems", "analysis", "management",
    "control", "protection", "support", "terms", "areas", "area", "fields", "field",
    "benefits", "benefit", "opportunities", "risks", "risk", "ability", "quality",
    "growth", "number", "sector", "sectors", "services", "service", "design",
    "practice", "practices", "response", "responses", "activities", "activity",
    "form", "forms", "life", "lives", "agenda", "state", "states", "level",
    "role", "roles", "access", "evidence", "concerns", "concern", "awareness",
    "understanding", "individuals", "individual", "users", "user", "people",
    "accuracy", "efficiency", "prediction", "detection", "classification",
    "segmentation", "recognition", "security", "learning", "training", "language",
    "task", "tasks", "computer", "evaluation", "feature", "features", "benchmark",
    "benchmarks", "agent", "agents", "controller", "controllers", "architecture",
    "architectures", "algorithm", "algorithms", "averaging", "experiments",
    "experiment", "device", "devices", "network", "networks", "machine", "machines",
    "error", "errors", "rate", "rates", "score", "scores", "metric", "metrics",
    "component", "components", "treatment", "average", "robot", "robots",
    "deployment", "definition", "modeling", "modelling", "consideration",
    "considerations", "regulation", "regulations", "intervention", "interventions",
    "integration", "adoption", "automation", "optimization", "optimisation",
    "organization", "organisation", "organizations", "organisations", "education",
    "communication", "information", "generation", "application", "situation",
    "condition", "conditions", "relation", "relationship", "relationships",
    "development", "improvement", "performance", "assessment", "measurement",
}

# Fixed technical terms. They contain stop words or "edge" words ("long short-term
# memory") or are often split into fragments ("support vector" + "machine"), so each is
# rewritten to ONE token before chunking and restored to normal spelling for display.
# Acronyms are mapped to the same token so "SVM" and "support vector machines" count together.
_PROTECTED_TERMS = {
    "internet of things": "", "quality of life": "", "state of the art": "", "big data": "",
    "social media": "", "man in the middle": "", "denial of service": "", "time series": "",
    "support vector machine": "SVM", "support vector regression": "SVR",
    "long short-term memory": "LSTM", "k-nearest neighbor": "KNN", "convolutional neural network": "CNN",
    "recurrent neural network": "RNN", "graph neural network": "GNN",
    "generative adversarial network": "GAN", "root mean square error": "RMSE",
    "mean absolute error": "MAE", "mean squared error": "MSE",
    "mean absolute percentage error": "MAPE", "area under the curve": "AUC",
    "principal component analysis": "PCA", "natural language processing": "NLP",
    "intrusion detection system": "IDS", "random forest": "", "gradient boosting": "",
    "decision tree": "", "naive bayes": "", "logistic regression": "", "linear regression": "",
}
_ALIASES = {"root mean squared error": "root mean square error",
            "k-nearest neighbour": "k-nearest neighbor", "k nearest neighbor": "k-nearest neighbor",
            "k nearest neighbour": "k-nearest neighbor", "support vector machines": "support vector machine"}
PHRASE_PROTECT = {}                 # regex -> single hyphenated token
PROTECT_DISPLAY = {}                # single token -> normal spelling
for _phrase, _acr in _PROTECTED_TERMS.items():
    _tok = _phrase.replace(" ", "-")
    PHRASE_PROTECT[re.escape(_phrase) + r"(?:s|es)?\b"] = _tok
    PROTECT_DISPLAY[_tok] = _phrase
    if _acr:
        PHRASE_PROTECT[r"\b" + _acr + r"s?\b"] = _tok      # case-sensitive on purpose
PROTECTED_TOKENS = set(PROTECT_DISPLAY)
PROTECTED_METHODS = {"support-vector-machine", "support-vector-regression", "long-short-term-memory",
                     "k-nearest-neighbor", "k-nearest-neighbour", "k-nearest-neighbor",
                     "convolutional-neural-network", "recurrent-neural-network", "graph-neural-network",
                     "generative-adversarial-network", "random-forest", "gradient-boosting",
                     "decision-tree", "naive-bayes", "logistic-regression", "linear-regression",
                     "principal-component-analysis", "natural-language-processing"}
PROTECTED_OUTCOMES = {"root-mean-square-error", "root-mean-squared-error", "mean-absolute-error",
                      "mean-squared-error", "mean-absolute-percentage-error", "area-under-the-curve"}

# Abbreviation -> spelled-out form, so a topic like "Machine Learning for ..."
# also excludes the concept "ML".
COMMON_ABBREVIATIONS = {
    "ml": "machine learning", "ai": "artificial intelligence", "dl": "deep learning",
    "nlp": "natural language processing", "cv": "computer vision",
    "rl": "reinforcement learning", "iot": "internet of things",
    "cnn": "convolutional neural network", "rnn": "recurrent neural network",
    "gan": "generative adversarial network", "svm": "support vector machine",
}

# --- concept typing ---------------------------------------------------------
_METHOD_ANY = {
    "learning", "neural", "forest", "regression", "classifier", "classifiers",
    "clustering", "svm", "cnn", "lstm", "transformer", "transformers", "bayesian",
    "fuzzy", "genetic", "ensemble", "boosting", "blockchain", "encryption",
    "cryptography", "authentication", "firewall", "sensor", "sensors", "sensing",
    "imaging", "simulation", "optimization", "optimisation", "analytics", "mining",
    "automation", "robot", "robots", "robotics", "drone", "drones", "satellite",
    "iot", "internet-of-things", "algorithm", "algorithms", "architecture", "tree",
    "intelligence", "machine", "regressor", "autoencoder", "gnn", "ai", "genai",
    "platform", "platforms", "toolkit", "framework", "frameworks", "network",
    "networks", "big-data", "chatbot", "chatbots", "app", "apps", "vector",
    "perceptron", "lasso", "xgboost", "arima", "knn",
}
_TASK_HEADS = {"prediction", "detection", "classification", "segmentation",
               "recognition", "forecasting", "estimation", "identification"}
_CONTEXT_HEADS = {
    "user", "farmer", "adult", "student", "citizen", "population", "people", "woman",
    "women", "man", "men", "child", "children", "youth", "employee", "patient",
    "worker", "consumer", "respondent", "participant", "community", "village",
    "region", "area", "country", "sector", "institution", "organisation",
    "organization", "bank", "school", "household", "farm", "enterprise", "sme",
    "customer", "elderly", "senior", "teacher", "learner", "stakeholder",
    "professional", "driver", "passenger", "city", "environment", "setting",
    "condition", "smartphone", "university", "college", "hospital", "ecosystem",
    "demographic", "group", "society", "nation", "state", "district",
}
_OUTCOME_HEADS = {
    "accuracy", "yield", "risk", "vulnerability", "susceptibility", "loss", "cost",
    "efficiency", "productivity", "stress", "fraud", "attack", "threat", "incident",
    "crime", "breach", "error", "harm", "bias", "performance", "quality", "adoption",
    "prediction", "detection", "classification", "segmentation", "recognition",
    "forecasting", "congestion", "delay", "mortality", "satisfaction", "scam",
    "violation", "exposure", "damage", "failure", "discrimination", "inequality",
    "emission", "outcome", "impact", "resilience", "disease", "infection", "cybercrime",
    "cyberfraud", "cyberattack", "rate", "score", "consumption", "latency",
    "rmse", "mae", "mse", "mape", "auc", "roc", "f1", "precision", "recall", "r2",
    "overhead", "emission", "malware", "ransomware", "phishing",
}

# The tests below compare against FOLDED words (users -> user, analytics -> analytic).
# _fold is defined further down, so a tiny local copy is used here.
def _f(w):
    w = w.lower()
    if len(w) > 4 and w.endswith("ies"):
        return w[:-3] + "y"
    if len(w) > 3 and w.endswith("s") and not w.endswith(("ss", "us", "is", "as", "os")):
        return w[:-1]
    return w


_METHOD_ANY = {_f(w) for w in _METHOD_ANY}
_CONTEXT_HEADS = {_f(w) for w in _CONTEXT_HEADS}
_OUTCOME_HEADS = {_f(w) for w in _OUTCOME_HEADS}
_TASK_HEADS = {_f(w) for w in _TASK_HEADS}

_NOUN_SUFFIXES = ("tion", "sion", "ment", "ness", "ity", "ism", "ance", "ence", "ship",
                  "ogy", "ics", "hood", "ure", "ing", "ery", "age")

TYPES = ("METHOD", "FACTOR", "OUTCOME", "CONTEXT")
_TYPE_ORDER = {t: i for i, t in enumerate(TYPES)}
_COMPLEMENTARY = {
    frozenset(p) for p in [
        ("METHOD", "CONTEXT"), ("METHOD", "OUTCOME"), ("FACTOR", "OUTCOME"),
        ("FACTOR", "CONTEXT"), ("METHOD", "FACTOR"), ("OUTCOME", "CONTEXT"),
    ]
}

# --- explicit "this is under-studied" statements ------------------------------
# Each entry: (weight, regex). Direct statements that something is under-studied
# weigh most; generic "future research should..." closing lines weigh least.
_GAP_PATTERNS = [(w, re.compile(p, re.IGNORECASE)) for w, p in [
    (4.5,
    r"\b(?:limited|little|scarce|sparse|insufficient|inadequate|scant)\s+(?:\w+\s+){0,2}?"
    r"(?:research|studies|study|evidence|literature|work|attention|investigation|empirical|understanding)\b"),
    (4.5, r"\b(?:few|no|not enough|too few)\s+(?:\w+\s+){0,2}?"
    r"(?:studies|research|works|investigations|attempts|papers|empirical)\b"),
    (4.5, r"\black of (?:\w+\s+){0,2}?(?:research|studies|evidence|empirical|attention|"
    r"investigation|longitudinal|comparative|validation|standardi[sz]ation|consensus)\b"),
    (4.5, r"\b(?:remains?|remained|is|are)\s+(?:largely\s+|still\s+|relatively\s+)?"
    r"(?:unclear|unexplored|unknown|understudied|underexplored|under-explored|"
    r"under-researched|poorly understood|not well understood|neglected)\b"),
    (4.5, r"\b(?:has|have)\s+(?:not|rarely|seldom)\s+been\s+(?:\w+\s+)?"
    r"(?:explored|examined|studied|investigated|addressed|tested|evaluated|considered)\b"),
    (4.5, r"\b(?:gap|gaps)\s+in\s+(?:the\s+)?(?:literature|research|knowledge|understanding)\b"),
    (4.5, r"\bresearch gap\b"),
    (3.5, r"\b(?:fail(?:s|ed)?\s+to|overlook(?:s|ed)?|neglect(?:s|ed)?|do(?:es)? not "
    r"(?:account for|consider|address|capture))\b"),
    (3.5, r"\bexisting\s+(?:\w+\s+){0,2}?(?:frameworks?|models?|approaches|methods|systems|"
    r"studies|solutions)\s+(?:are|is|remain|fail|lack|do not|cannot)\b"),
    (3.5, r"\b(?:insufficient|ineffective|inadequate)\b"),
    (2.5, r"\b(?:future|further|more)\s+(?:work|research|studies|investigation|study)\b"),
    (2.5, r"\bmost\s+(?:existing\s+)?(?:studies|research|work|approaches)\s+"
    r"(?:focus|rely|are|have|use|assume|neglect|ignore)\b"),
    (2.5, r"\bmajority of (?:the\s+)?(?:research|studies|work)\b"),
]]

# --- hypothesis shapes ------------------------------------------------------------------
# Placeholders: {x} and {y} are the two concepts in the order of the pair
# rule, {topic} is the research topic. No template depends on a/an or on
# singular/plural agreement with a concept (the first letter is capitalised
# after filling).
TEMPLATES = {
    "method_context": {
        "text": [
            "{x} adapted to {y} will achieve better {m} than the same {x} trained on general "
            "data in {topic}, because the retrieved studies build and validate {x} without "
            "testing conditions specific to {y}.",
            "In {topic}, {x} adapted to {y} will outperform generic {x} on {m}, indicating "
            "that {y} should be treated as a moderating condition rather than a neutral background.",
        ],
        "null": "{x} adapted to {y} does not differ from a generic {x} in terms of {m} in {topic}.",
        "iv": "adaptation of {x} to {y} (adapted versus generic)",
        "dv": "{m}",
        "test": "Train a generic {x} and a {y}-adapted {x} on matched data, then compare {m} on a "
                "held-out sample from {y} with a paired test (paired t-test or Wilcoxon signed-rank) "
                "and report the effect size.",
    },
    "method_outcome": {
        "text": [
            "{x} will improve {y} compared with conventional approaches in {topic}, and the "
            "advantage will hold across datasets or settings rather than in a single one.",
            "Compared with conventional methods, {x} will produce significantly better {y} in "
            "{topic}, and the gain will remain after controlling for sample size and study design.",
        ],
        "null": "{x} produces no difference in {y} compared with conventional approaches in {topic}.",
        "iv": "use of {x} versus a conventional approach",
        "dv": "{y}",
        "test": "Run {x} and a conventional baseline on the same data splits across at least two "
                "datasets or settings; compare {y} with cross-validation and a significance test "
                "on the difference.",
    },
    "factor_outcome": {
        "text": [
            "{x} will be significantly associated with {y} in {topic}, and the association will "
            "remain after adjusting for baseline differences between participants or settings.",
            "Differences in {x} will be associated with measurable differences in {y} in "
            "{topic}, independent of baseline characteristics.",
        ],
        "null": "There is no association between {x} and {y} in {topic}.",
        "iv": "{x}",
        "dv": "{y}",
        "test": "Measure {x} and {y} in a sample drawn from {topic} and fit a regression with {x} as "
                "the predictor and baseline covariates; report the coefficient with its confidence "
                "interval.",
    },
    "factor_context": {
        "text": [
            "The association between {x} and {m} in {topic} will differ for {y} from the pattern "
            "reported in existing studies, which pool settings together.",
            "In {topic}, the way {x} relates to {m} among {y} will differ from the general "
            "pattern studied so far, so existing findings cannot be assumed to transfer to {y}.",
        ],
        "null": "The association between {x} and {m} in {topic} does not differ between {y} and other settings.",
        "iv": "{x}, compared between {y} and a reference setting",
        "dv": "{m}",
        "test": "Collect comparable data from {y} and from a reference setting, then test the "
                "{x} x setting interaction in a regression of {m}.",
    },
    "method_factor": {
        "text": [
            "Adding {y} as an input to {x} will improve {m} in {topic} compared with {x} "
            "without {y}.",
            "In {topic}, {x} with {y} included will achieve better {m} than {x} without {y}, "
            "because the retrieved studies do not model {y} explicitly.",
        ],
        "null": "Adding {y} to {x} does not change {m} in {topic}.",
        "iv": "inclusion of {y} in {x} (with versus without)",
        "dv": "{m}",
        "test": "Build two versions of {x}, with and without {y}; compare {m} on identical "
                "evaluation data with a paired test and report the effect size.",
    },
    "outcome_context": {
        "text": [
            "{x} will differ significantly across {y} in {topic}, and the difference will persist "
            "after adjusting for baseline characteristics.",
            "In {topic}, {x} will vary systematically between {y}, a difference that existing "
            "studies obscure by pooling all settings.",
        ],
        "null": "There is no difference in {x} across {y} in {topic}.",
        "iv": "{y}",
        "dv": "{x}",
        "test": "Compare {x} between {y} and a reference group using data from {topic}; apply a "
                "group-comparison test (t-test, ANOVA or non-parametric equivalent) and adjust for covariates.",
    },
    "factor_factor": {
        "text": [
            "{x} will be significantly associated with {y} in {topic}, and the association will "
            "remain after adjusting for baseline differences between participants or settings.",
            "Differences in {x} will be accompanied by measurable differences in {y} in {topic}, "
            "independent of baseline characteristics.",
        ],
        "null": "There is no association between {x} and {y} in {topic}.",
        "iv": "{x}",
        "dv": "{y}",
        "test": "Measure {x} and {y} in a sample drawn from {topic}; regress {y} on {x} with baseline "
                "covariates and report the coefficient with its confidence interval.",
    },
    "method_method": {
        "text": [
            "A combined {x} and {y} approach will achieve better {m} in {topic} than either "
            "{x} or {y} used alone.",
            "In {topic}, combining {x} with {y} will improve {m} beyond what either achieves "
            "alone, because the retrieved studies evaluate them separately.",
        ],
        "null": "A combined {x} and {y} approach does not differ from the better of the two alone in {m} in {topic}.",
        "iv": "{x}, {y}, or their combination",
        "dv": "{m}",
        "test": "Benchmark {x}, {y} and a combined approach on one shared dataset with identical "
                "splits; compare {m} with a paired significance test.",
    },
    "context_context": {
        "text": [
            "{m} in {topic} will differ significantly between {x} and {y}, and a model or finding "
            "established in one setting will transfer poorly to the other.",
            "Findings on {topic} obtained in {x} will not transfer to {y} without recalibration, "
            "with {m} differing between the two.",
        ],
        "null": "{m} in {topic} does not differ between {x} and {y}.",
        "iv": "setting ({x} versus {y})",
        "dv": "{m}",
        "test": "Apply the same instrument or model to samples from {x} and {y}; compare {m} and "
                "test whether a model fitted on one setting predicts the other.",
    },
    "outcome_outcome": {
        "text": [
            "{x} and {y} will be significantly correlated in {topic}, and the strength of the "
            "correlation will differ across settings.",
            "In {topic}, changes in {x} will be associated with changes in {y}, a relationship "
            "that existing studies report only separately.",
        ],
        "null": "{x} and {y} are not associated in {topic}.",
        "iv": "{x}",
        "dv": "{y}",
        "test": "Measure {x} and {y} together in one sample from {topic}; estimate their correlation "
                "or regression relationship with a confidence interval.",
    },
}


# Templates for the gap kinds found by the domain analysis. Extra placeholders:
# {tctx} the topic's own setting ("in India", "among elderly in India"),
# {paper} short title of the single study, {mod} a moderating factor, {med} a mediator.
KIND_TEMPLATES = {
    "context_transfer": {
        "text": [
            "{x} will be significantly associated with {y} {tctx}, in line with the relationship "
            "reported in other settings but not yet tested {tctx} in the retrieved studies.",
            "The relationship between {x} and {y} reported in earlier studies will also be "
            "observed {tctx}, with a comparable direction and strength.",
        ],
        "null": "{tctx_cap}, there is no association between {x} and {y}.",
        "iv": "{x}",
        "dv": "{y}",
        "test": "Measure {x} and {y} in a sample drawn {tctx}; regress {y} on {x} with baseline "
                "covariates and compare the coefficient with values reported in earlier studies.",
        "plain": "Earlier studies link {x} to {y}, mostly in other settings. This hypothesis asks "
                 "whether the same link holds {tctx}.",
    },
    "under_evidenced": {
        "text": [
            "The relationship between {x} and {y} reported in \"{paper}\" will be reproduced in "
            "independent samples within {topic}, with a comparable direction and effect size.",
            "Independent samples within {topic} will show the same relationship between {x} and "
            "{y} that a single earlier study reported, with a comparable effect size.",
        ],
        "null": "The relationship between {x} and {y} is not reproduced in independent samples within {topic}.",
        "iv": "{x}",
        "dv": "{y}",
        "test": "Repeat the analysis of \"{paper}\" on an independent sample or dataset from {topic}; "
                "compare direction and effect size and check whether the confidence intervals overlap.",
        "plain": "Only one retrieved study reports a link between {x} and {y}. This hypothesis asks "
                 "whether that link can be reproduced independently.",
    },
    "conflict": {
        "text": [
            "The effect of {x} on {y} in {topic} will depend on {mod}: retrieved studies report "
            "different results, and the difference will be explained by {mod}.",
            "{x} will be related to {y} in {topic} only under certain values of {mod}, which "
            "would reconcile the inconsistent results in the retrieved studies.",
        ],
        "null": "{mod} does not change the relationship between {x} and {y} in {topic}.",
        "iv": "{x}, with {mod} as a moderator",
        "dv": "{y}",
        "test": "Fit a regression of {y} on {x}, {mod} and the {x} x {mod} interaction; the "
                "hypothesis is supported if the interaction is significant.",
        "plain": "Studies disagree about whether {x} affects {y}. This hypothesis proposes that "
                 "{mod} explains the disagreement.",
    },
    "bridge": {
        "text": [
            "{x} will be associated with {y} in {topic} through {med}: the retrieved studies link "
            "{x} to {med} and {med} to {y} but do not test the full pathway.",
            "The association between {x} and {y} in {topic} will be partly explained by {med}.",
        ],
        "null": "{med} does not mediate the relationship between {x} and {y} in {topic}.",
        "iv": "{x}",
        "dv": "{y}, with {med} as a mediator",
        "test": "Fit a mediation model ({x} -> {med} -> {y}); test the indirect effect with a "
                "bootstrap confidence interval.",
        "plain": "Studies link {x} to {med} and {med} to {y}, but nobody has tested the whole chain. "
                 "This hypothesis tests whether {med} connects them.",
    },
}

_PLAIN_EXPLICIT = ("The authors of a retrieved paper say this area is under-studied. This hypothesis "
                   "states a specific, testable relationship between {x} and {y}.")


def _pair_rule(type_a, type_b):
    """Returns (rule_name, swap). swap=True means the second concept fills {x}."""
    ta, tb = sorted([type_a, type_b], key=lambda t: _TYPE_ORDER[t])
    swap = _TYPE_ORDER[type_a] > _TYPE_ORDER[type_b]
    names = {
        ("METHOD", "FACTOR"): "method_factor",
        ("METHOD", "OUTCOME"): "method_outcome",
        ("METHOD", "CONTEXT"): "method_context",
        ("FACTOR", "OUTCOME"): "factor_outcome",
        ("FACTOR", "CONTEXT"): "factor_context",
        ("OUTCOME", "CONTEXT"): "outcome_context",
        ("METHOD", "METHOD"): "method_method",
        ("FACTOR", "FACTOR"): "factor_factor",
        ("OUTCOME", "OUTCOME"): "outcome_outcome",
        ("CONTEXT", "CONTEXT"): "context_context",
    }
    return names[(ta, tb)], swap


# ---------------------------------------------------------------------------
# small text helpers
# ---------------------------------------------------------------------------
_TOKEN_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9\-/]*(?:'s)?|[^\sA-Za-z0-9]")
_SENT_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z\"'(\[])")


def _fold(word):
    """Light plural folding so 'users' and 'user' count as one word."""
    w = word.lower().strip("-")
    if len(w) > 4 and w.endswith("ies"):
        return w[:-3] + "y"
    if len(w) > 3 and w.endswith("s") and not w.endswith(("ss", "us", "is", "as", "os")):
        return w[:-1]
    return w


def _split_sentences(text):
    text = (text or "").replace("’", "'").replace("“", '"').replace("”", '"')
    # abstracts scraped from OpenAlex sometimes glue sentences: "scams.In India"
    text = re.sub(r"([a-z])\.([A-Z])", r"\1. \2", text)
    text = re.sub(r"^\s*abstract\s*[:\-]\s*", "", text, flags=re.IGNORECASE)
    parts = _SENT_SPLIT.split(text.strip())
    return [p.strip() for p in parts if len(p.strip()) > 20]


def _protect_phrases(sentence):
    out = sentence
    for alias, canonical in _ALIASES.items():
        out = re.sub(re.escape(alias), canonical, out, flags=re.IGNORECASE)
    for pattern, repl in PHRASE_PROTECT.items():
        flags = 0 if pattern.startswith(r"\b") and pattern[2:4].isupper() else re.IGNORECASE
        out = re.sub(pattern, repl, out, flags=flags)
    return out


def _restore_display(text):
    return " ".join(PROTECT_DISPLAY.get(w, w) for w in text.split())


def _is_boundary(surface, low):
    if not surface[0].isalpha():
        return True                      # punctuation or a number
    if "based" in low or low.endswith(("-explored", "-researched", "-studied", "-art")):
        return True                      # "learning-based", "under-explored", "state-of-the-art"
    if any(ch.isdigit() for ch in surface):
        return True
    if low in FUNCTION_WORDS or low in VERB_FORMS:
        return True
    if len(low) < 2:
        return True
    if low.endswith("ly") and len(low) > 4 and low not in _LY_EXCEPTIONS:
        return True
    return False


def _topic_word_set(topic):
    """Folded words of the topic, plus abbreviations whose spelled-out form
    is fully contained in the topic (topic 'Machine Learning ...' -> 'ml')."""
    topic_lower = topic.lower()
    words = {_fold(w) for w in re.findall(r"[a-z][a-z\-]+", topic_lower)}
    for abbrev, expansion in COMMON_ABBREVIATIONS.items():
        if all(w in topic_lower for w in expansion.split()):
            words.add(abbrev)
    return words


def _stable_rng(*parts):
    digest = hashlib.md5("|".join(parts).encode("utf-8")).hexdigest()
    return random.Random(int(digest[:12], 16))


def _truncate(text, limit=230):
    text = " ".join(text.split())
    if len(text) <= limit:
        return text
    cut = text[:limit].rsplit(" ", 1)[0]
    return cut.rstrip(",;:") + " ..."


# ---------------------------------------------------------------------------
# step 1: concepts
# ---------------------------------------------------------------------------
def _sentence_chunks(sentence):
    """Cuts a sentence into runs of content words. Returns a list of chunks;
    each chunk is a list of (display, folded_lower, is_proper) tuples."""
    sentence = _protect_phrases(sentence)
    tokens = [m.group(0) for m in _TOKEN_RE.finditer(sentence)]
    # title-case lines ("Ethical AI & Responsible Innovation") would make every
    # word look like a proper noun, so capitalisation is only trusted otherwise.
    alpha = [t for t in tokens if t[0].isalpha()]
    capitalised = sum(1 for t in alpha if t[0].isupper())
    trust_caps = alpha and (capitalised / len(alpha)) < 0.5

    chunks, current = [], []
    prev_is_sentence_start = True
    for tok in tokens:
        surface = tok[:-2] if tok.endswith("'s") else tok
        low = surface.lower().strip("-/")
        boundary = _is_boundary(surface, low)
        if boundary:
            if current:
                chunks.append(current)
                current = []
        else:
            is_acronym = surface.isupper() and 2 <= len(surface) <= 6
            is_proper = (trust_caps and not prev_is_sentence_start and surface[0].isupper()
                         and surface[1:].islower() and low not in FUNCTION_WORDS)
            if is_acronym:
                display = surface
            elif is_proper:
                display = surface
            else:
                display = low
            current.append((display, low, is_proper))
        prev_is_sentence_start = False
    if current:
        chunks.append(current)
    return chunks


def _ngrams_from_chunk(chunk, max_len=4):
    """All contiguous n-grams (1..max_len) of a chunk that are acceptable
    concept candidates. Yields (key, display, is_proper)."""
    for i in range(len(chunk)):
        for j in range(i + 1, min(len(chunk), i + max_len) + 1):
            gram = chunk[i:j]
            lows = [g[1] for g in gram]
            folded = [_fold(l) for l in lows]
            if lows[0] in EDGE_WORDS or lows[-1] in EDGE_WORDS:
                continue
            if folded[0] in EDGE_WORDS or folded[-1] in EDGE_WORDS:
                continue
            if any(l in META_WORDS or f in META_WORDS for l, f in zip(lows, folded)):
                continue
            if any(len(l) < 3 and not g[0].isupper() for l, g in zip(lows, gram)):
                continue
            if len(gram) > 1 and lows[-1].endswith("ed") and lows[-1] not in _ED_NOUNS:
                continue                      # "everyday AI unveiled", "guidelines meant"
            proper = any(g[2] for g in gram)
            key = tuple(folded)
            if len(gram) == 1 and lows[0] in PROTECTED_TOKENS:
                yield key, _restore_display(" ".join(g[0] for g in gram)), False
                continue
            if len(gram) == 1:
                low, fold = lows[0], folded[0]
                is_acronym = gram[0][0].isupper() and len(gram[0][0]) >= 2
                if low in GENERIC_SINGLE or fold in GENERIC_SINGLE:
                    continue
                if len(low) < 5 and not (is_acronym or proper):
                    continue
            key = tuple(folded)
            display = _restore_display(" ".join(g[0] for g in gram))
            yield key, display, proper


def _classify(display_tokens, proper):
    joined = "-".join(t.lower() for t in display_tokens)
    if joined in PROTECTED_METHODS:
        return "METHOD"
    if joined in PROTECTED_OUTCOMES:
        return "OUTCOME"
    folded = [_fold(t.lower()) for t in display_tokens]
    head = folded[-1]
    if proper and len(display_tokens) == 1:
        return "CONTEXT"                 # a lone proper noun is treated as a place / setting
    if head in _CONTEXT_HEADS:
        return "CONTEXT"
    if head in _OUTCOME_HEADS:
        return "OUTCOME"
    if head in _METHOD_ANY or any(f in _METHOD_ANY for f in folded):
        return "METHOD"
    return "FACTOR"


class _Corpus:
    """Concept inventory + co-occurrence facts for one paper set."""

    def __init__(self, papers, topic, low_coverage_titles=()):
        self.papers = papers
        self.topic = topic
        self.topic_words = _topic_word_set(topic)
        self.n = len(papers)
        self.concepts = {}                      # key -> dict
        self.sentence_keys = {}                 # (paper_idx, sent_idx) -> set(keys)
        self.sentences = {}                     # (paper_idx, sent_idx) -> text
        self.raw_text = " ".join((p.get("abstract") or "") for p in papers)
        self.paper_words = [
            {_fold(w) for w in re.findall(r"[a-z][a-z\-]+", ((p.get("title") or "") + " " +
                                                            (p.get("abstract") or "")).lower())}
            for p in papers
        ]
        self._build(set(low_coverage_titles))

    # -- build -----------------------------------------------------------
    def _build(self, low_coverage_titles):
        surface_counts = defaultdict(Counter)
        papers_of = defaultdict(set)
        title_papers = defaultdict(set)
        proper_votes = defaultdict(int)
        token_total = Counter()      # how often a word occurs in a content-word run ...
        token_final = Counter()      # ... and how often it ENDS that run (nouns do; adjectives rarely)

        for pi, paper in enumerate(self.papers):
            title = paper.get("title") or ""
            for field, text in (("title", title), ("abstract", paper.get("abstract") or "")):
                sents = [title] if field == "title" else _split_sentences(text)
                for si, sent in enumerate(sents):
                    seen_here = set()
                    for chunk in _sentence_chunks(sent):
                        for ci, tok in enumerate(chunk):
                            token_total[_fold(tok[1])] += 1
                            if ci == len(chunk) - 1:
                                token_final[_fold(tok[1])] += 1
                        for key, display, proper in _ngrams_from_chunk(chunk):
                            if self._is_topic_echo(key):
                                continue
                            surface_counts[key][display] += 1
                            papers_of[key].add(pi)
                            if field == "title":
                                title_papers[key].add(pi)
                            if proper:
                                proper_votes[key] += 1
                            seen_here.add(key)
                    if field == "abstract":
                        self.sentence_keys[(pi, si)] = seen_here
                        self.sentences[(pi, si)] = sent

        low_cov_idx = {pi for pi, p in enumerate(self.papers) if p.get("title") in low_coverage_titles}
        lowercase_words = {_fold(w) for w in re.findall(r"\b[a-z][a-z\-]{2,}\b", self.raw_text)}

        raw = {}
        for key, papers_set in papers_of.items():
            display = surface_counts[key].most_common(1)[0][0]
            tokens = display.split()
            proper = proper_votes[key] > 0 and all(
                t[0].isupper() or t.lower() in FUNCTION_WORDS for t in tokens)
            if proper and len(key) == 1 and key[0] in lowercase_words:
                proper = False           # "Evaluation" is a common word that happened to be capitalised
            if len(key) == 1 and proper and len(papers_set) < 2:
                continue                 # a one-paper capitalised word is too likely a stray title word
            if len(key) == 1 and not proper and not (display.isupper() and len(display) >= 2):
                if _classify(tokens, False) == "FACTOR" and not key[0].endswith(_NOUN_SUFFIXES):
                    continue             # no sign that this lone word is a subject noun
                # A lone word is only a concept if it behaves like a NOUN: it
                # mostly ends its phrase ("... awareness"), instead of sitting
                # in front of another word ("digital literacy", "responsible AI").
                total = token_total[key[0]]
                if total == 0 or token_final[key[0]] / total < 0.55:
                    continue
            ctype = _classify(tokens, proper)
            df = len(papers_set)
            n_tok = len(key)
            score = df * (1 + 0.6 * (n_tok - 1))
            if n_tok == 1:
                score *= 0.6
            score += 0.5 * len(title_papers[key])
            if papers_set and papers_set <= low_cov_idx:
                score += 1.0                         # appears only in thinly covered themes
            raw[key] = {
                "key": key, "display": display, "type": ctype, "df": df,
                "papers": papers_set, "score": score, "proper": proper,
            }

        # Drop a shorter phrase that mostly lives inside a longer one.
        keys_by_len = sorted(raw, key=len, reverse=True)
        dominated = set()
        for long_key in keys_by_len:
            if raw[long_key]["df"] < 2:
                continue
            for short_key in raw:
                if len(short_key) >= len(long_key) or short_key in dominated:
                    continue
                if _is_subsequence(short_key, long_key) and \
                        raw[long_key]["df"] >= 0.6 * raw[short_key]["df"]:
                    dominated.add(short_key)

        self.concepts = {k: v for k, v in raw.items() if k not in dominated}

    def _is_topic_echo(self, key):
        """True if a phrase just restates the research topic: every word is a
        topic word, or what is left after removing topic words is generic
        (e.g. topic 'machine learning ...' vs the phrase 'machine learning algorithms')."""
        words = set(key)
        if words <= self.topic_words:
            return True
        rest = words - self.topic_words
        generic = {_fold(w) for w in GENERIC_SINGLE | EDGE_WORDS} | {"algorithm", "technique"}
        return bool(words & self.topic_words) and rest <= generic

    # -- queries ---------------------------------------------------------
    def inventory(self, min_df=2, limit=60):
        items = [c for c in self.concepts.values()
                 if c["df"] >= min_df or (c["proper"] and c["df"] >= 1)]
        items.sort(key=lambda c: (-c["score"], c["display"]))
        return items[:limit]

    def cooccurrence(self, a, b):
        return len(a["papers"] & b["papers"])

    def concepts_in_sentence(self, pi, si):
        keys = self.sentence_keys.get((pi, si), set())
        return [self.concepts[k] for k in keys if k in self.concepts]


def _is_subsequence(short, long):
    """True if `short` appears as a contiguous run inside `long`."""
    n = len(short)
    return any(long[i:i + n] == short for i in range(len(long) - n + 1))


# ---------------------------------------------------------------------------
# step 2: gaps
# ---------------------------------------------------------------------------
def _find_explicit_gaps(corpus):
    """Sentences where the authors themselves flag a limitation or an
    under-studied area. Returns a list of dicts."""
    found = []
    for (pi, si), sent in corpus.sentences.items():
        if not (45 <= len(sent) <= 420):
            continue
        if re.search(r"\bp\s*[<=>]|=\s*\d", sent):           # statistics, not a gap statement
            continue
        hits = [(w, m) for w, m in ((w, p.search(sent)) for w, p in _GAP_PATTERNS) if m]
        if hits:
            weight, match = max(hits, key=lambda h: h[0])
            found.append({"paper_idx": pi, "sent_idx": si, "sentence": sent, "weight": weight,
                          "trigger_pos": (match.start() + match.end()) // 2})
    return found


def _is_weak_single(c):
    """A lone ordinary word is a shakier variable than a multi-word phrase."""
    acronym = c["display"].isupper() and len(c["display"]) >= 2
    return len(c["key"]) == 1 and " " not in c["display"] and not acronym


def _complementary(a, b):
    return frozenset((a["type"], b["type"])) in _COMPLEMENTARY


def _wset(c):
    """Words of a concept, looking inside protected multi-word terms."""
    return {_fold(w) for t in c["key"] for w in t.split("-") if w and w not in FUNCTION_WORDS}


def _disjoint(a, b):
    return not (_wset(a) & _wset(b))


# ---------------------------------------------------------------------------
# step 3: write hypotheses
# ---------------------------------------------------------------------------
def _fill(template, x, y, topic, m=""):
    text = template.format(x=x, y=y, topic=topic, m=m)
    return text[0].upper() + text[1:] if text else text


def _role_text(concept, in_outcome_slot):
    """How a concept reads inside a sentence. A task such as 'crop yield
    prediction' reads naturally as 'accuracy of crop yield prediction' when it
    is the thing being measured."""
    head = concept["key"][-1]
    if in_outcome_slot and head in _TASK_HEADS:
        return "accuracy of " + concept["display"]
    return concept["display"]


_OUTCOME_SLOT = {
    "method_outcome": "y", "factor_outcome": "y", "outcome_context": "x",
    "outcome_outcome": "both",
}


def _topic_phrase(topic, corpus):
    """Lower-cases the first word of the topic for use mid-sentence, unless the
    word is a proper noun or acronym (it never appears in lower case in the papers)."""
    words = topic.split()
    content = [w for w in words if w.lower() not in FUNCTION_WORDS]
    if len(content) > 1 and all(w[0].isupper() for w in content[1:]):
        # Title Case topic: lower-case everything except acronyms
        return " ".join(w if (w.isupper() and len(w) > 1) else w.lower() for w in words)
    first = words[0] if words else ""
    if len(first) > 1 and first[0].isupper() and first[1:].islower():
        if re.search(r"\b" + re.escape(first.lower()) + r"\b", corpus.raw_text):
            return first.lower() + topic[len(first):]
    return topic


_FINDING_CUES = re.compile(
    r"\b(found|find|show(?:s|ed|n)?|demonstrat\w+|improv\w+|reduc\w+|increas\w+|outperform\w*|"
    r"achiev\w+|associated|significant\w*|correlat\w+|predict\w+|result(?:s|ed)? in|indicat\w+|"
    r"reveal\w*|evidence)\b", re.IGNORECASE)


def _default_measure(topic_words):
    task_words = {"prediction", "detection", "classification", "segmentation", "recognition",
                  "forecasting", "estimation", "learning", "neural", "network", "model"}
    return "predictive performance" if topic_words & task_words else "outcomes"


def _pick_measure(corpus, x_c, y_c):
    """A concrete, measurable outcome taken from the papers (e.g. 'mean
    absolute error', 'fraud'), preferring one that co-occurs with x or y."""
    used = set(x_c["key"]) | set(y_c["key"])
    best, best_score = None, 0.0
    for c in corpus.concepts.values():
        if c["type"] != "OUTCOME" or c["df"] < 2 or set(c["key"]) & used:
            continue
        if _is_weak_single(c) and c["df"] < 3:
            continue
        link = len(c["papers"] & (x_c["papers"] | y_c["papers"]))
        s = 2 * link + 0.3 * c["score"]
        if s > best_score:
            best, best_score = c, s
    return best


_MEASURE_RULES = {"method_outcome", "factor_outcome", "outcome_context", "outcome_outcome"}


# ---------------------------------------------------------------------------
# step 2 (new): understand the domain, then find gaps in what the papers report
# ---------------------------------------------------------------------------
_TOPIC_STOP = {"using", "based", "approach", "analysis", "method", "methods", "study", "system",
               "systems", "technique", "techniques", "model", "models", "review", "overview"}
_CONTEXT_MODIFIERS = {"elderly", "older", "rural", "urban", "young", "senior", "low-income",
                      "developing", "remote"}
_SYNONYM_STEMS = {"elder": {"elder", "older", "senior", "aged", "aging", "ageing"},
                  "rural": {"rural", "village"}, "urban": {"urban", "city", "cities"}}

# Minimum share of the topic's vocabulary a paper must contain for the claims it
# makes to count as being about this topic (and for its concepts to count as core).
CORE_COVERAGE = 0.4
_POPULATION_WORDS = {_f(w) for w in (
    "elderly", "older", "senior", "farmers", "students", "women", "men", "children", "youth",
    "users", "patients", "workers", "employees", "consumers", "adults", "citizens", "teachers",
    "learners", "professionals", "customers", "people", "residents")}

_FINDING_CUES = re.compile(
    r"\b(found|find|show(?:s|ed|n)?|demonstrat\w+|improv\w+|reduc\w+|increas\w+|outperform\w*|"
    r"achiev\w+|associated|significant\w*|correlat\w+|predict\w+|result(?:s|ed)? in|indicat\w+|"
    r"reveal\w*|evidence|identif\w+|conclud\w+)\b", re.IGNORECASE)
_POSITIVE = re.compile(r"\b(improv\w+|outperform\w*|effective|benefit\w*|positive\w*|enhanc\w+)\b", re.I)
_NEGATIVE = re.compile(r"\b(limited|ineffective|fail\w*|no significant|not significant|no effect|"
                       r"worse|poor(?:ly)?|insufficient|inadequate)\b", re.I)


_LIST_CONNECTORS = re.compile(r"\b(and|or|as well as|such as|including|e\.g\.|namely|like|plus|versus|vs)\b|[,;()]",
                              re.IGNORECASE)
_RELATION_CUES = re.compile(
    r"\b(improv\w*|enhanc\w*|reduc\w*|increas\w*|decreas\w*|affect\w*|influenc\w*|impact\w*|"
    r"predict\w*|associat\w*|correlat\w*|lead\w*|led|caus\w*|enabl\w*|outperform\w*|depend\w*|"
    r"limit\w*|determin\w*|explain\w*|relat\w*|link\w*|shap\w*|driv\w*|drove|expos\w*|"
    r"mitigat\w*|prevent\w*|contribut\w*|undermin\w*|rely|relies|relied|reliant|"
    r"vulnerab\w*|threaten\w*|protect\w*|facilitat\w*|hinder\w*|boost\w*|strengthen\w*|"
    r"weaken\w*|result(?:s|ed|ing)? in)\b",
    re.IGNORECASE)


def _word_tokens(text):
    return re.findall(r"[a-z]+", text.lower())


def _stem_hit(tokens, stem):
    if len(stem) >= 5:
        return any(t.startswith(stem) for t in tokens)
    return stem in tokens


def _topic_stems(topic):
    stems = set()
    for w in _word_tokens(topic):
        if len(w) < 2 or w in FUNCTION_WORDS or w in _TOPIC_STOP:
            continue
        stems.add(w[:5] if len(w) > 5 else w)
    return stems


def _topic_context(topic):
    """The setting named inside the topic itself, e.g. 'among elderly in India'
    -> ('among', 'elderly in India'); 'in India' -> ('in', 'India'); None if the
    topic names no particular setting."""
    words = topic.split()
    content = [w for w in words if w.lower() not in FUNCTION_WORDS]
    title_case = len(content) > 1 and all(w[0].isupper() for w in content[1:])
    for m in re.finditer(r"\b(among|in|for|on|across|within)\b", topic, flags=re.IGNORECASE):
        tail = topic[m.end():].strip()
        if not tail:
            continue
        toks = tail.split()
        has_proper = (not title_case) and any(
            t[0].isupper() and t.lower() not in FUNCTION_WORDS for t in toks)
        has_head = any(_fold(t.lower()) in _CONTEXT_HEADS or t.lower() in _CONTEXT_MODIFIERS
                       for t in toks)
        if has_proper or has_head:
            first = _fold(toks[0].lower())
            people = first in _POPULATION_WORDS or toks[0].lower() in _CONTEXT_MODIFIERS
            return ("among" if (people or m.group(1).lower() == "among") else "in"), tail
    return None


class _Domain:
    """What the retrieved literature says about the topic: which concepts are
    central to it, how they are typed, and which relationships the papers
    actually report (two concepts in the same sentence of the same abstract)."""

    def __init__(self, corpus, topic):
        self.c = corpus
        self.topic = topic
        self.stems = _topic_stems(topic)
        self.paper_tokens = [set(_word_tokens((p.get("title") or "") + " " + (p.get("abstract") or "")))
                             for p in corpus.papers]
        self.refs_of = defaultdict(set)
        for ref, keys in corpus.sentence_keys.items():
            for k in keys:
                if k in corpus.concepts:
                    self.refs_of[k].add(ref)
        ctx = _topic_context(topic)
        self.ctx_prep, self.ctx_phrase = ctx if ctx else (None, None)
        self.ctx_groups, ctx_stems = [], set()
        if self.ctx_phrase:
            for w in _word_tokens(self.ctx_phrase):
                if w in FUNCTION_WORDS or len(w) < 3:
                    continue
                stem = w[:5] if len(w) > 5 else w
                ctx_stems.add(stem)
                self.ctx_groups.append(_SYNONYM_STEMS.get(stem, {stem}))
        self.ctx_text = f"{self.ctx_prep} {self.ctx_phrase}" if self.ctx_phrase else ""
        self.ctx_is_population = bool(self.ctx_phrase) and any(
            _fold(w) in _POPULATION_WORDS for w in _word_tokens(self.ctx_phrase))
        # Relevance is judged on the topic's DOMAIN words. The setting named in the
        # topic ("elderly", "India") is what a hypothesis may test, so a paper that
        # does not mention it is still on-topic - and that absence is the gap.
        self.domain_stems = (self.stems - ctx_stems) or self.stems
        self.paper_cov = [self._coverage(toks) for toks in self.paper_tokens]

    def _coverage(self, tokens):
        if not self.domain_stems:
            return 1.0
        toks = list(tokens)
        return sum(1 for s in self.domain_stems if _stem_hit(toks, s)) / len(self.domain_stems)

    # -- concepts ------------------------------------------------------------
    def concept_coverage(self, concept):
        covs = [self.paper_cov[pi] for pi in concept["papers"]]
        return sum(covs) / len(covs) if covs else 0.0

    def is_core(self, c):
        """A variable the literature on THIS topic is built around."""
        if c["df"] < 2:
            return False
        if _is_weak_single(c) and (c["df"] < 3 or c["proper"]):
            return False
        return self.concept_coverage(c) >= CORE_COVERAGE

    def is_gap_anchor(self, c):
        """Looser test for the concept an author names in a stated gap."""
        acronym = c["display"].isupper() and len(c["display"]) >= 2
        if len(c["key"]) == 1 and not acronym and c["df"] < 2:
            return False
        return self.concept_coverage(c) >= CORE_COVERAGE

    # -- relationships -------------------------------------------------------------
    def relation_refs(self, a, b):
        return sorted(self.refs_of[a["key"]] & self.refs_of[b["key"]])

    def states_relation(self, ref, a, b):
        """True if the sentence actually says something connects the two concepts
        (a relation verb between them), not merely lists them side by side."""
        sent = self.c.sentences[ref]
        spans = []
        for c in (a, b):
            pat = r"[-\s]+".join(re.escape(t) + r"(?:s|es)?" for t in c["key"])
            m = re.search(r"\b" + pat + r"\b", sent, flags=re.IGNORECASE)
            if not m:
                return False
            spans.append(m.span())
        (s1, e1), (s2, e2) = sorted(spans)
        if s2 < e1:                                   # one phrase overlaps the other
            return False
        between = sent[e1:s2]
        leftover = _LIST_CONNECTORS.sub(" ", between)
        if not re.search(r"[a-z]", leftover.lower()):
            return False                              # just "X, Y and Z" - a list
        window = sent[e1:min(len(sent), e2 + 40)]
        return bool(_RELATION_CUES.search(window))

    def claim_on_topic(self, ref):
        """A reported claim counts only if its paper is genuinely about the topic AND
        the sentence itself uses the topic's vocabulary."""
        if self.paper_cov[ref[0]] < CORE_COVERAGE:
            return False
        toks = _word_tokens(self.c.sentences[ref])
        return any(_stem_hit(toks, s) for s in self.domain_stems)

    def mentions_context(self, pi):
        if not self.ctx_groups:
            return True
        toks = self.paper_tokens[pi]
        return all(any(s in toks or any(t.startswith(s) for t in toks if len(s) >= 5) for s in grp)
                   for grp in self.ctx_groups)

    def relation_evidence(self, a, b, limit=2, refs=None):
        refs = refs if refs is not None else self.relation_refs(a, b)
        best = {}
        for ref in refs:
            sent = self.c.sentences[ref]
            if not (40 <= len(sent) <= 360) or not self.claim_on_topic(ref):
                continue
            if not self.states_relation(ref, a, b):
                continue
            score = (2 if _FINDING_CUES.search(sent) else 0) + self.paper_cov[ref[0]]
            if ref[0] not in best or score > best[ref[0]][0]:
                best[ref[0]] = (score, sent)
        ranked = sorted(best.items(), key=lambda kv: -kv[1][0])[:limit]
        return [{"concept": f"{a['display']} + {b['display']}",
                 "title": self.c.papers[pi].get("title"), "year": self.c.papers[pi].get("year"),
                 "sentence": _truncate(sent, 300)} for pi, (_, sent) in ranked]

    def summary(self, core, limit=6):
        by_type = {t: [] for t in TYPES}
        for c in core:
            if len(by_type[c["type"]]) < limit:
                by_type[c["type"]].append({"concept": c["display"], "papers": c["df"]})
        rels = []
        for a, b in itertools.combinations(core, 2):
            if not _disjoint(a, b):
                continue
            usable = [r for r in self.relation_refs(a, b) if self.claim_on_topic(r)]
            papers = {pi for pi, _ in usable}
            if usable and any(_FINDING_CUES.search(self.c.sentences[r]) for r in usable):
                rels.append({"between": [a["display"], b["display"]], "papers": len(papers)})
        rels.sort(key=lambda r: -r["papers"])
        return {
            "topic_vocabulary": sorted(self.domain_stems),
            "setting_named_in_topic": self.ctx_text or None,
            "core_concepts": {t.lower(): v for t, v in by_type.items()},
            "relationships_reported": rels[:limit],
        }


def _core_concepts(domain, limit=40):
    core = [c for c in domain.c.concepts.values() if domain.is_core(c)]
    core.sort(key=lambda c: (-c["score"], c["display"]))
    return core[:limit]


def _order_by_appearance(domain, a, b, refs):
    """Keeps the order the papers use ('X ... Y') when the two concepts are the same type."""
    for ref in refs:
        low = domain.c.sentences[ref].lower()
        pa, pb = low.find(a["display"].lower()), low.find(b["display"].lower())
        if pa >= 0 and pb >= 0:
            return (a, b) if pa <= pb else (b, a)
    return a, b


def _gap_seeds(domain, core):
    """Gaps that the literature itself exposes. Every seed is built from two
    concepts the papers actually relate to each other - never from two concepts
    merely picked because they never appear together."""
    corpus = domain.c
    seeds, ctx = [], domain.ctx_text
    base = {"context_transfer": 4.5, "conflict": 4.0, "under_evidenced": 3.0}

    # (1) relationships reported by the papers but not yet established for this topic
    for a, b in itertools.combinations(core, 2):
        if not _disjoint(a, b):
            continue
        if _is_weak_single(a) or _is_weak_single(b):
            continue                        # a lone ordinary word is too vague to anchor a claim
        usable = [r for r in domain.relation_refs(a, b)
                  if domain.claim_on_topic(r) and domain.states_relation(r, a, b)]
        if not usable:
            continue
        findings = [r for r in usable if _FINDING_CUES.search(corpus.sentences[r])]
        if not findings:
            continue                        # merely mentioned together, no reported result
        papers = {pi for pi, _ in usable}
        kind, extra = None, {}
        in_ctx = [pi for pi in papers if domain.mentions_context(pi)]
        if domain.ctx_is_population and "METHOD" in (a["type"], b["type"]):
            in_ctx = None                   # e.g. "AI -> threat detection" says nothing about elderly people
        if ctx and in_ctx is not None and len(in_ctx) / len(papers) <= 0.5:
            kind, extra = "context_transfer", {"ctx_papers": len(in_ctx), "n_papers": len(papers)}
        elif len(papers) >= 2 and not (ctx and in_ctx is not None and len(in_ctx) / len(papers) <= 0.5):
            pos = {pi for pi, si in findings if _POSITIVE.search(corpus.sentences[(pi, si)])}
            neg = {pi for pi, si in findings if _NEGATIVE.search(corpus.sentences[(pi, si)])}
            if pos and neg and pos != neg:
                mods = Counter()
                for ref in usable:
                    for k in corpus.sentence_keys.get(ref, ()):
                        m = corpus.concepts.get(k)
                        if m and m["type"] in ("FACTOR", "CONTEXT") and _disjoint(m, a) \
                                and _disjoint(m, b) and domain.is_core(m):
                            mods[k] += 1
                if mods:
                    kind, extra = "conflict", {"moderator": corpus.concepts[mods.most_common(1)[0][0]]}
        elif len(papers) == 1 and _complementary(a, b):
            kind = "under_evidenced"
        if kind is None:
            continue                        # well-established relationship: not a gap
        a2, b2 = _order_by_appearance(domain, a, b, usable)
        score = (base[kind] + 0.5 * min(len(papers), 4) + 0.05 * (a["score"] + b["score"])
                 + (1.0 if _complementary(a, b) else 0.0))
        seeds.append({"kind": kind, "a": a2, "b": b2, "score": score, "refs": usable, **extra})

    # (2) gaps the authors state outright. Both variables must be tied together by the
    # text itself: either named in the gap sentence with a stated relationship, or
    # linked by another on-topic sentence that states one.
    for gap in _find_explicit_gaps(corpus):
        pi, si = gap["paper_idx"], gap["sent_idx"]
        if domain.paper_cov[pi] < CORE_COVERAGE:
            continue
        in_sentence = [c for c in corpus.concepts_in_sentence(pi, si)
                       if domain.is_gap_anchor(c) and not _is_weak_single(c)
                       and (domain.is_core(c) or any(_stem_hit(list(c["key"]), s) for s in domain.domain_stems))]
        if not in_sentence:
            continue
        lowered = gap["sentence"].lower()

        def distance(c):
            pos = lowered.find(c["display"].lower())
            return abs(pos - gap["trigger_pos"]) if pos >= 0 else 10_000

        in_sentence.sort(key=lambda c: (distance(c), -c["score"]))
        anchor, partner, refs = in_sentence[0], None, None
        for cand in in_sentence[1:]:
            if _disjoint(anchor, cand) and domain.states_relation((pi, si), anchor, cand):
                partner, refs = cand, [(pi, si)]
                break
        if partner is None and gap["weight"] > 2.5:       # generic "future work" lines must name both
            linked = []
            for c in core:
                if c["key"] == anchor["key"] or not _disjoint(anchor, c) or _is_weak_single(c):
                    continue
                rr = [r for r in domain.relation_refs(anchor, c)
                      if domain.claim_on_topic(r) and domain.states_relation(r, anchor, c)]
                if rr:
                    linked.append((c, rr))
            linked.sort(key=lambda t: (-_complementary(anchor, t[0]), -t[0]["score"]))
            if linked:
                partner, refs = linked[0]
        if partner is None:
            continue
        a2, b2 = _order_by_appearance(domain, anchor, partner, refs)
        seeds.append({"kind": "explicit_gap", "a": a2, "b": b2,
                      "score": gap["weight"] + 0.3 * anchor["score"] + 0.2 * partner["score"],
                      "refs": refs, "gap_paper": corpus.papers[pi], "gap_sentence": gap["sentence"]})

    # (3) lowest-confidence tier: two core concepts linked only through a third
    direct = {frozenset((a["key"], b["key"])) for a, b in itertools.combinations(core, 2)
              if domain.relation_refs(a, b)}
    core = [c for c in core if not _is_weak_single(c)]
    for a, b in itertools.combinations(core[:25], 2):
        if not _disjoint(a, b) or frozenset((a["key"], b["key"])) in direct or not _complementary(a, b):
            continue
        for m in core[:25]:
            if m["key"] in (a["key"], b["key"]) or not (_disjoint(m, a) and _disjoint(m, b)):
                continue
            ra = [r for r in domain.relation_refs(a, m) if domain.claim_on_topic(r)
                  and domain.states_relation(r, a, m) and _FINDING_CUES.search(corpus.sentences[r])]
            rb = [r for r in domain.relation_refs(m, b) if domain.claim_on_topic(r)
                  and domain.states_relation(r, m, b) and _FINDING_CUES.search(corpus.sentences[r])]
            if ra and rb:
                seeds.append({"kind": "bridge", "a": a, "b": b, "mediator": m, "refs": ra + rb,
                              "score": 2.0 + 0.05 * (a["score"] + b["score"]),
                              "bridge_refs": (ra, rb)})
                break
    return seeds


# ---------------------------------------------------------------------------
# step 3 (new): write the hypothesis and run the checks
# ---------------------------------------------------------------------------
_GAP_STRENGTH = {"explicit_gap": 1.0, "context_transfer": 0.9, "conflict": 0.9,
                 "under_evidenced": 0.7, "bridge": 0.5}
_GAP_TEXT = {
    "explicit_gap": "gap stated by the authors of a retrieved paper",
    "context_transfer": "relationship reported in the literature but not yet tested in this topic's setting",
    "conflict": "retrieved studies report conflicting results for the same relationship",
    "under_evidenced": "relationship reported by only one retrieved study",
    "bridge": "two concepts linked in the literature only through a third (indirect evidence)",
}
_MEASURE_RULES = {"method_outcome", "factor_outcome", "outcome_context", "outcome_outcome"}


def _short(title, limit=80):
    title = " ".join((title or "").split())
    return title if len(title) <= limit else title[:limit].rsplit(" ", 1)[0] + " ..."


def _quality(domain, seed, x_c, y_c, measure_kind, evidence):
    kind = seed["kind"]
    ev_papers = {e["title"] for e in evidence}
    paper_idx = {pi for pi, _ in seed["refs"]}
    relevance = round(sum(domain.paper_cov[pi] for pi in paper_idx) / len(paper_idx), 2) if paper_idx else 0.0
    testability = {"outcome": 1.0, "construct": 0.8, "fallback": 0.6}[measure_kind]
    gap = _GAP_STRENGTH[kind]
    support = 1.0 if len(ev_papers) >= 2 else (0.6 if ev_papers else 0.0)
    validity = round(0.25 * relevance + 0.25 * testability + 0.25 * gap + 0.25 * support, 2)
    if validity >= 0.8 and measure_kind == "outcome":
        label = "well supported by the retrieved literature"
    elif validity >= 0.6:
        label = "partly supported - refine before use"
    else:
        label = "weak - review before use"

    flags = []
    for c in (x_c, y_c):
        if _is_weak_single(c):
            flags.append(f"'{c['display']}' is a single common word; check it is a real variable here.")
    if measure_kind == "construct":
        flags.append(f"Define how '{y_c['display']}' will be measured (scale, instrument or dataset field).")
    if measure_kind == "fallback":
        flags.append("No concrete outcome measure was found in the papers; choose and define one before testing.")
    if kind == "under_evidenced":
        flags.append("Only one retrieved study supports this relationship; read it critically before building on it.")
    if kind == "bridge":
        flags.append("Indirect evidence only (A-to-C and C-to-B are reported, A-to-B is not); lower confidence.")
    if kind == "context_transfer":
        flags.append(f"'Not tested {domain.ctx_text}' is judged against the {domain.c.n} retrieved papers only; "
                     "confirm with a wider search.")
    flags.append("Originality is judged only against the retrieved papers; confirm it in the Novelty Check "
                 "and a wider search before claiming it.")
    if len(ev_papers) < 2:
        flags.append("Fewer than two papers support the relationship; read more of the literature.")
    return {
        "relevance": relevance, "testability": testability, "gap_strength": gap,
        "literature_support": support, "validity_score": validity, "label": label,
        "review_flags": flags,
    }


def _compose(seed, domain, topic, index):
    corpus, kind = domain.c, seed["kind"]
    a, b = seed["a"], seed["b"]
    rule, swap = _pair_rule(a["type"], b["type"])
    x_c, y_c = (b, a) if swap else (a, b)
    rng = _stable_rng(topic, x_c["display"], y_c["display"], kind)
    topic_txt = _topic_phrase(topic, corpus)

    if kind == "explicit_gap":
        tpl = TEMPLATES[rule]
        slot = _OUTCOME_SLOT.get(rule)
        x_txt = _role_text(x_c, slot in ("x", "both"))
        y_txt = _role_text(y_c, slot in ("y", "both"))
        if rule in _MEASURE_RULES:
            measure_kind, measure_txt = "outcome", (y_txt if slot in ("y", "both") else x_txt)
        else:
            picked = _pick_measure(corpus, x_c, y_c)
            measure_kind = "outcome" if picked else "fallback"
            measure_txt = _role_text(picked, True) if picked else _default_measure(corpus.topic_words)
        extra = {}
        plain = _PLAIN_EXPLICIT
    else:
        tpl = KIND_TEMPLATES[kind]
        x_txt, y_txt = x_c["display"], _role_text(y_c, True)
        measure_txt = y_txt
        measure_kind = "outcome" if y_c["type"] == "OUTCOME" else "construct"
        paper = _short(corpus.papers[min(pi for pi, _ in seed["refs"])].get("title"))
        extra = {"tctx": domain.ctx_text, "tctx_cap": domain.ctx_text[:1].upper() + domain.ctx_text[1:],
                 "paper": paper,
                 "mod": seed["moderator"]["display"] if seed.get("moderator") else "study setting",
                 "med": seed["mediator"]["display"] if seed.get("mediator") else ""}
        plain = tpl["plain"]

    def fill(t):
        text = t.format(x=x_txt, y=y_txt, topic=topic_txt, m=measure_txt, **extra)
        return text[0].upper() + text[1:] if text else text

    text = fill(rng.choice(tpl["text"]))

    if kind == "bridge":
        ev = (domain.relation_evidence(a, seed["mediator"], 1, seed["bridge_refs"][0]) +
              domain.relation_evidence(seed["mediator"], b, 1, seed["bridge_refs"][1]))
    else:
        ev = domain.relation_evidence(x_c, y_c, 2, seed["refs"])
    if kind == "explicit_gap":
        gp = seed["gap_paper"]
        gap_ev = {"concept": "stated gap", "title": gp.get("title"), "year": gp.get("year"),
                  "sentence": _truncate(seed["gap_sentence"], 300)}
        ev = [gap_ev] + [e for e in ev if e["sentence"][:60] != gap_ev["sentence"][:60]]
    quality = _quality(domain, seed, x_c, y_c, measure_kind, ev)

    n_papers = len({pi for pi, _ in seed["refs"]})
    first = corpus.papers[seed["refs"][0][0]]
    if kind == "explicit_gap":
        gp = seed["gap_paper"]
        rationale = (f"Gap stated in the literature: in \"{gp.get('title')}\" ({gp.get('year')}), "
                     f"\"{_truncate(seed['gap_sentence'])}\" This hypothesis tests that gap through "
                     f"{x_c['display']} and {y_c['display']}.")
    elif kind == "context_transfer":
        k = seed["ctx_papers"]
        scope = ("none of them examines it" if k == 0 else f"only {k} of them examine it")
        rationale = (f"The retrieved literature reports a link between {x_c['display']} and "
                     f"{y_c['display']} ({n_papers} paper{'s' if n_papers != 1 else ''}, e.g. "
                     f"\"{_short(first.get('title'))}\"), but {scope} {domain.ctx_text}. "
                     f"This hypothesis tests whether the link holds there.")
    elif kind == "under_evidenced":
        rationale = (f"Only one retrieved study (\"{_short(first.get('title'))}\", {first.get('year')}) "
                     f"reports a link between {x_c['display']} and {y_c['display']}. This hypothesis tests "
                     f"whether it can be reproduced independently.")
    elif kind == "conflict":
        rationale = (f"Retrieved studies disagree about the effect of {x_c['display']} on {y_c['display']}; "
                     f"{extra['mod']} appears in the studies involved and is proposed as the explanation.")
    else:
        rationale = (f"The retrieved studies link {x_c['display']} to {extra['med']} and {extra['med']} to "
                     f"{y_c['display']}, but not {x_c['display']} to {y_c['display']} directly.")

    return {
        "id": f"H{index}",
        "hypothesis": text,
        "plain_language": fill(plain),
        "null_hypothesis": fill(tpl["null"]),
        "independent_variable": fill(tpl["iv"]),
        "dependent_variable": fill(tpl["dv"]),
        "measure": measure_txt,
        "suggested_test": fill(tpl["test"]),
        "rationale": rationale,
        "gap_type": _GAP_TEXT[kind],
        "supporting_evidence": ev,
        "quality_checks": quality,
        "hypothesis_type": kind if kind != "explicit_gap" else rule,
        "grounding_terms": [x_c["display"], y_c["display"]],
    }


# ---------------------------------------------------------------------------
# step 3 (v4): hypotheses written from standard research designs for the domain
# ---------------------------------------------------------------------------
# A researcher does not write "X and Y reported by a single earlier study". They ask the
# questions their field asks: does an extra input improve a model? do two methods differ?
# does a model transfer to a new place? does awareness reduce risk? Each design below is a
# readable sentence with roles (technique, factor, outcome, group) that are filled ONLY with
# concepts the retrieved papers use for this topic.
_ADVANCED_WORDS = ("random-forest", "gradient-boost", "neural", "long-short-term", "convolutional",
                   "recurrent", "deep", "support-vector", "transformer", "xgboost", "ensemble")
_BASELINE_WORDS = ("linear-regression", "logistic-regression", "naive-bayes", "arima", "moving-average")
_PROTECTIVE = ("awareness", "literacy", "training", "education", "knowledge", "skill", "hands-on",
               "behaviour", "behavior", "practice", "vigilance")
_HARM = ("threat", "fraud", "vulnerab", "risk", "attack", "cybercrime", "crime", "breach", "scam",
         "loss", "misuse", "incident", "victim", "phishing", "malware")
_CONDITION = re.compile(r"\b(weather|rain|season|holiday|event|peak|accident|incident|disruption|"
                        r"temperature|condition|congestion|emergency|rush)", re.I)
_DATA_LIKE = re.compile(r"\b(data|dataset|datasets|records|samples)\b", re.I)
_MODEL_LIKE = re.compile(r"(network|forest|regress|tree|boost|support-vector|long-short|nearest|bayes|learning|"
                        r"transformer|autoencoder|clustering|ensemble|classifier|xgboost|lasso|arima|perceptron|"
                        r"gradient|\bsvm\b|\bcnn\b|\brnn\b|\bgnn\b|\blstm\b|\bgan\b|\bknn\b|bert|gpt)", re.I)
_NOT_INPUT = re.compile(r"(task|collection|rich|framework|pipeline|source|text-to-text|training|dataset|set\b|"
                        r"real-world|benchmark|annotated|labeled|unlabeled)", re.I)
_INPUT_LIKE = re.compile(r"\b(data|feature|features|signal|signals|image|images|imagery|flow|volume|"
                         r"speed|weather|temperature|rainfall|season|seasonal|trajectories|parameters|variables|"
                         r"indicators|embeddings|metadata|historical|trend|text|audio|spectral|satellite|gps|"
                         r"calendar|holiday|occupancy|density)\b", re.I)
_GOV_FACTOR = re.compile(r"(governance|framework|polic|principle|accountab|transparen|oversight|audit|regulat|"
                         r"guideline|literacy|training|education|awareness)", re.I)
_GOV_OUTCOME = re.compile(r"(bias|harm|discriminat|incident|misuse|risk|unfair|violation)", re.I)
_UMBRELLA = {"deep-learning", "machine-learning", "neural-network", "artificial-intelligence",
             "sensor", "simulation", "platform"}


def _dash(c):
    return "-".join(c["key"])


def _split_topic(topic):
    m = re.match(r"^(.*?)\b(?:for|in|of|on|among|using)\b\s+(.*)$", topic.strip(), re.IGNORECASE)
    if m and m.group(1).strip():
        return m.group(1).strip(), m.group(2).strip()
    return topic.strip(), ""


def _is_ai_topic(topic):
    return bool(re.search(r"\b(ai|a\.i\.|artificial intelligence|machine learning|algorithm\w*|"
                          r"llms?|chatbots?|generative|automated decision)\b", topic, re.IGNORECASE))


def _family(topic):
    t = topic.lower()
    if re.search(r"learning|neural|predict|forecast|detect|classif|segment|recogni|deep|machine|"
                 r"language processing|nlp|sentiment|computer vision|image|speech|reinforcement|recommend|"
                 r"autonomous|robot", t) and not re.search(r"hacking|awareness|ethic", t):
        return "ml"
    if re.search(r"hacking|cyber|security|privacy|awareness|literacy|behavio|trust|adoption|"
                 r"education|training|perception", t):
        return "human_security"
    if re.search(r"ethic|governance|regulat|polic|bias|fair|accountab|responsible", t):
        return "governance"
    return "general"


def _measure_phrase(task):
    t = task.lower()
    for word, phrase in (("detect", "detection accuracy"), ("classif", "classification accuracy"),
                         ("segment", "segmentation accuracy"), ("recogni", "recognition accuracy")):
        if word in t:
            return phrase
    return "prediction accuracy"


def _model_phrase(display):
    if re.search(r"network$", display, re.I):
        return display + "s"
    return display if re.search(r"(network|networks|model|models|algorithm|algorithms|classifier|classifiers)$",
                                display, re.I) else display + " models"


def _concept_evidence(domain, c, limit=1, avoid_titles=()):
    """Best on-topic sentence(s) from distinct papers that say something about the concept."""
    best = {}
    for ref in domain.refs_of[c["key"]]:
        if not domain.claim_on_topic(ref):
            continue
        sent = domain.c.sentences[ref]
        if not (50 <= len(sent) <= 340):
            continue
        title = domain.c.papers[ref[0]].get("title")
        if title in avoid_titles:
            continue
        score = (2 if _FINDING_CUES.search(sent) else 0) + domain.paper_cov[ref[0]]
        if ref[0] not in best or score > best[ref[0]][0]:
            best[ref[0]] = (score, sent)
    ranked = sorted(best.items(), key=lambda kv: -kv[1][0])[:limit]
    return [{"concept": c["display"], "title": domain.c.papers[pi].get("title"),
             "year": domain.c.papers[pi].get("year"), "sentence": _truncate(sent, 300)}
            for pi, (_, sent) in ranked]


def _topic_evidence(domain, avoid_titles=(), limit=2):
    """Sentences from the papers that report a finding about the topic itself. Used when a
    hypothesis rests on the topic's own technique ('deep learning') rather than on a specific
    named model."""
    best = {}
    for ref, sent in domain.c.sentences.items():
        if not domain.claim_on_topic(ref) or not (60 <= len(sent) <= 340) or not _FINDING_CUES.search(sent):
            continue
        title = domain.c.papers[ref[0]].get("title")
        if title in avoid_titles:
            continue
        score = domain.paper_cov[ref[0]] + (1 if _EFFECT.search(sent) else 0)
        if ref[0] not in best or score > best[ref[0]][0]:
            best[ref[0]] = (score, sent)
    ranked = sorted(best.items(), key=lambda kv: -kv[1][0])[:limit]
    return [{"concept": "topic", "title": domain.c.papers[pi].get("title"),
             "year": domain.c.papers[pi].get("year"), "sentence": _truncate(sent, 300)}
            for pi, (_, sent) in ranked]


def _build_pools(domain, core, task_words):
    """Sort concepts into the slots a research design needs. A term only enters a slot if it can
    actually play that part (a model, an input, a protective factor, a harm, a group), and a term
    that merely repeats the task is excluded."""
    pools = {k: [] for k in ("METHOD", "FACTOR", "OUTCOME", "GROUP", "COND", "DATA", "INPUT", "PROT",
                             "HARM", "GOVF", "GOVO")}
    for c in core:
        d, dash = c["display"], _dash(c)
        echo = len(set(c["key"]) & task_words) >= max(1, len(c["key"]) // 2 + len(c["key"]) % 2)
        if _is_weak_single(c):
            continue
        if c["type"] == "METHOD" and _MODEL_LIKE.search(dash) and dash not in _UMBRELLA and not echo:
            pools["METHOD"].append(c)
        if c["type"] in ("FACTOR", "CONTEXT") and _INPUT_LIKE.search(d) and not _NOT_INPUT.search(d) \
                and not echo:
            pools["INPUT"].append(c)
        if re.search(r"(data|records|samples)$", d, re.I) and not _NOT_INPUT.search(d) \
                and c["type"] != "OUTCOME" and not echo:
            pools["DATA"].append(c)
        if c["type"] in ("FACTOR", "CONTEXT") and _CONDITION.search(d) and not echo \
                and not _DATA_LIKE.search(d):
            pools["COND"].append(c)
        if c["type"] == "CONTEXT" and any(_fold(w) in _POPULATION_WORDS for w in _word_tokens(d)):
            pools["GROUP"].append(c)
        if c["type"] in ("FACTOR", "METHOD") and _is_protective(c):
            pools["PROT"].append(c)
        if c["type"] in ("OUTCOME", "FACTOR") and _is_harm(c):
            pools["HARM"].append(c)
        if _GOV_FACTOR.search(d) and c["type"] != "OUTCOME":
            pools["GOVF"].append(c)
        if _GOV_OUTCOME.search(d):
            pools["GOVO"].append(c)
        if c["type"] == "OUTCOME":
            pools["OUTCOME"].append(c)
        if c["type"] == "FACTOR":
            pools["FACTOR"].append(c)
    return pools


# Each design: roles, readable wordings, null hypothesis, variables, a test, a plain-language line.
# {Tm}/{T1m}/{T2m} = "<technique> models"; {task} = what is predicted/studied; {meas} = measure.
DESIGNS = {
    "ml_input": {
        "family": "ml", "roles": ["T", "F"],
        "text": [
            "Adding {F} as an input will improve the {meas} of {Tm} for {task} compared with the same models without {F}.",
            "{Tm} trained with {F} as an input will outperform {Tm} trained without it in {meas} for {task}.",
        ],
        "null": "Adding {F} as an input makes no difference to the {meas} of {Tm} for {task}.",
        "iv": "whether {F} is included as an input to {Tm}", "dv": "{meas}",
        "test": "Train {Tm} on the same data with and without {F}; compare {meas} on a held-out test set (or by "
                "cross-validation) with a paired test and report the effect size.",
        "plain": "The papers use {T} and discuss {F}. This tests whether giving {F} to the model makes its results measurably better.",
    },
    "ml_compare": {
        "family": "ml", "roles": ["T1", "T2"],
        "text": [
            "{T1m} and {T2m} will differ significantly in {meas} for {task} when trained and tested on identical data.",
            "On identical data and features, the choice between {T1m} and {T2m} will change the {meas} achieved for {task}.",
        ],
        "directional": "{ADVm} will achieve higher {meas} than {BASEm} for {task} on identical data, because such models can capture non-linear patterns that simpler models cannot.",
        "null": "There is no difference in {meas} between {T1m} and {T2m} for {task}.",
        "iv": "model type ({T1} versus {T2})", "dv": "{meas}",
        "test": "Benchmark both models on the same data splits and features; compare {meas} with repeated "
                "cross-validation and a paired significance test.",
        "plain": "The papers use both {T1} and {T2} but rarely compare them under identical conditions. This tests which is more accurate.",
    },
    "ml_condition": {
        "family": "ml", "roles": ["T", "C"],
        "text": [
            "The {meas} of {Tm} for {task} will be lower under {C} than under typical conditions, and including {C} as an input will reduce that drop.",
            "{Tm} will lose accuracy for {task} under {C}, and adding {C} as an input will recover part of the loss.",
        ],
        "null": "The {meas} of {Tm} for {task} is the same under {C} and under typical conditions.",
        "iv": "presence of {C} (and whether it is an input)", "dv": "{meas}",
        "test": "Split the test data into cases with {C} and typical cases; compare {meas} for {Tm} with and without "
                "{C} as an input, using a paired test within each group.",
        "plain": "Models often do worse in unusual conditions such as {C}. This tests whether that is true here and whether feeding the model {C} helps.",
    },
    "ml_fusion": {
        "family": "ml", "roles": ["F1", "F2"],
        "text": [
            "Combining {F1} with {F2} as inputs will improve the {meas} for {task} more than using either alone.",
            "Models for {task} that use both {F1} and {F2} will achieve higher {meas} than models that use only one of them.",
        ],
        "null": "Combining {F1} and {F2} gives no better {meas} for {task} than the better of the two used alone.",
        "iv": "input set ({F1}, {F2}, or both)", "dv": "{meas}",
        "test": "Train the same model on {F1} alone, {F2} alone and both; compare {meas} on a held-out set with a "
                "paired test.",
        "plain": "The papers use {F1} and {F2} separately. This tests whether using them together gives better results.",
    },
    "ml_transfer": {
        "family": "ml", "roles": ["T"],
        "text": [
            "{Tm} trained on data from one dataset or setting will show lower {meas} for {task} when applied to another, unless they are retrained.",
            "The {meas} of {Tm} for {task} will drop when they are tested on a different dataset, setting or time period from the one they were trained on.",
        ],
        "null": "The {meas} of {Tm} for {task} does not change when tested on a different location or period.",
        "iv": "whether test data come from the training source or a new one", "dv": "{meas}",
        "test": "Train on one dataset, setting or period and test on another (and on held-out data from the same source); "
                "compare {meas} with a paired test.",
        "plain": "Most studies test a model on data like the data it learned from. This tests whether it still works somewhere new.",
    },
    "ml_data": {
        "family": "ml", "roles": ["T", "D"],
        "text": [
            "Increasing the amount of {D} will improve the {meas} of {Tm} for {task}, with smaller gains once the data are plentiful.",
            "{Tm} trained on more {D} will achieve higher {meas} for {task}, and the gain will level off as the data grow.",
        ],
        "null": "The amount of {D} has no effect on the {meas} of {Tm} for {task}.",
        "iv": "amount of {D} used for training", "dv": "{meas}",
        "test": "Train {Tm} on increasing fractions of {D} (for example 10%, 25%, 50%, 100%); plot {meas} against "
                "data size and test the trend.",
        "plain": "More data usually helps, but by how much? This measures how the accuracy of {Tm} changes as the amount of {D} grows.",
    },
    "ml_robust": {
        "family": "ml", "roles": ["T"],
        "text": [
            "The {meas} of {Tm} for {task} will decline as the share of missing or noisy input data increases.",
            "{Tm} for {task} will lose {meas} as the input data become noisier or more incomplete.",
        ],
        "null": "The {meas} of {Tm} for {task} does not change as missing or noisy input data increase.",
        "iv": "proportion of missing or noisy input data", "dv": "{meas}",
        "test": "Corrupt the test data with increasing levels of noise or missing values (for example 0%, 10%, 20%, 30%); "
                "plot {meas} against the corruption level and test the trend.",
        "plain": "Real data are messy. This measures how quickly {Tm} get worse as the data get worse.",
    },
    "ml_baseline": {
        "family": "ml", "roles": ["T"],
        "text": [
            "{Tm} will achieve higher {meas} for {task} than a simple statistical baseline such as linear regression or a historical average.",
            "For {task}, {Tm} will beat a simple statistical baseline in {meas}, and the margin will be large enough to matter in practice.",
        ],
        "null": "{Tm} do not differ from a simple statistical baseline in {meas} for {task}.",
        "iv": "model type ({T} versus a simple baseline)", "dv": "{meas}",
        "test": "Fit {Tm} and a simple baseline on the same training data; compare {meas} on a held-out test set with a "
                "paired test and report the size of the improvement.",
        "plain": "A complex model is only worth using if it beats a simple one. This checks whether {Tm} do.",
    },
    "gen_assoc": {
        "family": "any", "roles": ["F1", "F2"],
        "text": [
            "{F1} will be significantly associated with {F2} in studies of {topic}, and the association will remain after adjusting for background characteristics.",
            "Differences in {F1} will be accompanied by differences in {F2} in {topic}, independent of background characteristics.",
        ],
        "null": "There is no association between {F1} and {F2} in {topic}.",
        "iv": "{F1}", "dv": "{F2}",
        "test": "Measure {F1} and {F2} in a sample relevant to {topic}; regress {F2} on {F1} with background covariates "
                "and report the coefficient with its confidence interval.",
        "plain": "The papers discuss both {F1} and {F2}. This tests whether they move together.",
    },
    "gv_adopt": {
        "family": "human_security", "roles": ["F", "O"],
        "text": [
            "Organisations that put {F} in place will report lower {O} than organisations that do not.",
            "Where {F} is in place, {O} will be lower than where it is absent.",
        ],
        "null": "{O} does not differ between organisations with and without {F}.",
        "iv": "whether {F} is in place", "dv": "{O}",
        "test": "Compare {O} between organisations with and without {F} using survey or audit data, adjusting for "
                "organisation size and sector.",
        "plain": "The papers describe {F} and {O}. This tests whether having {F} actually goes with lower {O}.",
    },
    "gv_gap": {
        "family": "human_security", "roles": ["F", "G"],
        "text": [
            "{F} will be applied less consistently for {G} than for other groups.",
            "{G} will be covered by {F} less often than other groups.",
        ],
        "null": "{F} is applied equally to {G} and other groups.",
        "iv": "group ({G} versus others)", "dv": "how consistently {F} is applied",
        "test": "Review how {F} is applied across groups, including {G}; compare coverage with a group-comparison test.",
        "plain": "Rules and frameworks may not reach everyone equally. This tests whether {G} are covered as well as others.",
    },
    "hs_protect": {
        "family": "human_security", "roles": ["F", "O"],
        "text": [
            "Higher levels of {F} will be associated with lower {O} {ctx}.",
            "People with higher levels of {F} will experience lower {O} than people with lower levels of {F} {ctx}.",
        ],
        "neutral": [
            "{F} will be significantly associated with {O} {ctx}, even after adjusting for age and education.",
            "Differences in {F} will be accompanied by differences in {O} {ctx}.",
        ],
        "null": "There is no association between {F} and {O} {ctx}.",
        "iv": "{F}", "dv": "{O}",
        "test": "Survey a sample {ctx}; measure {F} and {O} and regress {O} on {F} with age and education as "
                "covariates. Report the coefficient and its confidence interval.",
        "plain": "The papers describe both {F} and {O}. This tests whether people who score higher on {F} really experience lower {O}.",
    },
    "hs_train": {
        "family": "human_security", "roles": ["F", "O"],
        "text": [
            "{Ctx}, a training programme that raises {F} will reduce {O} compared with a control group that receives no training.",
            "{Ctx}, participants who complete a training programme on {F} will report lower {O} afterwards than a control group.",
        ],
        "null": "A training programme on {F} makes no difference to {O} compared with no training.",
        "iv": "training on {F} (programme versus control)", "dv": "{O}",
        "test": "Randomise participants {ctx} to a training programme or a control group; measure {F} and {O} before "
                "and after, and compare the change between groups.",
        "plain": "If people with stronger {F} are better protected, teaching {F} should reduce {O}. This tests that directly.",
    },
    "hs_group": {
        "family": "human_security", "roles": ["G", "F"],
        "text": [
            "{G} will show lower {F} than other user groups, and this gap will be linked to {O_more}.",
            "Levels of {F} will be lower among {G} than among other groups, and the difference will predict {O_more}.",
        ],
        "null": "{F} does not differ between {G} and other groups.",
        "iv": "group ({G} versus others)", "dv": "{F}",
        "test": "Compare {F} between {G} and other groups using a validated scale, adjusting for age and education; "
                "then test whether the difference predicts {O}.",
        "plain": "Some groups may be less prepared than others. This tests whether {G} really have lower {F} and whether that matters.",
    },
    "hs_moderate": {
        "family": "human_security", "roles": ["F", "O", "G"],
        "text": [
            "The link between {F} and {O} will be stronger among {G} than among other groups.",
            "{F} will protect against {O} more strongly among {G} than among other groups.",
        ],
        "null": "The link between {F} and {O} is the same for {G} and other groups.",
        "iv": "{F}, with group membership ({G} or not) as a moderator", "dv": "{O}",
        "test": "Regress {O} on {F}, group membership and their interaction; the hypothesis is supported if the "
                "interaction is significant.",
        "plain": "The same awareness may not help every group equally. This tests whether {G} benefit more.",
    },
    "hs_joint": {
        "family": "human_security", "roles": ["F1", "F2", "O"],
        "text": [
            "{F1} and {F2} will each be associated with {O} {ctx}, and together they will explain more of the variation in {O} than either alone.",
            "People with high levels of both {F1} and {F2} will experience lower {O} than people with high levels of only one {ctx}.",
        ],
        "null": "{F1} and {F2} together explain no more of {O} than the better of the two alone.",
        "iv": "{F1} and {F2}", "dv": "{O}",
        "test": "Fit a regression of {O} on {F1}, {F2} and their interaction; compare the model with each factor alone.",
        "plain": "The papers discuss {F1} and {F2} separately. This tests whether they work together against {O}.",
    },
}
_DESIGN_FAMILY_FALLBACK = {"governance": "human_security", "general": "human_security"}


_DEFICIT = re.compile(r"\b(gap|lack|deficit|low|poor|limited|absence|barrier|failure|weak|shortage)\b", re.I)


def _is_protective(c):
    d = c["display"].lower()
    return any(p in d for p in _PROTECTIVE) and not _DEFICIT.search(d)


def _is_harm(c):
    return any(p in c["display"].lower() for p in _HARM)


def _shown(c):
    """Display text for a sentence: lower-case unless it is an acronym or a place name."""
    d = c["display"]
    if c.get("proper") and len(d.split()) == 1:
        return d
    return " ".join(w if (w.isupper() and len(w) > 1) else w.lower() for w in d.split())


def _umbrella_concept(left):
    """The technique named in the topic itself ('machine learning'), usable as a model when the
    papers name no specific one."""
    key = tuple(_fold(w) for w in _word_tokens(left) if w not in FUNCTION_WORDS)
    return {"key": key, "display": left.lower(), "type": "METHOD", "df": 0, "papers": set(), "score": 0.5,
            "proper": False, "umbrella": True}


def _assignments(design_name, pools, left):
    top = lambda lst, n=5: lst[:n]
    M, INP, D, C, G = (pools[k] for k in ("METHOD", "INPUT", "DATA", "COND", "GROUP"))
    PROT, HARM = pools["PROT"], pools["HARM"] or [c for c in pools["OUTCOME"] if _is_harm(c)]
    methods = M or [_umbrella_concept(left)]
    if design_name == "ml_input":
        for t in top(methods, 4):
            for f in top(INP, 5):
                yield {"T": t, "F": f}
    elif design_name == "ml_compare":
        for i, t1 in enumerate(top(M, 5)):
            for t2 in top(M, 5)[i + 1:]:
                yield {"T1": t1, "T2": t2}
    elif design_name == "ml_condition":
        for t in top(methods, 4):
            for c in top(C, 4):
                yield {"T": t, "C": c}
    elif design_name == "ml_fusion":
        for i, a in enumerate(top(INP, 6)):
            for b in top(INP, 6)[i + 1:]:
                yield {"F1": a, "F2": b}
    elif design_name in ("ml_transfer", "ml_robust", "ml_baseline"):
        for t in top(methods, 5):
            yield {"T": t}
    elif design_name == "ml_data":
        for t in top(methods, 4):
            for d in (top(D, 2) or [{"key": ("train", "data"), "display": "training data", "type": "FACTOR",
                                     "df": 0, "papers": set(), "score": 0.5, "proper": False,
                                     "umbrella": True}]):
                yield {"T": t, "D": d}
    elif design_name in ("hs_protect", "hs_train"):
        for f in top(PROT, 5):
            for o in top(HARM, 4):
                if _disjoint(f, o):
                    yield {"F": f, "O": o}
    elif design_name == "hs_group":
        for g in top(G, 4):
            for f in top(PROT, 4):
                for o in top(HARM, 2):
                    yield {"G": g, "F": f, "O": o}
    elif design_name == "hs_moderate":
        for f in top(PROT, 4):
            for o in top(HARM, 3):
                for g in top(G, 3):
                    yield {"F": f, "O": o, "G": g}
    elif design_name == "hs_joint":
        for i, a in enumerate(top(PROT, 5)):
            for b in top(PROT, 5)[i + 1:]:
                for o in top(HARM, 2):
                    yield {"F1": a, "F2": b, "O": o}
    elif design_name == "gen_assoc":
        pool = [c for c in pools["FACTOR"] + pools["PROT"] + pools["GOVF"]
                if c["df"] >= 3 and " " in c["display"] and c["type"] == "FACTOR"]
        seen, pool2 = set(), []
        for c in pool:
            if c["key"] not in seen:
                seen.add(c["key"]); pool2.append(c)
        for i, a in enumerate(top(pool2, 6)):
            for b in top(pool2, 6)[i + 1:]:
                if _disjoint(a, b) and set(a["papers"]) & set(b["papers"]):
                    yield {"F1": a, "F2": b}
    elif design_name == "gv_adopt":
        for f in top(pools["GOVF"], 5):
            for o in top(pools["GOVO"], 4):
                if _disjoint(f, o):
                    yield {"F": f, "O": o}
    elif design_name == "gv_gap":
        for f in top(pools["GOVF"], 5):
            for g in top(G, 3):
                yield {"F": f, "G": g}


def _compose_design(design_name, roles, domain, topic, left, task, family, pair_state):
    spec = DESIGNS[design_name]
    corpus = domain.c
    rng = _stable_rng(topic, design_name, *[c["display"] for c in roles.values() if c])
    meas = _measure_phrase(task or topic)
    ctx = domain.ctx_text or ("among the people studied" if spec["family"] == "human_security" else "")
    names = {r: _shown(c) for r, c in roles.items() if c}
    task_txt = _topic_phrase(task or topic, corpus)
    vals = dict(topic=_topic_phrase(topic, corpus), task=task_txt, meas=meas, ctx=ctx,
                Ctx=ctx[:1].upper() + ctx[1:])
    vals.update(names)
    for r in ("T", "T1", "T2"):
        if r in names:
            vals[r + "m"] = _model_phrase(names[r])
    vals.setdefault("O", "")
    if roles.get("O") is None and "O" in spec["roles"]:
        return None

    template = rng.choice(spec["text"])
    direction_flag = None
    if design_name == "ml_compare":
        d1, d2 = _dash(roles["T1"]), _dash(roles["T2"])
        adv = lambda d: any(w in d for w in _ADVANCED_WORDS)
        base = lambda d: any(w in d for w in _BASELINE_WORDS)
        if adv(d1) and base(d2):
            vals["ADVm"], vals["BASEm"] = vals["T1m"], vals["T2m"]
        elif adv(d2) and base(d1):
            vals["ADVm"], vals["BASEm"] = vals["T2m"], vals["T1m"]
        if "ADVm" in vals:
            template, direction_flag = spec["directional"], "advanced-versus-simple model"
    if design_name == "hs_protect":
        F, O = roles["F"], roles["O"]
        if _is_protective(F) and _is_harm(O):
            direction_flag = "protective factor versus harm"
        else:
            template = rng.choice(spec["neutral"])
    fill = lambda t: re.sub(r"\s+([.,;])", r"\1", " ".join(t.format(**vals).split()))
    cap = lambda s: s[:1].upper() + s[1:] if s else s

    text, null, iv, dv = cap(fill(template)), cap(fill(spec["null"])), fill(spec["iv"]), fill(spec["dv"])
    test, plain = fill(spec["test"]), cap(fill(spec["plain"]))

    # --- evidence: what the retrieved papers say about each variable ---
    evidence, used_titles = [], set()
    for r, c in roles.items():
        if not c or c.get("umbrella"):
            continue
        for e in _concept_evidence(domain, c, 1, avoid_titles=used_titles):
            evidence.append(e)
            used_titles.add(e["title"])
    together = pair_state["together"]
    pair_ev = pair_state["evidence"]
    for e in pair_ev:
        if e["sentence"][:50] not in {x["sentence"][:50] for x in evidence}:
            evidence.insert(0, e)
    if len(evidence) < 2:
        evidence += _topic_evidence(domain, avoid_titles={e["title"] for e in evidence}, limit=2 - len(evidence))
    evidence = evidence[:4]

    concepts = [c for c in roles.values() if c and not c.get("umbrella")] or [c for c in roles.values() if c]
    shown = [_shown(c) for c in concepts]
    if together and pair_ev:
        rationale = (f"Retrieved studies already connect these ideas (e.g. \"{_short(pair_ev[0]['title'])}\": "
                     f"\"{_truncate(pair_ev[0]['sentence'], 200)}\"). This hypothesis turns that observation into a "
                     f"controlled, testable comparison.")
    else:
        counts = ", ".join(f"{_shown(c)} ({c['df']} papers)" for c in concepts)
        rationale = (f"The retrieved papers discuss {counts} but none of them tests these together for this "
                     f"topic. This hypothesis proposes that test.")

    paper_idx = {pi for c in concepts for pi in c["papers"]} or set(range(len(corpus.papers)))
    relevance = round(sum(domain.paper_cov[pi] for pi in paper_idx) / len(paper_idx), 2) if paper_idx else 0.0
    ev_papers = {e["title"] for e in evidence}
    measure_found = bool(pair_state.get("outcome_in_papers"))
    support = 1.0 if len(ev_papers) >= 2 else (0.6 if ev_papers else 0.0)
    gap = 0.8 if not together else 0.7
    testability = 1.0 if (family != "ml" or measure_found) else 0.9
    validity = round(0.25 * relevance + 0.25 * testability + 0.25 * gap + 0.25 * support, 2)
    label = ("well supported by the retrieved literature" if validity >= 0.8 else
             "partly supported - refine before use" if validity >= 0.6 else "weak - review before use")
    flags = ["Originality is judged only against the retrieved papers; confirm it in the Novelty Check and a "
             "wider search before claiming it."]
    if design_name == "gen_assoc":
        flags.append("General association design: the papers discuss both variables, but their exact roles were "
                     "not verified. Check that they make sense together before using it.")
    if direction_flag:
        flags.append(f"The direction ({direction_flag}) is an expectation from common patterns in the field, "
                     "not a result shown by the retrieved papers.")
    if len(ev_papers) < 2:
        flags.append("Fewer than two papers support these variables; read more of the literature.")
    for c in concepts:
        if _is_weak_single(c):
            flags.append(f"'{c['display']}' is a single common word; check it is a real variable here.")
    metrics = pair_state.get("metrics") or []
    measure_txt = meas + (f" (as reported in the papers: {', '.join(metrics)})" if metrics else "")
    return {
        "id": "H0", "hypothesis": text, "plain_language": plain, "null_hypothesis": null,
        "independent_variable": iv, "dependent_variable": dv, "measure": measure_txt,
        "suggested_test": test, "rationale": rationale,
        "gap_type": ("tested together for the first time in the retrieved literature" if not together
                     else "turns a reported connection into a controlled test"),
        "supporting_evidence": evidence,
        "quality_checks": {"relevance": relevance, "testability": testability, "gap_strength": gap,
                           "literature_support": support, "validity_score": validity, "label": label,
                           "review_flags": flags},
        "hypothesis_type": design_name, "grounding_terms": shown[:2],
        "_words": set().union(*[_wset(c) for c in concepts]) if concepts else set(),
        "_pair": frozenset(c["key"] for c in concepts),
        "_score": sum(c["score"] * domain.concept_coverage(c) for c in concepts) + (2.0 if together else 0.0)
                  + (1.5 if direction_flag else 0.0) + relevance,
    }


def _pair_state(domain, roles, pools):
    cs = [c for c in roles.values() if c and not c.get("umbrella")]
    evidence, together = [], False
    for i in range(len(cs)):
        for j in range(i + 1, len(cs)):
            refs = [r for r in domain.relation_refs(cs[i], cs[j])
                    if domain.claim_on_topic(r) and domain.states_relation(r, cs[i], cs[j])]
            if refs:
                together = True
                evidence += domain.relation_evidence(cs[i], cs[j], 1, refs)
    metrics = [c["display"] for c in pools["OUTCOME"][:3]]
    return {"together": together, "evidence": evidence[:1], "metrics": metrics,
            "outcome_in_papers": bool(pools["OUTCOME"])}


# ---------------------------------------------------------------------------
# step 2b: gap analysis across ALL papers using the constructs of the field
# ---------------------------------------------------------------------------
# For topics whose literature is conceptual or human-centred (ethics, governance, security
# awareness), a noun-phrase search finds few "X improves Y" sentences. A researcher instead asks:
# which ideas do the papers keep discussing, and which of those has anyone actually checked
# against an outcome? Each construct below is scanned for in EVERY abstract; a GAP is a pair
# (idea, outcome) that many papers discuss but few or none link to each other.
_EFFECT = re.compile(
    r"\b(improv\w*|reduc\w*|increas\w*|decreas\w*|affect\w*|influenc\w*|lead\w*|enhanc\w*|mitigat\w*|"
    r"ensur\w*|promot\w*|undermin\w*|erod\w*|foster\w*|build\w*|strengthen\w*|prevent\w*|address\w*|"
    r"shap\w*|associat\w*|link\w*|correlat\w*|protect\w*|support\w*)\b", re.I)

# (readable name, regex, kind)
GOV_FACTORS = [
    ("ethical principles and frameworks",
     r"\b(principles?|frameworks?|guidelines?|codes? of (?:ethics|conduct))\b", "framework"),
    ("AI governance and regulation",
     r"\b(governance|regulat\w+|legislat\w+|policy|policies|laws?|legal)\b", "regulation"),
    ("accountability and auditing mechanisms",
     r"\b(accountab\w+|auditing|audits?|oversight|liabilit\w+)\b", "accountability"),
    ("transparency and explainability",
     r"\b(transparen\w+|explainab\w+|explicab\w+|interpretab\w+)\b", "transparency"),
    ("stakeholder participation",
     r"\b(stakeholders?|participat\w+|public engagement|co-design|inclusiv\w+)\b", "participation"),
    ("AI literacy and ethics education",
     r"\b(literacy|ethics education|training|teaching|curricul\w+)\b", "education"),
]
GOV_OUTCOMES = [
    ("bias and discrimination in AI decisions", r"\b(bias\w*|discriminat\w+|unfair\w*|fairness)\b", "harm"),
    ("privacy violations", r"\b(privacy|data protection|surveillance)\b", "harm"),
    ("harm and misuse of AI systems", r"\b(harms?|misuse|abuse|safety|risks?)\b", "harm"),
    ("public trust in AI", r"\btrust\w*\b", "good"),
    ("compliance with ethical guidelines in practice", r"\b(complian\w+|enforce\w+|implement\w+)\b", "good"),
]
HS_FACTORS = [
    ("cybersecurity awareness", r"\b(cyber\s?security awareness|security awareness|cyber awareness|awareness)\b", "awareness"),
    ("digital literacy", r"\bdigital literacy\b|\bliteracy\b", "education"),
    ("cybersecurity training", r"\b(training|education|workshops?|campaigns?)\b", "education"),
    ("good cybersecurity practices", r"\b(security practices|safe practices|good practices|passwords?|hygiene|behaviou?rs?)\b", "practice"),
]
HS_OUTCOMES = [
    ("exposure to online fraud and scams", r"\b(fraud\w*|scams?|phishing)\b", "harm"),
    ("exposure to cyber threats", r"\b(cyber\s?threats?|cyber\s?attacks?|cyber\s?crimes?|cybercrimes?|attacks?|threats?)\b", "harm"),
    ("security vulnerabilities", r"\b(vulnerab\w+|susceptib\w+)\b", "harm"),
    ("identity theft", r"\bidentity theft\b", "harm"),
]
HS_GROUPS = [
    ("elderly users", r"\b(elderly|older adults?|older users?|seniors?|aged)\b"),
    ("rural users", r"\brural\b"),
    ("women", r"\bwomen\b"),
    ("students and young people", r"\b(students?|youth|young)\b"),
    ("smartphone users", r"\bsmartphones?\b"),
]

# Wordings for the governance family, one per kind of idea so that no two read alike.
# {dir} is "lower" for harms and "higher" for good outcomes.
GV_DESIGNS = {
    "framework": {
        "text": ["Organisations that have put {F} in place will report {dir} {O} than organisations that have not.",
                 "Organisations with {F} in place will show {dir} {O} than comparable organisations without them."],
        "null": "There is no difference in {O} between organisations with and without {F}.",
        "iv": "whether {F} are in place", "dv": "{O}",
        "test": "Compare {O} between organisations with and without {F} using survey or audit data, adjusting for "
                "organisation size and sector.",
        "plain": "Many papers propose {F}. This tests whether having them actually goes with {dir} {O}."},
    "regulation": {
        "text": ["Sectors or countries with {F} in force will show {dir} {O} than those without.",
                 "Where {F} are enforced, {O} will be {dir} than where they are absent."],
        "null": "There is no difference in {O} between sectors or countries with and without {F}.",
        "iv": "whether {F} are in force", "dv": "{O}",
        "test": "Compare {O} across sectors or countries with different levels of {F}, using public incident or survey "
                "data and adjusting for sector and size.",
        "plain": "The papers discuss {F}. This tests whether places that have it really see {dir} {O}."},
    "accountability": {
        "text": ["AI systems that are subject to {F} will show {dir} {O} than systems that are not.",
                 "Systems covered by {F} will have {dir} {O} after review than comparable unreviewed systems."],
        "null": "There is no difference in {O} between systems with and without {F}.",
        "iv": "whether the system is subject to {F}", "dv": "{O}",
        "test": "Compare {O} between audited and unaudited systems (or before and after an audit was introduced), "
                "using audit records or user reports.",
        "plain": "Papers call for {F}. This tests whether systems that have it really show {dir} {O}."},
    "transparency": {
        "text": ["Greater {F} in AI systems will be associated with {dir} {O}.",
                 "AI systems with more {F} will show {dir} {O} than systems with less."],
        "null": "There is no association between {F} and {O} in AI systems.",
        "iv": "level of {F}", "dv": "{O}",
        "test": "Rate a sample of AI systems for {F} and measure {O}; regress {O} on the {F} rating with system type "
                "as a covariate, or run an experiment that varies the level of {F}.",
        "plain": "The papers stress {F}. This tests whether more of it goes with {dir} {O}."},
    "participation": {
        "text": ["AI guidelines developed with {F} will be linked to {dir} {O} than guidelines developed without it.",
                 "Where {F} is part of how guidelines are made, {O} will be {dir} than where it is not."],
        "null": "There is no difference in {O} between guidelines made with and without {F}.",
        "iv": "whether {F} was part of developing the guidelines", "dv": "{O}",
        "test": "Compare {O} for guidelines or systems developed with and without {F}, using interviews or surveys of "
                "the people affected.",
        "plain": "The papers ask who gets a say in AI rules. This tests whether including {F} leads to {dir} {O}."},
    "education": {
        "text": ["People who complete {F} will show {dir} {O} than people who do not.",
                 "Completing {F} will be associated with {dir} {O} compared with no such education."],
        "null": "There is no difference in {O} between people who do and do not complete {F}.",
        "iv": "completion of {F}", "dv": "{O}",
        "test": "Randomise participants to {F} or a control, or compare participants with and without it, and measure "
                "{O} before and after.",
        "plain": "The papers argue for {F}. This tests whether it really changes {O}."},
}


class _Constructs:
    """Which retrieved papers discuss each construct, and which state a link between two of them."""

    def __init__(self, domain, factors, outcomes, groups=()):
        self.d = domain
        sents = domain.c.sentences
        self.meta = {}
        self.refs = {}
        for name, rx, kind in list(factors) + list(outcomes):
            self._add(name, rx, kind, sents)
        for name, rx in groups:
            self._add(name, rx, "group", sents)
        self.factors = [n for n, _, _ in factors if self.n_papers(n) >= 2]
        self.outcomes = [n for n, _, _ in outcomes if self.n_papers(n) >= 1]
        self.groups = [n for n, _ in groups if self.n_papers(n) >= 1]

    def _add(self, name, rx, kind, sents):
        compiled = re.compile(rx, re.I)
        self.meta[name] = {"kind": kind, "rx": compiled}
        self.refs[name] = sorted(r for r, s in sents.items()
                                 if self.d.paper_cov[r[0]] >= CORE_COVERAGE and compiled.search(s))

    def n_papers(self, name):
        return len({pi for pi, _ in self.refs[name]})

    def papers(self, name):
        return {pi for pi, _ in self.refs[name]}

    def linked(self, f, o):
        both = set(self.refs[f]) & set(self.refs[o])
        return [r for r in sorted(both) if _EFFECT.search(self.d.c.sentences[r])]

    def evidence(self, name, limit=1, avoid=()):
        best = {}
        for ref in self.refs[name]:
            sent = self.d.c.sentences[ref]
            if not (55 <= len(sent) <= 340):
                continue
            title = self.d.c.papers[ref[0]].get("title")
            if title in avoid:
                continue
            score = (2 if _FINDING_CUES.search(sent) else 0) + (1 if _EFFECT.search(sent) else 0)
            if ref[0] not in best or score > best[ref[0]][0]:
                best[ref[0]] = (score, sent)
        ranked = sorted(best.items(), key=lambda kv: -kv[1][0])[:limit]
        return [{"concept": name, "title": self.d.c.papers[pi].get("title"),
                 "year": self.d.c.papers[pi].get("year"), "sentence": _truncate(s, 300)}
                for pi, (_, s) in ranked]


def _construct_gaps(cons, domain, explicit_gaps):
    """Every (idea, outcome) pair, scored by how much more the papers DISCUSS than they LINK."""
    gaps = []
    stated = [g["sentence"] for g in explicit_gaps]
    for f in cons.factors:
        for o in cons.outcomes:
            nf, no = cons.n_papers(f), cons.n_papers(o)
            link_refs = cons.linked(f, o)
            k = len({pi for pi, _ in link_refs})
            if nf < 2 or no < 1:
                continue
            bonus = 2.0 if any(cons.meta[f]["rx"].search(s) or cons.meta[o]["rx"].search(s) for s in stated) else 0.0
            strength = min(nf, max(no, 1)) - k
            if strength <= 0:
                continue
            gaps.append({"factor": f, "outcome": o, "papers_factor": nf, "papers_outcome": no,
                         "papers_linking": k, "stated_by_authors": bool(bonus),
                         "score": strength + 0.4 * (nf + no) + bonus + (1.0 if k == 0 else 0.0)})
    gaps.sort(key=lambda g: -g["score"])
    return gaps


def _gap_sentence(g):
    n = g["papers_linking"]
    link = ("none of them states a link between the two" if n == 0 else
            f"only {n} of them state{'s' if n == 1 else ''} a link between the two")
    return (f"{g['factor'][0].upper() + g['factor'][1:]} is discussed in {g['papers_factor']} retrieved papers and "
            f"{g['outcome']} in {g['papers_outcome']}, but {link}.")


def _construct_candidates(domain, topic, family, explicit_gaps):
    """Hypotheses framed from the gaps found across all papers."""
    if family == "human_security":
        cons = _Constructs(domain, HS_FACTORS, HS_OUTCOMES, HS_GROUPS)
    else:
        cons = _Constructs(domain, GOV_FACTORS, GOV_OUTCOMES)
    gaps = _construct_gaps(cons, domain, explicit_gaps)
    topic_txt = _topic_phrase(topic, domain.c)
    topic_groups = []
    if family == "human_security" and domain.ctx_is_population:
        # the topic itself names the group being studied ("elderly in India"): that is the group to test
        pop = [w for w in _word_tokens(domain.ctx_phrase) if _fold(w) in _POPULATION_WORDS
               or w in _CONTEXT_MODIFIERS]
        if pop:
            name = domain.ctx_phrase if domain.ctx_phrase.lower().startswith(pop[0]) else pop[0] + " users"
            topic_groups = [name]
            cons.meta[name] = {"kind": "group", "rx": re.compile(r"\b" + re.escape(pop[0][:5]), re.I)}
            cons.refs[name] = sorted(r for r, s in domain.c.sentences.items() if cons.meta[name]["rx"].search(s))
    ctx = domain.ctx_text or "among the people studied"
    candidates = []

    def make(design, spec, roles, gap, extra_score=0.0):
        F, O = roles.get("F") or roles["F1"], roles["O"]
        valence = cons.meta[O]["kind"]
        vals = {"dir": "lower" if valence == "harm" else "higher", "ctx": ctx, "Ctx": ctx[:1].upper() + ctx[1:],
                "topic": topic_txt}
        vals.update(roles)
        o_name = roles["O"]
        vals["O_more"] = ("greater " + o_name) if o_name.startswith("exposure to") else ("greater exposure to " + o_name)
        for r in ("F1", "F2"):
            if r in roles:
                vals[r] = roles[r]
        fill = lambda t: re.sub(r"\s+([.,;])", r"\1", " ".join(t.format(**vals).split()))
        cap = lambda s: s[:1].upper() + s[1:] if s else s
        rng = _stable_rng(topic, design, *roles.values())
        template = rng.choice(spec["text"])
        evidence, used = [], set()
        link_refs = cons.linked(F, O)
        if link_refs:
            sent = domain.c.sentences[link_refs[0]]
            evidence.append({"concept": f"{F} + {O}", "title": domain.c.papers[link_refs[0][0]].get("title"),
                             "year": domain.c.papers[link_refs[0][0]].get("year"),
                             "sentence": _truncate(sent, 300)})
            used.add(evidence[0]["title"])
        for name in roles.values():
            for e in cons.evidence(name, 1, avoid=used):
                evidence.append(e)
                used.add(e["title"])
        evidence = evidence[:4]
        paper_idx = set().union(*[cons.papers(n) for n in roles.values()])
        relevance = round(sum(domain.paper_cov[pi] for pi in paper_idx) / len(paper_idx), 2) if paper_idx else 0.0
        ev_papers = {e["title"] for e in evidence}
        support = 1.0 if len(ev_papers) >= 2 else (0.6 if ev_papers else 0.0)
        gap_strength = 0.9 if (gap["stated_by_authors"] or gap["papers_linking"] == 0) else 0.7
        testability = 0.8
        validity = round(0.25 * relevance + 0.25 * testability + 0.25 * gap_strength + 0.25 * support, 2)
        label = ("well supported by the retrieved literature" if validity >= 0.85 else
                 "partly supported - refine before use" if validity >= 0.6 else "weak - review before use")
        flags = [f"Define how '{O}' will be measured (scale, instrument or dataset field).",
                 "The direction is an expectation from common patterns in the field, not a result shown by the "
                 "retrieved papers.",
                 "Originality is judged only against the retrieved papers; confirm it in the Novelty Check and a "
                 "wider search before claiming it."]
        if len(ev_papers) < 2:
            flags.append("Fewer than two papers support these variables; read more of the literature.")
        rationale = _gap_sentence(gap) + " This hypothesis proposes testing that relationship directly."
        return {
            "id": "H0", "hypothesis": cap(fill(template)), "plain_language": cap(fill(spec["plain"])),
            "null_hypothesis": cap(fill(spec["null"])), "independent_variable": fill(spec["iv"]),
            "dependent_variable": fill(spec["dv"]), "measure": O, "suggested_test": fill(spec["test"]),
            "rationale": rationale,
            "gap_type": ("stated by the authors and discussed far more than it is tested" if gap["stated_by_authors"]
                         else "widely discussed across the papers but rarely tested against an outcome"),
            "supporting_evidence": evidence,
            "quality_checks": {"relevance": relevance, "testability": testability, "gap_strength": gap_strength,
                               "literature_support": support, "validity_score": validity, "label": label,
                               "review_flags": flags},
            "hypothesis_type": design, "grounding_terms": [F, O],
            "_words": {F, O}, "_pair": frozenset([F, O]),
            "_score": 6.0 + gap["score"] + extra_score + relevance,
        }

    for gap in gaps[:40]:
        F, O = gap["factor"], gap["outcome"]
        kind = cons.meta[F]["kind"]
        if family == "human_security":
            groups = topic_groups or [g for g in cons.groups if cons.n_papers(g) >= 2]
            hs_specs = ("hs_protect",) if cons.meta[F]["kind"] == "education" else ("hs_protect", "hs_train")
            for design in hs_specs:
                spec = DESIGNS[design]
                candidates.append(make(design, spec, {"F": F, "O": O}, gap))
            for g in groups[:2]:
                candidates.append(make("hs_group", DESIGNS["hs_group"], {"G": g, "F": F, "O": O}, gap))
                candidates.append(make("hs_moderate", DESIGNS["hs_moderate"], {"F": F, "O": O, "G": g}, gap))
        else:
            spec = GV_DESIGNS[kind]
            candidates.append(make("gv_" + kind, spec, {"F": F, "O": O}, gap))
    if family == "human_security":                       # two different ideas against the same outcome
        by_outcome = {}
        for gap in gaps[:40]:
            by_outcome.setdefault(gap["outcome"], []).append(gap)
        for o, items in by_outcome.items():
            seen = []
            for g in items:
                if g["factor"] not in [x["factor"] for x in seen]:
                    seen.append(g)
            if len(seen) >= 2 and cons.meta[seen[0]["factor"]]["kind"] != cons.meta[seen[1]["factor"]]["kind"]:
                candidates.append(make("hs_joint", DESIGNS["hs_joint"],
                                       {"F1": seen[0]["factor"], "F2": seen[1]["factor"], "O": o}, seen[0]))
    return candidates, gaps, cons


def build_hypotheses_with_report(papers, topic, num_hypotheses=3, low_coverage_titles=()):
    """
    Pure function (no files, no network, no models). Returns (hypotheses, key_concepts, report).

    The hypotheses ALWAYS come in the number requested whenever the papers contain enough
    relevant concepts. They are written from standard research designs for the topic's kind of
    research (machine-learning application, human/security factors, ...), filled only with
    concepts that the retrieved papers use for this topic, each backed by sentences from them.
    """
    corpus = _Corpus(papers, topic, low_coverage_titles)
    domain = _Domain(corpus, topic)
    core = _core_concepts(domain, 60)
    family = _family(topic)
    left, task = _split_topic(topic)
    report = {"domain_model": domain.summary(core), "notes": [], "candidates_considered": 0,
              "rejected": {"off_topic_or_no_evidence": 0},
              "rejected_hypotheses": [], "abstained": False, "abstain_reason": None}
    report["domain_model"]["research_type"] = {
        "ml": "machine-learning application", "human_security": "human / security factors",
        "governance": "ethics and governance", "general": "general"}[family]
    if len(core) < 2:
        report["notes"].append(
            "Too few concepts central to this topic were found in the retrieved abstracts. "
            "Try a broader topic or retrieve more papers.")
        report["abstained"] = True
        report["abstain_reason"] = report["notes"][0]
        return [], [c["display"] for c in core], report

    task_words = {_fold(w) for w in _word_tokens(task or "") if w not in FUNCTION_WORDS}
    pools = _build_pools(domain, core, task_words)
    design_family = family if family in ("ml", "human_security") else None
    candidates = []

    # (a) designs for this kind of research, filled with the topic's own concepts
    for name, spec in DESIGNS.items():
        if design_family is None or spec["family"] != design_family:   # gen_assoc fallback stays disabled:
            continue                                                   # a wrong hypothesis is worse than none
        made = 0
        for roles in _assignments(name, pools, left):
            if any(roles.get(r) is None for r in spec["roles"]):
                continue
            distinct = {c["key"] for c in roles.values() if c}
            if len(distinct) < len([c for c in roles.values() if c]):
                continue
            if any(not _disjoint(a, b) for a, b in itertools.combinations([c for c in roles.values() if c], 2)):
                continue
            h = _compose_design(name, roles, domain, topic, left, task, family, _pair_state(domain, roles, pools))
            if h:
                candidates.append(h)
                made += 1
            if made >= 12:
                break

    # (b0) gaps found across ALL papers: ideas the papers keep discussing but rarely test
    gap_table = []
    # The governance wording names "AI" outright, so it may only be used for AI topics. Using it for
    # any other topic produced AI-governance hypotheses for e.g. microplastics.
    if family == "human_security" or (family == "governance" and _is_ai_topic(topic)):
        cand, gap_table, _ = _construct_candidates(domain, topic, "human_security" if family == "human_security"
                                                   else "governance", _find_explicit_gaps(corpus))
        candidates += cand
    report["gap_analysis"] = [{"gap": _gap_sentence(g), "papers_discussing_idea": g["papers_factor"],
                               "papers_discussing_outcome": g["papers_outcome"],
                               "papers_linking_them": g["papers_linking"],
                               "stated_by_authors": g["stated_by_authors"]} for g in gap_table[:6]]

    # (b) gaps the authors state outright, when both variables are tied together by the text
    for seed in (_gap_seeds(domain, core) if design_family else []):
        if seed["kind"] in ("explicit_gap", "context_transfer"):
            h = _compose(seed, domain, topic, 0)
            h["_words"] = set(seed["a"]["key"]) | set(seed["b"]["key"])
            h["_pair"] = frozenset([seed["a"]["key"], seed["b"]["key"]])
            h["_score"] = seed["score"] + 3.0 + h["quality_checks"]["relevance"]
            candidates.append(h)

    candidates = [h for h in candidates if h["quality_checks"]["literature_support"] > 0
                  and h["quality_checks"]["relevance"] >= 0.3]
    report["candidates_considered"] = len(candidates)

    # Validation gate: topic relevance, grounded variables, testability, evidence. Rejected
    # candidates are kept (with reasons) so the researcher can see why they were dropped.
    from hypothesis_validator import validate_all
    candidates, rejected_hyps = validate_all(candidates, topic, papers)
    report["rejected_hypotheses"] = rejected_hyps[:10]

    # greedy selection: every hypothesis uses a DIFFERENT design (so no two read alike), prefers
    # different variables, and the best-supported go first; the general-association fallback is last
    chosen, used_words, used_designs, used_pairs = [], set(), set(), set()
    for stage in (1, 2, 3):
        pool = sorted(candidates, key=lambda h: (h["hypothesis_type"] == "gen_assoc", -h["_score"]))
        while len(chosen) < num_hypotheses:
            pick = None
            for h in pool:
                if h in chosen or h["hypothesis_type"] in used_designs:
                    continue                      # one hypothesis per kind of study, so none read alike
                shared = len(h["_words"] & used_words)
                if (stage == 1 and shared) or (stage == 2 and shared > 1):
                    continue
                pick = h
                break
            if pick is None:
                break
            chosen.append(pick)
            used_words |= pick["_words"]
            used_designs.add(pick["hypothesis_type"])
            used_pairs.add(pick["_pair"])
        if len(chosen) >= num_hypotheses:
            break

    for i, h in enumerate(chosen, 1):
        h["id"] = f"H{i}"
        h["addresses_gap"] = h["rationale"]
        for k in ("_words", "_pair", "_score"):
            h.pop(k, None)
    if not report["gap_analysis"]:
        report["gap_analysis"] = [{"gap": h["rationale"]} for h in chosen]
    report["rejected"]["off_topic_or_no_evidence"] = max(0, report["candidates_considered"] - len(chosen))
    if not chosen:
        report["abstained"] = True
        report["abstain_reason"] = (
            "No hypothesis passed validation, so none is shown. "
            + ("Every drafted candidate was rejected (see the rejected list). " if rejected_hyps else
               "The retrieved papers did not support any testable relationship on this topic. ")
            + "Try a broader topic or retrieve more papers.")
        report["notes"].append(report["abstain_reason"])
    if len(chosen) < num_hypotheses:
        report["notes"].append(
            f"Only {len(chosen)} of {num_hypotheses} hypotheses could be written from concepts that are both "
            "relevant to the topic and supported by the retrieved papers. Retrieve more papers (Settings) "
            "for a wider base.")
    return chosen, [c["display"] for c in core[:8]], report


def build_hypotheses(papers, topic, num_hypotheses=3, low_coverage_titles=()):
    """Same as build_hypotheses_with_report, returning (hypotheses, key_concepts)."""
    hyps, concepts, _ = build_hypotheses_with_report(papers, topic, num_hypotheses, low_coverage_titles)
    return hyps, concepts


def _select_seeds(seeds, n):
    """Greedy pick: highest score first, no word reused across hypotheses (so no
    near-duplicates), and varied hypothesis shapes. There is deliberately no
    fallback that relaxes these rules to reach the requested count."""
    seeds = sorted(seeds, key=lambda s: -s["score"])
    chosen, used_words, shape_counts = [], set(), Counter()

    def shape_of(seed):
        return seed["kind"] if seed["kind"] != "explicit_gap" else \
            _pair_rule(seed["a"]["type"], seed["b"]["type"])[0]

    while len(chosen) < n:
        best, best_adj = None, -1e9
        for s in seeds:
            if s in chosen:
                continue
            words = set(s["a"]["key"]) | set(s["b"]["key"]) | (
                set(s["mediator"]["key"]) if s.get("mediator") else set())
            if words & used_words:
                continue
            adj = s["score"] - 1.5 * shape_counts[shape_of(s)]
            if adj > best_adj:
                best, best_adj = s, adj
        if best is None:
            break
        chosen.append(best)
        used_words |= set(best["a"]["key"]) | set(best["b"]["key"])
        if best.get("mediator"):
            used_words |= set(best["mediator"]["key"])
        shape_counts[shape_of(best)] += 1
    return chosen


# ---------------------------------------------------------------------------
# step 4 (optional): local LLM polish
# ---------------------------------------------------------------------------
_local_model = {"tokenizer": None, "model": None, "failed": False}


def _load_local_model():
    if _local_model["failed"]:
        return None
    if _local_model["model"] is None:
        try:
            from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
            name = getattr(config, "HYPOTHESIS_LLM_MODEL", "google/flan-t5-base")
            print(f"[hypothesis_generator] Loading local model '{name}' (first run downloads it once)...")
            _local_model["tokenizer"] = AutoTokenizer.from_pretrained(name)
            _local_model["model"] = AutoModelForSeq2SeqLM.from_pretrained(name)
        except Exception as e:                       # missing package, no download, low memory ...
            print(f"[hypothesis_generator] Local model unavailable ({e}); keeping rule-based wording.")
            _local_model["failed"] = True
            return None
    return _local_model


def _polish_with_local_model(hypothesis):
    """Rewrites one hypothesis more fluently. Returns the new text, or None
    when the model is unavailable or its output fails the checks."""
    loaded = _load_local_model()
    if loaded is None:
        return None
    terms = hypothesis["grounding_terms"]
    evidence = " ".join(e["sentence"] for e in hypothesis.get("supporting_evidence", [])[:1])
    prompt = (
        "Rewrite the following research hypothesis as one clear, formal and testable "
        f"sentence. Keep the exact terms \"{terms[0]}\" and \"{terms[1]}\". Do not add new "
        "concepts and do not change the meaning.\n\n"
        f"Evidence from the literature: {evidence}\n\n"
        f"Hypothesis: {hypothesis['hypothesis']}"
    )
    try:
        tok, model = loaded["tokenizer"], loaded["model"]
        inputs = tok(prompt, return_tensors="pt", truncation=True, max_length=384)
        output = model.generate(**inputs, max_new_tokens=110, num_beams=4,
                                no_repeat_ngram_size=3, early_stopping=True)
        text = tok.decode(output[0], skip_special_tokens=True).strip()
    except Exception as e:
        print(f"[hypothesis_generator] Local model failed on {hypothesis['id']} ({e}).")
        return None

    words = text.split()
    lowered = text.lower()
    if not (12 <= len(words) <= 80):
        return None
    if not all(t.lower() in lowered for t in terms):
        return None                               # model dropped a key term -> not trustworthy
    if text.lower() == hypothesis["hypothesis"].lower():
        return None
    return text[0].upper() + text[1:]


# ---------------------------------------------------------------------------
# entry point
# ---------------------------------------------------------------------------
def _cache_path(topic, settings):
    from retriever import _store_name
    return os.path.join(config.HYPOTHESIS_CACHE_DIR, f"{_store_name(topic, settings)}.json")


def _low_coverage_titles(synthesis, max_papers=2):
    titles = []
    for theme in (synthesis or {}).get("themes", {}).values():
        if theme.get("paper_count", 0) <= max_papers:
            titles.extend(theme.get("paper_titles", []))
    return titles


def generate_hypotheses(critic_result, settings=None, force_refresh=False):
    """
    Main entry point. Takes the Critic's approved result (from
    critic.run_critic_loop) and drafts testable hypotheses from the
    retrieved papers. The number drafted is settings["num_hypotheses"].
    """
    topic = critic_result["topic"]
    merged = config.merge_settings(settings)
    cache_file = _cache_path(topic, merged)

    if os.path.exists(cache_file) and not force_refresh:
        with open(cache_file, "r", encoding="utf-8") as f:
            cached = json.load(f)
        if cached.get("cache_version") == CACHE_VERSION:
            print(f"[hypothesis_generator] Cache hit for '{topic}'")
            return cached
        print(f"[hypothesis_generator] Ignoring cache written by an older version for '{topic}'")

    from retriever import retrieve_papers
    # force_refresh is deliberately NOT passed through: the Retriever's own
    # cache already holds the right paper set by the time this stage runs.
    papers = retrieve_papers(topic, settings=merged, force_refresh=False)
    synthesis = critic_result.get("approved_synthesis") or {}

    hypotheses, key_concepts, report = build_hypotheses_with_report(
        papers, topic,
        num_hypotheses=merged["num_hypotheses"],
        low_coverage_titles=_low_coverage_titles(synthesis),
    )

    # Optional second topic check with the sentence-embedding model (skipped if unavailable).
    import topic_gate
    from hypothesis_validator import MIN_EMBEDDING_SIMILARITY
    kept = []
    for h in hypotheses:
        sim = topic_gate.embedding_relevance(h["hypothesis"], topic)
        if sim is not None and sim < MIN_EMBEDDING_SIMILARITY:
            report["rejected_hypotheses"].append({
                "hypothesis": h["hypothesis"], "hypothesis_type": h.get("hypothesis_type"),
                "grounding_terms": h.get("grounding_terms"),
                "reasons": [f"Semantically unrelated to the topic (similarity {sim:.2f})."]})
        else:
            h["topic_similarity"] = None if sim is None else round(sim, 3)
            kept.append(h)
    hypotheses = kept
    if not hypotheses and not report.get("abstained"):
        report["abstained"] = True
        report["abstain_reason"] = "Every drafted hypothesis was judged unrelated to the topic."
        report["notes"].append(report["abstain_reason"])

    for note in report["notes"]:
        print(f"[hypothesis_generator] NOTE: {note}")

    if getattr(config, "HYPOTHESIS_USE_LOCAL_LLM", False):
        for h in hypotheses:
            polished = _polish_with_local_model(h)
            if polished:
                h["template_text"] = h["hypothesis"]
                h["hypothesis"] = polished
                h["polished_by"] = getattr(config, "HYPOTHESIS_LLM_MODEL", "local model")

    result = {
        "topic": topic,
        "cache_version": CACHE_VERSION,
        "critic_approved": critic_result.get("approved"),
        "key_terms_extracted": key_concepts,
        "domain_model": report["domain_model"],
        "gap_analysis": report["gap_analysis"],
        "notes": report["notes"],
        "rejected_hypotheses": report["rejected_hypotheses"],
        "abstained": bool(report.get("abstained")),
        "abstain_reason": report.get("abstain_reason"),
        "hypotheses": hypotheses,
    }

    with open(cache_file, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
    print(f"[hypothesis_generator] Cached {len(hypotheses)} hypotheses to {cache_file}")
    return result


if __name__ == "__main__":
    from synthesizer import synthesize
    from critic import run_critic_loop

    topic = "machine learning for crop yield prediction"
    synthesis = synthesize(topic)
    critic_result = run_critic_loop(synthesis, topic)
    hyp_result = generate_hypotheses(critic_result, force_refresh=True)

    print("\n=== GENERATED HYPOTHESES ===")
    print(f"Key concepts: {hyp_result['key_terms_extracted']}\n")
    for h in hyp_result["hypotheses"]:
        print(f"[{h['id']}] {h['hypothesis']}")
        print(f"     Null: {h['null_hypothesis']}")
        print(f"     Test: {h['suggested_test']}")
        print(f"     Measure: {h['measure']}")
        print(f"     Why : {h['rationale']}")
        print(f"     Quality: {h['quality_checks']['label']} (score {h['quality_checks']['validity_score']})\n")
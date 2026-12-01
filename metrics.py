"""
metrics.py – Offline Evaluation Suite for ResumeIQ
====================================================
Provides reference-free and reference-based evaluation of agent outputs.
Designed to run entirely offline – no IBM API key required.

Metrics implemented
-------------------
1. ROUGE-1 / ROUGE-2 / ROUGE-L  (via `rouge-score` or pure-Python fallback)
2. BLEU score                    (via `nltk` or pure-Python fallback)
3. Keyword Coverage              (custom; checks % of expected terms found)
4. JSON Structural Completeness  (checks required keys present in model output)
5. ATS Score Plausibility        (heuristic: score must be 0-100 integer)
6. PDF Parse Quality             (checks extracted text length, page count, density)
7. Prompt Format Compliance      (validates agent prompt structure and length)

All functions return a MetricResult dataclass for easy serialisation.

Synthetic Offline Runner
------------------------
``run_offline_evaluation()`` drives the full evaluation suite against a bank of
synthetic (pre-canned) agent outputs—zero API calls required—and writes the
results to ``test_results.json``.

Usage
-----
  # Run as a script to produce test_results.json
  python metrics.py

  # Or import individual helpers:
  from metrics import evaluate_agent_one, evaluate_agent_two, print_report
  r1 = evaluate_agent_one(predicted=agent_one_dict, reference_text=raw_resume)
  r2 = evaluate_agent_two(predicted=agent_two_dict)
  print_report([r1, r2])
"""

from __future__ import annotations

import json
import math
import logging
import re
import sys
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Optional heavy deps (graceful fallback to pure-Python implementations)
# ---------------------------------------------------------------------------

try:
    from rouge_score import rouge_scorer as _rouge_scorer  # type: ignore
    _HAS_ROUGE = True
except ImportError:
    _HAS_ROUGE = False
    logger.info("rouge-score not installed; using built-in ROUGE fallback.")

try:
    import nltk  # type: ignore
    # Ensure punkt tokenizer is available
    try:
        nltk.data.find("tokenizers/punkt")
    except LookupError:
        nltk.download("punkt", quiet=True)
    _HAS_NLTK = True
except ImportError:
    _HAS_NLTK = False
    logger.info("nltk not installed; using built-in BLEU fallback.")


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

@dataclass
class MetricResult:
    name: str
    scores: dict[str, float] = field(default_factory=dict)
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {"name": self.name, "scores": self.scores, "details": self.details}

    def summary_line(self) -> str:
        parts = [f"{k}={v:.4f}" for k, v in self.scores.items()]
        return f"[{self.name}] " + "  ".join(parts)


# ---------------------------------------------------------------------------
# Pure-Python ROUGE fallback
# ---------------------------------------------------------------------------

def _tokenise(text: str) -> list[str]:
    return re.findall(r"\b\w+\b", text.lower())


def _ngrams(tokens: list[str], n: int) -> Counter:
    return Counter(tuple(tokens[i: i + n]) for i in range(len(tokens) - n + 1))


def _rouge_n(hypothesis: str, reference: str, n: int) -> float:
    hyp_tokens = _tokenise(hypothesis)
    ref_tokens = _tokenise(reference)
    hyp_ng = _ngrams(hyp_tokens, n)
    ref_ng = _ngrams(ref_tokens, n)
    overlap = sum((hyp_ng & ref_ng).values())
    total_ref = sum(ref_ng.values())
    return overlap / total_ref if total_ref else 0.0


def _lcs_length(x: list[str], y: list[str]) -> int:
    m, n = len(x), len(y)
    # Space-optimised DP
    prev = [0] * (n + 1)
    for i in range(m):
        curr = [0] * (n + 1)
        for j in range(n):
            if x[i] == y[j]:
                curr[j + 1] = prev[j] + 1
            else:
                curr[j + 1] = max(curr[j], prev[j + 1])
        prev = curr
    return prev[n]


def _rouge_l(hypothesis: str, reference: str) -> float:
    hyp = _tokenise(hypothesis)
    ref = _tokenise(reference)
    lcs = _lcs_length(hyp, ref)
    return lcs / len(ref) if ref else 0.0


# ---------------------------------------------------------------------------
# ROUGE entry-point
# ---------------------------------------------------------------------------

def compute_rouge(hypothesis: str, reference: str) -> MetricResult:
    """
    Compute ROUGE-1, ROUGE-2, ROUGE-L between hypothesis and reference strings.
    Uses rouge-score library when available, falls back to built-in implementation.
    """
    if _HAS_ROUGE:
        scorer = _rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=True)
        scores = scorer.score(reference, hypothesis)
        return MetricResult(
            name="ROUGE",
            scores={
                "rouge1_f": round(scores["rouge1"].fmeasure, 4),
                "rouge2_f": round(scores["rouge2"].fmeasure, 4),
                "rougeL_f": round(scores["rougeL"].fmeasure, 4),
            },
        )

    # Pure-Python fallback
    r1 = _rouge_n(hypothesis, reference, 1)
    r2 = _rouge_n(hypothesis, reference, 2)
    rl = _rouge_l(hypothesis, reference)
    return MetricResult(
        name="ROUGE (fallback)",
        scores={"rouge1_f": round(r1, 4), "rouge2_f": round(r2, 4), "rougeL_f": round(rl, 4)},
    )


# ---------------------------------------------------------------------------
# Pure-Python BLEU fallback
# ---------------------------------------------------------------------------

def _brevity_penalty(c: int, r: int) -> float:
    if c >= r:
        return 1.0
    return math.exp(1 - r / c) if c > 0 else 0.0


def _bleu_n_precision(hypothesis: list[str], reference: list[str], n: int) -> float:
    hyp_ng = _ngrams(hypothesis, n)
    ref_ng = _ngrams(reference, n)
    clip = sum(min(cnt, ref_ng[ng]) for ng, cnt in hyp_ng.items())
    total = sum(hyp_ng.values())
    return clip / total if total else 0.0


def _bleu_pure(hypothesis: str, reference: str, max_n: int = 4) -> float:
    hyp_tokens = _tokenise(hypothesis)
    ref_tokens = _tokenise(reference)
    precisions = []
    for n in range(1, max_n + 1):
        p = _bleu_n_precision(hyp_tokens, ref_tokens, n)
        precisions.append(p)
    # Geometric mean of non-zero precisions
    non_zero = [p for p in precisions if p > 0]
    if not non_zero:
        return 0.0
    log_avg = sum(math.log(p) for p in non_zero) / len(non_zero)
    bp = _brevity_penalty(len(hyp_tokens), len(ref_tokens))
    return bp * math.exp(log_avg)


def compute_bleu(hypothesis: str, reference: str) -> MetricResult:
    """Compute corpus BLEU-4 (or fallback)."""
    if _HAS_NLTK:
        from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction  # type: ignore
        ref_tokens = _tokenise(reference)
        hyp_tokens = _tokenise(hypothesis)
        score = sentence_bleu(
            [ref_tokens],
            hyp_tokens,
            smoothing_function=SmoothingFunction().method1,
        )
        return MetricResult(name="BLEU", scores={"bleu4": round(score, 4)})

    score = _bleu_pure(hypothesis, reference)
    return MetricResult(name="BLEU (fallback)", scores={"bleu4": round(score, 4)})


# ---------------------------------------------------------------------------
# Keyword Coverage
# ---------------------------------------------------------------------------

def compute_keyword_coverage(text: str, expected_keywords: list[str]) -> MetricResult:
    """
    Fraction of `expected_keywords` that appear (case-insensitive) in `text`.
    """
    lower_text = text.lower()
    found = [kw for kw in expected_keywords if kw.lower() in lower_text]
    coverage = len(found) / len(expected_keywords) if expected_keywords else 1.0
    return MetricResult(
        name="KeywordCoverage",
        scores={"coverage": round(coverage, 4)},
        details={"found": found, "missing": [kw for kw in expected_keywords if kw not in found]},
    )


# ---------------------------------------------------------------------------
# JSON Structural Completeness
# ---------------------------------------------------------------------------

_AGENT_ONE_REQUIRED_KEYS = {
    "technical_skills", "soft_skills", "education_summary",
    "experience_summary", "ats_score", "skill_gaps",
}
_AGENT_TWO_REQUIRED_KEYS = {
    "top_job_roles", "missing_skills_roadmap", "resume_bullet_improvements",
}


def compute_structural_completeness(
    output_dict: dict,
    required_keys: set[str],
    name: str = "StructuralCompleteness",
) -> MetricResult:
    present = required_keys & set(output_dict.keys())
    score = len(present) / len(required_keys) if required_keys else 1.0
    return MetricResult(
        name=name,
        scores={"completeness": round(score, 4)},
        details={
            "present": sorted(present),
            "missing": sorted(required_keys - present),
        },
    )


# ---------------------------------------------------------------------------
# ATS Score Plausibility
# ---------------------------------------------------------------------------

def check_ats_plausibility(ats_score: Any) -> MetricResult:
    try:
        score = int(ats_score)
        valid = 0 <= score <= 100
    except (TypeError, ValueError):
        valid = False
        score = None
    return MetricResult(
        name="ATSPlausibility",
        scores={"valid": float(valid)},
        details={"ats_score": score},
    )


# ---------------------------------------------------------------------------
# PDF Parse Quality
# ---------------------------------------------------------------------------

def evaluate_pdf_parse_quality(
    extracted_text: str,
    source_bytes: bytes,
    page_count: int,
) -> MetricResult:
    """
    Heuristic quality assessment of text extracted from a PDF.

    Checks
    ------
    - text_length    : non-empty extraction (>= 50 chars)
    - char_per_page  : average characters per page >= 100  (guards against blank-page PDFs)
    - bytes_per_char : PDF bytes / extracted chars ratio, expected in [1, 500]
                       (flags image-only PDFs with almost no extracted text)
    - printable_ratio: fraction of printable ASCII characters >= 0.75

    Parameters
    ----------
    extracted_text : text string from PyPDF2 / pdfplumber
    source_bytes   : raw PDF bytes
    page_count     : number of pages reported by the parser
    """
    char_count = len(extracted_text)
    byte_count = len(source_bytes)

    # 1. Minimum length
    has_text = char_count >= 50
    # 2. Characters per page
    chars_per_page = char_count / max(page_count, 1)
    good_density = chars_per_page >= 100
    # 3. Bytes-per-char ratio (image-heavy PDFs have very high ratio).
    # Lower bound is 1.0 (UTF-8 text with minimal overhead);
    # upper bound is 500.0 (flags image-only PDFs with almost no extracted text).
    bpc = byte_count / char_count if char_count else float("inf")
    bpc_ok = 1.0 <= bpc <= 500.0
    # 4. Printable character ratio
    printable = sum(1 for c in extracted_text if c.isprintable())
    printable_ratio = printable / char_count if char_count else 0.0
    text_quality = printable_ratio >= 0.75

    overall = float(has_text and good_density and bpc_ok and text_quality)

    return MetricResult(
        name="PDFParseQuality",
        scores={
            "overall": overall,
            "printable_ratio": round(printable_ratio, 4),
            "chars_per_page": round(chars_per_page, 1),
            "bytes_per_char": round(bpc, 2) if bpc != float("inf") else -1,
        },
        details={
            "char_count": char_count,
            "page_count": page_count,
            "has_text": has_text,
            "good_density": good_density,
            "bpc_in_range": bpc_ok,
            "printable_ratio_ok": text_quality,
        },
    )


# ---------------------------------------------------------------------------
# Prompt Format Compliance
# ---------------------------------------------------------------------------

def evaluate_prompt_format(
    prompt: str,
    agent: str,
    max_tokens_estimate: int = 4096,
) -> MetricResult:
    """
    Validate that a formatted agent prompt meets structural requirements.

    Checks
    ------
    - has_system_block : prompt begins with the agent system instructions
    - has_resume_or_analysis_tag : ``<resume>`` for agent1, ``<analysis>`` for agent2
    - has_answer_tag   : ends with ``<answer>``
    - token_estimate_ok: estimated token count (chars // 4) <= max_tokens_estimate
    - non_empty        : at least 200 characters

    Parameters
    ----------
    prompt            : the full formatted prompt string
    agent             : ``"agent1"`` or ``"agent2"``
    max_tokens_estimate: upper bound for the total token estimate
    """
    checks: dict[str, bool] = {}

    checks["non_empty"] = len(prompt) >= 200

    if agent == "agent1":
        checks["has_system_block"] = "ATS" in prompt or "resume analyst" in prompt.lower()
        checks["has_input_tag"] = "<resume>" in prompt
    else:
        checks["has_system_block"] = "career advisor" in prompt.lower() or "job roles" in prompt.lower()
        checks["has_input_tag"] = "<analysis>" in prompt

    checks["has_answer_tag"] = "<answer>" in prompt

    token_est = len(prompt) // 4
    checks["token_estimate_ok"] = token_est <= max_tokens_estimate

    all_pass = all(checks.values())
    return MetricResult(
        name=f"PromptFormat-{agent}",
        scores={"compliant": float(all_pass)},
        details={
            "token_estimate": token_est,
            "checks": checks,
        },
    )


# ---------------------------------------------------------------------------
# High-level evaluation wrappers
# ---------------------------------------------------------------------------

def evaluate_agent_one(
    predicted: dict,
    reference_text: str = "",
    expected_keywords: Optional[list[str]] = None,
) -> list[MetricResult]:
    """
    Full evaluation of Agent 1 output.

    Parameters
    ----------
    predicted       : dict from AgentOneResult.to_dict()
    reference_text  : original resume text (for ROUGE / BLEU / keyword coverage)
    expected_keywords: list of terms we expect in the technical_skills output
    """
    results: list[MetricResult] = []

    # Structural completeness
    results.append(
        compute_structural_completeness(predicted, _AGENT_ONE_REQUIRED_KEYS, "Agent1-Structure")
    )

    # ATS plausibility
    results.append(check_ats_plausibility(predicted.get("ats_score")))

    if reference_text:
        # Reconstruct a "predicted summary" for text metrics
        predicted_text = " ".join([
            " ".join(predicted.get("technical_skills", [])),
            " ".join(predicted.get("soft_skills", [])),
            predicted.get("education_summary", ""),
            predicted.get("experience_summary", ""),
            " ".join(predicted.get("skill_gaps", [])),
        ])
        results.append(compute_rouge(predicted_text, reference_text))
        results.append(compute_bleu(predicted_text, reference_text))

    if expected_keywords:
        predicted_text = " ".join([
            " ".join(predicted.get("technical_skills", [])),
            " ".join(predicted.get("soft_skills", [])),
        ])
        results.append(compute_keyword_coverage(predicted_text, expected_keywords))

    return results


def evaluate_agent_two(
    predicted: dict,
    expected_keywords: Optional[list[str]] = None,
) -> list[MetricResult]:
    """Full evaluation of Agent 2 output."""
    results: list[MetricResult] = []

    results.append(
        compute_structural_completeness(predicted, _AGENT_TWO_REQUIRED_KEYS, "Agent2-Structure")
    )

    # Role count check
    roles = predicted.get("top_job_roles", [])
    role_count_ok = len(roles) == 5
    results.append(MetricResult(
        name="Agent2-RoleCount",
        scores={"correct_count": float(role_count_ok)},
        details={"expected": 5, "got": len(roles)},
    ))

    # Match percent range
    invalid_pcts = [
        r.get("match_percent", -1)
        for r in roles
        if not (0 <= int(r.get("match_percent", -1)) <= 100)
    ]
    results.append(MetricResult(
        name="Agent2-MatchPercentRange",
        scores={"all_valid": float(len(invalid_pcts) == 0)},
        details={"invalid": invalid_pcts},
    ))

    if expected_keywords:
        predicted_text = " ".join([
            r.get("role", "") for r in roles
        ] + predicted.get("missing_skills_roadmap", [])
          + predicted.get("resume_bullet_improvements", []))
        results.append(compute_keyword_coverage(predicted_text, expected_keywords))

    return results


# ---------------------------------------------------------------------------
# Report printer
# ---------------------------------------------------------------------------

def print_report(all_results: list[MetricResult]) -> None:
    """Pretty-print a list of MetricResult objects to stdout."""
    print("\n" + "=" * 60)
    print("  ResumeIQ – Evaluation Report")
    print("=" * 60)
    for r in all_results:
        print(r.summary_line())
        if r.details:
            for k, v in r.details.items():
                print(f"    {k}: {v}")
    print("=" * 60 + "\n")


# ---------------------------------------------------------------------------
# Synthetic fixture bank (zero API calls)
# ---------------------------------------------------------------------------

#: Pre-canned resume text for offline evaluation
SYNTHETIC_RESUME_TEXT = """\
Jane Smith
Senior Backend Engineer | jane.smith@example.com | linkedin.com/in/janesmith

EXPERIENCE
-----------
Senior Backend Engineer – FinTech Corp (2020–Present)
  • Designed and deployed RESTful microservices using Python and FastAPI, reducing
    API latency by 35% and serving 2M+ requests per day.
  • Led migration of legacy monolith to Kubernetes on IBM Cloud, cutting deployment
    time from 2 hours to 8 minutes.
  • Implemented CI/CD pipelines with GitHub Actions, achieving 95% automated test
    coverage across 12 services.

Backend Engineer – DataStream Inc (2017–2020)
  • Built real-time ETL pipelines using Apache Kafka and PostgreSQL.
  • Maintained Docker Compose environments across dev, staging, and production.
  • Mentored 3 junior engineers on code-review best practices.

EDUCATION
---------
BSc Computer Science – University of Edinburgh (2017)

SKILLS
------
Python, FastAPI, PostgreSQL, Docker, Kubernetes, Kafka, Git, GitHub Actions,
REST API design, SQL, Redis, Linux, Terraform (beginner)

CERTIFICATIONS
--------------
AWS Certified Developer – Associate (2022)
"""

#: Synthetic Agent 1 output matching the above resume
SYNTHETIC_AGENT_ONE_OUTPUT: dict = {
    "technical_skills": [
        "Python", "FastAPI", "PostgreSQL", "Docker", "Kubernetes",
        "Apache Kafka", "Git", "GitHub Actions", "Redis", "Linux", "SQL",
    ],
    "soft_skills": ["Leadership", "Mentoring", "Communication"],
    "education_summary": (
        "BSc Computer Science from the University of Edinburgh (2017). "
        "Strong academic foundation in algorithms, data structures, and systems programming."
    ),
    "experience_summary": (
        "7 years as a backend engineer, most recently at FinTech Corp where she led "
        "microservice architecture and Kubernetes migration. Prior experience building "
        "ETL pipelines at DataStream Inc."
    ),
    "ats_score": 82,
    "skill_gaps": ["Terraform (beyond beginner)", "Cloud-native observability (OpenTelemetry)", "Go or Rust"],
}

#: Synthetic Agent 2 output based on the above Agent 1 analysis
SYNTHETIC_AGENT_TWO_OUTPUT: dict = {
    "top_job_roles": [
        {
            "role": "Senior Backend Engineer",
            "match_percent": 92,
            "reasoning": "Deep Python + FastAPI + Kubernetes expertise maps precisely to this role.",
        },
        {
            "role": "Platform / Infrastructure Engineer",
            "match_percent": 85,
            "reasoning": "Kubernetes migration and CI/CD pipeline work demonstrates platform engineering skills.",
        },
        {
            "role": "Site Reliability Engineer",
            "match_percent": 78,
            "reasoning": "Experience with Docker, Kubernetes, and automation aligns well with SRE responsibilities.",
        },
        {
            "role": "Data Engineer",
            "match_percent": 70,
            "reasoning": "Kafka and PostgreSQL experience provides a solid foundation for data pipeline roles.",
        },
        {
            "role": "DevOps Engineer",
            "match_percent": 65,
            "reasoning": "GitHub Actions and Docker Compose exposure covers core DevOps tooling.",
        },
    ],
    "missing_skills_roadmap": [
        "Complete HashiCorp Terraform Associate certification (3–4 weeks).",
        "Build an OpenTelemetry instrumentation demo project using Jaeger.",
        "Complete a Go fundamentals course (A Tour of Go + 2 small projects).",
        "Contribute to one open-source Kubernetes operator to demonstrate depth.",
        "Earn CKA (Certified Kubernetes Administrator) certification.",
    ],
    "resume_bullet_improvements": [
        "Architected and deployed 12 FastAPI microservices processing 2M+ daily requests, reducing P95 latency by 35%.",
        "Led end-to-end Kubernetes migration of a 300K-LOC monolith, cutting deployment time by 93% (2 h → 8 min).",
        "Established GitHub Actions CI/CD pipelines achieving 95% automated test coverage across all production services.",
        "Designed real-time Kafka ETL pipelines ingesting 500K events/day with sub-second processing latency.",
    ],
}

#: Expected keywords for coverage checks
SYNTHETIC_EXPECTED_KEYWORDS_A1 = ["Python", "FastAPI", "Kubernetes", "Docker", "PostgreSQL"]
SYNTHETIC_EXPECTED_KEYWORDS_A2 = ["Kubernetes", "Terraform", "Platform", "SRE", "DevOps"]


# ---------------------------------------------------------------------------
# Offline evaluation runner → test_results.json
# ---------------------------------------------------------------------------

def run_offline_evaluation(output_path: str = "test_results.json") -> dict:
    """
    Execute the full metrics suite against the synthetic fixture bank and
    write results to *output_path*.  Zero API calls are made.

    Returns the results dict (also written to disk).
    """
    import sys as _sys

    # Ensure agents module is importable (may need sys.path set when run standalone)
    if str(Path(__file__).parent) not in _sys.path:
        _sys.path.insert(0, str(Path(__file__).parent))

    from agents import _build_agent_one_prompt, _build_agent_two_prompt, _parse_agent_one, AgentOneResult

    all_metric_results: dict[str, list[dict]] = {}

    # ── 1. PDF Parse Quality (synthetic minimal PDF bytes) ───────────────────
    _minimal_pdf_header = b"%PDF-1.4\n1 0 obj\n<< /Type /Catalog >>\nendobj\nxref\n"
    # Fake 'extracted' text long enough to look realistic
    _synthetic_extracted = SYNTHETIC_RESUME_TEXT
    _synthetic_page_count = 1
    _synthetic_pdf_bytes = _minimal_pdf_header + _synthetic_extracted.encode()

    pdf_quality = evaluate_pdf_parse_quality(
        extracted_text=_synthetic_extracted,
        source_bytes=_synthetic_pdf_bytes,
        page_count=_synthetic_page_count,
    )
    all_metric_results["pdf_parse_quality"] = [pdf_quality.to_dict()]

    # ── 2. Prompt Format Compliance ──────────────────────────────────────────
    # Build real prompts from the module under test
    _fake_a1 = AgentOneResult(
        technical_skills=SYNTHETIC_AGENT_ONE_OUTPUT["technical_skills"],
        soft_skills=SYNTHETIC_AGENT_ONE_OUTPUT["soft_skills"],
        education_summary=SYNTHETIC_AGENT_ONE_OUTPUT["education_summary"],
        experience_summary=SYNTHETIC_AGENT_ONE_OUTPUT["experience_summary"],
        ats_score=SYNTHETIC_AGENT_ONE_OUTPUT["ats_score"],
        skill_gaps=SYNTHETIC_AGENT_ONE_OUTPUT["skill_gaps"],
    )

    prompt_a1 = _build_agent_one_prompt(SYNTHETIC_RESUME_TEXT)
    prompt_a2 = _build_agent_two_prompt(_fake_a1, target_role="Senior Backend Engineer")

    prompt_fmt_a1 = evaluate_prompt_format(prompt_a1, agent="agent1")
    prompt_fmt_a2 = evaluate_prompt_format(prompt_a2, agent="agent2")
    all_metric_results["prompt_format"] = [
        prompt_fmt_a1.to_dict(),
        prompt_fmt_a2.to_dict(),
    ]

    # ── 3. Agent 1 metrics ───────────────────────────────────────────────────
    a1_results = evaluate_agent_one(
        predicted=SYNTHETIC_AGENT_ONE_OUTPUT,
        reference_text=SYNTHETIC_RESUME_TEXT,
        expected_keywords=SYNTHETIC_EXPECTED_KEYWORDS_A1,
    )
    all_metric_results["agent_one"] = [r.to_dict() for r in a1_results]

    # ── 4. Agent 2 metrics ───────────────────────────────────────────────────
    a2_results = evaluate_agent_two(
        predicted=SYNTHETIC_AGENT_TWO_OUTPUT,
        expected_keywords=SYNTHETIC_EXPECTED_KEYWORDS_A2,
    )
    all_metric_results["agent_two"] = [r.to_dict() for r in a2_results]

    # ── 5. Degraded inputs (edge-case fixtures) ──────────────────────────────
    _empty_a1: dict = {}
    _bad_ats_a1 = dict(SYNTHETIC_AGENT_ONE_OUTPUT, ats_score=150)
    _short_a2 = dict(SYNTHETIC_AGENT_TWO_OUTPUT,
                     top_job_roles=SYNTHETIC_AGENT_TWO_OUTPUT["top_job_roles"][:2])

    edge_results = []
    # Empty dict → structural completeness should be 0
    edge_results += evaluate_agent_one(predicted=_empty_a1)
    # Bad ATS score → ATS plausibility should fail
    edge_results += evaluate_agent_one(predicted=_bad_ats_a1)
    # Truncated role list → role-count check should fail
    edge_results += evaluate_agent_two(predicted=_short_a2)
    all_metric_results["edge_cases"] = [r.to_dict() for r in edge_results]

    # ── 6. Build final output document ───────────────────────────────────────
    output_doc = {
        "suite": "ResumeIQ Offline Evaluation",
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "api_calls_made": 0,
        "rouge_backend": "rouge-score" if _HAS_ROUGE else "pure-python-fallback",
        "bleu_backend": "nltk" if _HAS_NLTK else "pure-python-fallback",
        "results": all_metric_results,
        "summary": _build_summary(all_metric_results),
    }

    out_path = Path(output_path)
    out_path.write_text(json.dumps(output_doc, indent=2, ensure_ascii=False), encoding="utf-8")
    logger.info("test_results.json written to %s", out_path.resolve())
    return output_doc


def _build_summary(results: dict[str, list[dict]]) -> dict:
    """Compute pass/fail counts and mean scores across all metric groups."""
    total, passed = 0, 0
    score_sum: dict[str, list[float]] = {}

    for _group, metrics in results.items():
        for m in metrics:
            for metric_name, val in m.get("scores", {}).items():
                score_sum.setdefault(metric_name, []).append(val)
            # A result 'passes' if all its numeric scores >= 0.5 (heuristic threshold)
            all_scores = list(m.get("scores", {}).values())
            total += 1
            if all_scores and all(s >= 0.5 for s in all_scores):
                passed += 1

    mean_scores = {k: round(sum(v) / len(v), 4) for k, v in score_sum.items() if v}
    return {
        "total_metric_checks": total,
        "passed": passed,
        "failed": total - passed,
        "pass_rate": round(passed / total, 4) if total else 0.0,
        "mean_scores": mean_scores,
    }


# ---------------------------------------------------------------------------
# Script entry-point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    output_file = sys.argv[1] if len(sys.argv) > 1 else "test_results.json"
    doc = run_offline_evaluation(output_file)
    print_report([
        MetricResult(**r) if isinstance(r, dict) else r
        for group in doc["results"].values()
        for r in group
    ])
    summary = doc["summary"]
    print(f"Summary: {summary['passed']}/{summary['total_metric_checks']} checks passed "
          f"(pass rate {summary['pass_rate']:.1%})")
    print(f"Results written to: {output_file}")

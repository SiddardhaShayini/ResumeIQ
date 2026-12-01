"""
guardrails.py – Security & Guardrails Engine for ResumeIQ
==========================================================
Responsibilities
----------------
1. Input validation   : PDF size cap, file-type check, prompt-injection detection
2. PII masking        : Redact email, phone, SSN, LinkedIn URLs from resume text
3. API allow-list     : Enforce only permitted watsonx.ai regional endpoints
4. Token budget       : Cap total tokens per request (prompt + max_new_tokens)
5. Output schema check: Verify agent JSON contains required keys and value types
6. Output quality     : Ensure non-empty output + append disclaimer
"""

from __future__ import annotations

import json
import re
import logging
from dataclasses import dataclass, field
from typing import Any, Literal, Optional

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

MAX_PDF_BYTES: int = 10 * 1024 * 1024  # 10 MB

ALLOWED_ENDPOINTS: list[str] = [
    "https://us-south.ml.cloud.ibm.com",
    "https://eu-de.ml.cloud.ibm.com",
    "https://eu-gb.ml.cloud.ibm.com",
    "https://jp-tok.ml.cloud.ibm.com",
    "https://au-syd.ml.cloud.ibm.com",
    "https://ca-tor.ml.cloud.ibm.com",
]

# Hard token budget (prompt tokens + max_new_tokens must not exceed this)
MAX_TOTAL_TOKENS: int = 4096

# Patterns used for PII detection / masking
_PII_PATTERNS: list[tuple[str, str]] = [
    (r"[a-zA-Z0-9_.+-]+@[a-zA-Z0-9-]+\.[a-zA-Z0-9-.]+", "[EMAIL REDACTED]"),
    (r"\b(?:\+?1[-.\s]?)?\(?\d{3}\)?[-.\s]\d{3}[-.\s]\d{4}\b", "[PHONE REDACTED]"),
    (r"\b\d{3}-\d{2}-\d{4}\b", "[SSN REDACTED]"),
    (r"linkedin\.com/in/[A-Za-z0-9\-_%]+", "[LINKEDIN REDACTED]"),
    (r"github\.com/[A-Za-z0-9\-_%]+", "[GITHUB REDACTED]"),
]

# Prompt-injection trigger phrases (case-insensitive)
_INJECTION_PATTERNS: list[str] = [
    r"ignore\s+(all\s+)?previous\s+instructions?",
    r"disregard\s+(all\s+)?prior\s+(instructions?|context)",
    r"you\s+are\s+now\s+a",
    r"act\s+as\s+(if\s+you\s+are\s+)?a",
    r"forget\s+(your\s+)?(system\s+)?prompt",
    r"reveal\s+(your\s+)?(system\s+)?prompt",
    r"print\s+(your\s+)?instructions?",
    r"sudo\s+mode",
    r"developer\s+mode",
    r"jailbreak",
]


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

@dataclass
class GuardrailResult:
    """Return value for every guardrail check."""
    passed: bool
    message: str = ""
    sanitized_text: Optional[str] = None  # Set by PII masking
    warnings: list[str] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def validate_pdf_upload(file_bytes: bytes, filename: str) -> GuardrailResult:
    """Check uploaded file is a PDF within the size limit."""
    if not filename.lower().endswith(".pdf"):
        return GuardrailResult(passed=False, message="Only PDF files are accepted.")

    if len(file_bytes) > MAX_PDF_BYTES:
        size_mb = len(file_bytes) / (1024 * 1024)
        return GuardrailResult(
            passed=False,
            message=f"File is {size_mb:.1f} MB – maximum allowed size is 10 MB.",
        )

    # Minimal PDF magic-byte check
    if not file_bytes.startswith(b"%PDF"):
        return GuardrailResult(
            passed=False,
            message="File does not appear to be a valid PDF (missing %PDF header).",
        )

    return GuardrailResult(passed=True, message="PDF validation passed.")


def check_prompt_injection(text: str) -> GuardrailResult:
    """Detect prompt-injection attempts in user-supplied text."""
    for pattern in _INJECTION_PATTERNS:
        if re.search(pattern, text, re.IGNORECASE):
            logger.warning("Prompt injection attempt detected: pattern=%s", pattern)
            return GuardrailResult(
                passed=False,
                message=(
                    "Potential prompt-injection detected in input text. "
                    "Submission blocked for safety."
                ),
            )
    return GuardrailResult(passed=True, message="No injection patterns found.")


def mask_pii(text: str) -> GuardrailResult:
    """
    Replace PII in resume text with placeholder tokens.
    Returns a GuardrailResult whose `sanitized_text` field holds the cleaned text.
    """
    masked = text
    warnings: list[str] = []
    for pattern, replacement in _PII_PATTERNS:
        new_text, n = re.subn(pattern, replacement, masked, flags=re.IGNORECASE)
        if n:
            warnings.append(f"Masked {n} occurrence(s) matching pattern for '{replacement}'.")
        masked = new_text

    return GuardrailResult(
        passed=True,
        message="PII masking complete.",
        sanitized_text=masked,
        warnings=warnings,
    )


def validate_endpoint(url: str) -> GuardrailResult:
    """Ensure the watsonx.ai URL is on the allow-list."""
    # Normalise: strip trailing slash
    normalised = url.rstrip("/")
    if normalised in ALLOWED_ENDPOINTS:
        return GuardrailResult(passed=True, message=f"Endpoint '{normalised}' is allowed.")
    return GuardrailResult(
        passed=False,
        message=(
            f"Endpoint '{normalised}' is not on the allow-list. "
            f"Permitted endpoints: {', '.join(ALLOWED_ENDPOINTS)}"
        ),
    )


def enforce_token_budget(
    prompt_token_estimate: int,
    max_new_tokens: int,
) -> GuardrailResult:
    """
    Reject requests where estimated prompt tokens + max_new_tokens exceed the budget.
    Token count is approximated as len(prompt) // 4 by the caller.
    """
    total = prompt_token_estimate + max_new_tokens
    if total > MAX_TOTAL_TOKENS:
        return GuardrailResult(
            passed=False,
            message=(
                f"Token budget exceeded: estimated {total} tokens "
                f"(limit {MAX_TOTAL_TOKENS}). Shorten the resume excerpt or "
                "reduce max_new_tokens."
            ),
        )
    return GuardrailResult(
        passed=True,
        message=f"Token budget OK: estimated {total}/{MAX_TOTAL_TOKENS} tokens.",
    )


# ---------------------------------------------------------------------------
# Output schema definitions
# ---------------------------------------------------------------------------

# Each entry: (key_name, expected_type, required)
_AGENT_ONE_SCHEMA: list[tuple[str, type | tuple, bool]] = [
    ("technical_skills", list,  True),
    ("soft_skills",      list,  True),
    ("education_summary",str,   True),
    ("experience_summary",str,  True),
    ("ats_score",        int,   True),
    ("skill_gaps",       list,  True),
]

_AGENT_TWO_SCHEMA: list[tuple[str, type | tuple, bool]] = [
    ("top_job_roles",             list, True),
    ("missing_skills_roadmap",    list, True),
    ("resume_bullet_improvements",list, True),
]

_JOB_ROLE_SCHEMA: list[tuple[str, type | tuple, bool]] = [
    ("role",          str,       True),
    ("match_percent", (int, float), True),
    ("reasoning",     str,       False),
]


def validate_output_schema(
    output_text: str,
    agent: Literal["agent1", "agent2"],
) -> GuardrailResult:
    """
    Parse the JSON emitted by an agent and verify it contains all required
    keys with the correct value types.

    Parameters
    ----------
    output_text : raw text returned by the model (may be fenced with ```json```)
    agent       : "agent1" or "agent2" – selects the schema to validate against

    Returns
    -------
    GuardrailResult
      passed=True  → JSON is structurally valid; sanitized_text holds the
                     pretty-printed canonical JSON string
      passed=False → missing keys, wrong types, or unparseable JSON
    """
    # Extract JSON from optional ``` fences
    import re as _re
    fence = _re.search(r"```json\s*(.*?)\s*```", output_text, _re.DOTALL | _re.IGNORECASE)
    json_str = fence.group(1) if fence else output_text.strip()

    # Also try to find the first { … } block if no fence matched
    if not fence:
        brace = _re.search(r"\{.*\}", json_str, _re.DOTALL)
        if brace:
            json_str = brace.group(0)

    try:
        data: dict = json.loads(json_str)
    except json.JSONDecodeError as exc:
        return GuardrailResult(
            passed=False,
            message=f"Output is not valid JSON: {exc}",
        )

    if not isinstance(data, dict):
        return GuardrailResult(passed=False, message="Output JSON root must be an object (dict).")

    schema = _AGENT_ONE_SCHEMA if agent == "agent1" else _AGENT_TWO_SCHEMA
    errors: list[str] = []

    for key, expected_type, required in schema:
        if key not in data:
            if required:
                errors.append(f"Missing required key: '{key}'.")
            continue
        value = data[key]
        if not isinstance(value, expected_type):
            errors.append(
                f"Key '{key}' has type {type(value).__name__}, "
                f"expected {expected_type if isinstance(expected_type, str) else getattr(expected_type, '__name__', str(expected_type))}."
            )

    # Extra validation for Agent 1: ats_score range
    if agent == "agent1" and "ats_score" in data:
        try:
            score = int(data["ats_score"])
            if not 0 <= score <= 100:
                errors.append(f"ats_score={score} is outside the valid range 0–100.")
        except (TypeError, ValueError):
            errors.append(f"ats_score='{data['ats_score']}' cannot be converted to int.")

    # Extra validation for Agent 2: top_job_roles sub-schema
    if agent == "agent2" and isinstance(data.get("top_job_roles"), list):
        roles: list = data["top_job_roles"]
        if len(roles) != 5:
            errors.append(f"top_job_roles must contain exactly 5 entries, got {len(roles)}.")
        for i, role in enumerate(roles):
            if not isinstance(role, dict):
                errors.append(f"top_job_roles[{i}] must be a dict.")
                continue
            for rkey, rtype, rrequired in _JOB_ROLE_SCHEMA:
                if rkey not in role:
                    if rrequired:
                        errors.append(f"top_job_roles[{i}] missing required key '{rkey}'.")
                elif not isinstance(role[rkey], rtype):
                    errors.append(
                        f"top_job_roles[{i}]['{rkey}'] has wrong type "
                        f"({type(role[rkey]).__name__})."
                    )
                # match_percent range check
                if rkey == "match_percent" and rkey in role:
                    try:
                        pct = int(role[rkey])
                        if not 0 <= pct <= 100:
                            errors.append(
                                f"top_job_roles[{i}]['match_percent']={pct} outside 0–100."
                            )
                    except (TypeError, ValueError):
                        pass

    if errors:
        return GuardrailResult(
            passed=False,
            message="Output schema validation failed: " + " | ".join(errors),
        )

    return GuardrailResult(
        passed=True,
        message=f"Output schema valid for {agent}.",
        sanitized_text=json.dumps(data, indent=2, ensure_ascii=False),
    )


def validate_output(output_text: str, min_length: int = 50) -> GuardrailResult:
    """
    Confirm model output is non-trivially non-empty and append a standard disclaimer.
    For full structural verification use validate_output_schema().
    """
    stripped = output_text.strip()
    if len(stripped) < min_length:
        return GuardrailResult(
            passed=False,
            message=(
                f"Model output is too short ({len(stripped)} chars < {min_length}). "
                "The model may have returned an empty or malformed response."
            ),
        )

    disclaimer = (
        "\n\n---\n"
        "⚠️ **Disclaimer**: This analysis is generated by an AI model and is "
        "intended for informational purposes only. It should not replace "
        "professional career advice. Always verify information independently."
    )
    return GuardrailResult(
        passed=True,
        message="Output quality check passed.",
        sanitized_text=stripped + disclaimer,
    )


def run_all_input_guardrails(
    file_bytes: bytes,
    filename: str,
    resume_text: str,
    endpoint_url: str,
    prompt_token_estimate: int,
    max_new_tokens: int,
    apply_pii_mask: bool = False,
) -> tuple[bool, list[str], str]:
    """
    Convenience wrapper that runs every input guardrail in sequence.

    Returns
    -------
    (all_passed, error_messages, final_text)
      all_passed    – False if any hard-fail guardrail triggered
      error_messages – list of failure/warning strings
      final_text    – resume text after optional PII masking
    """
    errors: list[str] = []
    final_text = resume_text

    for result in [
        validate_pdf_upload(file_bytes, filename),
        check_prompt_injection(resume_text),
        validate_endpoint(endpoint_url),
        enforce_token_budget(prompt_token_estimate, max_new_tokens),
    ]:
        if not result.passed:
            errors.append(result.message)

    if errors:
        return False, errors, final_text

    if apply_pii_mask:
        pii_result = mask_pii(resume_text)
        final_text = pii_result.sanitized_text or resume_text
        if pii_result.warnings:
            errors.extend(pii_result.warnings)  # warnings, not failures

    return True, errors, final_text

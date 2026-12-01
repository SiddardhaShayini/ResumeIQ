"""
agents.py – Two-Agent Pipeline for ResumeIQ
============================================
Implements the IBM Granite-powered resume analysis pipeline:

  Agent 1 – ResumeAnalystAgent
    Input : raw resume text (str)
    Output: AgentOneResult – structured skills, education, ATS score, skill gaps

  Agent 2 – CareerAdvisorAgent
    Input : AgentOneResult + optional target_role (str)
    Output: AgentTwoResult – top-5 job roles (with match %), missing-skills
              roadmap, and concrete resume bullet improvements

Both agents call the watsonx.ai REST endpoint:
  POST {region_url}/ml/v1/text/generation?version=2023-05-29

Authentication uses IBM IAM token exchange:
  POST https://iam.cloud.ibm.com/identity/token

Model: ibm/granite-4-h-small
"""

from __future__ import annotations

import json
import logging
import re
import time
from dataclasses import dataclass, field
from typing import Optional

import requests

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

IAM_TOKEN_URL: str = "https://iam.cloud.ibm.com/identity/token"
WATSONX_API_VERSION: str = "2023-05-29"
MODEL_ID: str = "ibm/granite-4-h-small"

# Default generation parameters
DEFAULT_MAX_NEW_TOKENS: int = 1024
DEFAULT_TEMPERATURE: float = 0.3
DEFAULT_TOP_P: float = 0.9


# ---------------------------------------------------------------------------
# Data-transfer objects
# ---------------------------------------------------------------------------

@dataclass
class AgentOneResult:
    """Structured output from the Resume Analyst Agent."""
    technical_skills: list[str] = field(default_factory=list)
    soft_skills: list[str] = field(default_factory=list)
    education_summary: str = ""
    experience_summary: str = ""
    ats_score: int = 0            # 0-100
    skill_gaps: list[str] = field(default_factory=list)
    raw_response: str = ""        # original model text (for debugging)
    prompt_tokens: int = 0
    completion_tokens: int = 0
    latency_seconds: float = 0.0

    def to_dict(self) -> dict:
        return {
            "technical_skills": self.technical_skills,
            "soft_skills": self.soft_skills,
            "education_summary": self.education_summary,
            "experience_summary": self.experience_summary,
            "ats_score": self.ats_score,
            "skill_gaps": self.skill_gaps,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "latency_seconds": round(self.latency_seconds, 3),
        }


@dataclass
class JobRoleMatch:
    role: str
    match_percent: int
    reasoning: str = ""

    def to_dict(self) -> dict:
        return {"role": self.role, "match_percent": self.match_percent, "reasoning": self.reasoning}


@dataclass
class AgentTwoResult:
    """Structured output from the Career Advisor Agent."""
    top_job_roles: list[JobRoleMatch] = field(default_factory=list)
    missing_skills_roadmap: list[str] = field(default_factory=list)
    resume_bullet_improvements: list[str] = field(default_factory=list)
    raw_response: str = ""
    prompt_tokens: int = 0
    completion_tokens: int = 0
    latency_seconds: float = 0.0

    def to_dict(self) -> dict:
        return {
            "top_job_roles": [r.to_dict() for r in self.top_job_roles],
            "missing_skills_roadmap": self.missing_skills_roadmap,
            "resume_bullet_improvements": self.resume_bullet_improvements,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "latency_seconds": round(self.latency_seconds, 3),
        }


@dataclass
class PipelineResult:
    """Combined result from both agents."""
    agent_one: Optional[AgentOneResult] = None
    agent_two: Optional[AgentTwoResult] = None
    total_latency_seconds: float = 0.0
    total_prompt_tokens: int = 0
    total_completion_tokens: int = 0
    error: str = ""

    @property
    def succeeded(self) -> bool:
        return bool(self.agent_one and self.agent_two and not self.error)

    def to_dict(self) -> dict:
        return {
            "agent_one": self.agent_one.to_dict() if self.agent_one else None,
            "agent_two": self.agent_two.to_dict() if self.agent_two else None,
            "total_latency_seconds": round(self.total_latency_seconds, 3),
            "total_prompt_tokens": self.total_prompt_tokens,
            "total_completion_tokens": self.total_completion_tokens,
            "error": self.error,
        }


# ---------------------------------------------------------------------------
# IAM Token Exchange
# ---------------------------------------------------------------------------

class IAMTokenManager:
    """Cache and refresh IBM IAM bearer tokens."""

    def __init__(self, api_key: str) -> None:
        self._api_key = api_key
        self._token: Optional[str] = None
        self._expires_at: float = 0.0

    def get_token(self) -> str:
        if self._token and time.time() < self._expires_at - 60:
            return self._token
        self._token, self._expires_at = self._fetch_token()
        return self._token

    def _fetch_token(self) -> tuple[str, float]:
        resp = requests.post(
            IAM_TOKEN_URL,
            data={
                "grant_type": "urn:ibm:params:oauth:grant-type:apikey",
                "apikey": self._api_key,
            },
            headers={"Content-Type": "application/x-www-form-urlencoded"},
            timeout=30,
        )
        resp.raise_for_status()
        payload = resp.json()
        token: str = payload["access_token"]
        expires_at: float = time.time() + int(payload.get("expires_in", 3600))
        logger.debug("IAM token refreshed, expires in %s s", payload.get("expires_in"))
        return token, expires_at


# ---------------------------------------------------------------------------
# Low-level API call
# ---------------------------------------------------------------------------

def _call_watsonx(
    *,
    prompt: str,
    region_url: str,
    project_id: str,
    iam_manager: IAMTokenManager,
    max_new_tokens: int = DEFAULT_MAX_NEW_TOKENS,
    temperature: float = DEFAULT_TEMPERATURE,
    top_p: float = DEFAULT_TOP_P,
) -> tuple[str, int, int, float]:
    """
    Call the watsonx.ai text generation endpoint.

    Returns (generated_text, prompt_tokens, completion_tokens, latency_s)
    """
    url = f"{region_url.rstrip('/')}/ml/v1/text/generation?version={WATSONX_API_VERSION}"
    headers = {
        "Authorization": f"Bearer {iam_manager.get_token()}",
        "Content-Type": "application/json",
        "Accept": "application/json",
    }
    payload = {
        "model_id": MODEL_ID,
        "project_id": project_id,
        "input": prompt,
        "parameters": {
            "decoding_method": "sample",
            "max_new_tokens": max_new_tokens,
            "temperature": temperature,
            "top_p": top_p,
            "stop_sequences": ["</answer>"],
        },
    }

    t0 = time.monotonic()
    response = requests.post(url, json=payload, headers=headers, timeout=120)
    latency = time.monotonic() - t0

    response.raise_for_status()
    data = response.json()

    result_text: str = data["results"][0]["generated_text"]
    prompt_tokens: int = data["results"][0].get("input_token_count", 0)
    completion_tokens: int = data["results"][0].get("generated_token_count", 0)

    return result_text, prompt_tokens, completion_tokens, latency


# ---------------------------------------------------------------------------
# JSON extraction helper
# ---------------------------------------------------------------------------

def _extract_json(text: str) -> Optional[dict]:
    """
    Extract the first JSON object from model output.
    The model is prompted to emit JSON inside ```json ... ``` fences.
    Falls back to scanning for the outermost { ... }.
    """
    # Try fenced block first
    fence_match = re.search(r"```json\s*(.*?)\s*```", text, re.DOTALL | re.IGNORECASE)
    if fence_match:
        try:
            return json.loads(fence_match.group(1))
        except json.JSONDecodeError:
            pass

    # Fallback: find first { ... }
    brace_match = re.search(r"\{.*\}", text, re.DOTALL)
    if brace_match:
        try:
            return json.loads(brace_match.group(0))
        except json.JSONDecodeError:
            pass

    return None


# ---------------------------------------------------------------------------
# Agent 1 – Resume Analyst
# ---------------------------------------------------------------------------

_AGENT_ONE_SYSTEM = """\
You are an expert ATS (Applicant Tracking System) resume analyst. Your task is to
analyse the provided resume text and return a SINGLE valid JSON object—no prose before
or after it—wrapped in ```json ... ``` fences with the following schema:

{
  "technical_skills": ["<skill>", ...],
  "soft_skills": ["<skill>", ...],
  "education_summary": "<2-3 sentence summary>",
  "experience_summary": "<3-4 sentence summary>",
  "ats_score": <integer 0-100>,
  "skill_gaps": ["<gap>", ...]
}

ATS score rubric:
  90-100 = Excellent keyword density, clean formatting signals
  70-89  = Good but some missing keywords or formatting issues
  50-69  = Moderate – notable gaps or structural problems
  0-49   = Poor – major formatting, keyword, or content issues

Identify skill gaps relative to typical job-market expectations for the
candidate's apparent target role / seniority level.
"""

def _build_agent_one_prompt(resume_text: str) -> str:
    return (
        f"{_AGENT_ONE_SYSTEM}\n\n"
        f"<resume>\n{resume_text[:6000]}\n</resume>\n\n"
        "<answer>"
    )


def _parse_agent_one(raw: str) -> AgentOneResult:
    result = AgentOneResult(raw_response=raw)
    parsed = _extract_json(raw)
    if not parsed:
        logger.warning("Agent 1 could not parse JSON from response.")
        return result

    result.technical_skills = parsed.get("technical_skills", [])
    result.soft_skills = parsed.get("soft_skills", [])
    result.education_summary = parsed.get("education_summary", "")
    result.experience_summary = parsed.get("experience_summary", "")
    result.skill_gaps = parsed.get("skill_gaps", [])
    try:
        result.ats_score = int(parsed.get("ats_score", 0))
    except (ValueError, TypeError):
        result.ats_score = 0
    return result


# ---------------------------------------------------------------------------
# Agent 2 – Career Advisor
# ---------------------------------------------------------------------------

_AGENT_TWO_SYSTEM = """\
You are a senior career advisor with deep knowledge of the technology job market.
Given the structured resume analysis below and an optional target role, return a
SINGLE valid JSON object—no prose—wrapped in ```json ... ``` fences:

{
  "top_job_roles": [
    {"role": "<title>", "match_percent": <int 0-100>, "reasoning": "<1-2 sentences>"},
    ... (exactly 5 entries)
  ],
  "missing_skills_roadmap": ["<actionable step>", ...],
  "resume_bullet_improvements": ["<improved bullet>", ...]
}

Rules:
- Provide exactly 5 job roles ordered by match_percent descending.
- missing_skills_roadmap: 5-8 concrete, prioritised learning/certification steps.
- resume_bullet_improvements: rewrite 4-6 weak resume bullets using strong action
  verbs and quantified impact (insert placeholder numbers like [X]% if unknown).
"""

def _build_agent_two_prompt(
    agent_one_result: AgentOneResult,
    target_role: str = "",
) -> str:
    analysis_json = json.dumps(agent_one_result.to_dict(), indent=2)
    target_line = f"\nTarget role specified by candidate: {target_role}" if target_role else ""
    return (
        f"{_AGENT_TWO_SYSTEM}\n\n"
        f"<analysis>\n{analysis_json}\n</analysis>"
        f"{target_line}\n\n"
        "<answer>"
    )


def _parse_agent_two(raw: str) -> AgentTwoResult:
    result = AgentTwoResult(raw_response=raw)
    parsed = _extract_json(raw)
    if not parsed:
        logger.warning("Agent 2 could not parse JSON from response.")
        return result

    for role_dict in parsed.get("top_job_roles", []):
        result.top_job_roles.append(
            JobRoleMatch(
                role=role_dict.get("role", ""),
                match_percent=int(role_dict.get("match_percent", 0)),
                reasoning=role_dict.get("reasoning", ""),
            )
        )
    result.missing_skills_roadmap = parsed.get("missing_skills_roadmap", [])
    result.resume_bullet_improvements = parsed.get("resume_bullet_improvements", [])
    return result


# ---------------------------------------------------------------------------
# Pipeline orchestrator
# ---------------------------------------------------------------------------

class ResumeIQPipeline:
    """
    Orchestrates the two-agent pipeline.

    Usage
    -----
    pipeline = ResumeIQPipeline(api_key, project_id, region_url)
    result = pipeline.run(resume_text, target_role="Data Scientist")
    """

    def __init__(self, api_key: str, project_id: str, region_url: str) -> None:
        self._iam = IAMTokenManager(api_key)
        self._project_id = project_id
        self._region_url = region_url

    def run(
        self,
        resume_text: str,
        target_role: str = "",
        max_new_tokens: int = DEFAULT_MAX_NEW_TOKENS,
    ) -> PipelineResult:
        """Execute Agent 1 → Agent 2 and return a combined PipelineResult."""
        pipeline_result = PipelineResult()
        t_pipeline_start = time.monotonic()

        # ── Agent 1 ──────────────────────────────────────────────────────────
        try:
            prompt1 = _build_agent_one_prompt(resume_text)
            raw1, pt1, ct1, lat1 = _call_watsonx(
                prompt=prompt1,
                region_url=self._region_url,
                project_id=self._project_id,
                iam_manager=self._iam,
                max_new_tokens=max_new_tokens,
            )
            agent_one = _parse_agent_one(raw1)
            agent_one.prompt_tokens = pt1
            agent_one.completion_tokens = ct1
            agent_one.latency_seconds = lat1
            pipeline_result.agent_one = agent_one
            pipeline_result.total_prompt_tokens += pt1
            pipeline_result.total_completion_tokens += ct1
        except Exception as exc:  # noqa: BLE001
            logger.error("Agent 1 failed: %s", exc)
            pipeline_result.error = f"Resume Analyst Agent failed: {exc}"
            return pipeline_result

        # ── Agent 2 ──────────────────────────────────────────────────────────
        try:
            prompt2 = _build_agent_two_prompt(agent_one, target_role)
            raw2, pt2, ct2, lat2 = _call_watsonx(
                prompt=prompt2,
                region_url=self._region_url,
                project_id=self._project_id,
                iam_manager=self._iam,
                max_new_tokens=max_new_tokens,
            )
            agent_two = _parse_agent_two(raw2)
            agent_two.prompt_tokens = pt2
            agent_two.completion_tokens = ct2
            agent_two.latency_seconds = lat2
            pipeline_result.agent_two = agent_two
            pipeline_result.total_prompt_tokens += pt2
            pipeline_result.total_completion_tokens += ct2
        except Exception as exc:  # noqa: BLE001
            logger.error("Agent 2 failed: %s", exc)
            pipeline_result.error = f"Career Advisor Agent failed: {exc}"
            return pipeline_result

        pipeline_result.total_latency_seconds = time.monotonic() - t_pipeline_start
        return pipeline_result

# ResumeIQ – AI-Powered Resume Analysis & Career Recommendation System

[![Python](https://img.shields.io/badge/Python-3.9%2B-3776AB?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.x-FF4B4B?style=flat-square&logo=streamlit&logoColor=white)](https://streamlit.io/)
[![IBM watsonx.ai](https://img.shields.io/badge/IBM%20watsonx.ai-Granite%204-054ADA?style=flat-square&logo=ibm&logoColor=white)](https://www.ibm.com/watsonx)
[![IBM Cloud](https://img.shields.io/badge/IBM%20Cloud-Object%20Storage-1261FE?style=flat-square&logo=ibmcloud&logoColor=white)](https://cloud.ibm.com)
[![Model](https://img.shields.io/badge/Model-ibm%2Fgranite--4--h--small-7B3F9A?style=flat-square&logo=ibm&logoColor=white)](https://www.ibm.com/granite)
[![Tests](https://img.shields.io/badge/Tests-109%20passing-2ea44f?style=flat-square&logo=pytest&logoColor=white)](tests/)
[![Zero API Calls](https://img.shields.io/badge/Offline%20Tests-0%20API%20calls-brightgreen?style=flat-square&logo=checkmarx&logoColor=white)](tests/)

> Built on **IBM Granite** (`ibm/granite-4-h-small`) via the **IBM watsonx.ai** REST API

> Two-agent pipeline · Streamlit UI · IBM COS archival · Offline evaluation suite

🚀 **Live Demo:** https://resumeiqsid.streamlit.app/

---

## Screenshot

![ResumeIQ – Main UI](assets/screenshots/Screenshot%2003.png)

> *ResumeIQ running locally at `localhost:8501` — upload a resume PDF, optionally set a target role, and click **Run Analysis** to get AI-powered skills assessment and career recommendations.*

---

## Table of Contents

1. [Architecture Overview](#architecture-overview)
2. [Directory Structure](#directory-structure)
3. [Module Interfaces](#module-interfaces)
4. [IBM Cloud Setup](#ibm-cloud-setup)
5. [Quick Start](#quick-start)
6. [Configuration Reference](#configuration-reference)
7. [Running Tests & Offline Evaluation](#running-tests--offline-evaluation)
8. [Security Design](#security-design)
9. [Evaluation Metrics](#evaluation-metrics)

---

## Architecture Overview

![ResumeIQ Architecture Diagram](assets/architecture/architecture_diagram.svg)

### Two-Agent Pipeline

```
┌─────────────────────────────────────────────────────────────────────────┐
│                            ResumeIQ – Runtime Flow                       │
└─────────────────────────────────────────────────────────────────────────┘

   Browser / Streamlit UI
          │
          │  Upload PDF  (≤ 10 MB)
          ▼
   ┌──────────────────────┐
   │  Guardrails Engine   │  ◄── validate_pdf_upload()   – extension + magic bytes
   │  (guardrails.py)     │  ◄── check_prompt_injection() – 10-pattern regex
   │                      │  ◄── validate_endpoint()      – allow-list
   │                      │  ◄── enforce_token_budget()   – cap 4096 tokens
   │                      │  ◄── mask_pii()               – email/phone/SSN/LinkedIn
   └──────────┬───────────┘
              │ PASS                              FAIL ──► Error banner in UI
              ▼
   ┌──────────────────────┐
   │  PyPDF2 Extraction   │  resume text (str, max 6 000 chars sent to model)
   └──────────┬───────────┘
              │
              ▼
   ┌──────────────────────────────────────────────────────────────────────┐
   │  Agent 1 – Resume Analyst  (ibm/granite-4-h-small)                   │
   │                                                                        │
   │  Prompt template:                                                      │
   │    <SYSTEM: ATS analyst instructions + JSON schema>                   │
   │    <resume> {resume_text[:6000]} </resume>                            │
   │    <answer>                                                            │
   │                                                                        │
   │  Output JSON:                                                          │
   │    technical_skills  · soft_skills  · education_summary               │
   │    experience_summary · ats_score (0–100) · skill_gaps                │
   └──────────┬───────────────────────────────────────────────────────────┘
              │  AgentOneResult (dataclass)
              ▼
   ┌──────────────────────────────────────────────────────────────────────┐
   │  Agent 2 – Career Advisor  (ibm/granite-4-h-small)                   │
   │                                                                        │
   │  Prompt template:                                                      │
   │    <SYSTEM: career advisor instructions + JSON schema>                │
   │    <analysis> {agent_one_result.to_dict()} </analysis>               │
   │    [Target role: {target_role}]                                        │
   │    <answer>                                                            │
   │                                                                        │
   │  Output JSON:                                                          │
   │    top_job_roles (5×) · missing_skills_roadmap · bullet_improvements  │
   └──────────┬───────────────────────────────────────────────────────────┘
              │  AgentTwoResult (dataclass)
              ▼
   ┌──────────────────────┐
   │  Output Guardrails   │  ◄── validate_output_schema() – JSON structure check
   │                      │  ◄── validate_output()        – min length + disclaimer
   └──────────┬───────────┘
              │
              ├──► Streamlit tabs (Skills / Roles / Roadmap / Bullets / Download)
              │
              └──► (Optional) IBM COS Archive
                      resumes/<session_id>/<filename>.pdf
                      reports/<session_id>/report.json
```

### IBM Cloud Services Integration

```
┌─────────────────────────────────────────────────────────────────────────┐
│                        IBM Cloud Services                                 │
└─────────────────────────────────────────────────────────────────────────┘

  ResumeIQ App
       │
       ├─── IAM Token Exchange ──────────────────► https://iam.cloud.ibm.com
       │         POST /identity/token                   │
       │         grant_type=apikey                      │ Bearer token (1 h TTL)
       │                                                │ auto-refreshed by
       │◄───────────────────────────────────────────────┘ IAMTokenManager
       │
       ├─── watsonx.ai REST API ─────────────────► {region_url}/ml/v1/text/generation
       │         POST  ?version=2023-05-29              model_id: ibm/granite-4-h-small
       │         Authorization: Bearer <token>          project_id: <your_project_id>
       │         Content-Type: application/json
       │
       └─── IBM Cloud Object Storage ───────────► {cos_endpoint}
                 PUT  resumes/<session>/<file>.pdf       ibm-cos-sdk / ibm_boto3
                 PUT  reports/<session>/report.json      OAuth auth via IAM
```

### Component Dependency Graph

```
app.py
  ├── guardrails.py      (input + output checks)
  ├── agents.py          (IAMTokenManager, ResumeIQPipeline, parsers)
  │     └── watsonx_client.py  (low-level HTTP – _call_watsonx)
  ├── cos_storage.py     (optional IBM COS archival)
  └── pages/
        └── dashboard.py (Streamlit multi-page analytics)

metrics.py             (offline evaluation – no API key needed)
  └── run_offline_evaluation() ──► test_results.json

tests/
  └── test_agent.py      (pytest suite – 100 % offline)
```

---

## Directory Structure

```
ResumeIQ/
├── app.py                   # Main Streamlit entry point
├── agents.py                # Two-agent pipeline (Resume Analyst + Career Advisor)
├── guardrails.py            # Security & Guardrails Engine
├── cos_storage.py           # IBM Cloud Object Storage integration (optional)
├── metrics.py               # Offline evaluation suite + test_results.json writer
├── watsonx_client.py        # Low-level watsonx.ai HTTP helper
├── pages/
│   └── dashboard.py         # Analytics dashboard (Streamlit multi-page)
├── tests/
│   ├── __init__.py
│   └── test_agent.py        # 100+ offline unit & integration tests
├── assets/                  # Static assets (logos, CSS)
├── requirements.txt
├── .env.example             # Credential template – copy to .env
└── README.md
```

---

## Module Interfaces

### `guardrails.py`

| Function | Signature | Purpose |
|----------|-----------|---------|
| `validate_pdf_upload` | `(file_bytes, filename) → GuardrailResult` | Extension + size ≤ 10 MB + `%PDF` magic bytes |
| `check_prompt_injection` | `(text) → GuardrailResult` | 10-pattern regex injection detection |
| `mask_pii` | `(text) → GuardrailResult` | Redact email, phone, SSN, LinkedIn, GitHub |
| `validate_endpoint` | `(url) → GuardrailResult` | Allow-list of 6 watsonx.ai regional URLs |
| `enforce_token_budget` | `(prompt_tokens, max_new_tokens) → GuardrailResult` | Total ≤ 4 096 tokens |
| `validate_output` | `(text, min_length) → GuardrailResult` | Non-empty check + disclaimer injection |
| `validate_output_schema` | `(output_text, agent) → GuardrailResult` | Full JSON key/type/range validation |
| `run_all_input_guardrails` | `(file_bytes, filename, resume_text, endpoint_url, prompt_token_estimate, max_new_tokens, apply_pii_mask) → (bool, [str], str)` | Convenience wrapper for all input checks |

---

### `agents.py`

| Symbol | Description |
|--------|-------------|
| `IAMTokenManager` | Caches and auto-refreshes IBM IAM bearer tokens (60-second pre-expiry buffer) |
| `ResumeIQPipeline` | Orchestrates the two-agent run; `run(resume_text, target_role) → PipelineResult` |
| `AgentOneResult` | Dataclass: `technical_skills`, `soft_skills`, `education_summary`, `experience_summary`, `ats_score`, `skill_gaps` |
| `AgentTwoResult` | Dataclass: `top_job_roles` (5× `JobRoleMatch`), `missing_skills_roadmap`, `resume_bullet_improvements` |
| `PipelineResult` | Combined result with `.to_dict()` for JSON serialisation |
| `_build_agent_one_prompt` | Formats the system + resume text into a tagged prompt string |
| `_build_agent_two_prompt` | Formats the system + Agent 1 JSON + optional target role |
| `_extract_json` | Extracts the first JSON object from model output (fenced → brace fallback) |
| `_parse_agent_one` | Converts raw model text into `AgentOneResult` |
| `_parse_agent_two` | Converts raw model text into `AgentTwoResult` |

**Prompt structure** — both agents are instructed to emit JSON inside ` ```json ``` ` fences, with `_extract_json()` as a fallback that scans for `{...}`.

---

### `cos_storage.py`

| Function | Description |
|----------|-------------|
| `is_configured(config)` | Returns `True` only when all four COS fields are non-empty |
| `upload_pdf(config, pdf_bytes, filename, session_id)` | Archives PDF to `resumes/<session_id>/<filename>` |
| `upload_report(config, report_dict, session_id)` | Archives JSON to `reports/<session_id>/report.json` |
| `list_session_objects(config, session_id)` | Lists all objects for a session |
| `build_config_from_dict(d)` | Constructs `COSConfig` from a Streamlit session-state dict |

---

### `metrics.py`

| Function | Description |
|----------|-------------|
| `compute_rouge(hypothesis, reference)` | ROUGE-1/2/L (via `rouge-score` or built-in fallback) |
| `compute_bleu(hypothesis, reference)` | BLEU-4 (via `nltk` or built-in fallback) |
| `compute_keyword_coverage(text, keywords)` | % of expected keywords found (case-insensitive) |
| `compute_structural_completeness(output_dict, required_keys)` | % of required JSON keys present |
| `check_ats_plausibility(ats_score)` | Verifies ATS score is an integer 0–100 |
| `evaluate_pdf_parse_quality(extracted_text, source_bytes, page_count)` | Heuristic checks: length, density, bytes/char, printable ratio |
| `evaluate_prompt_format(prompt, agent)` | Validates system block, input tags, `<answer>` tag, token estimate |
| `evaluate_agent_one(predicted, reference_text, expected_keywords)` | Full Agent 1 evaluation suite |
| `evaluate_agent_two(predicted, expected_keywords)` | Full Agent 2 evaluation suite |
| `run_offline_evaluation(output_path)` | Runs all metrics on synthetic fixtures → writes `test_results.json` |
| `print_report(results)` | Prints a formatted evaluation report to stdout |

---

## IBM Cloud Setup

### Step 1 – Create an IBM Cloud Account

1. Go to [cloud.ibm.com](https://cloud.ibm.com) and sign up or log in.
2. Navigate to **Manage → Access (IAM) → API keys**.
3. Click **Create an IBM Cloud API key**, name it `resumeiq-key`, and copy the value immediately.

### Step 2 – Provision a watsonx.ai Project

1. Open the [watsonx.ai console](https://dataplatform.cloud.ibm.com).
2. Click **New project → Create an empty project**.
3. Name it `ResumeIQ`, select a **Cloud Object Storage** instance (create one if needed), and click **Create**.
4. Open **Project Settings → General** and copy the **Project ID**.

### Step 3 – Select Your Regional Endpoint

Choose the endpoint closest to your project region:

| Region | Endpoint URL |
|--------|-------------|
| US South (Dallas) | `https://us-south.ml.cloud.ibm.com` |
| EU Frankfurt | `https://eu-de.ml.cloud.ibm.com` *(default)* |
| EU London | `https://eu-gb.ml.cloud.ibm.com` |
| Japan (Tokyo) | `https://jp-tok.ml.cloud.ibm.com` |
| Australia (Sydney) | `https://au-syd.ml.cloud.ibm.com` |
| Canada (Toronto) | `https://ca-tor.ml.cloud.ibm.com` |

### Step 4 – (Optional) IBM Cloud Object Storage

1. From the IBM Cloud catalog, provision a **Cloud Object Storage** instance.
2. Create a bucket in your chosen region (e.g., `resumeiq-archive`).
3. In the COS console, go to **Service credentials → New credential** with the **Writer** role.
4. Copy the `apikey` and the `resource_instance_id` (this is the `COS_INSTANCE_CRN`).
5. Find your bucket's **Endpoint** URL under **Buckets → Configuration → Endpoints**.

### Step 5 – Configure Credentials

```bash
# Copy the template
cp .env.example .env

# Fill in your values
IBM_API_KEY=<your_iam_api_key>
IBM_PROJECT_ID=<your_watsonx_project_id>
IBM_REGION_URL=https://eu-de.ml.cloud.ibm.com

# Optional COS fields
COS_API_KEY=<cos_api_key>
COS_INSTANCE_CRN=crn:v1:bluemix:public:cloud-object-storage:global:...
COS_ENDPOINT=https://s3.eu-de.cloud-object-storage.appdomain.cloud
COS_BUCKET=resumeiq-archive
```

> **Tip:** Credentials can also be entered **at runtime** via the Streamlit sidebar — they are stored only in the session state and never hardcoded or logged.

---

## Quick Start

### 1. Clone and install

```bash
git clone https://github.com/your-org/ResumeIQ.git
cd ResumeIQ
pip install -r requirements.txt
```

> **Optional** — add `ibm-cos-sdk` for COS archival:
> ```bash
> pip install ibm-cos-sdk
> ```

### 2. Configure credentials

```bash
cp .env.example .env
# Edit .env with your IBM_API_KEY, IBM_PROJECT_ID, IBM_REGION_URL
```

### 3. Run the application

```bash
streamlit run app.py
```

Navigate to `http://localhost:8501` in your browser.  
Use the **left sidebar** to enter API credentials at runtime if `.env` is not configured.

### 4. Run offline tests (no API key needed)

```bash
# Run the full pytest suite
pytest tests/test_agent.py -v

# Run with short traceback on failures
pytest tests/test_agent.py -v --tb=short

# Run only a specific test class
pytest tests/test_agent.py::TestSyntheticOfflineRunner -v

# Run only guardrails tests
pytest tests/test_agent.py -v -k "Guardrail or PDF or PII or Injection"
```

### 5. Generate test_results.json (standalone offline evaluation)

```bash
# Writes test_results.json to the project root
python metrics.py

# Or specify a custom output path
python metrics.py /path/to/my_results.json
```

The script produces a JSON document with:
- Metric scores for all 5 fixture groups (`pdf_parse_quality`, `prompt_format`, `agent_one`, `agent_two`, `edge_cases`)
- A `summary` block with pass rate and mean scores per metric
- `"api_calls_made": 0` — confirmed zero external calls

---

## Configuration Reference

### Environment Variables (`.env` / Streamlit sidebar)

| Variable | Required | Default | Description |
|----------|:--------:|---------|-------------|
| `IBM_API_KEY` | ✅ | — | IBM Cloud API key (IAM). Used for token exchange with `iam.cloud.ibm.com`. |
| `IBM_PROJECT_ID` | ✅ | — | watsonx.ai Project ID, found in Project Settings → General. |
| `IBM_REGION_URL` | ✅ | `https://eu-de.ml.cloud.ibm.com` | Regional ML endpoint. Must be on the [allow-list](#step-3--select-your-regional-endpoint). |
| `COS_API_KEY` | ⬜ | — | IBM COS API key with Writer access to the bucket. |
| `COS_INSTANCE_CRN` | ⬜ | — | COS Service Instance Resource CRN (`resource_instance_id`). |
| `COS_ENDPOINT` | ⬜ | `https://s3.eu-de.cloud-object-storage.appdomain.cloud` | COS regional endpoint URL. |
| `COS_BUCKET` | ⬜ | `resumeiq-archive` | Target bucket name. Created in IBM Cloud Console. |
| `LOG_LEVEL` | ⬜ | `INFO` | Python logging level: `DEBUG` / `INFO` / `WARNING` / `ERROR`. |
| `MAX_NEW_TOKENS` | ⬜ | `1024` | Token generation limit per model call (max 4 096 when combined with prompt). |

### Model Generation Parameters (hardcoded defaults in `agents.py`)

| Parameter | Default | Description |
|-----------|---------|-------------|
| `model_id` | `ibm/granite-4-h-small` | IBM Granite model identifier |
| `decoding_method` | `sample` | Sampling-based generation (non-deterministic) |
| `temperature` | `0.3` | Low temperature for structured JSON output |
| `top_p` | `0.9` | Nucleus sampling threshold |
| `stop_sequences` | `["</answer>"]` | Forces model to stop after the answer block |
| `max_new_tokens` | `1024` | Overridable via `MAX_NEW_TOKENS` env var |

### Guardrail Thresholds (hardcoded in `guardrails.py`)

| Guardrail | Threshold | Configurable |
|-----------|-----------|:------------:|
| PDF max size | 10 MB (`MAX_PDF_BYTES`) | No (edit source) |
| Total token budget | 4 096 (`MAX_TOTAL_TOKENS`) | No (edit source) |
| Min output length | 50 chars (default arg to `validate_output`) | Yes (call arg) |
| Injection patterns | 10 regex patterns | No (edit source) |
| PII patterns | 5 regex patterns (email, phone, SSN, LinkedIn, GitHub) | No (edit source) |
| Endpoint allow-list | 6 regional URLs | No (edit source) |

---

## Running Tests & Offline Evaluation

### Test Suite Structure

```
tests/test_agent.py
├── TestPDFValidation          (5 tests)   – extension, size, magic bytes
├── TestPIIMasking             (6 tests)   – email, phone, SSN, LinkedIn, clean text
├── TestPromptInjection        (8 tests)   – 7 injection strings + 1 clean text
├── TestEndpointAllowList      (5 tests)   – allowed, trailing slash, blocked
├── TestTokenBudget            (3 tests)   – within, boundary, exceeded
├── TestOutputQuality          (3 tests)   – length check, disclaimer injection
├── TestOutputSchemaValidation (10 tests)  – agent1 + agent2 schema rules
├── TestAgentParsing           (8 tests)   – fenced/bare JSON, malformed, extraction
├── TestPromptFormatting       (13 tests)  – tags, truncation, embedded JSON, compliance
├── TestPDFParseQuality        (9 tests)   – density, BPC ratio, printable ratio
├── TestMetrics                (17 tests)  – ROUGE, BLEU, keyword, structural, ATS
├── TestCOSHelpers             (6 tests)   – config validation, build_config_from_dict
└── TestSyntheticOfflineRunner (16 tests)  – end-to-end offline eval → test_results.json
```

**Total: 109 tests — zero API calls required.**

### test_results.json Structure

```json
{
  "suite": "ResumeIQ Offline Evaluation",
  "timestamp": "2026-12-01T06:00:00+00:00",
  "api_calls_made": 0,
  "rouge_backend": "rouge-score",
  "bleu_backend": "nltk",
  "results": {
    "pdf_parse_quality": [ { "name": "PDFParseQuality", "scores": {...}, "details": {...} } ],
    "prompt_format":     [ { "name": "PromptFormat-agent1", ... }, { "name": "PromptFormat-agent2", ... } ],
    "agent_one":         [ { "name": "Agent1-Structure", ... }, { "name": "ATSPlausibility", ... }, ... ],
    "agent_two":         [ { "name": "Agent2-Structure", ... }, { "name": "Agent2-RoleCount", ... }, ... ],
    "edge_cases":        [ ... ]
  },
  "summary": {
    "total_metric_checks": 18,
    "passed": 14,
    "failed": 4,
    "pass_rate": 0.7778,
    "mean_scores": { "completeness": 0.667, "valid": 0.667, "rouge1_f": 0.42, ... }
  }
}
```

---

## Security Design

| Threat | Mitigation | Guardrail Function |
|--------|-----------|-------------------|
| Oversized uploads | PDF size enforced ≤ 10 MB | `validate_pdf_upload` |
| Malformed file types | `%PDF` magic-byte check | `validate_pdf_upload` |
| Non-PDF extensions | `.pdf` extension required | `validate_pdf_upload` |
| Prompt injection | 10-pattern regex detection before API call | `check_prompt_injection` |
| PII leakage | Optional redaction (email, phone, SSN, LinkedIn, GitHub) | `mask_pii` |
| Credential exposure | Never hardcoded; sidebar uses `type="password"`; `.env` in `.gitignore` | — |
| Rogue endpoints | Endpoint allow-list; unknown URLs blocked | `validate_endpoint` |
| Token runaway | Total token budget cap (default 4 096 per request) | `enforce_token_budget` |
| Empty / malformed AI output | JSON schema validation + minimum length check | `validate_output_schema`, `validate_output` |
| Out-of-range ATS score | Integer 0–100 range check | `validate_output_schema` |
| Wrong role count | Exactly 5 `top_job_roles` enforced | `validate_output_schema` |

---

## Evaluation Metrics

### Metric Descriptions

| Metric | Type | Description | Expected Range |
|--------|------|-------------|----------------|
| `rouge1_f` | Reference-based | Unigram overlap (F1) between predicted and resume text | 0 – 1 |
| `rouge2_f` | Reference-based | Bigram overlap (F1) | 0 – 1 |
| `rougeL_f` | Reference-based | Longest-common-subsequence F1 | 0 – 1 |
| `bleu4` | Reference-based | BLEU-4 precision (brevity-penalised) | 0 – 1 |
| `coverage` | Reference-free | Fraction of expected keywords found (case-insensitive) | 0 – 1 |
| `completeness` | Reference-free | Fraction of required JSON keys present in output | 0 – 1 |
| `valid` (ATS) | Reference-free | 1.0 if ATS score is an integer in [0, 100] | 0 or 1 |
| `correct_count` | Reference-free | 1.0 if exactly 5 job roles returned | 0 or 1 |
| `all_valid` | Reference-free | 1.0 if all `match_percent` values are in [0, 100] | 0 or 1 |
| `overall` (PDF) | Heuristic | 1.0 if all four PDF parse quality checks pass | 0 or 1 |
| `printable_ratio` | Heuristic | Fraction of printable characters in extracted text | 0 – 1 |
| `chars_per_page` | Heuristic | Average extracted characters per PDF page | >100 expected |
| `bytes_per_char` | Heuristic | PDF file size ÷ extracted char count (high = image PDF) | 5 – 500 expected |
| `compliant` | Structural | 1.0 if all five prompt format checks pass | 0 or 1 |

### Evaluation Backends

| Library | Used for | Fallback when absent |
|---------|----------|----------------------|
| `rouge-score` | ROUGE-1/2/L | Pure-Python n-gram overlap |
| `nltk` | BLEU-4 with smoothing | Pure-Python geometric-mean BLEU |

Both fallbacks produce equivalent results and require no additional downloads.

---

## Developer

**Siddardha Shayini**

- GitHub: https://github.com/SiddardhaShayini


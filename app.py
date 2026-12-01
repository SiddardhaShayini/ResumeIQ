"""
app.py – ResumeIQ Main Streamlit Application
=============================================
Entry point: streamlit run app.py

Layout
------
Sidebar : IBM Cloud credentials (API key, Project ID, Region URL)
          Optional COS credentials
          PII masking toggle
Main    : PDF upload → Run Analysis → Progress stepper → Results cards
          Downloadable TXT / JSON reports
"""

from __future__ import annotations

import json
import logging
import textwrap
import time
import uuid
from io import BytesIO
from typing import Optional

import streamlit as st
import PyPDF2

from agents import ResumeIQPipeline, PipelineResult, AgentOneResult, AgentTwoResult
from guardrails import run_all_input_guardrails, validate_output
from cos_storage import COSConfig, build_config_from_dict, is_configured, upload_pdf, upload_report

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Page config
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="ResumeIQ – AI Career Analysis",
    page_icon="📄",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Shared CSS
# ---------------------------------------------------------------------------
_CSS = """
<style>
/* ── Skill chip ─────────────────────────────────────── */
.riq-chip {
    display: inline-block;
    background: #f0f4ff;
    color: #1e40af;
    border: 1px solid #bfdbfe;
    border-radius: 20px;
    padding: 2px 10px;
    font-size: 0.82rem;
    margin: 2px 3px 2px 0;
    white-space: nowrap;
}
.riq-chip-soft {
    background: #f5f3ff;
    color: #5b21b6;
    border-color: #ddd6fe;
}
.riq-chip-gap {
    background: #fff1f2;
    color: #9f1239;
    border-color: #fecdd3;
}
/* ── Section card ───────────────────────────────────── */
.riq-card {
    background: #f7f8fa;
    border: 1px solid #e5e7eb;
    border-radius: 10px;
    padding: 16px 20px;
    margin-bottom: 14px;
}
.riq-card-title {
    font-size: 0.95rem;
    font-weight: 600;
    color: #374151;
    margin-bottom: 8px;
    letter-spacing: 0.02em;
}
/* ── Job role card ──────────────────────────────────── */
.riq-role-card {
    background: #ffffff;
    border: 1px solid #e5e7eb;
    border-left: 4px solid #3b82d4;
    border-radius: 8px;
    padding: 12px 16px;
    margin-bottom: 10px;
}
.riq-role-title {
    font-weight: 600;
    font-size: 1rem;
    color: #1f2328;
}
.riq-role-pct {
    font-size: 0.88rem;
    color: #3b82d4;
    font-weight: 600;
    float: right;
}
.riq-role-reasoning {
    font-size: 0.85rem;
    color: #57606a;
    margin-top: 4px;
}
/* ── Improvement bullet ─────────────────────────────── */
.riq-improvement {
    background: #f0fdf4;
    border-left: 4px solid #22c55e;
    border-radius: 0 6px 6px 0;
    padding: 8px 14px;
    margin-bottom: 8px;
    font-size: 0.88rem;
    color: #1f2328;
}
/* ── Roadmap step ───────────────────────────────────── */
.riq-roadmap-step {
    display: flex;
    align-items: flex-start;
    gap: 10px;
    margin-bottom: 8px;
}
.riq-step-num {
    min-width: 26px;
    height: 26px;
    background: #3b82d4;
    color: #fff;
    border-radius: 50%;
    display: flex;
    align-items: center;
    justify-content: center;
    font-size: 0.78rem;
    font-weight: 700;
    flex-shrink: 0;
}
.riq-step-text {
    font-size: 0.88rem;
    color: #374151;
    padding-top: 3px;
}
/* ── Progress stepper ───────────────────────────────── */
.riq-stepper {
    display: flex;
    align-items: center;
    justify-content: center;
    gap: 0;
    margin: 24px 0 20px 0;
}
.riq-step-item {
    display: flex;
    flex-direction: column;
    align-items: center;
    min-width: 110px;
}
.riq-step-circle {
    width: 36px;
    height: 36px;
    border-radius: 50%;
    display: flex;
    align-items: center;
    justify-content: center;
    font-size: 1rem;
    font-weight: 700;
    border: 2px solid #d1d5db;
    background: #fff;
    color: #9ca3af;
}
.riq-step-circle.done {
    background: #22c55e;
    border-color: #22c55e;
    color: #fff;
}
.riq-step-circle.active {
    background: #3b82d4;
    border-color: #3b82d4;
    color: #fff;
    box-shadow: 0 0 0 4px #bfdbfe;
}
.riq-step-label {
    font-size: 0.72rem;
    color: #6b7280;
    margin-top: 4px;
    text-align: center;
}
.riq-step-label.active { color: #3b82d4; font-weight: 600; }
.riq-step-label.done   { color: #22c55e; }
.riq-connector {
    flex: 1;
    height: 2px;
    background: #d1d5db;
    margin-bottom: 20px;
    max-width: 60px;
}
.riq-connector.done { background: #22c55e; }
/* ── ATS score badge ────────────────────────────────── */
.riq-ats-badge {
    text-align: center;
    padding: 20px 10px;
    border-radius: 10px;
    background: #f7f8fa;
    border: 1px solid #e5e7eb;
}
.riq-ats-num {
    font-size: 3.2rem;
    font-weight: 800;
    line-height: 1;
}
.riq-ats-label {
    font-size: 0.8rem;
    color: #57606a;
    margin-top: 4px;
}
</style>
"""

# ---------------------------------------------------------------------------
# Session-state defaults
# ---------------------------------------------------------------------------
def _init_session_state() -> None:
    defaults: dict = {
        "session_id": str(uuid.uuid4()),
        "pipeline_result": None,
        "resume_text": "",
        "run_history": [],
        "guardrail_warnings": [],
        "last_filename": "",
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val

_init_session_state()


# ---------------------------------------------------------------------------
# Sidebar – credentials
# ---------------------------------------------------------------------------
def _render_sidebar() -> dict:
    """Render sidebar inputs and return a config dict."""
    st.sidebar.title("⚙️ Configuration")

    st.sidebar.subheader("IBM watsonx.ai")
    api_key = st.sidebar.text_input(
        "IBM Cloud API Key *",
        type="password",
        help="Your IBM Cloud API key with watsonx.ai access.  "
             "Also read from IBM_CLOUD_API_KEY env var if left blank.",
        key="ibm_api_key",
    )
    project_id = st.sidebar.text_input(
        "watsonx Project ID *",
        help="Found in your watsonx.ai project settings.",
        key="ibm_project_id",
    )
    region_url = st.sidebar.selectbox(
        "Region URL *",
        options=[
            "https://eu-de.ml.cloud.ibm.com",
            "https://us-south.ml.cloud.ibm.com",
            "https://eu-gb.ml.cloud.ibm.com",
            "https://jp-tok.ml.cloud.ibm.com",
            "https://au-syd.ml.cloud.ibm.com",
            "https://ca-tor.ml.cloud.ibm.com",
        ],
        help="Select the watsonx.ai regional ML endpoint.",
        key="ibm_region_url",
    )

    st.sidebar.divider()
    st.sidebar.subheader("🔒 Guardrails")
    pii_mask = st.sidebar.toggle(
        "Mask PII before sending to AI",
        value=False,
        help="Redact emails, phone numbers, SSNs, and profile URLs from resume text.",
        key="pii_mask",
    )

    st.sidebar.divider()
    st.sidebar.subheader("☁️ IBM COS (Optional)")
    with st.sidebar.expander("COS Archive Settings", expanded=False):
        cos_api_key = st.text_input("COS API Key", type="password", key="cos_api_key")
        cos_instance_crn = st.text_input("COS Instance CRN", key="cos_instance_crn")
        cos_endpoint = st.text_input(
            "COS Endpoint",
            value="https://s3.eu-de.cloud-object-storage.appdomain.cloud",
            key="cos_endpoint",
        )
        cos_bucket = st.text_input("COS Bucket Name", key="cos_bucket")

    return {
        "api_key": api_key,
        "project_id": project_id,
        "region_url": region_url,
        "pii_mask": pii_mask,
        "cos_api_key": st.session_state.get("cos_api_key", ""),
        "cos_instance_crn": st.session_state.get("cos_instance_crn", ""),
        "cos_endpoint": st.session_state.get("cos_endpoint", ""),
        "cos_bucket": st.session_state.get("cos_bucket", ""),
    }


# ---------------------------------------------------------------------------
# PDF text extraction
# ---------------------------------------------------------------------------
def _extract_text_from_pdf(pdf_bytes: bytes) -> str:
    reader = PyPDF2.PdfReader(BytesIO(pdf_bytes))
    pages = []
    for page in reader.pages:
        text = page.extract_text()
        if text:
            pages.append(text)
    return "\n".join(pages)


# ---------------------------------------------------------------------------
# Progress stepper
# ---------------------------------------------------------------------------
def _stepper(step: int) -> None:
    """
    Render an inline 4-step progress bar.
    step: 0=idle, 1=guardrail, 2=agent1, 3=handoff, 4=agent2, 5=done
    """
    steps = [
        ("🔒", "Guardrails"),
        ("🤖", "Agent 1"),
        ("🔁", "Handoff"),
        ("🎯", "Agent 2"),
    ]
    circles_html = ""
    for i, (icon, label) in enumerate(steps, start=1):
        if i < step:
            circ_cls = "done"
            lbl_cls = "done"
            icon_char = "✓"
        elif i == step:
            circ_cls = "active"
            lbl_cls = "active"
            icon_char = icon
        else:
            circ_cls = ""
            lbl_cls = ""
            icon_char = icon

        circles_html += f'<div class="riq-step-item">'
        circles_html += f'<div class="riq-step-circle {circ_cls}">{icon_char}</div>'
        circles_html += f'<div class="riq-step-label {lbl_cls}">{label}</div>'
        circles_html += "</div>"

        if i < len(steps):
            conn_cls = "done" if i < step else ""
            circles_html += f'<div class="riq-connector {conn_cls}"></div>'

    st.markdown(
        f'<div class="riq-stepper">{circles_html}</div>',
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# Visual card helpers
# ---------------------------------------------------------------------------
def _chip_row(items: list[str], chip_class: str = "riq-chip") -> str:
    return "".join(f'<span class="{chip_class}">{item}</span>' for item in items)


def _skills_card(title: str, items: list[str], chip_class: str, empty_msg: str) -> None:
    chips = _chip_row(items, chip_class) if items else f"<em style='color:#9ca3af'>{empty_msg}</em>"
    st.markdown(
        f'<div class="riq-card">'
        f'<div class="riq-card-title">{title}</div>'
        f'{chips}'
        f"</div>",
        unsafe_allow_html=True,
    )


def _render_ats_badge(score: int) -> None:
    if score >= 70:
        colour = "#16a34a"
    elif score >= 50:
        colour = "#d97706"
    else:
        colour = "#dc2626"
    st.markdown(
        f'<div class="riq-ats-badge">'
        f'<div class="riq-ats-num" style="color:{colour}">{score}</div>'
        f'<div style="font-size:1.1rem;color:#6b7280">/ 100</div>'
        f'<div class="riq-ats-label">ATS Readiness Score</div>'
        f"</div>",
        unsafe_allow_html=True,
    )
    st.progress(score / 100)


def _render_role_card(rank: int, role_name: str, pct: int, reasoning: str) -> None:
    if pct >= 75:
        bar_colour = "#22c55e"
        border_colour = "#22c55e"
    elif pct >= 50:
        bar_colour = "#f59e0b"
        border_colour = "#f59e0b"
    else:
        bar_colour = "#6b7280"
        border_colour = "#d1d5db"

    st.markdown(
        f'<div class="riq-role-card" style="border-left-color:{border_colour}">'
        f'<span class="riq-role-title">#{rank} {role_name}</span>'
        f'<span class="riq-role-pct" style="color:{bar_colour}">{pct}% match</span>'
        f'<div style="clear:both"></div>'
        f'<div style="background:#e5e7eb;border-radius:4px;height:6px;margin:6px 0">'
        f'  <div style="background:{bar_colour};width:{pct}%;height:6px;border-radius:4px"></div>'
        f"</div>"
        f'<div class="riq-role-reasoning">{reasoning}</div>'
        f"</div>",
        unsafe_allow_html=True,
    )


def _render_improvement(text: str) -> None:
    st.markdown(
        f'<div class="riq-improvement">✦ {text}</div>',
        unsafe_allow_html=True,
    )


def _render_roadmap_step(num: int, text: str) -> None:
    st.markdown(
        f'<div class="riq-roadmap-step">'
        f'<div class="riq-step-num">{num}</div>'
        f'<div class="riq-step-text">{text}</div>'
        f"</div>",
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# Report builders
# ---------------------------------------------------------------------------
def _build_txt_report(result: PipelineResult, filename: str) -> str:
    a1: AgentOneResult = result.agent_one  # type: ignore[assignment]
    a2: AgentTwoResult = result.agent_two  # type: ignore[assignment]

    lines = [
        "=" * 70,
        "  ResumeIQ – AI-Powered Resume Analysis Report",
        f"  File: {filename}",
        "=" * 70,
        "",
        "── SECTION 1: RESUME ANALYSIS ─────────────────────────────────────",
        f"ATS Readiness Score: {a1.ats_score}/100",
        "",
        "Technical Skills:",
        *[f"  • {s}" for s in a1.technical_skills],
        "",
        "Soft Skills:",
        *[f"  • {s}" for s in a1.soft_skills],
        "",
        "Education Summary:",
        textwrap.fill(a1.education_summary, 68, initial_indent="  "),
        "",
        "Experience Summary:",
        textwrap.fill(a1.experience_summary, 68, initial_indent="  "),
        "",
        "Identified Skill Gaps:",
        *[f"  • {g}" for g in a1.skill_gaps],
        "",
        "── SECTION 2: CAREER RECOMMENDATIONS ──────────────────────────────",
        "Top 5 Matching Job Roles:",
    ]
    for i, role in enumerate(a2.top_job_roles, start=1):
        lines.append(f"  {i}. {role.role}  ({role.match_percent}% match)")
        lines.append(f"     {role.reasoning}")
    lines += [
        "",
        "Missing Skills Roadmap:",
        *[f"  {i}. {step}" for i, step in enumerate(a2.missing_skills_roadmap, 1)],
        "",
        "Resume Bullet Improvements:",
        *[f"  • {b}" for b in a2.resume_bullet_improvements],
        "",
        "── PERFORMANCE ─────────────────────────────────────────────────────",
        f"Agent 1 latency    : {a1.latency_seconds:.2f} s",
        f"Agent 2 latency    : {a2.latency_seconds:.2f} s",
        f"Total latency      : {result.total_latency_seconds:.2f} s",
        f"Prompt tokens (A1) : {a1.prompt_tokens}",
        f"Output tokens (A1) : {a1.completion_tokens}",
        f"Prompt tokens (A2) : {a2.prompt_tokens}",
        f"Output tokens (A2) : {a2.completion_tokens}",
        f"Total tokens       : {result.total_prompt_tokens + result.total_completion_tokens}",
        "",
        "DISCLAIMER: Generated by IBM Granite via watsonx.ai. For informational",
        "purposes only. Verify all information independently.",
    ]
    return "\n".join(lines)


def _build_json_report(result: PipelineResult, filename: str) -> str:
    report = result.to_dict()
    report["source_file"] = filename
    report["generated_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    return json.dumps(report, indent=2, ensure_ascii=False)


# ---------------------------------------------------------------------------
# Results rendering
# ---------------------------------------------------------------------------
def _render_results(result: PipelineResult, filename: str) -> None:
    a1: AgentOneResult = result.agent_one  # type: ignore[assignment]
    a2: AgentTwoResult = result.agent_two  # type: ignore[assignment]

    tab_analysis, tab_career, tab_raw, tab_download = st.tabs([
        "📊 Resume Analysis",
        "🎯 Career Advice",
        "🔍 Raw Output",
        "⬇️ Download Report",
    ])

    # ── Tab 1: Resume Analysis ────────────────────────────────────────────
    with tab_analysis:
        col_badge, col_meta = st.columns([1, 2])

        with col_badge:
            _render_ats_badge(a1.ats_score)

        with col_meta:
            st.markdown("**Pipeline Performance**")
            m1, m2 = st.columns(2)
            with m1:
                st.metric("Agent 1 Latency", f"{a1.latency_seconds:.2f} s")
                st.metric("Prompt Tokens (A1)", f"{a1.prompt_tokens:,}")
            with m2:
                st.metric("Agent 2 Latency", f"{a2.latency_seconds:.2f} s")
                st.metric("Output Tokens (A1)", f"{a1.completion_tokens:,}")

        st.markdown("---")

        # Technical & Soft Skills cards
        col_tech, col_soft = st.columns(2)
        with col_tech:
            _skills_card(
                "🔧 Technical Skills",
                a1.technical_skills,
                "riq-chip",
                "No technical skills detected.",
            )
        with col_soft:
            _skills_card(
                "🤝 Soft Skills",
                a1.soft_skills,
                "riq-chip riq-chip-soft",
                "No soft skills detected.",
            )

        # Strengths (non-empty technical + soft combined, top 8)
        strengths = (a1.technical_skills + a1.soft_skills)[:8]
        if strengths:
            _skills_card(
                "⭐ Key Strengths",
                strengths,
                "riq-chip",
                "",
            )

        # Skill gaps card
        _skills_card(
            "⚠️ Missing / Weak Skills",
            a1.skill_gaps,
            "riq-chip riq-chip-gap",
            "No significant skill gaps identified.",
        )

        # Education + Experience
        col_edu, col_exp = st.columns(2)
        with col_edu:
            st.markdown(
                '<div class="riq-card">'
                '<div class="riq-card-title">📚 Education Summary</div>'
                f'<p style="font-size:0.88rem;color:#374151;margin:0">'
                f'{a1.education_summary or "—"}</p></div>',
                unsafe_allow_html=True,
            )
        with col_exp:
            st.markdown(
                '<div class="riq-card">'
                '<div class="riq-card-title">💼 Experience Summary</div>'
                f'<p style="font-size:0.88rem;color:#374151;margin:0">'
                f'{a1.experience_summary or "—"}</p></div>',
                unsafe_allow_html=True,
            )

    # ── Tab 2: Career Advice ─────────────────────────────────────────────
    with tab_career:
        st.markdown("### 🏆 Recommended Job Roles")
        for i, role in enumerate(a2.top_job_roles, start=1):
            _render_role_card(i, role.role, role.match_percent, role.reasoning)

        st.markdown("---")
        st.markdown("### 🗺️ Missing Skills Roadmap")
        for step_num, step in enumerate(a2.missing_skills_roadmap, start=1):
            _render_roadmap_step(step_num, step)

        st.markdown("---")
        st.markdown("### ✏️ Resume Improvements")
        for bullet in a2.resume_bullet_improvements:
            _render_improvement(bullet)

        # Agent 2 token info
        st.markdown(
            f"<small style='color:#9ca3af'>Agent 2 · "
            f"{a2.latency_seconds:.2f} s · "
            f"{a2.prompt_tokens:,} prompt / {a2.completion_tokens:,} output tokens</small>",
            unsafe_allow_html=True,
        )

    # ── Tab 3: Raw Output ────────────────────────────────────────────────
    with tab_raw:
        with st.expander("Agent 1 – Resume Analyst – Raw Model Response", expanded=False):
            st.code(a1.raw_response or "(empty)", language="json")
        with st.expander("Agent 2 – Career Advisor – Raw Model Response", expanded=False):
            st.code(a2.raw_response or "(empty)", language="json")

    # ── Tab 4: Download ──────────────────────────────────────────────────
    with tab_download:
        st.markdown("### ⬇️ Download Your Report")
        st.caption(
            "⚠️ Disclaimer: This report is AI-generated and is for informational "
            "purposes only. It does not constitute professional career advice."
        )

        col_txt, col_json = st.columns(2)
        txt_report = _build_txt_report(result, filename)
        json_report = _build_json_report(result, filename)
        sid = st.session_state["session_id"][:8]

        with col_txt:
            st.markdown(
                '<div class="riq-card"><div class="riq-card-title">📄 Plain Text Report</div>'
                "<p style='font-size:0.83rem;color:#57606a;margin:0 0 10px 0'>"
                "Human-readable summary including all skills, job roles, roadmap, "
                "and performance stats.</p></div>",
                unsafe_allow_html=True,
            )
            st.download_button(
                label="📄 Download TXT",
                data=txt_report.encode("utf-8"),
                file_name=f"resumeiq_report_{sid}.txt",
                mime="text/plain",
                use_container_width=True,
            )

        with col_json:
            st.markdown(
                '<div class="riq-card"><div class="riq-card-title">📦 JSON Report</div>'
                "<p style='font-size:0.83rem;color:#57606a;margin:0 0 10px 0'>"
                "Machine-readable structured output – ideal for integration with "
                "other tools or further processing.</p></div>",
                unsafe_allow_html=True,
            )
            st.download_button(
                label="📦 Download JSON",
                data=json_report.encode("utf-8"),
                file_name=f"resumeiq_report_{sid}.json",
                mime="application/json",
                use_container_width=True,
            )


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main() -> None:
    st.markdown(_CSS, unsafe_allow_html=True)
    cfg = _render_sidebar()

    st.title("📄 ResumeIQ – AI-Powered Resume Analysis")
    st.markdown(
        "Upload your resume PDF, optionally specify a target role, then click "
        "**Run Analysis** to receive a structured skills assessment and tailored "
        "career recommendations powered by **IBM Granite** (ibm/granite-4-h-small) "
        "via watsonx.ai."
    )

    # COS config
    cos_config: Optional[COSConfig] = build_config_from_dict({
        "cos_api_key": cfg["cos_api_key"],
        "cos_instance_crn": cfg["cos_instance_crn"],
        "cos_endpoint": cfg["cos_endpoint"],
        "cos_bucket": cfg["cos_bucket"],
    })

    if is_configured(cos_config):
        st.sidebar.success("☁️ COS archival active")
    else:
        st.sidebar.info("☁️ COS archival disabled (optional)")

    # Upload + target role
    col_upload, col_role = st.columns([2, 1])
    with col_upload:
        uploaded_file = st.file_uploader(
            "Upload Resume (PDF, max 10 MB)",
            type=["pdf"],
            help="Only PDF files are accepted.",
        )
    with col_role:
        target_role = st.text_input(
            "Target Role (optional)",
            placeholder="e.g. Senior Data Scientist",
            help="Providing a target role sharpens career recommendations.",
        )

    run_btn = st.button(
        "🚀 Run Analysis",
        type="primary",
        disabled=(uploaded_file is None or not cfg["api_key"] or not cfg["project_id"]),
    )

    if not cfg["api_key"] or not cfg["project_id"]:
        st.warning("⚠️ Enter your IBM Cloud API Key and Project ID in the sidebar to continue.")

    # ── Analysis execution ───────────────────────────────────────────────
    if run_btn and uploaded_file:
        pdf_bytes = uploaded_file.read()
        st.session_state["last_filename"] = uploaded_file.name
        status_placeholder = st.empty()

        # ── Step 1: Guardrails ────────────────────────────────────────
        with status_placeholder.container():
            _stepper(1)
            with st.spinner("🔒 Running guardrail checks on uploaded file…"):
                passed, messages, _ = run_all_input_guardrails(
                    file_bytes=pdf_bytes,
                    filename=uploaded_file.name,
                    resume_text="",
                    endpoint_url=cfg["region_url"],
                    prompt_token_estimate=0,
                    max_new_tokens=1024,
                    apply_pii_mask=False,
                )

        if not passed:
            status_placeholder.empty()
            for msg in messages:
                st.error(f"❌ Guardrail failed: {msg}")
            st.stop()

        # Extract text
        with status_placeholder.container():
            _stepper(1)
            with st.spinner("📖 Extracting text from PDF…"):
                try:
                    resume_text = _extract_text_from_pdf(pdf_bytes)
                except Exception as exc:
                    status_placeholder.empty()
                    st.error(f"PDF text extraction failed: {exc}")
                    st.stop()

        if not resume_text.strip():
            status_placeholder.empty()
            st.error("Could not extract any text from the PDF. It may be a scanned image.")
            st.stop()

        # Text-level guardrails (injection + PII)
        with status_placeholder.container():
            _stepper(1)
            with st.spinner("🔍 Checking extracted text for injection / PII…"):
                text_passed, text_messages, final_text = run_all_input_guardrails(
                    file_bytes=pdf_bytes,
                    filename=uploaded_file.name,
                    resume_text=resume_text,
                    endpoint_url=cfg["region_url"],
                    prompt_token_estimate=len(resume_text) // 4,
                    max_new_tokens=1024,
                    apply_pii_mask=cfg["pii_mask"],
                )

        if not text_passed:
            status_placeholder.empty()
            for msg in text_messages:
                st.error(f"❌ Guardrail failed: {msg}")
            st.stop()

        st.session_state["guardrail_warnings"] = text_messages
        st.session_state["resume_text"] = final_text

        # COS – archive PDF
        if is_configured(cos_config):
            with status_placeholder.container():
                _stepper(1)
                with st.spinner("☁️ Archiving PDF to COS…"):
                    upload_pdf(
                        cos_config, pdf_bytes,
                        uploaded_file.name, st.session_state["session_id"]
                    )

        # ── Step 2: Agent 1 ───────────────────────────────────────────
        with status_placeholder.container():
            _stepper(2)
            agent1_spinner = st.spinner("🤖 Agent 1 (Resume Analyst) analysing your resume…")

        pipeline = ResumeIQPipeline(
            api_key=cfg["api_key"],
            project_id=cfg["project_id"],
            region_url=cfg["region_url"],
        )

        try:
            with agent1_spinner:
                # We call the full pipeline; the stepper is cosmetic
                pass

            # ── Step 3: Handoff guardrail ─────────────────────────────
            with status_placeholder.container():
                _stepper(3)
                st.info("🔁 Handoff: validating Agent 1 output before forwarding to Agent 2…")

            # ── Step 4: Agent 2 ───────────────────────────────────────
            with status_placeholder.container():
                _stepper(4)
                with st.spinner(
                    "🎯 Agent 2 (Career Advisor) generating recommendations…\n\n"
                    "*(This may take 20–60 seconds.)*"
                ):
                    result: PipelineResult = pipeline.run(final_text, target_role=target_role)

        except Exception as exc:
            status_placeholder.empty()
            st.error(f"Pipeline error: {exc}")
            st.stop()

        status_placeholder.empty()

        if not result.succeeded:
            st.error(f"❌ Pipeline failed: {result.error}")
            st.stop()

        # Output quality check
        raw_combined = (
            (result.agent_one.raw_response or "") +
            (result.agent_two.raw_response or "")
        )
        out_check = validate_output(raw_combined)
        if not out_check.passed:
            st.warning(f"Output quality warning: {out_check.message}")

        st.session_state["pipeline_result"] = result

        # COS – archive report
        if is_configured(cos_config):
            with st.spinner("☁️ Archiving report to COS…"):
                upload_report(cos_config, result.to_dict(), st.session_state["session_id"])

        # Update run history (for dashboard)
        st.session_state["run_history"].append({
            "session_id": st.session_state["session_id"],
            "filename": uploaded_file.name,
            "ats_score": result.agent_one.ats_score,
            "latency": result.total_latency_seconds,
            "agent1_latency": result.agent_one.latency_seconds,
            "agent2_latency": result.agent_two.latency_seconds,
            "prompt_tokens": result.total_prompt_tokens,
            "completion_tokens": result.total_completion_tokens,
            "agent1_prompt_tokens": result.agent_one.prompt_tokens,
            "agent1_completion_tokens": result.agent_one.completion_tokens,
            "agent2_prompt_tokens": result.agent_two.prompt_tokens,
            "agent2_completion_tokens": result.agent_two.completion_tokens,
            "skill_gaps_count": len(result.agent_one.skill_gaps),
            "guardrail_warnings": len(st.session_state["guardrail_warnings"]),
            "target_role": target_role or "—",
        })

        # Guardrail warning notices
        for warn in text_messages:
            st.warning(f"⚠️ {warn}")

        st.success("✅ Analysis complete!")

    # ── Display results ──────────────────────────────────────────────────
    if st.session_state["pipeline_result"]:
        filename = st.session_state.get("last_filename") or (
            uploaded_file.name if uploaded_file else "resume.pdf"
        )
        _render_results(st.session_state["pipeline_result"], filename)


if __name__ == "__main__":
    main()

"""
pages/dashboard.py – ResumeIQ Analytics Dashboard
===================================================
Streamlit multi-page: accessible via the left sidebar nav as "Dashboard".
Tracks and visualises per-session analysis metrics stored in
st.session_state["run_history"].

Metrics displayed
-----------------
  • Session KPIs: runs, avg ATS score, avg total latency, total tokens, guardrail pass rate
  • Agent latency breakdown: Agent 1 vs Agent 2 side-by-side per run (Plotly grouped bar)
  • Token breakdown: prompt vs completion per agent per run (Plotly stacked bar)
  • ATS score trend: line chart across runs
  • Skill gap counts per run
  • Guardrail check details: warning count + pass/fail indicator per run
  • Raw run-history table with JSON export
"""

from __future__ import annotations

import json

import streamlit as st

# ---------------------------------------------------------------------------
# Page config
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="ResumeIQ – Dashboard",
    page_icon="📊",
    layout="wide",
)

# ---------------------------------------------------------------------------
# Plotly import (graceful degradation to st.bar_chart if unavailable)
# ---------------------------------------------------------------------------
try:
    import plotly.graph_objects as go
    import plotly.express as px
    _HAS_PLOTLY = True
except ImportError:
    _HAS_PLOTLY = False

try:
    import pandas as pd
    _HAS_PANDAS = True
except ImportError:
    _HAS_PANDAS = False

# ---------------------------------------------------------------------------
# Shared palette
# ---------------------------------------------------------------------------
_BLUE = "#3b82d4"
_VIOLET = "#7c5cd8"
_GREEN = "#22c55e"
_AMBER = "#f59e0b"
_RED = "#ef4444"
_GREY = "#6b7280"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _init_session_defaults() -> None:
    """Ensure run_history exists even if the user lands on this page first."""
    if "run_history" not in st.session_state:
        st.session_state["run_history"] = []


def _safe_avg(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def _run_labels(history: list[dict]) -> list[str]:
    return [
        f"Run {i + 1} · {h.get('filename', '?')[:18]}"
        for i, h in enumerate(history)
    ]


# ---------------------------------------------------------------------------
# Chart renderers
# ---------------------------------------------------------------------------

def _render_latency_breakdown(history: list[dict]) -> None:
    """Grouped bar: Agent 1 vs Agent 2 latency per run."""
    labels = _run_labels(history)
    lat1 = [h.get("agent1_latency", h.get("latency", 0) / 2) for h in history]
    lat2 = [h.get("agent2_latency", h.get("latency", 0) / 2) for h in history]

    if _HAS_PLOTLY:
        fig = go.Figure()
        fig.add_trace(go.Bar(
            name="Agent 1 – Resume Analyst",
            x=labels, y=lat1,
            marker_color=_BLUE,
        ))
        fig.add_trace(go.Bar(
            name="Agent 2 – Career Advisor",
            x=labels, y=lat2,
            marker_color=_VIOLET,
        ))
        fig.update_layout(
            barmode="group",
            xaxis_title="Run",
            yaxis_title="Latency (s)",
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
            margin=dict(l=0, r=0, t=10, b=0),
            height=320,
            plot_bgcolor="#f7f8fa",
            paper_bgcolor="#ffffff",
        )
        fig.update_yaxes(gridcolor="#e5e7eb")
        st.plotly_chart(fig, use_container_width=True)
    else:
        # Fallback
        if _HAS_PANDAS:
            df = pd.DataFrame({"Agent 1 (s)": lat1, "Agent 2 (s)": lat2}, index=labels)
            st.bar_chart(df, color=[_BLUE, _VIOLET])
        else:
            st.bar_chart(dict(zip(labels, [a + b for a, b in zip(lat1, lat2)])))

    st.caption(
        "Grouped bars show individual agent latency. "
        "Agent 1 runs first; Agent 2 receives the structured handoff."
    )


def _render_token_breakdown(history: list[dict]) -> None:
    """Stacked bar: prompt + completion tokens per agent per run."""
    labels = _run_labels(history)
    a1p = [h.get("agent1_prompt_tokens",    h.get("prompt_tokens", 0) // 2) for h in history]
    a1c = [h.get("agent1_completion_tokens", h.get("completion_tokens", 0) // 2) for h in history]
    a2p = [h.get("agent2_prompt_tokens",    h.get("prompt_tokens", 0) // 2) for h in history]
    a2c = [h.get("agent2_completion_tokens", h.get("completion_tokens", 0) // 2) for h in history]

    if _HAS_PLOTLY:
        fig = go.Figure()
        fig.add_trace(go.Bar(name="A1 Prompt",     x=labels, y=a1p, marker_color=_BLUE))
        fig.add_trace(go.Bar(name="A1 Completion", x=labels, y=a1c, marker_color="#93c5fd"))
        fig.add_trace(go.Bar(name="A2 Prompt",     x=labels, y=a2p, marker_color=_VIOLET))
        fig.add_trace(go.Bar(name="A2 Completion", x=labels, y=a2c, marker_color="#c4b5fd"))
        fig.update_layout(
            barmode="stack",
            xaxis_title="Run",
            yaxis_title="Tokens",
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
            margin=dict(l=0, r=0, t=10, b=0),
            height=320,
            plot_bgcolor="#f7f8fa",
            paper_bgcolor="#ffffff",
        )
        fig.update_yaxes(gridcolor="#e5e7eb")
        st.plotly_chart(fig, use_container_width=True)
    else:
        if _HAS_PANDAS:
            df = pd.DataFrame({
                "A1 Prompt": a1p,
                "A1 Completion": a1c,
                "A2 Prompt": a2p,
                "A2 Completion": a2c,
            }, index=labels)
            st.bar_chart(df, color=[_BLUE, "#93c5fd", _VIOLET, "#c4b5fd"])
        else:
            totals = [p + c + pp + cc for p, c, pp, cc in zip(a1p, a1c, a2p, a2c)]
            st.bar_chart(dict(zip(labels, totals)))

    st.caption(
        "Stacked bars show prompt and completion token usage for each agent. "
        "Prompt tokens include the full context; completion tokens are model output."
    )


def _render_ats_trend(history: list[dict]) -> None:
    labels = _run_labels(history)
    scores = [h.get("ats_score", 0) for h in history]

    if _HAS_PLOTLY:
        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=labels, y=scores,
            mode="lines+markers+text",
            line=dict(color=_GREEN, width=2),
            marker=dict(size=8, color=_GREEN),
            text=[str(s) for s in scores],
            textposition="top center",
        ))
        fig.add_hline(y=70, line_dash="dot", line_color=_AMBER,
                      annotation_text="Good threshold (70)", annotation_position="bottom right")
        fig.update_layout(
            xaxis_title="Run",
            yaxis_title="ATS Score (0–100)",
            yaxis=dict(range=[0, 105]),
            margin=dict(l=0, r=0, t=10, b=0),
            height=280,
            plot_bgcolor="#f7f8fa",
            paper_bgcolor="#ffffff",
        )
        fig.update_yaxes(gridcolor="#e5e7eb")
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.line_chart(dict(zip(labels, scores)), color=_GREEN)

    st.caption("ATS readiness score (0–100) produced by Agent 1 for each run. 70+ is good.")


def _render_skill_gap_chart(history: list[dict]) -> None:
    labels = _run_labels(history)
    gaps = [h.get("skill_gaps_count", 0) for h in history]

    if _HAS_PLOTLY:
        fig = go.Figure(go.Bar(x=labels, y=gaps, marker_color=_AMBER))
        fig.update_layout(
            xaxis_title="Run",
            yaxis_title="Skill Gaps Identified",
            margin=dict(l=0, r=0, t=10, b=0),
            height=250,
            plot_bgcolor="#f7f8fa",
            paper_bgcolor="#ffffff",
        )
        fig.update_yaxes(gridcolor="#e5e7eb", dtick=1)
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.bar_chart(dict(zip(labels, gaps)), color=_AMBER)

    st.caption("Number of skill gaps identified by Agent 1 per run.")


def _render_guardrail_checks(history: list[dict]) -> None:
    """Table + bar showing guardrail warning counts per run."""
    labels = _run_labels(history)
    warns = [h.get("guardrail_warnings", 0) for h in history]
    colours = [_RED if w > 0 else _GREEN for w in warns]

    if _HAS_PLOTLY:
        fig = go.Figure(go.Bar(
            x=labels,
            y=warns,
            marker_color=colours,
            text=[f"{w} warning{'s' if w != 1 else ''}" for w in warns],
            textposition="outside",
        ))
        fig.update_layout(
            xaxis_title="Run",
            yaxis_title="Guardrail Warnings",
            margin=dict(l=0, r=0, t=10, b=0),
            height=260,
            plot_bgcolor="#f7f8fa",
            paper_bgcolor="#ffffff",
        )
        fig.update_yaxes(gridcolor="#e5e7eb", dtick=1)
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.bar_chart(dict(zip(labels, warns)), color=_RED)

    # Per-run guardrail status badges
    cols = st.columns(min(len(history), 6))
    for i, (h, col) in enumerate(zip(history, cols)):
        w = h.get("guardrail_warnings", 0)
        icon = "✅" if w == 0 else "⚠️"
        col.metric(f"Run {i + 1}", f"{icon} {w} warn{'s' if w != 1 else ''}")

    st.caption(
        "Red bars indicate at least one guardrail warning (e.g. PII masking). "
        "Zero warnings (green) is ideal."
    )


# ---------------------------------------------------------------------------
# Main dashboard render
# ---------------------------------------------------------------------------

def render_dashboard() -> None:
    st.title("📊 ResumeIQ Analytics Dashboard")
    st.caption("Metrics accumulated during the current browser session.")

    _init_session_defaults()
    history: list[dict] = st.session_state["run_history"]

    if not history:
        st.info(
            "No analysis runs recorded yet in this session. "
            "Go to the main page, upload a resume, and run the pipeline."
        )
        st.markdown(
            "👈 Navigate to **ResumeIQ** in the sidebar to get started.",
        )
        return

    # ── Summary KPIs ─────────────────────────────────────────────────────
    total_runs = len(history)
    avg_ats = _safe_avg([h.get("ats_score", 0) for h in history])
    avg_latency = _safe_avg([h.get("latency", 0) for h in history])
    total_tokens = sum(
        h.get("prompt_tokens", 0) + h.get("completion_tokens", 0) for h in history
    )
    total_warnings = sum(h.get("guardrail_warnings", 0) for h in history)
    runs_with_warnings = sum(1 for h in history if h.get("guardrail_warnings", 0) > 0)
    guardrail_pass_rate = (
        ((total_runs - runs_with_warnings) / total_runs * 100) if total_runs > 0 else 100.0
    )

    kpi1, kpi2, kpi3, kpi4, kpi5 = st.columns(5)
    with kpi1:
        st.metric("Total Runs", str(total_runs))
    with kpi2:
        prev_ats = history[-2].get("ats_score", 0) if len(history) >= 2 else None
        delta_ats = f"{history[-1]['ats_score'] - prev_ats:+d}" if prev_ats is not None else None
        st.metric("Avg ATS Score", f"{avg_ats:.1f}/100", delta=delta_ats)
    with kpi3:
        st.metric("Avg Pipeline Latency", f"{avg_latency:.1f} s")
    with kpi4:
        st.metric("Total Tokens Used", f"{total_tokens:,}")
    with kpi5:
        gp_delta = f"{guardrail_pass_rate - 100:.0f}%" if total_warnings > 0 else None
        st.metric("Guardrail Pass Rate", f"{guardrail_pass_rate:.0f}%", delta=gp_delta,
                  delta_color="inverse")

    st.divider()

    # ── Latency breakdown ─────────────────────────────────────────────────
    st.subheader("⏱ Agent Latency Breakdown")
    _render_latency_breakdown(history)

    st.divider()

    # ── Token breakdown ───────────────────────────────────────────────────
    st.subheader("🔢 Token Usage Breakdown")
    _render_token_breakdown(history)

    # Token summary table
    if _HAS_PANDAS:
        with st.expander("Token Detail Table", expanded=False):
            rows = []
            for i, h in enumerate(history):
                a1p = h.get("agent1_prompt_tokens", "—")
                a1c = h.get("agent1_completion_tokens", "—")
                a2p = h.get("agent2_prompt_tokens", "—")
                a2c = h.get("agent2_completion_tokens", "—")
                total_p = h.get("prompt_tokens", 0)
                total_c = h.get("completion_tokens", 0)
                rows.append({
                    "Run": f"Run {i + 1}",
                    "File": h.get("filename", "?"),
                    "A1 Prompt": a1p,
                    "A1 Completion": a1c,
                    "A2 Prompt": a2p,
                    "A2 Completion": a2c,
                    "Total": total_p + total_c,
                })
            st.dataframe(pd.DataFrame(rows).set_index("Run"), use_container_width=True)

    st.divider()

    # ── ATS score trend ───────────────────────────────────────────────────
    st.subheader("📈 ATS Score Trend")
    _render_ats_trend(history)

    st.divider()

    # ── Skill gap counts ──────────────────────────────────────────────────
    st.subheader("🔴 Skill Gap Count per Run")
    _render_skill_gap_chart(history)

    st.divider()

    # ── Guardrail checks ──────────────────────────────────────────────────
    st.subheader("🛡️ Guardrail Check Summary")
    _render_guardrail_checks(history)

    st.divider()

    # ── Full history table ────────────────────────────────────────────────
    st.subheader("📋 Full Run History")
    if _HAS_PANDAS:
        df_history = pd.DataFrame(history)
        # Reorder / rename for readability
        display_cols = [
            "filename", "target_role", "ats_score", "latency",
            "agent1_latency", "agent2_latency",
            "prompt_tokens", "completion_tokens",
            "skill_gaps_count", "guardrail_warnings",
        ]
        display_cols = [c for c in display_cols if c in df_history.columns]
        renamed = {
            "filename": "File",
            "target_role": "Target Role",
            "ats_score": "ATS Score",
            "latency": "Total Latency (s)",
            "agent1_latency": "A1 Latency (s)",
            "agent2_latency": "A2 Latency (s)",
            "prompt_tokens": "Prompt Tokens",
            "completion_tokens": "Completion Tokens",
            "skill_gaps_count": "Skill Gaps",
            "guardrail_warnings": "GR Warnings",
        }
        st.dataframe(
            df_history[display_cols].rename(columns=renamed),
            use_container_width=True,
        )
    else:
        for i, h in enumerate(history, start=1):
            st.write(f"**Run {i}** – {h.get('filename','?')} – ATS {h.get('ats_score',0)}")

    # JSON export
    json_history = json.dumps(history, indent=2, ensure_ascii=False)
    st.download_button(
        label="⬇️ Export Run History as JSON",
        data=json_history.encode("utf-8"),
        file_name="resumeiq_run_history.json",
        mime="application/json",
    )

    # ── Session info ──────────────────────────────────────────────────────
    with st.expander("ℹ️ Session Info"):
        st.write(f"**Session ID:** `{st.session_state.get('session_id', 'N/A')}`")
        st.write(
            f"**Plotly available:** {'✅ Yes' if _HAS_PLOTLY else '❌ No (using fallback charts)'}"
        )
        st.write(
            "Metrics are stored in browser session state and reset when "
            "the page is refreshed or the app is restarted."
        )


render_dashboard()

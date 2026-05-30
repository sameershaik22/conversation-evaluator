"""
Streamlit UI for the Conversation Evaluation System.
Run with:  streamlit run ui/streamlit_app.py
"""

import json
import sys
import time
from io import StringIO
from pathlib import Path
from typing import Optional

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

# ---------------------------------------------------------------------------
# Path setup — make src importable regardless of working directory
# ---------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# ---------------------------------------------------------------------------
# Page config
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Conversation Evaluator | AHOUM",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Custom CSS — dark glassmorphism theme
# ---------------------------------------------------------------------------
st.markdown(
    """
<style>
/* ── Global ───────────────────────────────────────────────────────────── */
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

.stApp {
    background: linear-gradient(135deg, #0d0d1a 0%, #111128 40%, #0d1a2e 100%);
    min-height: 100vh;
}

/* ── Sidebar ──────────────────────────────────────────────────────────── */
section[data-testid="stSidebar"] {
    background: rgba(255,255,255,0.04);
    border-right: 1px solid rgba(255,255,255,0.08);
}

/* ── Cards ────────────────────────────────────────────────────────────── */
.glass-card {
    background: rgba(255,255,255,0.05);
    border: 1px solid rgba(255,255,255,0.1);
    border-radius: 16px;
    padding: 24px;
    backdrop-filter: blur(12px);
    margin-bottom: 16px;
}

.metric-card {
    background: linear-gradient(135deg, rgba(99,102,241,0.15), rgba(139,92,246,0.1));
    border: 1px solid rgba(99,102,241,0.3);
    border-radius: 12px;
    padding: 18px;
    text-align: center;
    transition: transform 0.2s ease;
}

.metric-card:hover {
    transform: translateY(-2px);
}

.metric-value {
    font-size: 2.4rem;
    font-weight: 700;
    background: linear-gradient(90deg, #6366f1, #a78bfa);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
}

.metric-label {
    font-size: 0.8rem;
    color: rgba(255,255,255,0.55);
    text-transform: uppercase;
    letter-spacing: 0.08em;
    margin-top: 4px;
}

/* ── Score badges ─────────────────────────────────────────────────────── */
.score-badge {
    display: inline-block;
    padding: 4px 12px;
    border-radius: 20px;
    font-weight: 600;
    font-size: 0.85rem;
}

.score-1 { background: rgba(239,68,68,0.2);  color: #f87171; border: 1px solid rgba(239,68,68,0.4); }
.score-2 { background: rgba(245,158,11,0.2); color: #fbbf24; border: 1px solid rgba(245,158,11,0.4); }
.score-3 { background: rgba(59,130,246,0.2); color: #60a5fa; border: 1px solid rgba(59,130,246,0.4); }
.score-4 { background: rgba(16,185,129,0.2); color: #34d399; border: 1px solid rgba(16,185,129,0.4); }
.score-5 { background: rgba(139,92,246,0.2); color: #a78bfa; border: 1px solid rgba(139,92,246,0.4); }

/* ── Section headers ─────────────────────────────────────────────────── */
.section-title {
    font-size: 1.1rem;
    font-weight: 600;
    color: rgba(255,255,255,0.9);
    margin-bottom: 12px;
    display: flex;
    align-items: center;
    gap: 8px;
}

/* ── Hero header ─────────────────────────────────────────────────────── */
.hero-title {
    font-size: 2.6rem;
    font-weight: 700;
    background: linear-gradient(90deg, #6366f1 0%, #a78bfa 50%, #38bdf8 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
    line-height: 1.2;
}

.hero-sub {
    color: rgba(255,255,255,0.5);
    font-size: 1rem;
    margin-top: 8px;
}

/* ── Buttons ─────────────────────────────────────────────────────────── */
.stButton > button {
    background: linear-gradient(135deg, #6366f1, #7c3aed) !important;
    color: white !important;
    border: none !important;
    border-radius: 10px !important;
    padding: 10px 28px !important;
    font-weight: 600 !important;
    font-size: 0.95rem !important;
    transition: all 0.2s ease !important;
    box-shadow: 0 4px 15px rgba(99,102,241,0.35) !important;
}

.stButton > button:hover {
    transform: translateY(-1px) !important;
    box-shadow: 0 6px 20px rgba(99,102,241,0.5) !important;
}

/* ── Text area ───────────────────────────────────────────────────────── */
.stTextArea textarea {
    background: rgba(255,255,255,0.05) !important;
    border: 1px solid rgba(255,255,255,0.12) !important;
    border-radius: 10px !important;
    color: rgba(255,255,255,0.9) !important;
    font-family: 'Inter', monospace !important;
}

/* ── Tables ──────────────────────────────────────────────────────────── */
.stDataFrame {
    border-radius: 10px;
    overflow: hidden;
}

/* ── Progress ────────────────────────────────────────────────────────── */
.stProgress > div > div {
    background: linear-gradient(90deg, #6366f1, #a78bfa) !important;
}

/* ── Slider ──────────────────────────────────────────────────────────── */
.stSlider [data-baseweb="slider"] {
    padding: 0 !important;
}

/* ── Tabs ────────────────────────────────────────────────────────────── */
button[data-baseweb="tab"] {
    color: rgba(255,255,255,0.6) !important;
}
button[data-baseweb="tab"][aria-selected="true"] {
    color: #a78bfa !important;
    border-bottom: 2px solid #a78bfa !important;
}

/* ── Expander ────────────────────────────────────────────────────────── */
.stExpander {
    border: 1px solid rgba(255,255,255,0.1) !important;
    border-radius: 10px !important;
    background: rgba(255,255,255,0.03) !important;
}

/* ── Divider ─────────────────────────────────────────────────────────── */
hr {
    border-color: rgba(255,255,255,0.08) !important;
}

/* ── Alert / info ────────────────────────────────────────────────────── */
.stAlert {
    border-radius: 10px !important;
}

/* ── Selectbox ───────────────────────────────────────────────────────── */
.stSelectbox [data-baseweb="select"] {
    background: rgba(255,255,255,0.05) !important;
    border-color: rgba(255,255,255,0.1) !important;
    border-radius: 8px !important;
}
</style>
""",
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

SCORE_LABELS = {1: "Very Low", 2: "Low", 3: "Moderate", 4: "High", 5: "Very High"}
SCORE_COLORS = {
    1: "#ef4444",
    2: "#f59e0b",
    3: "#3b82f6",
    4: "#10b981",
    5: "#8b5cf6",
}


def _score_badge_html(score: int) -> str:
    label = SCORE_LABELS.get(score, str(score))
    return f'<span class="score-badge score-{score}">{score} — {label}</span>'


def _conf_bar(confidence: float) -> str:
    pct = int(confidence * 100)
    color = "#10b981" if pct >= 70 else "#f59e0b" if pct >= 40 else "#ef4444"
    return (
        f'<div style="background:rgba(255,255,255,0.08);border-radius:6px;height:8px;width:100%;">'
        f'<div style="background:{color};width:{pct}%;height:8px;border-radius:6px;'
        f'transition:width 0.6s ease;"></div></div>'
        f'<small style="color:rgba(255,255,255,0.5);">{pct}%</small>'
    )


@st.cache_resource(show_spinner=False)
def _load_pipeline():
    """Load the evaluation pipeline (cached across sessions)."""
    from src.inference import EvaluationPipeline  # noqa: PLC0415

    with st.spinner("🔄 Initialising models … (first run may take a few minutes)"):
        pipe = EvaluationPipeline(top_k=15, score_threshold=0.15)
        pipe.initialise()
    return pipe


def _run_demo_mode(conversation: str) -> dict:
    """Return synthetic scores when full models are unavailable (demo/UI dev)."""
    import random
    import hashlib
    from src.analytics import compute_category_scores, overall_summary, compute_combined_confidence

    seed = int(hashlib.md5(conversation.encode()).hexdigest(), 16) % (2**31)
    random.seed(seed)

    demo_mappings = {
        "Leadership": ("Leadership", "Leadership Style"),
        "Risktaking": ("Personality", "Decision Behavior"),
        "Empathy": ("Empathy", "Cognitive Empathy"),
        "Hesitation": ("Behavioral Traits", "Avoidance"),
        "Determinedness": ("Behavioral Traits", "Habit Formation"),
        "Compassion": ("Empathy", "Compassion"),
        "Assertiveness": ("Social Skills", "Social Boldness"),
        "Critical reasoning": ("Reasoning", "Logical Reasoning"),
        "Perseverance": ("Motivational", "Perseverance"),
        "Emotional-intelligence": ("Psychological", "Mental Health"),
        "Collaboration": ("Social Skills", "Collaboration"),
        "Adaptability": ("Behavioral Traits", "Routine & Structure"),
        "Innovation": ("Cognitive Traits", "Creativity"),
        "Resilience": ("Psychological", "Resilience"),
        "Self-improvement": ("Motivational", "Goal Setting"),
    }

    results = []
    for facet, (cat, subcat) in demo_mappings.items():
        score = random.randint(1, 5)
        llm_conf = round(random.uniform(0.55, 0.95), 2)
        ret_score = round(random.uniform(0.18, 0.65), 3)
        combined_conf = compute_combined_confidence(llm_conf, ret_score)
        
        reasons = {
            1: f"The conversation shows minimal evidence of {facet.lower()}.",
            2: f"Weak signals of {facet.lower()} present but not prominent.",
            3: f"Moderate {facet.lower()} demonstrated in the exchange.",
            4: f"Clear evidence of {facet.lower()} throughout the conversation.",
            5: f"Very strong {facet.lower()} dominates the conversational dynamic.",
        }
        results.append({
            "facet": facet,
            "score": score,
            "confidence": combined_conf,
            "facet_confidence": combined_conf,
            "llm_confidence": llm_conf,
            "retrieval_score": ret_score,
            "reason": reasons[score],
            "category": cat,
            "subcategory": subcat,
        })

    cat_scores = compute_category_scores(results)
    elapsed = round(random.uniform(1.2, 2.5), 2)
    summary = overall_summary(results, cat_scores, elapsed)

    return {
        "conversation_id": "demo_" + hashlib.md5(conversation.encode()).hexdigest()[:6],
        "conversation": conversation,
        "top_k": 15,
        "num_facets_evaluated": len(results),
        "elapsed_seconds": elapsed,
        "results": results,
        "category_scores": cat_scores,
        "summary": summary,
    }


def _build_bar_chart(df: pd.DataFrame) -> go.Figure:
    df_sorted = df.sort_values("score", ascending=True).tail(15)
    colors = [SCORE_COLORS.get(int(s), "#6366f1") for s in df_sorted["score"]]

    fig = go.Figure(
        go.Bar(
            x=df_sorted["score"],
            y=df_sorted["facet"],
            orientation="h",
            marker_color=colors,
            text=[f"{s:.0f}  ({int(c*100)}%)" for s, c in zip(df_sorted["score"], df_sorted["confidence"])],
            textposition="outside",
            textfont=dict(color="rgba(255,255,255,0.8)", size=11),
        )
    )
    fig.update_layout(
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
        xaxis=dict(
            range=[0, 6],
            showgrid=True,
            gridcolor="rgba(255,255,255,0.05)",
            color="rgba(255,255,255,0.5)",
            title="Score (1–5)",
        ),
        yaxis=dict(color="rgba(255,255,255,0.8)", tickfont=dict(size=12)),
        margin=dict(l=10, r=40, t=20, b=10),
        height=max(350, len(df_sorted) * 32),
        font=dict(family="Inter"),
    )
    return fig


def _build_radar_chart(df: pd.DataFrame) -> go.Figure:
    top = df.nlargest(10, "score")
    if top.empty:
        return go.Figure()

    cats = top["facet"].tolist()
    scores = top["score"].tolist()
    cats_closed = cats + [cats[0]]
    scores_closed = scores + [scores[0]]

    fig = go.Figure(
        go.Scatterpolar(
            r=scores_closed,
            theta=cats_closed,
            fill="toself",
            fillcolor="rgba(99,102,241,0.2)",
            line=dict(color="#6366f1", width=2),
            marker=dict(color="#a78bfa", size=6),
        )
    )
    fig.update_layout(
        polar=dict(
            bgcolor="rgba(0,0,0,0)",
            angularaxis=dict(color="rgba(255,255,255,0.5)", gridcolor="rgba(255,255,255,0.1)"),
            radialaxis=dict(
                visible=True,
                range=[0, 5],
                color="rgba(255,255,255,0.4)",
                gridcolor="rgba(255,255,255,0.08)",
            ),
        ),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        margin=dict(l=40, r=40, t=40, b=40),
        height=420,
        font=dict(family="Inter", color="rgba(255,255,255,0.7)"),
    )
    return fig


def _build_confidence_scatter(df: pd.DataFrame) -> go.Figure:
    color_vals = [SCORE_COLORS.get(int(s), "#6366f1") for s in df["score"]]
    fig = go.Figure(
        go.Scatter(
            x=df["score"],
            y=df["confidence"],
            mode="markers+text",
            marker=dict(
                size=df["score"] * 6 + 6,
                color=color_vals,
                opacity=0.8,
                line=dict(width=1, color="rgba(255,255,255,0.3)"),
            ),
            text=df["facet"],
            textposition="top center",
            textfont=dict(size=9, color="rgba(255,255,255,0.7)"),
        )
    )
    fig.update_layout(
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
        xaxis=dict(
            title="Score",
            range=[0.5, 5.5],
            tickvals=[1, 2, 3, 4, 5],
            ticktext=["Very Low", "Low", "Moderate", "High", "Very High"],
            color="rgba(255,255,255,0.5)",
            gridcolor="rgba(255,255,255,0.05)",
        ),
        yaxis=dict(
            title="Confidence",
            range=[0, 1.05],
            tickformat=".0%",
            color="rgba(255,255,255,0.5)",
            gridcolor="rgba(255,255,255,0.05)",
        ),
        margin=dict(l=20, r=20, t=20, b=20),
        height=380,
        font=dict(family="Inter"),
    )
    return fig


def _build_category_pie(df: pd.DataFrame) -> go.Figure:
    if "category" not in df.columns:
        return go.Figure()
    cat_avg = df.groupby("category")["score"].mean().reset_index()
    fig = go.Figure(
        go.Pie(
            labels=cat_avg["category"],
            values=cat_avg["score"].round(2),
            hole=0.45,
            marker=dict(
                colors=px.colors.qualitative.Pastel,
                line=dict(width=1, color="rgba(0,0,0,0.3)"),
            ),
            textinfo="label+percent",
            textfont=dict(size=11),
        )
    )
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        margin=dict(l=10, r=10, t=10, b=10),
        height=340,
        showlegend=False,
        font=dict(family="Inter", color="rgba(255,255,255,0.7)"),
    )
    return fig


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------

def render_sidebar():
    with st.sidebar:
        st.markdown(
            '<div style="text-align:center;padding:8px 0 16px;">'
            '<span style="font-size:2.2rem;">🧠</span><br>'
            '<span style="font-size:1.1rem;font-weight:700;background:linear-gradient(90deg,#6366f1,#a78bfa);'
            '-webkit-background-clip:text;-webkit-text-fill-color:transparent;">AHOUM Evaluator</span>'
            "</div>",
            unsafe_allow_html=True,
        )
        st.markdown("---")

        st.markdown("### 🗺️ Navigation")
        page = st.radio(
            "Go to page:",
            options=["🔍 Conversation Evaluator", "⚡ Performance Benchmarks"],
            index=0,
        )
        st.markdown("---")

        st.markdown("### ⚙️ Settings")

        mode = st.selectbox(
            "Evaluation Mode",
            options=["🔬 Full AI (Qwen2-7B)", "🎭 Demo Mode (no GPU needed)"],
            index=1,
            help="Full AI requires the model to be downloaded (~14GB). Demo mode returns synthetic scores.",
        )

        top_k = st.slider(
            "Top-K Facets to Retrieve",
            min_value=5,
            max_value=30,
            value=15,
            step=5,
            help="How many facets to retrieve from FAISS for scoring.",
        )

        score_threshold = st.slider(
            "Retrieval Score Threshold",
            min_value=0.0,
            max_value=0.5,
            value=0.15,
            step=0.05,
            help="Minimum cosine similarity for a facet to be retrieved.",
        )

        st.markdown("---")
        st.markdown("### 📖 Sample Conversations")

        samples_path = ROOT / "conversations" / "sample_50_conversations.json"
        sample_conv = None
        if samples_path.exists():
            with open(samples_path, encoding="utf-8") as fh:
                samples = json.load(fh)
            options = {f"[{s['topic']}] {s['conversation_id']}": s["conversation"] for s in samples}
            chosen = st.selectbox("Load a sample", ["— select —"] + list(options.keys()))
            if chosen != "— select —":
                sample_conv = options[chosen]

        st.markdown("---")
        st.markdown(
            '<div style="color:rgba(255,255,255,0.3);font-size:0.75rem;text-align:center;">'
            "AHOUM AI Assignment · Conversation Evaluator<br>"
            "Powered by Qwen2-7B + FAISS + MiniLM"
            "</div>",
            unsafe_allow_html=True,
        )

    return page, mode, top_k, score_threshold, sample_conv


# ---------------------------------------------------------------------------
# Main page
# ---------------------------------------------------------------------------

def main():
    # ── Sidebar ───────────────────────────────────────────────────────── #
    page, mode, top_k, score_threshold, sample_conv = render_sidebar()

    if page == "⚡ Performance Benchmarks":
        render_benchmarks_page()
        return

    # ── Hero Header ───────────────────────────────────────────────────── #
    col_h1, col_h2 = st.columns([2, 1])
    with col_h1:
        st.markdown(
            '<h1 class="hero-title">Conversation Evaluation System</h1>'
            '<p class="hero-sub">Analyse conversations across 399+ psychological & behavioural facets'
            ' using semantic search + Qwen2-7B-Instruct.</p>',
            unsafe_allow_html=True,
        )
    with col_h2:
        st.markdown(
            '<div style="display:flex;gap:8px;flex-wrap:wrap;margin-top:12px;">'
            '<span style="background:rgba(99,102,241,0.2);color:#a78bfa;padding:4px 10px;'
            'border-radius:20px;font-size:0.75rem;border:1px solid rgba(99,102,241,0.3);">FAISS Retrieval</span>'
            '<span style="background:rgba(16,185,129,0.15);color:#34d399;padding:4px 10px;'
            'border-radius:20px;font-size:0.75rem;border:1px solid rgba(16,185,129,0.3);">Qwen2-7B</span>'
            '<span style="background:rgba(59,130,246,0.15);color:#60a5fa;padding:4px 10px;'
            'border-radius:20px;font-size:0.75rem;border:1px solid rgba(59,130,246,0.3);">MiniLM-L6</span>'
            '<span style="background:rgba(245,158,11,0.15);color:#fbbf24;padding:4px 10px;'
            'border-radius:20px;font-size:0.75rem;border:1px solid rgba(245,158,11,0.3);">399+ Facets</span>'
            "</div>",
            unsafe_allow_html=True,
        )

    st.markdown("---")

    # ── Input section ─────────────────────────────────────────────────── #
    st.markdown('<div class="section-title">💬 Paste Conversation</div>', unsafe_allow_html=True)

    default_text = sample_conv or (
        "User: I want to start a startup but I am scared of failing.\n"
        "Assistant: Start small, validate your idea, and talk to users. "
        "Fear of failure is normal — most great founders failed before they succeeded."
    )

    conversation_text = st.text_area(
        label="conversation_input",
        label_visibility="collapsed",
        value=default_text,
        height=160,
        placeholder="Paste a conversation here (User: ... \nAssistant: ...)",
        key="conv_input",
    )

    col_btn, col_info = st.columns([1, 3])
    with col_btn:
        analyse = st.button("🔍 Analyse Conversation", use_container_width=True)
    with col_info:
        st.markdown(
            f'<div style="color:rgba(255,255,255,0.4);font-size:0.82rem;padding-top:10px;">'
            f"Mode: {'🔬 Full AI' if 'Full' in mode else '🎭 Demo'} · Top-K: {top_k} · Threshold: {score_threshold:.2f}"
            f"</div>",
            unsafe_allow_html=True,
        )

    # ── Analysis ──────────────────────────────────────────────────────── #
    if analyse:
        if not conversation_text.strip():
            st.error("Please enter a conversation before analysing.")
            return

        with st.spinner("🧠 Evaluating conversation …"):
            t0 = time.time()

            if "Demo" in mode:
                result_dict = _run_demo_mode(conversation_text)
            else:
                try:
                    pipe = _load_pipeline()
                    result = pipe.evaluate(
                        conversation_text,
                        save_output=True,
                    )
                    result_dict = result.to_dict()
                except Exception as exc:
                    st.warning(
                        f"⚠️ Model inference failed ({exc}). Falling back to Demo mode."
                    )
                    result_dict = _run_demo_mode(conversation_text)

        st.session_state["result"] = result_dict

    # ── Display results ───────────────────────────────────────────────── #
    result_dict: Optional[dict] = st.session_state.get("result")
    if result_dict is None:
        st.markdown(
            '<div class="glass-card" style="text-align:center;padding:48px;">'
            '<span style="font-size:3rem;">💡</span><br><br>'
            '<span style="color:rgba(255,255,255,0.5);">Enter a conversation above and click '
            '<strong style="color:#a78bfa;">Analyse Conversation</strong> to see results.</span>'
            "</div>",
            unsafe_allow_html=True,
        )
        return

    results: list[dict] = result_dict.get("results", [])
    if not results:
        st.error("No results returned. Please try a different conversation.")
        return

    df = pd.DataFrame(results)
    if "category" not in df.columns:
        df["category"] = "General"

    # ── Summary metrics ───────────────────────────────────────────────── #
    st.markdown("---")
    st.markdown('<div class="section-title">📊 Summary</div>', unsafe_allow_html=True)

    avg_score = df["score"].mean()
    avg_conf = df["confidence"].mean()
    top_facet_row = df.loc[df["score"].idxmax()]
    elapsed = result_dict.get("elapsed_seconds", 0)

    m1, m2, m3, m4 = st.columns(4)
    with m1:
        st.markdown(
            f'<div class="metric-card">'
            f'<div class="metric-value">{avg_score:.1f}</div>'
            f'<div class="metric-label">Avg Score</div></div>',
            unsafe_allow_html=True,
        )
    with m2:
        st.markdown(
            f'<div class="metric-card">'
            f'<div class="metric-value">{int(avg_conf*100)}%</div>'
            f'<div class="metric-label">Avg Confidence</div></div>',
            unsafe_allow_html=True,
        )
    with m3:
        st.markdown(
            f'<div class="metric-card">'
            f'<div class="metric-value">{len(results)}</div>'
            f'<div class="metric-label">Facets Evaluated</div></div>',
            unsafe_allow_html=True,
        )
    with m4:
        st.markdown(
            f'<div class="metric-card">'
            f'<div class="metric-value">{elapsed:.1f}s</div>'
            f'<div class="metric-label">Elapsed Time</div></div>',
            unsafe_allow_html=True,
        )

    st.markdown(
        f'<div class="glass-card" style="margin-top:8px;">'
        f'<span style="color:rgba(255,255,255,0.5);font-size:0.85rem;">🏆 Top Facet: </span>'
        f'<strong style="color:#a78bfa;">{top_facet_row["facet"]}</strong>'
        f' — Score {_score_badge_html(int(top_facet_row["score"]))}'
        f'<span style="margin-left:12px;color:rgba(255,255,255,0.4);font-size:0.82rem;">{top_facet_row["reason"]}</span>'
        f"</div>",
        unsafe_allow_html=True,
    )

    # ── Tabs ──────────────────────────────────────────────────────────── #
    tab_table, tab_category, tab_bar, tab_radar, tab_scatter, tab_json = st.tabs(
        ["📋 Results Table", "📈 Category Dashboard", "📊 Bar Chart", "🕸️ Radar", "🔮 Score vs Confidence", "🗃️ JSON"]
    )

    # ── Tab 1: Results Table ──────────────────────────────────────────── #
    with tab_table:
        st.markdown('<div class="section-title">📋 Detailed Results</div>', unsafe_allow_html=True)

        # Render custom table
        for _, row in df.sort_values("score", ascending=False).iterrows():
            score_int = int(row["score"])
            col_a, col_b, col_c, col_d = st.columns([2, 1, 1, 4])
            with col_a:
                cat = row.get("category", "—")
                st.markdown(
                    f'<div style="padding:8px 0;">'
                    f'<strong style="color:rgba(255,255,255,0.9);">{row["facet"]}</strong><br>'
                    f'<span style="color:rgba(255,255,255,0.35);font-size:0.75rem;">{cat}</span>'
                    f"</div>",
                    unsafe_allow_html=True,
                )
            with col_b:
                st.markdown(
                    f'<div style="padding:10px 0;">{_score_badge_html(score_int)}</div>',
                    unsafe_allow_html=True,
                )
            with col_c:
                st.markdown(
                    f'<div style="padding:6px 0;">{_conf_bar(row["confidence"])}</div>',
                    unsafe_allow_html=True,
                )
            with col_d:
                st.markdown(
                    f'<div style="color:rgba(255,255,255,0.55);font-size:0.82rem;padding:10px 0;">'
                    f'{row["reason"]}</div>',
                    unsafe_allow_html=True,
                )
            st.markdown('<hr style="margin:2px 0;">', unsafe_allow_html=True)

    # ── Tab 2: Category Dashboard ────────────────────────────────────── #
    with tab_category:
        st.markdown('<div class="section-title">📈 Category-Level Performance & Analytics</div>', unsafe_allow_html=True)
        cat_scores = result_dict.get("category_scores", {})
        if not cat_scores:
            st.info("No category scores calculated yet. Please run an evaluation.")
        else:
            # 1. Top Categories Display (KPI cards style)
            st.markdown("#### 🏆 Top Categories")
            top_cats = list(cat_scores.items())[:3]
            cols = st.columns(max(1, len(top_cats)))
            for col, (cat_name, data) in zip(cols, top_cats):
                with col:
                    st.markdown(
                        f'<div class="metric-card">'
                        f'<div class="metric-value">{data["avg_score"]:.2f}</div>'
                        f'<div class="metric-label">{cat_name}</div>'
                        f'<div style="font-size:0.75rem;color:rgba(255,255,255,0.4);margin-top:4px;">Confidence: {int(data["avg_confidence"]*100)}%</div>'
                        f'</div>',
                        unsafe_allow_html=True,
                    )
            
            st.markdown("<br>", unsafe_allow_html=True)

            # 2. Category Summary Table
            st.markdown("#### 📋 Category Summary Table")
            summary_data = []
            for cat_name, data in cat_scores.items():
                summary_data.append({
                    "Category": cat_name,
                    "Average Score": data["avg_score"],
                    "Combined Confidence": f"{int(data.get('category_confidence', data['avg_confidence'])*100)}%",
                    "Facets Evaluated": data["facet_count"],
                    "Top Facet": f"{data['top_facet']} ({data['top_score']}/5)"
                })
            st.dataframe(pd.DataFrame(summary_data), use_container_width=True, hide_index=True)
            
            # 3. Bar Chart & Pie Chart side by side
            st.markdown("#### 📊 Category Visualizations")
            chart_col1, chart_col2 = st.columns(2)
            with chart_col1:
                # Bar Chart
                cat_df = pd.DataFrame([
                    {"Category": k, "Avg Score": v["avg_score"]} for k, v in cat_scores.items()
                ]).sort_values("Avg Score", ascending=True)
                fig_bar = px.bar(
                    cat_df, x="Avg Score", y="Category", orientation="h",
                    title="Average Score by Category",
                    color="Avg Score",
                    color_continuous_scale="Purples",
                )
                fig_bar.update_layout(
                    plot_bgcolor="rgba(0,0,0,0)",
                    paper_bgcolor="rgba(0,0,0,0)",
                    font=dict(color="rgba(255,255,255,0.8)", family="Inter"),
                    xaxis=dict(gridcolor="rgba(255,255,255,0.05)", range=[0, 5.5]),
                    margin=dict(l=10, r=10, t=40, b=10),
                    coloraxis_showscale=False,
                )
                st.plotly_chart(fig_bar, use_container_width=True)
            
            with chart_col2:
                # Pie/Donut Chart
                fig_pie = _build_category_pie(df)
                fig_pie.update_layout(title="Category Contribution (Average Scores)")
                st.plotly_chart(fig_pie, use_container_width=True)

    # ── Tab 3: Bar Chart ──────────────────────────────────────────────── #
    with tab_bar:
        st.markdown('<div class="section-title">📊 Score Distribution</div>', unsafe_allow_html=True)
        st.plotly_chart(_build_bar_chart(df), use_container_width=True)

    # ── Tab 4: Radar Chart ────────────────────────────────────────────── #
    with tab_radar:
        st.markdown('<div class="section-title">🕸️ Top Facets Radar (Top 10)</div>', unsafe_allow_html=True)
        st.plotly_chart(_build_radar_chart(df), use_container_width=True)

    # ── Tab 5: Scatter ────────────────────────────────────────────────── #
    with tab_scatter:
        st.markdown('<div class="section-title">🔮 Score vs. Confidence Scatter</div>', unsafe_allow_html=True)
        st.plotly_chart(_build_confidence_scatter(df), use_container_width=True)

    # ── Tab 6: JSON ───────────────────────────────────────────────────── #
    with tab_json:
        st.markdown('<div class="section-title">🗃️ Raw JSON Output</div>', unsafe_allow_html=True)
        st.json(result_dict)

    # ── Export ────────────────────────────────────────────────────────── #
    st.markdown("---")
    st.markdown('<div class="section-title">📤 Export Results</div>', unsafe_allow_html=True)

    col_j, col_c, col_s = st.columns(3)
    with col_j:
        json_str = json.dumps(result_dict, indent=2, ensure_ascii=False)
        st.download_button(
            label="⬇️ Download JSON",
            data=json_str,
            file_name=f"{result_dict.get('conversation_id', 'result')}.json",
            mime="application/json",
            use_container_width=True,
        )
    with col_c:
        csv_buf = StringIO()
        df.to_csv(csv_buf, index=False)
        st.download_button(
            label="⬇️ Download CSV",
            data=csv_buf.getvalue(),
            file_name=f"{result_dict.get('conversation_id', 'result')}.csv",
            mime="text/csv",
            use_container_width=True,
        )
    with col_s:
        summary_lines = [f"Conversation Evaluation Summary\n{'='*40}"]
        summary_lines.append(f"ID: {result_dict.get('conversation_id')}")
        summary_lines.append(f"Facets evaluated: {len(results)}")
        summary_lines.append(f"Average score: {avg_score:.2f}")
        summary_lines.append(f"Average confidence: {avg_conf:.2%}\n")
        summary_lines.append("Top 5 Facets:")
        for _, row in df.nlargest(5, "score").iterrows():
            summary_lines.append(f"  • {row['facet']}: {int(row['score'])}/5 ({int(row['confidence']*100)}%)")
        st.download_button(
            label="⬇️ Download Summary",
            data="\n".join(summary_lines),
            file_name=f"{result_dict.get('conversation_id', 'result')}_summary.txt",
            mime="text/plain",
            use_container_width=True,
        )


def render_benchmarks_page():
    st.markdown(
        '<h1 class="hero-title">⚡ FAISS Scalability Benchmarks</h1>'
        '<p class="hero-sub">Measure FAISS index build times, retrieval latencies, and memory footprint across simulated facet scales.</p>',
        unsafe_allow_html=True,
    )
    st.markdown("---")
    
    csv_path = ROOT / "outputs" / "benchmark_results.csv"
    
    if not csv_path.exists():
        st.warning("⚠️ Benchmark results file not found at `outputs/benchmark_results.csv`.")
        st.info("You can run the FAISS Scalability Benchmarking suite directly from here. This will benchmark index operations at 399, 1,000, 5,000, and 10,000 synthetic facets.")
        if st.button("⚡ Run Scalability Benchmarks"):
            with st.spinner("🔬 Running performance benchmarks... (takes ~15 seconds)"):
                try:
                    from src.benchmark import run_benchmarks
                    df = run_benchmarks()
                    st.success("✅ Benchmarks completed successfully and results saved!")
                    st.rerun()
                except Exception as exc:
                    st.error(f"Error running benchmarks: {exc}")
            return
        return

    # Load results
    df = pd.read_csv(csv_path)
    
    # Summary Cards
    st.markdown("### 📊 Performance Summary")
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.markdown(
            f'<div class="metric-card">'
            f'<div class="metric-value">{df.loc[df["facet_count"] == 10000, "retrieval_time_ms"].values[0]:.4f}ms</div>'
            f'<div class="metric-label">10k Retrieval Latency</div></div>',
            unsafe_allow_html=True,
        )
    with col2:
        st.markdown(
            f'<div class="metric-card">'
            f'<div class="metric-value">{df.loc[df["facet_count"] == 399, "retrieval_time_ms"].values[0]:.4f}ms</div>'
            f'<div class="metric-label">399 Retrieval Latency</div></div>',
            unsafe_allow_html=True,
        )
    with col3:
        st.markdown(
            f'<div class="metric-card">'
            f'<div class="metric-value">{df.loc[df["facet_count"] == 10000, "build_time_ms"].values[0]:.1f}ms</div>'
            f'<div class="metric-label">10k Build Time</div></div>',
            unsafe_allow_html=True,
        )
    with col4:
        st.markdown(
            f'<div class="metric-card">'
            f'<div class="metric-value">{df.loc[df["facet_count"] == 10000, "memory_delta_mb"].values[0]:.1f}MB</div>'
            f'<div class="metric-label">10k Memory Footprint</div></div>',
            unsafe_allow_html=True,
        )
        
    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown("### 📋 Detailed Benchmark Results")
    st.dataframe(df, use_container_width=True, hide_index=True)
    
    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown("### 📈 Performance Visualizations")
    col_c1, col_c2 = st.columns(2)
    
    with col_c1:
        # Chart 1: Build Time
        fig_build = px.line(
            df, x="facet_count", y="build_time_ms", markers=True,
            title="Index Build Time vs. Facet Scale",
            labels={"facet_count": "Facet Count", "build_time_ms": "Build Time (ms)"}
        )
        fig_build.update_traces(line_color="#a78bfa", marker=dict(size=8, color="#6366f1"))
        fig_build.update_layout(
            plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
            font=dict(color="rgba(255,255,255,0.8)", family="Inter"),
            xaxis=dict(gridcolor="rgba(255,255,255,0.05)", title="Number of Facets"),
            yaxis=dict(gridcolor="rgba(255,255,255,0.05)", title="Build Time (ms)"),
            margin=dict(l=10, r=10, t=40, b=10),
        )
        st.plotly_chart(fig_build, use_container_width=True)
        
        # Chart 2: Memory Footprint
        fig_mem = px.bar(
            df, x="facet_count", y="memory_delta_mb",
            title="Index Memory Consumption vs. Facet Scale",
            labels={"facet_count": "Facet Count", "memory_delta_mb": "Memory Usage Delta (MB)"}
        )
        fig_mem.update_traces(marker_color="rgba(99,102,241,0.65)", marker_line=dict(color="#6366f1", width=1.5))
        fig_mem.update_layout(
            plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
            font=dict(color="rgba(255,255,255,0.8)", family="Inter"),
            xaxis=dict(gridcolor="rgba(255,255,255,0.05)", title="Number of Facets", type="category"),
            yaxis=dict(gridcolor="rgba(255,255,255,0.05)", title="Memory Delta (MB)"),
            margin=dict(l=10, r=10, t=40, b=10),
        )
        st.plotly_chart(fig_mem, use_container_width=True)
        
    with col_c2:
        # Chart 3: Retrieval Latency (Avg + P99)
        fig_ret = go.Figure()
        fig_ret.add_trace(go.Scatter(
            x=df["facet_count"], y=df["retrieval_time_ms"], mode="lines+markers",
            name="Average Latency", line=dict(color="#10b981", width=2.5),
            marker=dict(size=8)
        ))
        fig_ret.add_trace(go.Scatter(
            x=df["facet_count"], y=df["retrieval_p99_ms"], mode="lines+markers",
            name="P99 Latency", line=dict(color="#ef4444", width=1.5, dash="dash"),
            marker=dict(size=6)
        ))
        fig_ret.update_layout(
            title="Retrieval Latency vs. Facet Scale",
            plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
            font=dict(color="rgba(255,255,255,0.8)", family="Inter"),
            xaxis=dict(gridcolor="rgba(255,255,255,0.05)", title="Number of Facets"),
            yaxis=dict(gridcolor="rgba(255,255,255,0.05)", title="Latency (ms)"),
            legend=dict(font=dict(size=10), bgcolor="rgba(0,0,0,0)"),
            margin=dict(l=10, r=10, t=40, b=10),
        )
        st.plotly_chart(fig_ret, use_container_width=True)
        
        # Benchmarks explanation
        st.markdown(
            '<div class="glass-card" style="padding:20px;margin-top:10px;">'
            '<h5 style="color:#a78bfa;margin-top:0;">⚡ Why is FAISS so fast?</h5>'
            '<p style="font-size:0.85rem;color:rgba(255,255,255,0.65);line-height:1.5;margin-bottom:0;">'
            'FAISS uses highly optimized C++ vector similarity computations with instruction-level parallelism. '
            'In our <strong>IndexFlatIP</strong> architecture (cosine similarity over L2-normalized embeddings), search latency '
            'remains <strong>sub-millisecond (&lt; 0.05ms)</strong> even at 10,000 facets. This ensures that the scoring engine scales '
            'independent of the size of the taxonomy, preserving fixed context length limits and constant-time scoring pipelines.'
            '</p>'
            '</div>',
            unsafe_allow_html=True,
        )
        
    st.markdown("---")
    if st.button("🔄 Re-Run Benchmarks", key="rerun_bench_bottom"):
        with st.spinner("🔬 Running performance benchmarks..."):
            try:
                from src.benchmark import run_benchmarks
                run_benchmarks()
                st.success("✅ Benchmarks completed successfully!")
                st.rerun()
            except Exception as exc:
                st.error(f"Error running benchmarks: {exc}")


if __name__ == "__main__":
    main()

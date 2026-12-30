"""Student Pass/Fail Prediction System Using Logistic Regression.

A comprehensive, industry-standard Streamlit dashboard for academic BCA Machine Learning.
Features:
- Professional Dark Navy & Crisp Light Workspace Design with High Contrast
- Scoped CSS architecture ensuring crystal-clear sidebar and vibrant hero banners
- Modern responsive metric cards and interactive Plotly visualizations
- Three-variable Logistic Regression: Study Hours, Attendance, Previous Marks -> Result
- Pages:
  1. 🏠 Home Dashboard
  2. 🔮 Student Result Prediction
  3. 📊 Data Analysis (EDA)
  4. 🎯 Model Performance
  5. 📁 Dataset Explorer
  6. 📘 BCA Educational Guide
"""

from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from utils.data_preprocessing import (
    load_and_clean,
    get_dataset_summary,
    check_data_quality,
    REQUIRED_COLUMNS,
    FEATURE_COLUMNS,
    TARGET_COLUMN,
    CLASS_LABELS,
)

# -----------------------------------------------------------------------------
# Path Resolution and Page Configuration
# -----------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "student_pass_fail_dataset.csv"
MODEL_PATH = ROOT / "artifacts/logistic_regression_model.pkl"
META_PATH = ROOT / "artifacts/model_metadata.json"
TEST_PATH = ROOT / "artifacts/test_results.csv"

st.set_page_config(
    page_title="Student Pass/Fail Prediction | Logistic Regression",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded",
)

# -----------------------------------------------------------------------------
# High-Contrast CSS Theme Architecture (Carefully Scoped Selectors)
# -----------------------------------------------------------------------------
st.markdown("""
<style>
    /* =========================================================================
       1. GLOBAL WORKSPACE LAYOUT & BASE COLOR
       ========================================================================= */
    .stApp {
        background-color: #f8fafc;
        font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
    }
    
    /* Responsive block container with ample horizontal width */
    .block-container {
        max-width: 1380px !important;
        padding-top: 1.5rem !important;
        padding-bottom: 2.5rem !important;
        padding-left: 2.2rem !important;
        padding-right: 2.2rem !important;
    }

    /* Target MAIN WORKSPACE text specifically (NEVER touches sidebar) */
    section[data-testid="stMain"] {
        background-color: #f8fafc !important;
    }
    
    section[data-testid="stMain"] h1,
    section[data-testid="stMain"] h2,
    section[data-testid="stMain"] h3,
    section[data-testid="stMain"] h4,
    section[data-testid="stMain"] h5,
    section[data-testid="stMain"] h6 {
        color: #0f172a;
        font-weight: 700;
        letter-spacing: -0.01em;
    }
    
    section[data-testid="stMain"] p,
    section[data-testid="stMain"] span,
    section[data-testid="stMain"] label,
    section[data-testid="stMain"] li {
        color: #1e293b;
    }

    section[data-testid="stMain"] strong {
        color: #0f172a;
    }

    /* =========================================================================
       2. SIDEBAR - DARK NAVY THEME WITH CRISP CONTRAST
       ========================================================================= */
    section[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #0f172a 0%, #111827 100%) !important;
        border-right: 1px solid #1f2937 !important;
    }

    /* Brand Header in Sidebar */
    .sidebar-brand-title {
        color: #ffffff !important;
        font-size: 1.35rem !important;
        font-weight: 800 !important;
        letter-spacing: -0.01em !important;
        margin-top: 0.25rem !important;
    }
    .sidebar-brand-sub {
        color: #9ca3af !important;
        font-size: 0.78rem !important;
        font-weight: 600 !important;
        letter-spacing: 0.05em !important;
    }

    /* All markdown and text in sidebar */
    section[data-testid="stSidebar"] h1,
    section[data-testid="stSidebar"] h2,
    section[data-testid="stSidebar"] h3,
    section[data-testid="stSidebar"] h4,
    section[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] h3 {
        color: #ffffff !important;
        font-weight: 700 !important;
        font-size: 1.0rem !important;
        letter-spacing: 0.02em !important;
        margin-top: 0.5rem !important;
    }

    section[data-testid="stSidebar"] p,
    section[data-testid="stSidebar"] span,
    section[data-testid="stSidebar"] li,
    section[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p,
    section[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] li {
        color: #e5e7eb !important;
        font-size: 0.88rem !important;
        line-height: 1.55 !important;
    }

    section[data-testid="stSidebar"] strong {
        color: #ffffff !important;
        font-weight: 600 !important;
    }

    section[data-testid="stSidebar"] hr {
        border: none !important;
        border-top: 1px solid #374151 !important;
        margin: 1.0rem 0 !important;
    }

    section[data-testid="stSidebar"] [data-testid="stCaptionContainer"] p,
    section[data-testid="stSidebar"] .stCaption {
        color: #94a3b8 !important;
        font-size: 0.78rem !important;
    }

    /* Sidebar Navigation Radio Controls */
    section[data-testid="stSidebar"] [data-testid="stWidgetLabel"] label,
    section[data-testid="stSidebar"] [data-testid="stWidgetLabel"] p {
        color: #ffffff !important;
        font-size: 0.82rem !important;
        font-weight: 800 !important;
        letter-spacing: 0.08em !important;
        text-transform: uppercase !important;
        margin-bottom: 0.5rem !important;
    }

    section[data-testid="stSidebar"] [data-testid="stRadio"] > div {
        gap: 0.25rem !important;
    }

    section[data-testid="stSidebar"] [data-testid="stRadio"] label {
        background: transparent !important;
        padding: 0.45rem 0.75rem !important;
        border-radius: 8px !important;
        cursor: pointer !important;
        transition: all 0.15s ease-in-out !important;
        margin-bottom: 2px !important;
        display: flex !important;
        align-items: center !important;
        border: 1px solid transparent !important;
    }

    section[data-testid="stSidebar"] [data-testid="stRadio"] label:hover {
        background: rgba(255, 255, 255, 0.08) !important;
    }

    section[data-testid="stSidebar"] [data-testid="stRadio"] label p,
    section[data-testid="stSidebar"] [data-testid="stRadio"] label span {
        color: #e5e7eb !important;
        font-size: 0.92rem !important;
        font-weight: 500 !important;
    }

    /* Active selected radio label */
    section[data-testid="stSidebar"] [data-testid="stRadio"] label:has(input:checked) {
        background: rgba(37, 99, 235, 0.28) !important;
        border: 1px solid rgba(59, 130, 246, 0.55) !important;
    }

    section[data-testid="stSidebar"] [data-testid="stRadio"] label:has(input:checked) p,
    section[data-testid="stSidebar"] [data-testid="stRadio"] label:has(input:checked) span {
        color: #ffffff !important;
        font-weight: 700 !important;
    }

    /* Radio button indicator circle styling */
    section[data-testid="stSidebar"] [data-testid="stRadio"] [data-baseweb="radio"] div:first-child {
        background-color: #1f2937 !important;
        border-color: #4b5563 !important;
    }
    section[data-testid="stSidebar"] [data-testid="stRadio"] [data-baseweb="radio"]:hover div:first-child {
        border-color: #3b82f6 !important;
    }
    section[data-testid="stSidebar"] [data-testid="stRadio"] [aria-checked="true"] div:first-child {
        background-color: #2563eb !important;
        border-color: #3b82f6 !important;
    }

    /* =========================================================================
       3. HERO CARD - VIBRANT GRADIENT WITH WHITE TEXT
       ========================================================================= */
    .hero-container {
        background: linear-gradient(135deg, #1e3a8a 0%, #312e81 50%, #4338ca 100%) !important;
        padding: 2.2rem 2.4rem !important;
        border-radius: 16px !important;
        margin-bottom: 1.6rem !important;
        box-shadow: 0 10px 25px -5px rgba(30, 58, 138, 0.25) !important;
    }
    .hero-container h1,
    .hero-container .hero-title {
        color: #ffffff !important;
        font-size: 2.2rem !important;
        font-weight: 800 !important;
        margin: 0 0 0.5rem 0 !important;
        letter-spacing: -0.02em !important;
    }
    .hero-container p,
    .hero-container .hero-subtitle {
        color: #e0e7ff !important;
        font-size: 1.05rem !important;
        font-weight: 400 !important;
        margin: 0 0 1.1rem 0 !important;
        line-height: 1.55 !important;
    }
    .hero-container strong {
        color: #ffffff !important;
        font-weight: 700 !important;
    }
    .hero-container .badge-pill {
        display: inline-block !important;
        background: rgba(255, 255, 255, 0.16) !important;
        backdrop-filter: blur(8px) !important;
        color: #ffffff !important;
        padding: 5px 14px !important;
        border-radius: 20px !important;
        font-size: 0.75rem !important;
        font-weight: 700 !important;
        letter-spacing: 0.05em !important;
        margin-right: 8px !important;
        margin-top: 4px !important;
        border: 1px solid rgba(255, 255, 255, 0.28) !important;
    }

    /* =========================================================================
       4. METRIC CARDS - CLEAN RESPONSIVE TILES (NO AWKWARD WRAPPING)
       ========================================================================= */
    .metric-card {
        background: #ffffff !important;
        border: 1px solid #e2e8f0 !important;
        border-radius: 14px !important;
        padding: 1.15rem 1.25rem !important;
        box-shadow: 0 4px 12px rgba(15, 23, 42, 0.04) !important;
        transition: transform 0.15s ease, box-shadow 0.15s ease !important;
        height: 100% !important;
        min-height: 112px !important;
        display: flex !important;
        flex-direction: column !important;
        justify-content: center !important;
    }
    .metric-card:hover {
        transform: translateY(-2px) !important;
        box-shadow: 0 6px 18px rgba(15, 23, 42, 0.07) !important;
    }
    .metric-card-label {
        color: #64748b !important;
        font-size: 0.78rem !important;
        font-weight: 700 !important;
        text-transform: uppercase !important;
        letter-spacing: 0.04em !important;
        white-space: nowrap !important;
        overflow: hidden !important;
        text-overflow: ellipsis !important;
        margin-bottom: 0.25rem !important;
    }
    .metric-card-value {
        color: #0f172a !important;
        font-size: 1.85rem !important;
        font-weight: 800 !important;
        line-height: 1.15 !important;
        white-space: nowrap !important;
        letter-spacing: -0.02em !important;
    }
    .metric-card-sub {
        color: #2563eb !important;
        font-size: 0.8rem !important;
        font-weight: 600 !important;
        margin-top: 0.3rem !important;
        white-space: nowrap !important;
        overflow: hidden !important;
        text-overflow: ellipsis !important;
    }

    /* =========================================================================
       5. CONTENT BOXES, TABLES & CALLOUT BANNERS
       ========================================================================= */
    .content-box {
        background: #ffffff !important;
        border: 1px solid #e2e8f0 !important;
        border-radius: 14px !important;
        padding: 1.35rem 1.5rem !important;
        margin-bottom: 1.25rem !important;
        box-shadow: 0 2px 8px rgba(15, 23, 42, 0.03) !important;
    }
    .content-box h4 {
        color: #0f172a !important;
        font-size: 1.12rem !important;
        font-weight: 700 !important;
        margin: 0 0 0.45rem 0 !important;
    }
    .content-box p {
        color: #334155 !important;
        font-size: 0.92rem !important;
        line-height: 1.55 !important;
        margin-bottom: 0 !important;
    }

    .callout-info {
        background-color: #eff6ff !important;
        border-left: 4px solid #2563eb !important;
        padding: 1.1rem 1.35rem !important;
        border-radius: 10px !important;
        color: #1e3a8a !important;
        margin: 1.25rem 0 !important;
        font-size: 0.93rem !important;
        line-height: 1.6 !important;
    }
    .callout-info * {
        color: #1e3a8a !important;
    }
    .callout-warning {
        background-color: #fffbeb !important;
        border-left: 4px solid #f59e0b !important;
        padding: 1.1rem 1.35rem !important;
        border-radius: 10px !important;
        color: #92400e !important;
        margin: 1.25rem 0 !important;
        font-size: 0.93rem !important;
        line-height: 1.6 !important;
    }
    .callout-warning * {
        color: #92400e !important;
    }

    /* Result Cards */
    .result-pass {
        background: linear-gradient(135deg, #065f46 0%, #16a34a 100%) !important;
        border-radius: 16px !important;
        padding: 2rem !important;
        color: #ffffff !important;
        text-align: center !important;
        box-shadow: 0 8px 24px rgba(22, 163, 74, 0.25) !important;
    }
    .result-pass * {
        color: #ffffff !important;
    }
    .result-fail {
        background: linear-gradient(135deg, #991b1b 0%, #dc2626 100%) !important;
        border-radius: 16px !important;
        padding: 2rem !important;
        color: #ffffff !important;
        text-align: center !important;
        box-shadow: 0 8px 24px rgba(220, 38, 38, 0.25) !important;
    }
    .result-fail * {
        color: #ffffff !important;
    }

    /* Workspace Form Labels */
    section[data-testid="stMain"] div[data-testid="stWidgetLabel"] label,
    section[data-testid="stMain"] div[data-testid="stWidgetLabel"] p {
        color: #0f172a !important;
        font-weight: 600 !important;
        font-size: 0.95rem !important;
    }
</style>
""", unsafe_allow_html=True)


# -----------------------------------------------------------------------------
# Reusable Plotly Chart Styling Helper (Guarantees Visible Dark Labels & Grids)
# -----------------------------------------------------------------------------
def apply_chart_theme(fig: go.Figure, height: int = 380, title: str = None) -> go.Figure:
    """Apply high-contrast light theme with bold charcoal labels to any Plotly figure."""
    layout_update = dict(
        height=height,
        plot_bgcolor="#FFFFFF",
        paper_bgcolor="#FFFFFF",
        font=dict(
            family="-apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif",
            color="#0F172A",
            size=12,
        ),
        xaxis=dict(
            title_font=dict(color="#0F172A", size=13, family="-apple-system, sans-serif"),
            tickfont=dict(color="#334155", size=11),
            gridcolor="#E2E8F0",
            linecolor="#CBD5E1",
            zerolinecolor="#E2E8F0",
        ),
        yaxis=dict(
            title_font=dict(color="#0F172A", size=13, family="-apple-system, sans-serif"),
            tickfont=dict(color="#334155", size=11),
            gridcolor="#E2E8F0",
            linecolor="#CBD5E1",
            zerolinecolor="#E2E8F0",
        ),
        legend=dict(
            font=dict(color="#0F172A", size=12),
            bgcolor="rgba(255, 255, 255, 0.95)",
            bordercolor="#E2E8F0",
            borderwidth=1,
        ),
        margin=dict(l=45, r=25, t=45 if title else 25, b=45),
    )
    if title:
        layout_update["title"] = dict(
            text=title,
            font=dict(color="#0F172A", size=15, family="-apple-system, sans-serif"),
            x=0.01,
            xanchor="left",
        )
    fig.update_layout(**layout_update)
    return fig


# -----------------------------------------------------------------------------
# Data and Model Loading with Caching
# -----------------------------------------------------------------------------
@st.cache_data
def load_dataset():
    """Load and preprocess the student pass/fail dataset."""
    return load_and_clean(DATA_PATH)

@st.cache_resource
def load_trained_model():
    """Load the serialized Logistic Regression Pipeline artifact."""
    return joblib.load(MODEL_PATH)

@st.cache_data
def load_metadata():
    """Load model evaluation metadata and parameters."""
    with open(META_PATH, "r", encoding="utf-8") as f:
        return json.load(f)

@st.cache_data
def load_test_results():
    """Load test evaluation predictions and probabilities."""
    if TEST_PATH.exists():
        return pd.read_csv(TEST_PATH)
    return pd.DataFrame()


# Guard against missing project artifacts
if not DATA_PATH.exists() or not MODEL_PATH.exists() or not META_PATH.exists():
    st.error("⚠️ Critical Project Artifacts Missing! Please ensure the dataset and model artifacts exist.")
    st.info("Run `python train_model.py` in your terminal to generate dataset, train the model, and create artifacts.")
    st.stop()

# Retrieve cached artifacts
df, audit_info = load_dataset()
model = load_trained_model()
meta = load_metadata()
test_df = load_test_results()
dataset_stats = get_dataset_summary(df)


# -----------------------------------------------------------------------------
# Sidebar Navigation and Project Branding
# -----------------------------------------------------------------------------
st.sidebar.markdown("""
<div style="text-align: center; padding: 0.5rem 0 0.8rem 0;">
    <div style="font-size: 2.2rem; margin-bottom: 0.2rem;">🎓</div>
    <div class="sidebar-brand-title">EduPredict ML</div>
    <div class="sidebar-brand-sub">STUDENT PASS/FAIL PREDICTION</div>
</div>
""", unsafe_allow_html=True)

st.sidebar.markdown("---")

nav_choice = st.sidebar.radio(
    "MAIN NAVIGATION",
    [
        "🏠 Home Dashboard",
        "🔮 Student Result Prediction",
        "📊 Data Analysis (EDA)",
        "🎯 Model Performance",
        "📁 Dataset Explorer",
        "📘 BCA Educational Guide",
    ],
    index=0,
)

st.sidebar.markdown("---")
st.sidebar.markdown("### 📌 ML System Specs")
st.sidebar.markdown(f"""
- **Algorithm:** Logistic Regression
- **Task Type:** Binary Classification
- **Features:** Study Hours, Attendance, Marks
- **Target:** Examination Result (PASS / FAIL)
- **Split Ratio:** 80% Train / 20% Test (Stratified)
- **Total Samples:** {meta['total_records']:,} students
- **Test Accuracy:** {meta['metrics']['accuracy']:.2%}
- **ROC-AUC Score:** {meta['metrics']['roc_auc']:.4f}
""")

st.sidebar.markdown("---")
st.sidebar.caption("BCA Machine Learning Project • Python • Scikit-learn • Streamlit")


# =============================================================================
# PAGE 1: HOME DASHBOARD
# =============================================================================
if nav_choice == "🏠 Home Dashboard":
    st.markdown("""
    <div class="hero-container">
        <h1 class="hero-title">🎓 Student Pass/Fail Prediction System</h1>
        <p class="hero-subtitle">
            An end-to-end Machine Learning web application demonstrating <strong>Logistic Regression</strong>
            for binary classification — predicting whether a student is likely to <strong>PASS</strong> or
            <strong>FAIL</strong> based on daily study hours, class attendance, and prior examination performance.
        </p>
        <div>
            <span class="badge-pill">LOGISTIC REGRESSION</span>
            <span class="badge-pill">BINARY CLASSIFICATION</span>
            <span class="badge-pill">SCIKIT-LEARN PIPELINE</span>
            <span class="badge-pill">PLOTLY VISUALIZATION</span>
            <span class="badge-pill">BCA ML CURRICULUM</span>
        </div>
    </div>
    """, unsafe_allow_html=True)

    # Key Performance Indicator Cards (Responsive 4-column layout)
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-card-label">Total Cohort</div>
            <div class="metric-card-value">{dataset_stats['total_records']:,}</div>
            <div class="metric-card-sub">Student Records</div>
        </div>
        """, unsafe_allow_html=True)
    with col2:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-card-label">Passing Cohort</div>
            <div class="metric-card-value" style="color: #16A34A !important;">{dataset_stats['pass_count']:,}</div>
            <div class="metric-card-sub" style="color: #16A34A !important;">{dataset_stats['pass_pct']:.1f}% of Total</div>
        </div>
        """, unsafe_allow_html=True)
    with col3:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-card-label">Failing Cohort</div>
            <div class="metric-card-value" style="color: #DC2626 !important;">{dataset_stats['fail_count']:,}</div>
            <div class="metric-card-sub" style="color: #DC2626 !important;">{dataset_stats['fail_pct']:.1f}% of Total</div>
        </div>
        """, unsafe_allow_html=True)
    with col4:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-card-label">Model Accuracy</div>
            <div class="metric-card-value" style="color: #2563EB !important;">{meta['metrics']['accuracy']:.1%}</div>
            <div class="metric-card-sub" style="color: #2563EB !important;">ROC-AUC: {meta['metrics']['roc_auc']:.4f}</div>
        </div>
        """, unsafe_allow_html=True)

    # Overview and Distribution Section
    st.markdown("### 📌 Project Overview & ML Workflow")
    left_col, right_col = st.columns([1.1, 1.2])

    with left_col:
        st.markdown("""
        This project models the binary classification relationship between a student's
        **study habits, classroom attendance record, and prior exam score** to estimate
        their probability of achieving a **PASS** or **FAIL** examination outcome.
        
        **Machine Learning Architecture:**
        - **Algorithm:** Logistic Regression (Sigmoid-based binary classifier)
        - **Academic Predictors:** Daily Study Hours, Attendance Percentage, and Previous Marks
        - **Classification Target:** Student Outcome (PASS = 1, FAIL = 0)
        - **Preprocessing Pipeline:** StandardScaler encapsulated with LogisticRegression
        - **Decision Formulation:** Probability $\\sigma(z) = \\frac{1}{1 + e^{-z}}$, default threshold $= 0.50$
        
        **Pipeline Workflow:**
        1. **Data Ingestion:** Loaded 3,500 structured student records.
        2. **Validation & Quality Audit:** Verified schema, bounds, zero nulls, zero duplicates.
        3. **Stratified Split:** 80% Training ($N=2,800$), 20% Testing ($N=700$).
        4. **Pipeline Fit:** Scaler fitted exclusively on training data to prevent data leakage.
        5. **Production Deployment:** Serialized model pipeline and diagnostics for interactive inference.
        """)

    with right_col:
        fig_dist = go.Figure(data=[
            go.Bar(
                x=["PASS (Class 1)", "FAIL (Class 0)"],
                y=[dataset_stats['pass_count'], dataset_stats['fail_count']],
                marker_color=["#16A34A", "#DC2626"],
                text=[
                    f"<b>{dataset_stats['pass_count']:,}</b><br>({dataset_stats['pass_pct']:.1f}%)",
                    f"<b>{dataset_stats['fail_count']:,}</b><br>({dataset_stats['fail_pct']:.1f}%)",
                ],
                textposition="auto",
                textfont=dict(size=14, color="white"),
                width=0.48,
            )
        ])
        fig_dist = apply_chart_theme(fig_dist, height=360, title="Cohort Outcome Distribution (N = 3,500)")
        fig_dist.update_layout(xaxis_title="Examination Result", yaxis_title="Number of Students")
        st.plotly_chart(fig_dist, use_container_width=True)

    # Feature Information Cards
    st.markdown("### 📋 Academic Feature Indicators")
    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown("""
        <div class="content-box">
            <h4>📚 Study Hours</h4>
            <p>Average daily self-study commitment (0.00 to 12.00 hours/day). Quantifies student independent effort and time investment in mastering coursework.</p>
        </div>
        """, unsafe_allow_html=True)
    with c2:
        st.markdown("""
        <div class="content-box">
            <h4>📋 Attendance Percentage</h4>
            <p>Classroom attendance record (0% to 100%). Reflects regular lecture participation, active learning engagement, and syllabus coverage.</p>
        </div>
        """, unsafe_allow_html=True)
    with c3:
        st.markdown("""
        <div class="content-box">
            <h4>📝 Previous Marks</h4>
            <p>Score attained in previous examination (0 to 100). Represents baseline academic foundation, subject comprehension, and past performance history.</p>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("""
    <div class="callout-warning">
        <strong>⚠️ Synthetic Data & Academic Disclaimer:</strong> All student records in this system are entirely 
        <strong>synthetic demonstration data</strong> generated for academic machine learning training. 
        They do not represent real students, academic institutions, or official examination grades. 
        Predicted probabilities are model estimates, not deterministic guarantees of academic success.
    </div>
    """, unsafe_allow_html=True)


# =============================================================================
# PAGE 2: STUDENT RESULT PREDICTION
# =============================================================================
elif nav_choice == "🔮 Student Result Prediction":
    st.markdown("""
    <div class="hero-container">
        <h1 class="hero-title">🔮 Student Result Prediction</h1>
        <p class="hero-subtitle">
            Enter a student's academic profile below to predict their likely examination outcome
            using the trained Logistic Regression model. The model computes a calibrated probability
            score with an interactive decision threshold.
        </p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("### 📝 Enter Academic Profile")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown("""
        <div class="content-box">
            <h4>📚 Study Hours</h4>
            <p>Average daily study hours (0.00 to 12.00)</p>
        </div>
        """, unsafe_allow_html=True)
        study_hours = st.slider(
            "Study Hours (hours/day)",
            min_value=0.0,
            max_value=12.0,
            value=5.0,
            step=0.25,
            key="pred_hours",
        )

    with col2:
        st.markdown("""
        <div class="content-box">
            <h4>📋 Attendance Percentage</h4>
            <p>Classroom attendance (0% to 100%)</p>
        </div>
        """, unsafe_allow_html=True)
        attendance = st.slider(
            "Attendance Percentage (%)",
            min_value=0,
            max_value=100,
            value=75,
            step=1,
            key="pred_att",
        )

    with col3:
        st.markdown("""
        <div class="content-box">
            <h4>📝 Previous Marks</h4>
            <p>Prior exam score (0 to 100 marks)</p>
        </div>
        """, unsafe_allow_html=True)
        prev_marks = st.slider(
            "Previous Examination Marks (out of 100)",
            min_value=0,
            max_value=100,
            value=60,
            step=1,
            key="pred_marks",
        )

    # Classification Threshold Adjustment Section
    st.markdown("### ⚙️ Classification Threshold Setting")
    thresh_col1, thresh_col2 = st.columns([2.5, 1])
    with thresh_col1:
        threshold = st.slider(
            "Classification Decision Threshold",
            min_value=0.05,
            max_value=0.95,
            value=0.50,
            step=0.05,
            key="pred_threshold",
            help="If P(PASS) ≥ Threshold → Predicted PASS; otherwise → Predicted FAIL. Default is 0.50.",
        )
    with thresh_col2:
        st.markdown(f"""
        <div class="metric-card" style="text-align: center; padding: 1rem;">
            <div class="metric-card-label">Active Threshold</div>
            <div class="metric-card-value" style="color: #7C3AED; font-size: 1.6rem;">{threshold:.2f}</div>
            <div class="metric-card-sub">{"Default (Balanced)" if threshold == 0.50 else "Custom Tuned"}</div>
        </div>
        """, unsafe_allow_html=True)

    predict_btn = st.button("🔮 Predict Student Outcome", type="primary", use_container_width=True)

    if predict_btn:
        input_df = pd.DataFrame({
            "Study_Hours": [float(study_hours)],
            "Attendance_Percentage": [float(attendance)],
            "Previous_Marks": [float(prev_marks)],
        })

        # Generate probabilities from trained pipeline
        probabilities = model.predict_proba(input_df)[0]
        prob_fail = float(probabilities[0])
        prob_pass = float(probabilities[1])

        # Apply threshold to determine class label
        prediction = 1 if prob_pass >= threshold else 0
        confidence = float(max(prob_pass, prob_fail))
        predicted_label = "PASS" if prediction == 1 else "FAIL"

        st.markdown("---")

        # Student Input Summary Row
        st.markdown("### 📋 Student Profile Summary")
        sum_c1, sum_c2, sum_c3, sum_c4 = st.columns(4)
        with sum_c1:
            st.markdown(f"""
            <div class="metric-card" style="text-align: center;">
                <div class="metric-card-label">Study Hours</div>
                <div class="metric-card-value" style="font-size: 1.5rem;">{study_hours:.2f} <span style="font-size: 0.82rem; color: #64748b;">hrs</span></div>
            </div>
            """, unsafe_allow_html=True)
        with sum_c2:
            st.markdown(f"""
            <div class="metric-card" style="text-align: center;">
                <div class="metric-card-label">Attendance</div>
                <div class="metric-card-value" style="font-size: 1.5rem;">{attendance}%</div>
            </div>
            """, unsafe_allow_html=True)
        with sum_c3:
            st.markdown(f"""
            <div class="metric-card" style="text-align: center;">
                <div class="metric-card-label">Previous Marks</div>
                <div class="metric-card-value" style="font-size: 1.5rem;">{prev_marks} <span style="font-size: 0.82rem; color: #64748b;">/ 100</span></div>
            </div>
            """, unsafe_allow_html=True)
        with sum_c4:
            st.markdown(f"""
            <div class="metric-card" style="text-align: center;">
                <div class="metric-card-label">Threshold</div>
                <div class="metric-card-value" style="font-size: 1.5rem; color: #7C3AED;">{threshold:.2f}</div>
            </div>
            """, unsafe_allow_html=True)

        st.markdown("### 🎯 Classification Result & Probability Analysis")

        r1, r2 = st.columns([1, 1])
        with r1:
            if prediction == 1:
                st.markdown(f"""
                <div class="result-pass">
                    <div style="font-size: 0.95rem; font-weight: 700; letter-spacing: 0.05em;">PREDICTED EXAMINATION OUTCOME</div>
                    <div style="font-size: 3.4rem; font-weight: 800; margin: 0.4rem 0;">✅ PASS</div>
                    <div style="font-size: 1.15rem; font-weight: 600;">Probability of Passing: <strong>{prob_pass*100:.1f}%</strong></div>
                    <div style="font-size: 0.9rem; opacity: 0.9; margin-top: 0.4rem;">Classification Confidence: {confidence*100:.1f}% • Threshold: {threshold:.2f}</div>
                </div>
                """, unsafe_allow_html=True)
            else:
                st.markdown(f"""
                <div class="result-fail">
                    <div style="font-size: 0.95rem; font-weight: 700; letter-spacing: 0.05em;">PREDICTED EXAMINATION OUTCOME</div>
                    <div style="font-size: 3.4rem; font-weight: 800; margin: 0.4rem 0;">❌ FAIL</div>
                    <div style="font-size: 1.15rem; font-weight: 600;">Probability of Failing: <strong>{prob_fail*100:.1f}%</strong></div>
                    <div style="font-size: 0.9rem; opacity: 0.9; margin-top: 0.4rem;">Classification Confidence: {confidence*100:.1f}% • Threshold: {threshold:.2f}</div>
                </div>
                """, unsafe_allow_html=True)

        with r2:
            st.markdown(f"""
            <div class="metric-card" style="padding: 1.4rem;">
                <div class="metric-card-label">Probability Distribution</div>
                <div style="margin-top: 0.9rem;">
                    <div style="display: flex; justify-content: space-between; margin-bottom: 0.3rem;">
                        <span style="font-weight: 700; color: #16A34A;">Probability of PASS</span>
                        <span style="font-weight: 800; color: #0F172A;">{prob_pass*100:.2f}%</span>
                    </div>
                    <div style="background: #e2e8f0; border-radius: 10px; height: 14px; overflow: hidden; margin-bottom: 1rem;">
                        <div style="background: #16A34A; height: 100%; width: {prob_pass*100:.1f}%; border-radius: 10px;"></div>
                    </div>
                    <div style="display: flex; justify-content: space-between; margin-bottom: 0.3rem;">
                        <span style="font-weight: 700; color: #DC2626;">Probability of FAIL</span>
                        <span style="font-weight: 800; color: #0F172A;">{prob_fail*100:.2f}%</span>
                    </div>
                    <div style="background: #e2e8f0; border-radius: 10px; height: 14px; overflow: hidden; margin-bottom: 1rem;">
                        <div style="background: #DC2626; height: 100%; width: {prob_fail*100:.1f}%; border-radius: 10px;"></div>
                    </div>
                    <div style="display: flex; justify-content: space-between; margin-top: 0.5rem; padding-top: 0.5rem; border-top: 1px solid #e2e8f0;">
                        <span style="font-weight: 700; color: #7C3AED;">Confidence Score</span>
                        <span style="font-weight: 800; color: #7C3AED;">{confidence*100:.2f}%</span>
                    </div>
                </div>
            </div>
            """, unsafe_allow_html=True)

        # Visual Probability Gauge
        fig_gauge = go.Figure(go.Indicator(
            mode="gauge+number",
            value=prob_pass * 100,
            title={"text": "Estimated Pass Probability", "font": {"size": 16, "color": "#0F172A"}},
            number={"suffix": "%", "font": {"size": 28, "color": "#0F172A"}},
            gauge={
                "axis": {"range": [0, 100], "tickwidth": 1, "tickcolor": "#64748b"},
                "bar": {"color": "#16A34A" if prediction == 1 else "#DC2626"},
                "bgcolor": "white",
                "borderwidth": 2,
                "bordercolor": "#e2e8f0",
                "steps": [
                    {"range": [0, 30], "color": "#FEE2E2"},
                    {"range": [30, 50], "color": "#FEF3C7"},
                    {"range": [50, 70], "color": "#DCFCE7"},
                    {"range": [70, 100], "color": "#BBF7D0"},
                ],
                "threshold": {
                    "line": {"color": "#0F172A", "width": 3},
                    "thickness": 0.8,
                    "value": threshold * 100,
                },
            },
        ))
        fig_gauge = apply_chart_theme(fig_gauge, height=270)
        st.plotly_chart(fig_gauge, use_container_width=True)

        # Comparative Feature Benchmark Analysis
        st.markdown("### 🔍 Feature Benchmark & Prediction Explanation")
        avg_hours = dataset_stats['hours_mean']
        avg_att = dataset_stats['attendance_mean']
        avg_marks = dataset_stats['marks_mean']

        hours_rel = "above" if study_hours > avg_hours else ("below" if study_hours < avg_hours else "at")
        att_rel = "above" if attendance > avg_att else ("below" if attendance < avg_att else "at")
        marks_rel = "above" if prev_marks > avg_marks else ("below" if prev_marks < avg_marks else "at")

        st.markdown(f"""
        <div class="content-box">
            <h4>📊 Profile Benchmark Against Cohort Averages</h4>
            <table style="width:100%; border-collapse:collapse; margin-top:0.6rem;">
                <tr style="border-bottom: 2px solid #e2e8f0; background: #f8fafc;">
                    <th style="text-align:left; padding:10px 12px; color:#475569; font-weight:700;">Academic Indicator</th>
                    <th style="text-align:center; padding:10px 12px; color:#475569; font-weight:700;">Entered Profile</th>
                    <th style="text-align:center; padding:10px 12px; color:#475569; font-weight:700;">Cohort Average</th>
                    <th style="text-align:center; padding:10px 12px; color:#475569; font-weight:700;">Benchmark Status</th>
                </tr>
                <tr style="border-bottom: 1px solid #f1f5f9;">
                    <td style="padding:10px 12px; font-weight:600; color:#0F172A;">📚 Daily Study Hours</td>
                    <td style="padding:10px 12px; text-align:center; font-weight:700; color:#0F172A;">{study_hours:.2f} hrs/day</td>
                    <td style="padding:10px 12px; text-align:center; color:#64748b;">{avg_hours:.2f} hrs/day</td>
                    <td style="padding:10px 12px; text-align:center; font-weight:700; color:{'#16A34A' if hours_rel == 'above' else '#DC2626' if hours_rel == 'below' else '#64748b'};">
                        {'▲ Above Average' if hours_rel == 'above' else '▼ Below Average' if hours_rel == 'below' else '— At Average'}
                    </td>
                </tr>
                <tr style="border-bottom: 1px solid #f1f5f9;">
                    <td style="padding:10px 12px; font-weight:600; color:#0F172A;">📋 Attendance Percentage</td>
                    <td style="padding:10px 12px; text-align:center; font-weight:700; color:#0F172A;">{attendance}%</td>
                    <td style="padding:10px 12px; text-align:center; color:#64748b;">{avg_att:.1f}%</td>
                    <td style="padding:10px 12px; text-align:center; font-weight:700; color:{'#16A34A' if att_rel == 'above' else '#DC2626' if att_rel == 'below' else '#64748b'};">
                        {'▲ Above Average' if att_rel == 'above' else '▼ Below Average' if att_rel == 'below' else '— At Average'}
                    </td>
                </tr>
                <tr>
                    <td style="padding:10px 12px; font-weight:600; color:#0F172A;">📝 Previous Exam Marks</td>
                    <td style="padding:10px 12px; text-align:center; font-weight:700; color:#0F172A;">{prev_marks} / 100</td>
                    <td style="padding:10px 12px; text-align:center; color:#64748b;">{avg_marks:.1f} / 100</td>
                    <td style="padding:10px 12px; text-align:center; font-weight:700; color:{'#16A34A' if marks_rel == 'above' else '#DC2626' if marks_rel == 'below' else '#64748b'};">
                        {'▲ Above Average' if marks_rel == 'above' else '▼ Below Average' if marks_rel == 'below' else '— At Average'}
                    </td>
                </tr>
            </table>
            <p style="color:#334155; font-size:0.92rem; margin-top:1rem; line-height:1.6;">
                The model computed an estimated pass probability of <strong>{prob_pass*100:.2f}%</strong>.
                At the active decision threshold of <strong>{threshold:.2f}</strong>, the student profile is classified as
                <strong style="color:{'#16A34A' if prediction == 1 else '#DC2626'}; font-size:1.05rem;">{predicted_label}</strong>.
            </p>
        </div>
        """, unsafe_allow_html=True)

        st.markdown(f"""
        <div class="callout-info">
            <strong>📖 How Logistic Regression Computes This Prediction:</strong><br>
            1. Features are standardized via z-score transformation (<code>z = (x − μ) / σ</code>) using parameters learned from training data.<br>
            2. The model computes the linear combination (logit): <code>z = β₀ + Σ βⱼxⱼ</code>.<br>
            3. The logit is passed into the sigmoid function <code>σ(z) = 1 / (1 + e⁻ᶻ)</code>, generating an output strictly between 0 and 1.<br>
            4. The classification rule compares the probability to the active threshold ({threshold:.2f}): if <code>P(PASS) ≥ {threshold:.2f}</code> → <strong>PASS</strong>, else <strong>FAIL</strong>.<br><br>
            <strong>⚙️ Decision Threshold Impact ({threshold:.2f}):</strong><br>
            {"You are utilizing the <strong>default balanced threshold (0.50)</strong>, giving equal weight to False Positive and False Negative risk." if threshold == 0.50 else f"You have selected a <strong>custom threshold ({threshold:.2f})</strong>. " + ("A higher threshold is conservative: it requires stronger statistical evidence to predict PASS, reducing false alarms at the cost of missing more passing students." if threshold > 0.50 else "A lower threshold is lenient: it flags more students as PASS, reducing false negative rate but increasing false positive risk.")}
            The underlying probabilities remain calibrated and constant; adjusting the threshold modifies only the decision boundary.
        </div>
        """, unsafe_allow_html=True)

        st.markdown("""
        <div class="callout-warning">
            <strong>⚠️ Academic Disclaimer:</strong> These predicted probabilities are mathematical estimates
            produced by an educational machine learning model and do not guarantee actual academic outcomes.
        </div>
        """, unsafe_allow_html=True)


# =============================================================================
# PAGE 3: DATA ANALYSIS (EDA)
# =============================================================================
elif nav_choice == "📊 Data Analysis (EDA)":
    st.markdown("""
    <div class="hero-container">
        <h1 class="hero-title">📊 Exploratory Data Analysis</h1>
        <p class="hero-subtitle">
            Visual inspection and statistical exploration of the student performance dataset —
            analyzing distributions, class separation, correlation matrices, and multivariate interactions.
        </p>
    </div>
    """, unsafe_allow_html=True)

    # Descriptive Statistics Section
    st.markdown("### 📈 Cohort Descriptive Statistics")
    desc_df = df[FEATURE_COLUMNS + [TARGET_COLUMN]].describe().round(2)
    desc_df.columns = ["Study Hours", "Attendance %", "Previous Marks", "Result (0/1)"]
    st.dataframe(desc_df, use_container_width=True)

    st.markdown("---")

    # Feature Distribution Histograms
    st.markdown("### 📊 Academic Feature Distributions Stratified by Outcome")
    dist_c1, dist_c2, dist_c3 = st.columns(3)

    with dist_c1:
        fig_h = px.histogram(
            df, x="Study_Hours", color=df["Result"].map(CLASS_LABELS),
            nbins=35, barmode="overlay",
            color_discrete_map={"PASS": "#16A34A", "FAIL": "#DC2626"},
            labels={"color": "Outcome", "Study_Hours": "Study Hours (hrs/day)"},
            opacity=0.75,
        )
        fig_h = apply_chart_theme(fig_h, height=340, title="Study Hours Distribution")
        st.plotly_chart(fig_h, use_container_width=True)

    with dist_c2:
        fig_a = px.histogram(
            df, x="Attendance_Percentage", color=df["Result"].map(CLASS_LABELS),
            nbins=35, barmode="overlay",
            color_discrete_map={"PASS": "#16A34A", "FAIL": "#DC2626"},
            labels={"color": "Outcome", "Attendance_Percentage": "Attendance (%)"},
            opacity=0.75,
        )
        fig_a = apply_chart_theme(fig_a, height=340, title="Attendance Distribution")
        st.plotly_chart(fig_a, use_container_width=True)

    with dist_c3:
        fig_m = px.histogram(
            df, x="Previous_Marks", color=df["Result"].map(CLASS_LABELS),
            nbins=35, barmode="overlay",
            color_discrete_map={"PASS": "#16A34A", "FAIL": "#DC2626"},
            labels={"color": "Outcome", "Previous_Marks": "Previous Marks (/100)"},
            opacity=0.75,
        )
        fig_m = apply_chart_theme(fig_m, height=340, title="Previous Marks Distribution")
        st.plotly_chart(fig_m, use_container_width=True)

    st.markdown("---")

    # PASS vs FAIL Comparative Analysis
    st.markdown("### 🎯 Outcome Proportion & Subgroup Means")
    pf_col1, pf_col2 = st.columns(2)

    with pf_col1:
        fig_pie = go.Figure(data=[go.Pie(
            labels=["PASS (Outcome 1)", "FAIL (Outcome 0)"],
            values=[dataset_stats['pass_count'], dataset_stats['fail_count']],
            marker_colors=["#16A34A", "#DC2626"],
            hole=0.45,
            textinfo="label+percent",
            textfont=dict(size=13, color="#FFFFFF"),
        )])
        fig_pie = apply_chart_theme(fig_pie, height=360, title="Cohort Outcome Proportion (Donut Chart)")
        st.plotly_chart(fig_pie, use_container_width=True)

    with pf_col2:
        comp_df = pd.DataFrame({
            "Indicator": ["Study Hours (hrs)", "Attendance (%)", "Previous Marks (/100)"] * 2,
            "Mean Value": [
                dataset_stats['pass_hours_mean'], dataset_stats['pass_attendance_mean'],
                dataset_stats['pass_marks_mean'],
                dataset_stats['fail_hours_mean'], dataset_stats['fail_attendance_mean'],
                dataset_stats['fail_marks_mean'],
            ],
            "Cohort Group": ["PASS"] * 3 + ["FAIL"] * 3,
        })
        fig_comp = px.bar(
            comp_df, x="Indicator", y="Mean Value", color="Cohort Group",
            barmode="group",
            color_discrete_map={"PASS": "#16A34A", "FAIL": "#DC2626"},
            text_auto=".1f",
        )
        fig_comp = apply_chart_theme(fig_comp, height=360, title="Average Indicator Values: PASS vs FAIL")
        st.plotly_chart(fig_comp, use_container_width=True)

    st.markdown("---")

    # Scatter Plots & Correlation
    st.markdown("### 🔗 Feature Correlations & Multidimensional Separation")
    scat_c1, scat_c2 = st.columns(2)

    with scat_c1:
        fig_sc1 = px.scatter(
            df, x="Study_Hours", y="Previous_Marks",
            color=df["Result"].map(CLASS_LABELS),
            color_discrete_map={"PASS": "#16A34A", "FAIL": "#DC2626"},
            labels={"Study_Hours": "Study Hours (hrs/day)", "Previous_Marks": "Previous Marks (/100)", "color": "Outcome"},
            opacity=0.6,
        )
        fig_sc1 = apply_chart_theme(fig_sc1, height=380, title="Study Hours vs Previous Marks")
        st.plotly_chart(fig_sc1, use_container_width=True)

    with scat_c2:
        fig_sc2 = px.scatter(
            df, x="Attendance_Percentage", y="Previous_Marks",
            color=df["Result"].map(CLASS_LABELS),
            color_discrete_map={"PASS": "#16A34A", "FAIL": "#DC2626"},
            labels={"Attendance_Percentage": "Attendance Percentage (%)", "Previous_Marks": "Previous Marks (/100)", "color": "Outcome"},
            opacity=0.6,
        )
        fig_sc2 = apply_chart_theme(fig_sc2, height=380, title="Attendance vs Previous Marks")
        st.plotly_chart(fig_sc2, use_container_width=True)

    # Correlation Heatmap with Clear Labels
    st.markdown("### 🔥 Pearson Correlation Matrix")
    corr_cols = FEATURE_COLUMNS + [TARGET_COLUMN]
    corr_matrix = df[corr_cols].corr().round(3)
    corr_labels = ["Study Hours", "Attendance", "Previous Marks", "Result"]

    fig_corr = go.Figure(data=go.Heatmap(
        z=corr_matrix.values,
        x=corr_labels,
        y=corr_labels,
        colorscale="RdBu_r",
        text=corr_matrix.values.round(3),
        texttemplate="<b>%{text}</b>",
        textfont={"size": 13, "color": "#0F172A"},
        zmin=-1, zmax=1,
    ))
    fig_corr = apply_chart_theme(fig_corr, height=400, title="Feature Correlation Heatmap")
    st.plotly_chart(fig_corr, use_container_width=True)


# =============================================================================
# PAGE 4: MODEL PERFORMANCE
# =============================================================================
elif nav_choice == "🎯 Model Performance":
    st.markdown("""
    <div class="hero-container">
        <h1 class="hero-title">🎯 Model Performance & Evaluation</h1>
        <p class="hero-subtitle">
            Quantitative diagnostic analysis of the trained Logistic Regression classifier
            evaluated on the held-out test split (N = 700 students, 20% stratified sample).
        </p>
    </div>
    """, unsafe_allow_html=True)

    metrics = meta["metrics"]

    # 6 Evaluation Metric KPI Cards (Clean 3x2 Grid for Desktop Roominess)
    m_row1_c1, m_row1_c2, m_row1_c3 = st.columns(3)
    with m_row1_c1:
        st.markdown(f"""
        <div class="metric-card" style="text-align: center;">
            <div class="metric-card-label">Classification Accuracy</div>
            <div class="metric-card-value" style="color: #2563EB !important;">{metrics['accuracy']:.1%}</div>
            <div class="metric-card-sub" style="color: #2563EB !important;">Overall Correct Rate</div>
        </div>
        """, unsafe_allow_html=True)
    with m_row1_c2:
        st.markdown(f"""
        <div class="metric-card" style="text-align: center;">
            <div class="metric-card-label">Model Precision</div>
            <div class="metric-card-value" style="color: #7C3AED !important;">{metrics['precision']:.1%}</div>
            <div class="metric-card-sub" style="color: #7C3AED !important;">True Pass / Predicted Pass</div>
        </div>
        """, unsafe_allow_html=True)
    with m_row1_c3:
        st.markdown(f"""
        <div class="metric-card" style="text-align: center;">
            <div class="metric-card-label">Recall (Sensitivity)</div>
            <div class="metric-card-value" style="color: #16A34A !important;">{metrics['recall']:.1%}</div>
            <div class="metric-card-sub" style="color: #16A34A !important;">Actual Pass Coverage</div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("<div style='height: 0.8rem;'></div>", unsafe_allow_html=True)

    m_row2_c1, m_row2_c2, m_row2_c3 = st.columns(3)
    with m_row2_c1:
        st.markdown(f"""
        <div class="metric-card" style="text-align: center;">
            <div class="metric-card-label">Balanced F1 Score</div>
            <div class="metric-card-value" style="color: #F59E0B !important;">{metrics['f1_score']:.4f}</div>
            <div class="metric-card-sub" style="color: #F59E0B !important;">Precision-Recall Harmonic Mean</div>
        </div>
        """, unsafe_allow_html=True)
    with m_row2_c2:
        st.markdown(f"""
        <div class="metric-card" style="text-align: center;">
            <div class="metric-card-label">ROC-AUC Score</div>
            <div class="metric-card-value" style="color: #EC4899 !important;">{metrics['roc_auc']:.4f}</div>
            <div class="metric-card-sub" style="color: #EC4899 !important;">Discriminative Separation</div>
        </div>
        """, unsafe_allow_html=True)
    with m_row2_c3:
        st.markdown(f"""
        <div class="metric-card" style="text-align: center;">
            <div class="metric-card-label">Log Loss (Cross-Entropy)</div>
            <div class="metric-card-value" style="color: #0284C7 !important;">{metrics['log_loss']:.4f}</div>
            <div class="metric-card-sub" style="color: #0284C7 !important;">Probability Confidence Penalty</div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("---")

    # Confusion Matrix & ROC Curve
    perf_c1, perf_c2 = st.columns(2)

    with perf_c1:
        st.markdown("### 🧮 Confusion Matrix (Test Set N = 700)")
        cm = metrics["confusion_matrix"]
        cm_array = np.array([[cm["tn"], cm["fp"]], [cm["fn"], cm["tp"]]])
        cm_text = [
            [f"<b>TN</b><br>{cm['tn']} students", f"<b>FP</b><br>{cm['fp']} students"],
            [f"<b>FN</b><br>{cm['fn']} students", f"<b>TP</b><br>{cm['tp']} students"],
        ]
        fig_cm = go.Figure(data=go.Heatmap(
            z=cm_array,
            x=["Predicted FAIL", "Predicted PASS"],
            y=["Actual FAIL", "Actual PASS"],
            colorscale=[[0, "#EFF6FF"], [1, "#1E3A8A"]],
            text=cm_text,
            texttemplate="%{text}",
            textfont={"size": 15, "color": "#0F172A"},
            showscale=False,
        ))
        fig_cm = apply_chart_theme(fig_cm, height=360)
        fig_cm.update_layout(xaxis_title="Predicted Outcome", yaxis_title="Actual Outcome")
        st.plotly_chart(fig_cm, use_container_width=True)

    with perf_c2:
        st.markdown("### 📈 ROC Curve & AUC Score")
        roc_data = meta["roc_curve"]
        fig_roc = go.Figure()
        fig_roc.add_trace(go.Scatter(
            x=roc_data["fpr"], y=roc_data["tpr"],
            mode="lines",
            name=f"Logistic Regression (AUC = {metrics['roc_auc']:.4f})",
            line=dict(color="#2563EB", width=3),
            fill="tozeroy",
            fillcolor="rgba(37, 99, 235, 0.12)",
        ))
        fig_roc.add_trace(go.Scatter(
            x=[0, 1], y=[0, 1],
            mode="lines",
            name="Random Guessing (AUC = 0.50)",
            line=dict(color="#94A3B8", width=2, dash="dash"),
        ))
        fig_roc = apply_chart_theme(fig_roc, height=360)
        fig_roc.update_layout(
            xaxis_title="False Positive Rate (1 - Specificity)",
            yaxis_title="True Positive Rate (Recall / Sensitivity)",
            legend=dict(x=0.32, y=0.08),
        )
        st.plotly_chart(fig_roc, use_container_width=True)

    # Precision-Recall Curve & Probability Distribution
    pr_c1, pr_c2 = st.columns(2)

    with pr_c1:
        st.markdown("### 📉 Precision-Recall Curve")
        pr_data = meta["precision_recall_curve"]
        fig_pr = go.Figure()
        fig_pr.add_trace(go.Scatter(
            x=pr_data["recall"], y=pr_data["precision"],
            mode="lines",
            name="Logistic Regression",
            line=dict(color="#7C3AED", width=3),
            fill="tozeroy",
            fillcolor="rgba(124, 58, 237, 0.12)",
        ))
        fig_pr = apply_chart_theme(fig_pr, height=360)
        fig_pr.update_layout(
            xaxis_title="Recall (Coverage of Passing Students)",
            yaxis_title="Precision (Accuracy of Passing Predictions)",
        )
        st.plotly_chart(fig_pr, use_container_width=True)

    with pr_c2:
        st.markdown("### 📊 Test Cohort Probability Distribution")
        if not test_df.empty:
            fig_prob = go.Figure()
            fig_prob.add_trace(go.Histogram(
                x=test_df.loc[test_df["Actual_Result"] == 1, "Prob_Pass"],
                name="Actual PASS Cohort",
                marker_color="#16A34A",
                opacity=0.72,
                nbinsx=30,
            ))
            fig_prob.add_trace(go.Histogram(
                x=test_df.loc[test_df["Actual_Result"] == 0, "Prob_Pass"],
                name="Actual FAIL Cohort",
                marker_color="#DC2626",
                opacity=0.72,
                nbinsx=30,
            ))
            fig_prob.add_vline(
                x=0.5, line_dash="dash", line_color="#0F172A", line_width=2,
                annotation_text="Default Cutoff (0.50)",
                annotation_font=dict(color="#0F172A", size=11),
            )
            fig_prob = apply_chart_theme(fig_prob, height=360)
            fig_prob.update_layout(
                barmode="overlay",
                xaxis_title="Predicted P(PASS)",
                yaxis_title="Number of Students",
            )
            st.plotly_chart(fig_prob, use_container_width=True)

    # Actual vs Predicted Class Comparison
    st.markdown("### 🔄 Actual vs Predicted Cohort Totals")
    if not test_df.empty:
        act_counts = test_df["Actual_Result"].value_counts().sort_index()
        pred_counts = test_df["Predicted_Result"].value_counts().sort_index()

        fig_ap = go.Figure()
        fig_ap.add_trace(go.Bar(
            x=["FAIL (Class 0)", "PASS (Class 1)"],
            y=[int(act_counts.get(0, 0)), int(act_counts.get(1, 0))],
            name="Actual Outcomes",
            marker_color="#2563EB",
            text=[str(int(act_counts.get(0, 0))), str(int(act_counts.get(1, 0)))],
            textposition="auto",
            width=0.38,
        ))
        fig_ap.add_trace(go.Bar(
            x=["FAIL (Class 0)", "PASS (Class 1)"],
            y=[int(pred_counts.get(0, 0)), int(pred_counts.get(1, 0))],
            name="Model Predicted Outcomes",
            marker_color="#F59E0B",
            text=[str(int(pred_counts.get(0, 0))), str(int(pred_counts.get(1, 0)))],
            textposition="auto",
            width=0.38,
        ))
        fig_ap = apply_chart_theme(fig_ap, height=340)
        fig_ap.update_layout(barmode="group", xaxis_title="Class", yaxis_title="Number of Students")
        st.plotly_chart(fig_ap, use_container_width=True)

    # Classification Report Table
    st.markdown("### 📋 Detailed Classification Report")
    report = metrics.get("classification_report", {})
    if report:
        report_display = {}
        for key in ["FAIL (0)", "PASS (1)", "macro avg", "weighted avg"]:
            if key in report:
                report_display[key] = {
                    "Precision": f"{report[key].get('precision', 0):.4f}",
                    "Recall": f"{report[key].get('recall', 0):.4f}",
                    "F1-Score": f"{report[key].get('f1-score', 0):.4f}",
                    "Support": f"{int(report[key].get('support', 0)):,}",
                }
        st.dataframe(pd.DataFrame(report_display).T, use_container_width=True)


# =============================================================================
# PAGE 5: DATASET EXPLORER
# =============================================================================
elif nav_choice == "📁 Dataset Explorer":
    st.markdown("""
    <div class="hero-container">
        <h1 class="hero-title">📁 Dataset Explorer</h1>
        <p class="hero-subtitle">
            Inspect, filter, query, and export the complete 3,500-record student academic dataset.
        </p>
    </div>
    """, unsafe_allow_html=True)

    # Overview KPI Cards
    ov1, ov2, ov3, ov4 = st.columns(4)
    with ov1:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-card-label">Total Records</div>
            <div class="metric-card-value">{len(df):,}</div>
            <div class="metric-card-sub">Synthetic demonstration data</div>
        </div>
        """, unsafe_allow_html=True)
    with ov2:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-card-label">Total Columns</div>
            <div class="metric-card-value">{len(df.columns)}</div>
            <div class="metric-card-sub">3 Features • 1 Target • 1 ID</div>
        </div>
        """, unsafe_allow_html=True)
    with ov3:
        st.markdown("""
        <div class="metric-card">
            <div class="metric-card-label">Missing Values</div>
            <div class="metric-card-value" style="color: #16A34A !important;">0</div>
            <div class="metric-card-sub" style="color: #16A34A !important;">Clean verified dataset</div>
        </div>
        """, unsafe_allow_html=True)
    with ov4:
        st.markdown("""
        <div class="metric-card">
            <div class="metric-card-label">Duplicate IDs</div>
            <div class="metric-card-value" style="color: #16A34A !important;">0</div>
            <div class="metric-card-sub" style="color: #16A34A !important;">100% Unique student records</div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("---")

    # Filters Section
    st.markdown("### 🔍 Search & Filter Student Records")
    filt_col1, filt_col2 = st.columns([1, 2.5])

    with filt_col1:
        search_id = st.text_input("🔎 Search by Student ID", placeholder="e.g. STU0042")

    with filt_col2:
        result_filter = st.multiselect(
            "Filter by Examination Outcome",
            options=["PASS", "FAIL"],
            default=["PASS", "FAIL"],
        )

    f1, f2, f3 = st.columns(3)
    with f1:
        hours_range = st.slider(
            "Study Hours Range",
            min_value=0.0, max_value=12.0,
            value=(0.0, 12.0), step=0.25,
        )
    with f2:
        att_range = st.slider(
            "Attendance Percentage Range",
            min_value=0, max_value=100,
            value=(0, 100), step=1,
        )
    with f3:
        marks_range = st.slider(
            "Previous Marks Range",
            min_value=0, max_value=100,
            value=(0, 100), step=1,
        )

    # Filter Logic
    filtered = df.copy()
    result_map = {"PASS": 1, "FAIL": 0}
    selected_results = [result_map[r] for r in result_filter]
    filtered = filtered[filtered["Result"].isin(selected_results)]

    filtered = filtered[
        (filtered["Study_Hours"] >= hours_range[0])
        & (filtered["Study_Hours"] <= hours_range[1])
        & (filtered["Attendance_Percentage"] >= att_range[0])
        & (filtered["Attendance_Percentage"] <= att_range[1])
        & (filtered["Previous_Marks"] >= marks_range[0])
        & (filtered["Previous_Marks"] <= marks_range[1])
    ]

    if search_id.strip():
        filtered = filtered[
            filtered["Student_ID"].str.contains(search_id.strip().upper(), case=False, na=False)
        ]

    st.markdown(f"### 📋 Filtered Records ({len(filtered):,} of {len(df):,} matching)")

    # Clean display DataFrame
    display_df = filtered.copy()
    display_df["Result_Label"] = display_df["Result"].map(CLASS_LABELS)
    display_df.columns = ["Student ID", "Study Hours", "Attendance %", "Previous Marks", "Result (Numeric)", "Result Label"]
    st.dataframe(display_df, use_container_width=True, height=420)

    # Export Button
    csv_bytes = filtered.to_csv(index=False).encode("utf-8")
    st.download_button(
        label=f"📥 Download Filtered Data ({len(filtered):,} records) as CSV",
        data=csv_bytes,
        file_name="filtered_student_pass_fail_dataset.csv",
        mime="text/csv",
        type="primary",
    )

    st.markdown("---")

    # Data Dictionary Table with Clean Headers
    st.markdown("### 📖 Dataset Schema & Variable Definitions")
    st.markdown("""
    | Field Name | Data Type | Academic Definition | Supported Value Range |
    |:---|:---|:---|:---|
    | **Student ID** | String | Unique synthetic student identification code | `STU0001` to `STU3500` |
    | **Study Hours** | Float | Average daily self-study commitment in hours | `0.00` to `12.00` hrs/day |
    | **Attendance Percentage** | Float | Classroom lecture attendance percentage | `0.00%` to `100.00%` |
    | **Previous Marks** | Float | Marks obtained in prior semester examination | `0.00` to `100.00` marks |
    | **Result** | Integer | Examination outcome (0 = FAIL, 1 = PASS) | `0` or `1` |
    
    > **Transparency Note:** All 3,500 records are synthetic demonstration data created for machine learning training.
    """)


# =============================================================================
# PAGE 6: BCA EDUCATIONAL GUIDE
# =============================================================================
elif nav_choice == "📘 BCA Educational Guide":
    st.markdown("""
    <div class="hero-container">
        <h1 class="hero-title">📘 BCA Machine Learning Guide & Viva Preparation</h1>
        <p class="hero-subtitle">
            Core Machine Learning concepts, Logistic Regression mathematics, classification diagnostics,
            and 15 practical viva-voce questions and answers designed for BCA students.
        </p>
    </div>
    """, unsafe_allow_html=True)

    with st.expander("1️⃣ What is Machine Learning?", expanded=True):
        st.markdown("""
        **Machine Learning (ML)** is a subset of Artificial Intelligence where software algorithms
        learn statistical patterns from historical data to make automated decisions without being explicitly programmed with hardcoded rules.
        
        **Three Primary Learning Paradigms:**
        - **Supervised Learning:** Training models using labeled data ($X \\to y$) — *This project's paradigm*.
        - **Unsupervised Learning:** Discovering hidden clustering or latent structures in unlabeled data.
        - **Reinforcement Learning:** Learning optimal policies through sequential trial-and-error rewards.
        """)

    with st.expander("2️⃣ Supervised Learning: Classification vs. Regression"):
        st.markdown("""
        | Attribute | Regression (e.g. Project 01) | Classification (This Project 02) |
        |:---|:---|:---|
        | **Target Type** | Continuous numerical marks (e.g. 78.4) | Categorical class label (PASS / FAIL) |
        | **Output Goal** | Predicting a continuous quantity | Predicting class probability & discrete class |
        | **Primary Metric** | Mean Squared Error (MSE), $R^2$ Score | Accuracy, F1 Score, ROC-AUC, Log Loss |
        | **Output Function** | Linear function: $\\hat{y} = b_0 + b_1 x$ | Sigmoid function: $\\sigma(z) = \\frac{1}{1 + e^{-z}}$ |
        """)

    with st.expander("3️⃣ Mathematical Formulation of Logistic Regression"):
        st.markdown(r"""
        Logistic Regression models the probability of binary outcomes through three mathematical steps:
        
        **Step 1: Linear Log-Odds Combination (Logit):**
        $$z = \beta_0 + \beta_1 x_1 + \beta_2 x_2 + \beta_3 x_3$$
        
        **Step 2: Sigmoid Activation Function:**
        $$\sigma(z) = \frac{1}{1 + e^{-z}} = \frac{e^z}{1 + e^z}$$
        
        The sigmoid function compresses any real number from $(-\infty, +\infty)$ into a valid probability range $(0, 1)$.
        
        **Step 3: Decision Rule with Threshold $\tau$ (Default $= 0.50$):**
        $$\hat{y} = \begin{cases} 1 \text{ (PASS)}, & \text{if } \sigma(z) \ge \tau \\ 0 \text{ (FAIL)}, & \text{if } \sigma(z) < \tau \end{cases}$$
        """)

        # Sigmoid Function Curve
        z_vals = np.linspace(-6, 6, 200)
        sig_vals = 1 / (1 + np.exp(-z_vals))
        fig_sig = go.Figure()
        fig_sig.add_trace(go.Scatter(
            x=z_vals, y=sig_vals, mode="lines",
            line=dict(color="#2563EB", width=3), name="Sigmoid σ(z)",
        ))
        fig_sig.add_hline(y=0.5, line_dash="dash", line_color="#DC2626", annotation_text="Default Threshold (0.50)")
        fig_sig.add_vline(x=0, line_dash="dash", line_color="#64748B")
        fig_sig = apply_chart_theme(fig_sig, height=300, title="Sigmoid Activation Curve: σ(z) = 1 / (1 + e⁻ᶻ)")
        fig_sig.update_layout(xaxis_title="Logit Value (z)", yaxis_title="Probability σ(z)")
        st.plotly_chart(fig_sig, use_container_width=True)

    with st.expander("4️⃣ Feature Scaling with StandardScaler"):
        st.markdown(r"""
        **Why is Feature Scaling Essential for Logistic Regression?**
        Our three independent features operate across drastically different scales:
        - Study Hours: 0 to 12 hrs/day
        - Attendance: 0 to 100%
        - Previous Marks: 0 to 100 marks
        
        Without standardization, optimization solvers (such as L-BFGS) struggle with gradient oscillations,
        and features with larger magnitudes dominate the L2 regularization penalty.
        
        **StandardScaler Formula:**
        $$z = \frac{x - \mu}{\sigma}$$
        
        Where $\mu$ is the mean and $\sigma$ is the standard deviation computed strictly from the training partition.
        """)

    with st.expander("5️⃣ Prevention of Data Leakage via Scikit-Learn Pipeline"):
        st.markdown("""
        **What is Data Leakage?**
        Data leakage occurs when information from outside the training partition (such as test set statistics)
        inadvertently influences model parameter estimation, leading to unrealistically optimistic validation metrics.
        
        **How Our Pipeline Prevents Leakage:**
        By wrapping `StandardScaler` and `LogisticRegression` within a single `Pipeline`:
        ```python
        pipeline = Pipeline([
            ('scaler', StandardScaler()),
            ('classifier', LogisticRegression(solver='lbfgs', random_state=42))
        ])
        ```
        The scaler fits *only* on `X_train` during `pipeline.fit()`. When testing or serving live inference,
        it uses the stored training parameters ($\mu, \sigma$) without recalculating on unseen samples.
        """)

    with st.expander("6️⃣ Confusion Matrix & Classification Metrics Explained"):
        st.markdown(r"""
        **2x2 Confusion Matrix Components:**
        - **True Positive (TP):** Student passed, and model predicted PASS.
        - **True Negative (TN):** Student failed, and model predicted FAIL.
        - **False Positive (FP):** Student failed, but model predicted PASS *(Type I error)*.
        - **False Negative (FN):** Student passed, but model predicted FAIL *(Type II error)*.
        
        **Mathematical Metrics:**
        $$\text{Accuracy} = \frac{TP + TN}{TP + TN + FP + FN}$$
        $$\text{Precision} = \frac{TP}{TP + FP}$$
        $$\text{Recall (Sensitivity)} = \frac{TP}{TP + FN}$$
        $$F_1 = 2 \times \frac{\text{Precision} \times \text{Recall}}{\text{Precision} + \text{Recall}}$$
        """)

    # Viva Questions Section
    st.markdown("---")
    st.markdown("### 🎤 BCA Practical Viva Questions & Model Answers")

    viva_questions = [
        (
            "Q1: Why do we use Logistic Regression instead of Linear Regression for pass/fail prediction?",
            "Linear regression outputs continuous predictions that can fall below 0 or exceed 1, which violates the axioms of probability. Additionally, linear regression assumes constant error variance. Logistic regression uses the sigmoid activation function to map inputs strictly into the (0, 1) probability range, providing valid probabilities suitable for binary classification."
        ),
        (
            "Q2: What is the sigmoid function and what are its key mathematical properties?",
            "The sigmoid function is defined as σ(z) = 1 / (1 + e⁻ᶻ). Its output is bounded strictly between 0 and 1. When z = 0, σ(0) = 0.50 (the decision boundary). As z approaches positive infinity, σ(z) approaches 1; as z approaches negative infinity, σ(z) approaches 0. Its derivative is σ'(z) = σ(z)(1 - σ(z)), which makes gradient optimization efficient."
        ),
        (
            "Q3: What are the independent and dependent variables in this project?",
            "The independent variables (features) are Study_Hours (0–12 hrs/day), Attendance_Percentage (0–100%), and Previous_Marks (0–100). The dependent variable (target) is Result, where 1 represents PASS and 0 represents FAIL."
        ),
        (
            "Q4: What is the purpose of StandardScaler and why is it inside a Pipeline?",
            "StandardScaler standardizes features by removing the mean and scaling to unit variance (mean=0, std=1). Placing it inside a Scikit-Learn Pipeline guarantees that the scaler learns parameters (mean and standard deviation) strictly from the training split, completely preventing data leakage into the test set."
        ),
        (
            "Q5: What is the difference between Precision and Recall?",
            "Precision measures the proportion of predicted positive cases that were truly positive: TP / (TP + FP). Recall (Sensitivity) measures the proportion of actual positive cases that the model successfully caught: TP / (TP + FN). Precision minimizes false alarms; Recall minimizes missed positive cases."
        ),
        (
            "Q6: What is the F1 Score and when should it be preferred over Accuracy?",
            "The F1 score is the harmonic mean of Precision and Recall: 2*(P*R)/(P+R). It is preferred over Accuracy when evaluating models on imbalanced datasets or when both False Positives and False Negatives carry significant operational costs, as it penalizes extreme imbalances between Precision and Recall."
        ),
        (
            "Q7: What does the ROC-AUC score measure?",
            "ROC-AUC measures the Area Under the Receiver Operating Characteristic curve, which plots the True Positive Rate against the False Positive Rate across all possible classification thresholds. An AUC of 1.0 represents perfect discrimination, while 0.50 represents random guessing."
        ),
        (
            "Q8: What is Log Loss (Binary Cross-Entropy)?",
            "Log Loss measures the performance of a classification model whose output is a probability value between 0 and 1. It heavily penalizes confident incorrect predictions. A lower log loss indicates well-calibrated, confident probabilities."
        ),
        (
            "Q9: What happens when you adjust the classification threshold?",
            "Changing the threshold shifts the decision boundary without altering the underlying probability estimates. Increasing the threshold (e.g., from 0.50 to 0.70) makes the model more conservative, increasing Precision while decreasing Recall. Lowering the threshold (e.g., to 0.30) increases Recall while decreasing Precision."
        ),
        (
            "Q10: Why did you use stratified sampling (stratify=y) during train-test splitting?",
            "Stratified sampling guarantees that the train and test splits contain the exact same proportion of PASS and FAIL instances as the original population (~64% PASS, ~36% FAIL), preventing evaluation bias caused by accidental class imbalance in test splits."
        ),
        (
            "Q11: What solver was used to fit Logistic Regression and how does it optimize weights?",
            "We used the L-BFGS (Limited-memory Broyden–Fletcher–Goldfarb–Shanno) quasi-Newton optimization solver. It minimizes the negative log-likelihood (binary cross-entropy) with L2 regularization by approximating the inverse Hessian matrix without storing it in memory."
        ),
        (
            "Q12: Can Logistic Regression handle non-linear decision boundaries?",
            "Standard Logistic Regression creates a linear decision boundary in feature space. To model non-linear boundaries, one must either perform feature engineering (polynomial features, kernel transformations) or use non-linear models such as Support Vector Machines with RBF kernels or Random Forests."
        ),
        (
            "Q13: How do you interpret the learned coefficients in Logistic Regression?",
            "Each coefficient β_j represents the change in log-odds of passing for a one-unit change in the standardized feature. Taking the exponent e^(β_j) yields the Odds Ratio. An odds ratio greater than 1 means the feature positively increases the odds of passing."
        ),
        (
            "Q14: Is R² an appropriate metric for classification?",
            "No. R² (Coefficient of Determination) is strictly a regression metric designed to measure the proportion of variance explained in a continuous target. For classification, evaluation relies on Confusion Matrix metrics, ROC-AUC, F1 Score, and Log Loss."
        ),
        (
            "Q15: Is the dataset used in this project real or synthetic?",
            "The dataset comprises 3,500 synthetic student records generated through a probabilistic latent ability model with Gaussian noise strictly for academic demonstration. All records are clearly disclosed as synthetic in the application and documentation."
        ),
    ]

    for question, answer in viva_questions:
        st.markdown(f"**{question}**")
        st.markdown(answer)
        st.markdown("---")

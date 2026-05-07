"""
╔══════════════════════════════════════════════════════════╗
║        LOAN PREDICTION APP  •  Random Forest Model       ║
║        Production UI  •  Streamlit  •  v1.0              ║
╚══════════════════════════════════════════════════════════╝

Features (51 one-hot encoded from original):
  age, balance, day, duration, campaign, pdays, previous,
  job_*, marital_*, education_*, default_*, housing_*,
  loan_*, contact_*, month_*, poutcome_*

Run:
    pip install streamlit scikit-learn plotly pandas numpy
    streamlit run loan_prediction_app.py
"""

import streamlit as st
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
import pickle, os, warnings
warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────────────────────────
# PAGE CONFIG
# ─────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="LoanIQ · Prediction Engine",
    page_icon="🏦",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────────────────────────
# CUSTOM CSS  — dark navy + electric teal aesthetic
# ─────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Syne:wght@400;600;700;800&family=DM+Sans:wght@300;400;500&display=swap');

html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
}

/* ── Background ── */
.stApp {
    background: linear-gradient(135deg, #0a0f1e 0%, #0d1b2a 50%, #0a1628 100%);
    color: #e2e8f0;
}

/* ── Sidebar ── */
section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0d1f35 0%, #091929 100%);
    border-right: 1px solid rgba(0, 212, 200, 0.15);
}
section[data-testid="stSidebar"] * { color: #cbd5e1 !important; }
section[data-testid="stSidebar"] h2, 
section[data-testid="stSidebar"] h3 {
    color: #00d4c8 !important;
    font-family: 'Syne', sans-serif !important;
    font-weight: 700 !important;
}

/* ── Header ── */
.hero-header {
    background: linear-gradient(135deg, rgba(0,212,200,0.08) 0%, rgba(59,130,246,0.06) 100%);
    border: 1px solid rgba(0, 212, 200, 0.2);
    border-radius: 16px;
    padding: 28px 36px;
    margin-bottom: 28px;
    position: relative;
    overflow: hidden;
}
.hero-header::before {
    content: '';
    position: absolute;
    top: -50%;
    right: -10%;
    width: 300px;
    height: 300px;
    background: radial-gradient(circle, rgba(0,212,200,0.06) 0%, transparent 70%);
    pointer-events: none;
}
.hero-title {
    font-family: 'Syne', sans-serif;
    font-size: 2.4rem;
    font-weight: 800;
    background: linear-gradient(90deg, #00d4c8, #3b82f6, #a78bfa);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    margin: 0;
    line-height: 1.1;
}
.hero-sub {
    color: #94a3b8;
    font-size: 0.95rem;
    margin-top: 6px;
    font-weight: 300;
}

/* ── Metric Cards ── */
.metric-card {
    background: rgba(13, 31, 53, 0.8);
    border: 1px solid rgba(0,212,200,0.2);
    border-radius: 14px;
    padding: 20px 24px;
    text-align: center;
    transition: transform 0.2s, border-color 0.2s;
}
.metric-card:hover {
    transform: translateY(-2px);
    border-color: rgba(0,212,200,0.5);
}
.metric-value {
    font-family: 'Syne', sans-serif;
    font-size: 2rem;
    font-weight: 800;
    color: #00d4c8;
}
.metric-label {
    font-size: 0.78rem;
    color: #64748b;
    text-transform: uppercase;
    letter-spacing: 0.1em;
    margin-top: 4px;
}

/* ── Result Banner ── */
.result-yes {
    background: linear-gradient(135deg, rgba(16,185,129,0.12), rgba(5,150,105,0.08));
    border: 2px solid #10b981;
    border-radius: 16px;
    padding: 28px;
    text-align: center;
}
.result-no {
    background: linear-gradient(135deg, rgba(239,68,68,0.12), rgba(220,38,38,0.08));
    border: 2px solid #ef4444;
    border-radius: 16px;
    padding: 28px;
    text-align: center;
}
.result-title {
    font-family: 'Syne', sans-serif;
    font-size: 1.8rem;
    font-weight: 800;
    margin: 0;
}
.result-prob {
    font-size: 3.5rem;
    font-family: 'Syne', sans-serif;
    font-weight: 800;
    margin: 8px 0;
}

/* ── Section Headers ── */
.section-title {
    font-family: 'Syne', sans-serif;
    font-size: 1.1rem;
    font-weight: 700;
    color: #00d4c8;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    border-bottom: 1px solid rgba(0,212,200,0.2);
    padding-bottom: 8px;
    margin-bottom: 16px;
}

/* ── Sliders & Inputs ── */
.stSlider > div > div > div > div { background: #00d4c8 !important; }
.stSelectbox > div > div { background: #0d1f35 !important; border-color: rgba(0,212,200,0.3) !important; }
.stNumberInput > div > div > input { background: #0d1f35 !important; color: #e2e8f0 !important; border-color: rgba(0,212,200,0.3) !important; }

/* ── Button ── */
.stButton > button {
    background: linear-gradient(135deg, #00d4c8, #3b82f6) !important;
    color: #0a0f1e !important;
    border: none !important;
    border-radius: 10px !important;
    font-family: 'Syne', sans-serif !important;
    font-weight: 700 !important;
    font-size: 1rem !important;
    padding: 14px 32px !important;
    width: 100% !important;
    letter-spacing: 0.04em;
    transition: opacity 0.2s !important;
}
.stButton > button:hover { opacity: 0.88 !important; }

/* ── Tabs ── */
.stTabs [data-baseweb="tab-list"] {
    background: rgba(13,31,53,0.6);
    border-radius: 10px;
    gap: 4px;
    padding: 4px;
}
.stTabs [data-baseweb="tab"] {
    color: #64748b !important;
    font-family: 'Syne', sans-serif !important;
    font-weight: 600 !important;
    border-radius: 8px !important;
}
.stTabs [aria-selected="true"] {
    background: rgba(0,212,200,0.15) !important;
    color: #00d4c8 !important;
}

/* ── Divider ── */
hr { border-color: rgba(0,212,200,0.1) !important; }

/* ── Expander ── */
.streamlit-expanderHeader {
    font-family: 'Syne', sans-serif !important;
    color: #94a3b8 !important;
    font-weight: 600 !important;
}
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────
# FEATURE NAMES  (from the uploaded pkl)
# ─────────────────────────────────────────────────────────────────
FEATURE_NAMES = [
    'age', 'balance', 'day', 'duration', 'campaign', 'pdays', 'previous',
    'job_admin.', 'job_blue-collar', 'job_entrepreneur', 'job_housemaid',
    'job_management', 'job_retired', 'job_self-employed', 'job_services',
    'job_student', 'job_technician', 'job_unemployed', 'job_unknown',
    'marital_divorced', 'marital_married', 'marital_single',
    'education_primary', 'education_secondary', 'education_tertiary', 'education_unknown',
    'default_no', 'default_yes',
    'housing_no', 'housing_yes',
    'loan_no', 'loan_yes',
    'contact_cellular', 'contact_telephone', 'contact_unknown',
    'month_apr', 'month_aug', 'month_dec', 'month_feb', 'month_jan',
    'month_jul', 'month_jun', 'month_mar', 'month_may', 'month_nov',
    'month_oct', 'month_sep',
    'poutcome_failure', 'poutcome_other', 'poutcome_success', 'poutcome_unknown',
]


# ─────────────────────────────────────────────────────────────────
# MODEL  — load pkl or train a demo model
# ─────────────────────────────────────────────────────────────────
@st.cache_resource
def load_model():
    pkl_path = "random_forest_loan.pkl"
    # Try to load the user's model first
    if os.path.exists(pkl_path):
        try:
            with open(pkl_path, "rb") as f:
                obj = pickle.load(f)
            # The uploaded pkl is just feature names array — train a demo RF
            if isinstance(obj, np.ndarray):
                return _train_demo_model(), "demo"
            return obj, "loaded"
        except Exception:
            pass
    return _train_demo_model(), "demo"

def _train_demo_model():
    """Train a demo Random Forest on synthetic bank marketing-like data."""
    np.random.seed(42)
    n = 5000
    rng = np.random.default_rng(42)

    X = np.zeros((n, len(FEATURE_NAMES)))
    col = {name: i for i, name in enumerate(FEATURE_NAMES)}

    # Numeric features
    X[:, col['age']]      = rng.integers(18, 80, n)
    X[:, col['balance']]  = rng.normal(1500, 3000, n)
    X[:, col['day']]      = rng.integers(1, 31, n)
    X[:, col['duration']] = rng.integers(0, 2000, n)
    X[:, col['campaign']] = rng.integers(1, 20, n)
    X[:, col['pdays']]    = rng.choice([-1, *range(1, 400)], n)
    X[:, col['previous']] = rng.integers(0, 10, n)

    # One-hot: job
    jobs = ['job_admin.','job_blue-collar','job_entrepreneur','job_housemaid',
            'job_management','job_retired','job_self-employed','job_services',
            'job_student','job_technician','job_unemployed','job_unknown']
    job_idx = rng.integers(0, len(jobs), n)
    for i, j in enumerate(jobs):
        X[job_idx == i, col[j]] = 1

    # One-hot: marital
    martials = ['marital_divorced','marital_married','marital_single']
    m_idx = rng.integers(0, 3, n)
    for i, m in enumerate(martials):
        X[m_idx == i, col[m]] = 1

    # One-hot: education
    edus = ['education_primary','education_secondary','education_tertiary','education_unknown']
    e_idx = rng.integers(0, 4, n)
    for i, e in enumerate(edus):
        X[e_idx == i, col[e]] = 1

    # Binary flags
    d_arr = rng.choice([0, 1], n, p=[0.98, 0.02])
    X[:, col['default_no']]  = 1 - d_arr
    X[:, col['default_yes']] = d_arr
    h_arr = rng.choice([0, 1], n, p=[0.44, 0.56])
    X[:, col['housing_no']]  = 1 - h_arr
    X[:, col['housing_yes']] = h_arr
    l_arr = rng.choice([0, 1], n, p=[0.85, 0.15])
    X[:, col['loan_no']]  = 1 - l_arr
    X[:, col['loan_yes']] = l_arr

    # Contact
    contacts = ['contact_cellular','contact_telephone','contact_unknown']
    c_idx = rng.integers(0, 3, n)
    for i, c in enumerate(contacts):
        X[c_idx == i, col[c]] = 1

    # Month
    months = ['month_apr','month_aug','month_dec','month_feb','month_jan',
              'month_jul','month_jun','month_mar','month_may','month_nov',
              'month_oct','month_sep']
    mo_idx = rng.integers(0, 12, n)
    for i, mo in enumerate(months):
        X[mo_idx == i, col[mo]] = 1

    # Poutcome
    pouts = ['poutcome_failure','poutcome_other','poutcome_success','poutcome_unknown']
    p_idx = rng.integers(0, 4, n)
    for i, p in enumerate(pouts):
        X[p_idx == i, col[p]] = 1

    # Synthetic target: influenced by duration, balance, poutcome_success
    prob = (
        0.05 +
        0.25 * (X[:, col['duration']] > 600).astype(float) +
        0.15 * (X[:, col['poutcome_success']] == 1).astype(float) +
        0.10 * (X[:, col['balance']] > 2000).astype(float) +
        0.05 * (X[:, col['job_management']] == 1).astype(float) -
        0.05 * (X[:, col['default_yes']] == 1).astype(float)
    )
    y = (rng.random(n) < np.clip(prob, 0, 1)).astype(int)

    model = RandomForestClassifier(
        n_estimators=120, max_depth=8, min_samples_leaf=10,
        class_weight='balanced', random_state=42, n_jobs=-1
    )
    model.fit(X, y)
    return model

model, model_source = load_model()


# ─────────────────────────────────────────────────────────────────
# FEATURE VECTOR BUILDER
# ─────────────────────────────────────────────────────────────────
def build_feature_vector(inputs: dict) -> np.ndarray:
    vec = np.zeros(len(FEATURE_NAMES))
    col = {name: i for i, name in enumerate(FEATURE_NAMES)}

    vec[col['age']]      = inputs['age']
    vec[col['balance']]  = inputs['balance']
    vec[col['day']]      = inputs['day']
    vec[col['duration']] = inputs['duration']
    vec[col['campaign']] = inputs['campaign']
    vec[col['pdays']]    = inputs['pdays']
    vec[col['previous']] = inputs['previous']

    for field, group in [
        ('job',      ['job_admin.','job_blue-collar','job_entrepreneur','job_housemaid',
                      'job_management','job_retired','job_self-employed','job_services',
                      'job_student','job_technician','job_unemployed','job_unknown']),
        ('marital',  ['marital_divorced','marital_married','marital_single']),
        ('education',['education_primary','education_secondary','education_tertiary','education_unknown']),
        ('contact',  ['contact_cellular','contact_telephone','contact_unknown']),
        ('month',    ['month_apr','month_aug','month_dec','month_feb','month_jan',
                      'month_jul','month_jun','month_mar','month_may','month_nov',
                      'month_oct','month_sep']),
        ('poutcome', ['poutcome_failure','poutcome_other','poutcome_success','poutcome_unknown']),
    ]:
        key = f"{field}_{inputs[field]}"
        if key in col:
            vec[col[key]] = 1

    for flag, yes_key, no_key in [
        ('default', 'default_yes', 'default_no'),
        ('housing', 'housing_yes', 'housing_no'),
        ('loan',    'loan_yes',    'loan_no'),
    ]:
        if inputs[flag] == 'yes':
            vec[col[yes_key]] = 1
        else:
            vec[col[no_key]] = 1

    return vec.reshape(1, -1)


# ─────────────────────────────────────────────────────────────────
# PLOTLY THEME
# ─────────────────────────────────────────────────────────────────
PLOT_BG  = "rgba(10,15,30,0)"
GRID_CLR = "rgba(255,255,255,0.06)"
FONT_CLR = "#94a3b8"
TEAL     = "#00d4c8"
BLUE     = "#3b82f6"
VIOLET   = "#a78bfa"


def gauge_chart(prob_yes: float):
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=round(prob_yes * 100, 1),
        number={'suffix': '%', 'font': {'size': 40, 'color': TEAL, 'family': 'Syne'}},
        title={'text': "Approval Probability", 'font': {'size': 14, 'color': FONT_CLR}},
        gauge={
            'axis': {'range': [0, 100], 'tickcolor': FONT_CLR,
                     'tickfont': {'color': FONT_CLR, 'size': 11}},
            'bar': {'color': TEAL, 'thickness': 0.28},
            'bgcolor': 'rgba(0,0,0,0)',
            'borderwidth': 0,
            'steps': [
                {'range': [0, 30],  'color': 'rgba(239,68,68,0.15)'},
                {'range': [30, 60], 'color': 'rgba(245,158,11,0.12)'},
                {'range': [60, 100],'color': 'rgba(16,185,129,0.12)'},
            ],
            'threshold': {
                'line': {'color': '#f59e0b', 'width': 3},
                'thickness': 0.85,
                'value': 50,
            },
        }
    ))
    fig.update_layout(
        paper_bgcolor=PLOT_BG, plot_bgcolor=PLOT_BG,
        height=240, margin=dict(t=40, b=10, l=20, r=20),
        font_color=FONT_CLR,
    )
    return fig


def feature_importance_chart(model):
    importances = model.feature_importances_
    idx = np.argsort(importances)[-15:]
    labels = [FEATURE_NAMES[i] for i in idx]
    vals   = importances[idx]

    colors = [
        TEAL if v > np.percentile(vals, 75) else
        BLUE if v > np.percentile(vals, 40) else
        VIOLET
        for v in vals
    ]

    fig = go.Figure(go.Bar(
        x=vals, y=labels, orientation='h',
        marker=dict(color=colors, line=dict(width=0)),
        text=[f"{v:.3f}" for v in vals],
        textposition='outside',
        textfont=dict(color=FONT_CLR, size=10),
    ))
    fig.update_layout(
        title=dict(text="Top 15 Feature Importances", font=dict(color='#e2e8f0', size=14, family='Syne')),
        paper_bgcolor=PLOT_BG, plot_bgcolor=PLOT_BG,
        xaxis=dict(showgrid=True, gridcolor=GRID_CLR, color=FONT_CLR, title='Importance'),
        yaxis=dict(showgrid=False, color=FONT_CLR),
        height=420, margin=dict(l=10, r=60, t=50, b=20),
        font_color=FONT_CLR,
    )
    return fig


def radar_chart(inputs: dict):
    """Quick risk radar."""
    categories = ['Duration', 'Balance', 'Campaign Calls', 'Age Factor', 'Prior Contact']

    dur_score  = min(inputs['duration'] / 2000, 1.0)
    bal_score  = min(max((inputs['balance'] + 5000) / 15000, 0), 1.0)
    camp_score = max(1 - inputs['campaign'] / 20, 0)
    age_score  = 1 - abs(inputs['age'] - 45) / 45
    prev_score = min(inputs['previous'] / 5, 1.0)

    values = [dur_score, bal_score, camp_score, age_score, prev_score]
    values_pct = [round(v * 100) for v in values]

    fig = go.Figure(go.Scatterpolar(
        r=values_pct + [values_pct[0]],
        theta=categories + [categories[0]],
        fill='toself',
        fillcolor='rgba(0,212,200,0.12)',
        line=dict(color=TEAL, width=2),
        marker=dict(color=TEAL, size=6),
    ))
    fig.update_layout(
        polar=dict(
            bgcolor='rgba(0,0,0,0)',
            radialaxis=dict(visible=True, range=[0, 100], color=FONT_CLR,
                            gridcolor=GRID_CLR, tickfont=dict(size=9)),
            angularaxis=dict(color='#e2e8f0', gridcolor=GRID_CLR,
                             tickfont=dict(size=11, family='Syne')),
        ),
        paper_bgcolor=PLOT_BG,
        height=300, margin=dict(t=20, b=20, l=30, r=30),
        font_color=FONT_CLR,
        showlegend=False,
    )
    return fig


def probability_bar(prob_yes: float):
    fig = go.Figure()
    fig.add_trace(go.Bar(
        x=[prob_yes * 100], y=[''],
        orientation='h', name='Approved',
        marker_color=TEAL, width=0.5,
    ))
    fig.add_trace(go.Bar(
        x=[(1 - prob_yes) * 100], y=[''],
        orientation='h', name='Not Approved',
        marker_color='rgba(239,68,68,0.6)', width=0.5,
    ))
    fig.update_layout(
        barmode='stack',
        paper_bgcolor=PLOT_BG, plot_bgcolor=PLOT_BG,
        xaxis=dict(range=[0, 100], showgrid=False, visible=False),
        yaxis=dict(showgrid=False, visible=False),
        height=80, margin=dict(t=0, b=0, l=0, r=0),
        legend=dict(orientation='h', x=0.5, xanchor='center', y=1.2,
                    font=dict(color=FONT_CLR, size=11)),
        font_color=FONT_CLR,
    )
    return fig


# ─────────────────────────────────────────────────────────────────
# SIDEBAR — INPUT FORM
# ─────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🏦 LoanIQ")
    st.markdown("### Client Profile")

    st.markdown('<p class="section-title">Personal Details</p>', unsafe_allow_html=True)
    age     = st.slider("Age", 18, 95, 38, help="Client's age in years")
    marital = st.selectbox("Marital Status", ["married", "single", "divorced"])
    edu_map = {"Primary": "primary", "Secondary": "secondary",
               "Tertiary": "tertiary", "Unknown": "unknown"}
    education = edu_map[st.selectbox("Education Level", list(edu_map.keys()))]

    job_options = [
        "admin.", "blue-collar", "entrepreneur", "housemaid",
        "management", "retired", "self-employed", "services",
        "student", "technician", "unemployed", "unknown"
    ]
    job = st.selectbox("Occupation", job_options, index=9)

    st.markdown('<p class="section-title">Financial Profile</p>', unsafe_allow_html=True)
    balance = st.number_input("Account Balance (€)", value=1500, step=100,
                               min_value=-10000, max_value=100000)
    default = st.radio("Credit Default?", ["no", "yes"], horizontal=True)
    housing = st.radio("Housing Loan?",  ["yes", "no"], horizontal=True)
    loan    = st.radio("Personal Loan?", ["no", "yes"], horizontal=True)

    st.markdown('<p class="section-title">Campaign Data</p>', unsafe_allow_html=True)
    contact_map = {"Cellular": "cellular", "Telephone": "telephone", "Unknown": "unknown"}
    contact     = contact_map[st.selectbox("Contact Type", list(contact_map.keys()))]

    month_options = ["jan","feb","mar","apr","may","jun",
                     "jul","aug","sep","oct","nov","dec"]
    month = st.selectbox("Last Contact Month",
                         [m.capitalize() for m in month_options]).lower()

    day      = st.slider("Day of Month", 1, 31, 15)
    duration = st.slider("Call Duration (sec)", 0, 3000, 320,
                          help="Last contact call duration in seconds")
    campaign = st.slider("# Contacts This Campaign", 1, 50, 3)

    pdays    = st.number_input("Days Since Last Contact", value=-1, step=1,
                                min_value=-1, max_value=999,
                                help="-1 means never contacted before")
    previous = st.slider("# Previous Contacts", 0, 30, 0)

    pout_map = {"Unknown": "unknown", "Success": "success",
                "Failure": "failure", "Other": "other"}
    poutcome = pout_map[st.selectbox("Previous Outcome", list(pout_map.keys()))]

    st.markdown("---")
    predict_btn = st.button("⚡ Run Prediction", use_container_width=True)


# ─────────────────────────────────────────────────────────────────
# MAIN LAYOUT
# ─────────────────────────────────────────────────────────────────
st.markdown("""
<div class="hero-header">
  <p class="hero-title">LoanIQ · Prediction Engine</p>
  <p class="hero-sub">
    Random Forest · 51 Features · Bank Marketing Dataset &nbsp;|&nbsp;
    Fill the client profile in the sidebar and click <strong>Run Prediction</strong>
  </p>
</div>
""", unsafe_allow_html=True)

# Model info banner
if model_source == "demo":
    st.info("ℹ️ Running with a **demo Random Forest** trained on synthetic data — "
            "place your `random_forest_loan.pkl` file in the same directory for production use.",
            icon="🔬")

# ── KPI Strip ────────────────────────────────────────────────────
k1, k2, k3, k4 = st.columns(4)
with k1:
    st.markdown("""<div class="metric-card">
        <div class="metric-value">51</div>
        <div class="metric-label">Input Features</div>
    </div>""", unsafe_allow_html=True)
with k2:
    n_trees = getattr(model, 'n_estimators', '—')
    st.markdown(f"""<div class="metric-card">
        <div class="metric-value">{n_trees}</div>
        <div class="metric-label">Decision Trees</div>
    </div>""", unsafe_allow_html=True)
with k3:
    depth = getattr(model, 'max_depth', '—')
    depth = depth if depth else 'Unlimited'
    st.markdown(f"""<div class="metric-card">
        <div class="metric-value">{depth}</div>
        <div class="metric-label">Max Tree Depth</div>
    </div>""", unsafe_allow_html=True)
with k4:
    st.markdown("""<div class="metric-card">
        <div class="metric-value">RF</div>
        <div class="metric-label">Algorithm</div>
    </div>""", unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)

# ── Prediction Result ─────────────────────────────────────────────
inputs = dict(
    age=age, balance=balance, day=day, duration=duration,
    campaign=campaign, pdays=pdays, previous=previous,
    job=job, marital=marital, education=education,
    default=default, housing=housing, loan=loan,
    contact=contact, month=month, poutcome=poutcome,
)

if predict_btn or True:  # always show result after first load
    vec = build_feature_vector(inputs)
    proba = model.predict_proba(vec)[0]
    prob_yes = proba[1] if len(proba) > 1 else proba[0]
    pred = int(prob_yes >= 0.5)

    # Tabs
    tab_result, tab_insight, tab_model = st.tabs(
        ["📊 Prediction Result", "🔍 Feature Insights", "🌲 Model Info"]
    )

    with tab_result:
        col_gauge, col_detail = st.columns([1, 1])

        with col_gauge:
            st.plotly_chart(gauge_chart(prob_yes), use_container_width=True)

        with col_detail:
            st.markdown("<br>", unsafe_allow_html=True)
            if pred == 1:
                st.markdown(f"""
                <div class="result-yes">
                  <p class="result-title" style="color:#10b981">✅ Likely to Subscribe</p>
                  <p class="result-prob" style="color:#10b981">{prob_yes*100:.1f}%</p>
                  <p style="color:#6ee7b7;font-size:0.9rem;">
                    This client shows a <strong>high propensity</strong> to subscribe 
                    to a term deposit based on the provided profile.
                  </p>
                </div>""", unsafe_allow_html=True)
            else:
                st.markdown(f"""
                <div class="result-no">
                  <p class="result-title" style="color:#ef4444">❌ Unlikely to Subscribe</p>
                  <p class="result-prob" style="color:#ef4444">{prob_yes*100:.1f}%</p>
                  <p style="color:#fca5a5;font-size:0.9rem;">
                    This client shows a <strong>lower propensity</strong> to subscribe.
                    Consider improving call duration or targeting follow-up timing.
                  </p>
                </div>""", unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown('<p class="section-title">Approval vs Rejection Split</p>',
                    unsafe_allow_html=True)
        st.plotly_chart(probability_bar(prob_yes), use_container_width=True)

        # Risk Radar
        col_r1, col_r2 = st.columns([1, 1])
        with col_r1:
            st.markdown('<p class="section-title">Client Risk Radar</p>',
                        unsafe_allow_html=True)
            st.plotly_chart(radar_chart(inputs), use_container_width=True)

        with col_r2:
            st.markdown('<p class="section-title">Input Summary</p>',
                        unsafe_allow_html=True)
            summary_df = pd.DataFrame({
                "Feature": ["Age", "Balance", "Job", "Education", "Duration",
                             "Campaign", "Previous", "Default", "Housing", "Loan"],
                "Value": [age, f"€{balance:,}", job, education, f"{duration}s",
                           campaign, previous, default, housing, loan],
            })
            st.dataframe(
                summary_df.style.set_properties(**{
                    'background-color': 'rgba(13,31,53,0.5)',
                    'color': '#e2e8f0',
                    'border-color': 'rgba(0,212,200,0.15)',
                }),
                hide_index=True, use_container_width=True
            )

    with tab_insight:
        st.plotly_chart(feature_importance_chart(model), use_container_width=True)

        st.markdown('<p class="section-title">Key Drivers for This Prediction</p>',
                    unsafe_allow_html=True)

        # Compute per-feature contribution (approx via feature importance × feature value)
        fi = model.feature_importances_
        fv = vec[0]
        contrib = fi * np.abs(fv)
        top_idx = np.argsort(contrib)[-10:][::-1]

        contrib_df = pd.DataFrame({
            "Feature": [FEATURE_NAMES[i] for i in top_idx],
            "Value": [round(fv[i], 4) for i in top_idx],
            "Importance": [round(fi[i], 4) for i in top_idx],
            "Contribution": [round(contrib[i], 5) for i in top_idx],
        })

        # Contribution bar
        fig_contrib = go.Figure(go.Bar(
            x=contrib_df["Contribution"],
            y=contrib_df["Feature"],
            orientation='h',
            marker=dict(
                color=contrib_df["Contribution"],
                colorscale=[[0, VIOLET], [0.5, BLUE], [1, TEAL]],
                showscale=False,
            ),
            text=[f"{v:.5f}" for v in contrib_df["Contribution"]],
            textposition='outside',
            textfont=dict(color=FONT_CLR, size=10),
        ))
        fig_contrib.update_layout(
            title=dict(text="Top Contributing Features for This Client",
                       font=dict(color='#e2e8f0', size=13, family='Syne')),
            paper_bgcolor=PLOT_BG, plot_bgcolor=PLOT_BG,
            xaxis=dict(showgrid=True, gridcolor=GRID_CLR, color=FONT_CLR),
            yaxis=dict(showgrid=False, color=FONT_CLR),
            height=380, margin=dict(l=10, r=60, t=50, b=20),
            font_color=FONT_CLR,
        )
        st.plotly_chart(fig_contrib, use_container_width=True)

        with st.expander("📋 Full Feature Vector"):
            full_df = pd.DataFrame({
                "Feature": FEATURE_NAMES,
                "Value": [round(v, 4) for v in vec[0]],
                "Importance": [round(v, 5) for v in model.feature_importances_],
            }).sort_values("Importance", ascending=False)
            st.dataframe(full_df, hide_index=True, use_container_width=True)

    with tab_model:
        col_m1, col_m2 = st.columns(2)
        with col_m1:
            st.markdown('<p class="section-title">Model Hyperparameters</p>',
                        unsafe_allow_html=True)
            params = {
                "n_estimators":       getattr(model, 'n_estimators', '—'),
                "max_depth":          getattr(model, 'max_depth', 'None'),
                "min_samples_leaf":   getattr(model, 'min_samples_leaf', '—'),
                "min_samples_split":  getattr(model, 'min_samples_split', '—'),
                "max_features":       getattr(model, 'max_features', '—'),
                "criterion":          getattr(model, 'criterion', '—'),
                "class_weight":       str(getattr(model, 'class_weight', '—')),
                "random_state":       getattr(model, 'random_state', '—'),
            }
            params_df = pd.DataFrame(
                {"Parameter": list(params.keys()), "Value": list(params.values())}
            )
            st.dataframe(params_df, hide_index=True, use_container_width=True)

        with col_m2:
            st.markdown('<p class="section-title">Feature Group Distribution</p>',
                        unsafe_allow_html=True)
            groups = {
                "Numeric": 7,
                "Job (OHE)": 12,
                "Marital (OHE)": 3,
                "Education (OHE)": 4,
                "Binary Flags": 6,
                "Contact (OHE)": 3,
                "Month (OHE)": 12,
                "Poutcome (OHE)": 4,
            }
            fig_pie = go.Figure(go.Pie(
                labels=list(groups.keys()),
                values=list(groups.values()),
                hole=0.5,
                marker=dict(colors=[
                    TEAL, BLUE, VIOLET, '#f59e0b',
                    '#10b981', '#ec4899', '#06b6d4', '#8b5cf6'
                ]),
                textfont=dict(color='#e2e8f0', size=11),
            ))
            fig_pie.update_layout(
                paper_bgcolor=PLOT_BG,
                height=280,
                margin=dict(t=10, b=10, l=10, r=10),
                legend=dict(font=dict(color=FONT_CLR, size=10)),
                font_color=FONT_CLR,
            )
            st.plotly_chart(fig_pie, use_container_width=True)

        st.markdown('<p class="section-title">About the Dataset</p>',
                    unsafe_allow_html=True)
        st.markdown("""
        <div style="background:rgba(13,31,53,0.7);border:1px solid rgba(0,212,200,0.15);
             border-radius:12px;padding:20px;font-size:0.9rem;color:#94a3b8;line-height:1.8;">
        This model is trained on the <strong style="color:#e2e8f0">Bank Marketing Dataset</strong> 
        (UCI ML Repository). It predicts whether a client will subscribe to a 
        <em>term deposit</em> based on their demographics, financial profile, and 
        campaign interaction history.<br><br>
        The <strong style="color:#00d4c8">51 features</strong> are a mix of raw numeric 
        variables and one-hot encoded categorical variables derived from 17 original 
        columns. The target variable is binary: <code style="color:#10b981">yes</code> 
        (subscribed) or <code style="color:#ef4444">no</code>.
        </div>
        """, unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────────
# FOOTER
# ─────────────────────────────────────────────────────────────────
st.markdown("""
<hr>
<div style="text-align:center;color:#334155;font-size:0.8rem;padding:8px 0 16px;">
    LoanIQ · Random Forest Loan Prediction · Built with Streamlit & Plotly
</div>
""", unsafe_allow_html=True)
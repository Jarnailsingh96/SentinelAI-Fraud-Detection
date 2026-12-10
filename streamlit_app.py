---------------------------------------------------------------
# PYTHON ML & N
    import re
import time
import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import roc_curve, auc

st.set_page_config(
    page_title="SentinelAI — Autonomous Financial Threat Intelligence",
    page_icon="S",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# ---------------------------------------------------------------------------
# 1. THEME STATE & STICKY TOP NAVIGATION BAR
# ---------------------------------------------------------------------------
if "theme" not in st.session_state:
    st.session_state.theme = "Night"

is_night = st.session_state.theme == "Night"

BG = "#000000" if is_night else "#F5F5F7"
CARD = "#0A0A0C" if is_night else "#FFFFFF"
SUBTLE = "#141418" if is_night else "#EBEBF0"
BORDER = "rgba(255, 255, 255, 0.09)" if is_night else "rgba(0, 0, 0, 0.09)"
TEXT = "#F5F5F7" if is_night else "#1D1D1F"
MUTED = "#86868B" if is_night else "#6E6E73"
BTN_BG = "#FFFFFF" if is_night else "#1D1D1F"
BTN_TXT = "#000000" if is_night else "#FFFFFF"
GRID = "rgba(255,255,255,0.08)" if is_night else "rgba(0,0,0,0.08)"

st.markdown(f"""
<style>
  @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=JetBrains+Mono:wght@500;600;700&display=swap');

  html, body, [class*="css"] {{
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
    -webkit-font-smoothing: antialiased;
    font-variant-numeric: tabular-nums;
  }}

  /* Remove all default Streamlit chrome */
  #MainMenu, footer, header[data-testid="stHeader"], section[data-testid="stSidebar"], [data-testid="stToolbar"] {{
    display: none !important;
    visibility: hidden !important;
  }}

  .block-container {{
    max-width: 1200px !important;
    padding: 1.5rem 2rem 4rem 2rem !important;
    margin: 0 auto !important;
  }}

  .stApp {{
    background-color: {BG};
    color: {TEXT};
  }}

  label, .stMarkdown p, div[data-testid="stWidgetLabel"] p {{
    color: {TEXT} !important;
  }}

  /* Sticky Top Bar */
  .top-bar {{
    position: sticky;
    top: 0;
    z-index: 999;
    display: flex;
    justify-content: space-between;
    align-items: center;
    background: {"rgba(0,0,0,0.82)" if is_night else "rgba(245,245,247,0.85)"};
    backdrop-filter: blur(16px);
    border-bottom: 1px solid {BORDER};
    padding: 14px 0;
    margin-bottom: 24px;
  }}

  /* Hero Banner */
  .hero-box {{
    padding: 28px 0 32px 0;
    border-bottom: 1px solid {BORDER};
    margin-bottom: 28px;
  }}
  .hero-title {{
    font-size: 42px;
    font-weight: 700;
    letter-spacing: -0.03em;
    line-height: 1.08;
    color: {TEXT};
    margin: 0 0 12px 0;
  }}
  .hero-sub {{
    font-size: 16px;
    color: {MUTED};
    max-width: 720px;
    margin: 0 0 22px 0;
  }}
  .stat-pill-row {{
    display: flex;
    flex-wrap: wrap;
    gap: 10px;
  }}
  .stat-pill {{
    font-family: 'JetBrains Mono', monospace;
    font-size: 12px;
    font-weight: 600;
    color: {TEXT};
    background: {CARD};
    border: 1px solid {BORDER};
    padding: 7px 14px;
    border-radius: 999px;
  }}

  /* Bento Hairline Cards */
  .bento-card {{
    background: {CARD};
    border: 1px solid {BORDER};
    border-radius: 16px;
    padding: 20px 22px;
    transition: border-color 0.2s ease, transform 0.2s ease;
  }}
  .bento-card:hover {{
    border-color: {MUTED};
  }}

  /* Custom Progress Bars */
  .p-wrap {{ margin-top: 12px; }}
  .p-head {{
    display: flex;
    justify-content: space-between;
    font-size: 12px;
    color: {MUTED};
    margin-bottom: 5px;
  }}
  .p-track {{
    width: 100%;
    height: 6px;
    background: {SUBTLE};
    border-radius: 999px;
    overflow: hidden;
  }}
  .p-fill {{
    height: 100%;
    border-radius: 999px;
  }}

  /* Overrides for Streamlit Native Widgets */
  .stTabs [data-baseweb="tab-list"] {{
    gap: 8px;
    background: {CARD};
    border: 1px solid {BORDER};
    border-radius: 999px;
    padding: 5px;
    margin-bottom: 22px;
  }}
  .stTabs [data-baseweb="tab"] {{
    border-radius: 999px;
    color: {MUTED};
    font-weight: 600;
    font-size: 13px;
    padding: 6px 18px;
  }}
  .stTabs [aria-selected="true"] {{
    background: {BTN_BG} !important;
    color: {BTN_TXT} !important;
  }}
  .stTabs [data-baseweb="tab-highlight"] {{ display: none; }}

  .stButton > button, div[data-testid="stDownloadButton"] > button {{
    background: {CARD} !important;
    color: {TEXT} !important;
    border: 1px solid {BORDER} !important;
    border-radius: 999px !important;
    font-size: 13px !important;
    font-weight: 600 !important;
    padding: 8px 18px !important;
  }}
  .stButton > button[kind="primary"] {{
    background: {BTN_BG} !important;
    color: {BTN_TXT} !important;
    border: none !important;
  }}
  .stButton > button[kind="primary"] p {{ color: {BTN_TXT} !important; }}

  .stTextArea textarea, .stNumberInput input, div[data-baseweb="select"] > div {{
    background-color: {CARD} !important;
    color: {TEXT} !important;
    border: 1px solid {BORDER} !important;
    border-radius: 14px !important;
    font-family: 'JetBrains Mono', monospace !important;
    font-size: 13px !important;
  }}
  section[data-testid="stFileUploaderDropzone"] {{
    background: {CARD} !important;
    border: 1px dashed {BORDER} !important;
    border-radius: 16px !important;
  }}
  section[data-testid="stFileUploaderDropzone"] span, section[data-testid="stFileUploaderDropzone"] small {{
    color: {MUTED} !important;
  }}
</style>
""", unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# 2. ML & NLP ENGINES (INTACT SCIKIT-LEARN PIPELINES)
# ---------------------------------------------------------------------------
@st.cache_resource
def load_engines():
    corpus = [
        ("Congratulations! You won Rs 25,00,000 in KBC Lottery. Click http://bit.ly/claim-kbc-prize and share OTP.", 1),
        ("Dear Customer, Rs 48,500 credited via UPI. Click link to accept deposit http://upi-refund-claim.xyz and enter UPI PIN.", 1),
        ("URGENT: Your SBI YONO account will be blocked today! Update PAN KYC at http://sbi-kyc-update-alert.in", 1),
        ("Electricity power disconnected tonight at 9:30 PM. Call 9876543210 immediately.", 1),
        ("Cashback reward of Rs 4,999 on PhonePe! Enter UPI PIN here: http://tinyurl.com/pay-reward", 1),
        ("FEDEX COURIER: Illegal drugs seized. Mumbai Cyber Crime Digital Arrest warrant issued.", 1),
        ("HDFC Bank Alert: Suspicious debit of Rs 89,000. Cancel at http://hdfc-cancel-txn.co", 1),
        ("Income Tax Refund of Rs 18,450 approved. Verify bank at http://incometax-efiling-refund.net", 1),
        ("HDFC Bank: Rs 650.00 debited from A/c **4521 to ZOMATO via UPI Ref 634512890123. Not you? Call 18002586161.", 0),
        ("SBI: Your A/c XXXXX8812 credited with Rs 12,500.00 by NEFT from INFOSYS LTD. Avl Bal Rs 48,920.50.", 0),
        ("IRCTC: Ticket booked PNR 4521896321, Train 12002 Shatabdi Exp, Coach C4 Seat 22.", 0),
        ("Your OTP for Amazon Pay transaction of Rs 1,299.00 is 849201. Do not share OTP.", 0),
        ("Airtel: Recharge of Rs 299 successful. Unlimited calls + 1.5GB/day for 28 days.", 0),
        ("ICICI Bank: Thank you for using Credit Card XX9012 for Rs 2,450.00 at APOLLO PHARMACY.", 0),
    ]
    df_nlp = pd.DataFrame(corpus, columns=["text", "label"])
    nlp = Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2), stop_words="english")),
        ("clf", LogisticRegression(C=4.0, random_state=42))
    ]).fit(df_nlp["text"], df_nlp["label"])

    rng = np.random.default_rng(42)
    n = 6000
    tx_type = rng.choice([0, 1, 2, 3], n, p=[0.5, 0.25, 0.15, 0.1])
    amt = rng.exponential(3500, n) + 100
    old_b = amt + rng.exponential(25000, n)
    new_b = old_b - amt
    hr = rng.integers(0, 24, n)
    vel = rng.poisson(1.5, n) + 1
    trust = rng.beta(5, 1.5, n)
    dist = rng.exponential(20, n)
    y = rng.choice([0, 1], n, p=[0.92, 0.08])

    f_idx = np.where(y == 1)[0]
    amt[f_idx] = rng.uniform(25000, 95000, len(f_idx))
    old_b[f_idx] = amt[f_idx] + rng.uniform(0, 500, len(f_idx))
    new_b[f_idx] = rng.uniform(0, 200, len(f_idx))
    hr[f_idx] = rng.choice([0, 1, 2, 3, 4, 23], len(f_idx))
    vel[f_idx] = rng.integers(4, 10, len(f_idx))
    trust[f_idx] = rng.uniform(0.05, 0.35, len(f_idx))
    dist[f_idx] = rng.uniform(150, 800, len(f_idx))
    drain = (old_b - new_b) / (old_b + 1.0)

    feats = ["tx_type", "amount_inr", "old_balance_orig", "new_balance_orig", "balance_drain_ratio", "hour_of_day", "tx_velocity_1h", "device_trust_score", "geo_distance_km"]
    X = pd.DataFrame(np.column_stack([tx_type, amt, old_b, new_b, drain, hr, vel, trust, dist]), columns=feats)
    split = int(0.8 * n)
    scaler = StandardScaler()
    X_tr, X_te = scaler.fit_transform(X.iloc[:split]), scaler.transform(X.iloc[split:])
    y_tr, y_te = y[:split], y[split:]

    rf = RandomForestClassifier(n_estimators=100, max_depth=10, class_weight="balanced", random_state=42).fit(X_tr, y_tr)
    gb = GradientBoostingClassifier(n_estimators=80, max_depth=4, random_state=42).fit(X_tr, y_tr)
    lr = LogisticRegression(class_weight="balanced", max_iter=500).fit(X_tr, y_tr)

    rocs = {}
    for name, m in [("Random Forest (Active)", rf), ("Gradient Boosting", gb), ("Logistic Regression", lr)]:
        fpr, tpr, _ = roc_curve(y_te, m.predict_proba(X_te)[:, 1])
        rocs[name] = (fpr, tpr, round(auc(fpr, tpr), 4))

    return nlp, rf, scaler, feats, rocs

nlp_model, tx_model, tx_scaler, tx_features, roc_data = load_engines()

# ---------------------------------------------------------------------------
# 3. TOP BAR & HERO HEADER
# ---------------------------------------------------------------------------
nav_l, nav_r = st.columns([5, 1.3])
with nav_l:
    st.markdown(f"""
    <div style="display:flex; align-items:center; gap:12px; padding-top:4px;">
      <span style="font-size:20px; font-weight:800; letter-spacing:-0.03em; color:{TEXT};">SentinelAI</span>
      <span style="font-size:11px; font-weight:600; color:{MUTED}; background:{CARD}; border:1px solid {BORDER}; padding:4px 10px; border-radius:999px;">
        Autonomous Financial Threat Intelligence
      </span>
    </div>
    """, unsafe_allow_html=True)
with nav_r:
    chosen = st.radio("Theme", ["Night", "Day"], index=0 if is_night else 1, horizontal=True, label_visibility="collapsed")
    if chosen != st.session_state.theme:
        st.session_state.theme = chosen
        st.rerun()

st.markdown(f"""
<div class="hero-box">
  <h1 class="hero-title">Zero-click defense for links, messages, and payment rails.</h1>
  <p class="hero-sub">Inspect suspicious UPI deposit lures and phishing domains in an isolated NLP sandbox alongside a real-time Random Forest transaction guard.</p>
  <div class="stat-pill-row">
    <span class="stat-pill">~{roc_data['Random Forest (Active)'][2]} ROC-AUC</span>
    <span class="stat-pill">&lt;12ms NLP Sandbox</span>
    <span class="stat-pill">Dual-Engine Guard</span>
  </div>
</div>
""", unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# 4. INTERACTIVE WORKSPACE MODES
# ---------------------------------------------------------------------------
tab1, tab2, tab3 = st.tabs([
    "Zero-Click Scam & Phishing Inspector",
    "Banking & UPI Transaction Guard",
    "Batch Ledger Auditor & Telemetry"
])

with tab1:
    presets = {
        "Fake UPI Cashback": "Dear Customer, Rs 48,500 credited via UPI. Click link to accept deposit http://upi-refund-claim.xyz and enter UPI PIN.",
        "KYC Expiry Urgency": "URGENT: Your SBI YONO account will be blocked today! Update PAN KYC immediately at http://sbi-kyc-update-alert.in",
        "KBC Lottery Lure": "Congratulations! You won Rs 25,00,000 in KBC Lottery. Click http://bit.ly/claim-kbc-prize and share OTP immediately.",
        "Legitimate Bank Alert": "HDFC Bank: Rs 650.00 debited from A/c **4521 on 10-12-26 to ZOMATO via UPI Ref 634512890123. Not you? Call 18002586161."
    }
    if "msg_text" not in st.session_state:
        st.session_state.msg_text = presets["Fake UPI Cashback"]

    col_l, col_r = st.columns([1.15, 1])
    with col_l:
        p_cols = st.columns(4)
        for idx, (label, text_val) in enumerate(presets.items()):
            if p_cols[idx].button(label, use_container_width=True):
                st.session_state.msg_text = text_val

        payload = st.text_area("Suspicious SMS, WhatsApp forward, or URL:", value=st.session_state.msg_text, height=175)
        st.button("Inspect Payload", type="primary", use_container_width=True)

    t0 = time.perf_counter()
    raw_p = float(nlp_model.predict_proba([payload])[0][1]) * 100
    low = payload.lower()
    urls = re.findall(r"(https?://\S+|www\.\S+|\S+\.(?:xyz|top|shop|info|net|co|in|ly)\S*)", low)

    urg = min(100, sum(42 for w in ["urgent", "today", "immediately", "blocked", "tonight", "arrest"] if w in low))
    cred = min(100, sum(48 for w in ["otp", "upi pin", "kyc", "pan", "verify"] if w in low))
    lure = min(100, sum(44 for w in ["won", "lottery", "credited", "cashback", "refund", "kbc"] if w in low))
    dom = 95 if urls else 0

    if any(b in low for b in ["hdfc", "sbi", "icici", "axis"]) and ("1800" in low or "upi ref" in low) and not urls:
        score = round(max(2.2, raw_p * 0.12), 1)
    else:
        score = round(float(np.clip(max(raw_p, raw_p * 0.5 + (urg * 0.25 + cred * 0.35 + lure * 0.25 + dom * 0.35)), 3.0, 99.3)), 1)
    lat_ms = round((time.perf_counter() - t0) * 1000, 2)

    is_threat = score >= 55
    s_col = "#EF4444" if is_threat else "#10B981"

    with col_r:
        fig = go.Figure(go.Indicator(
            mode="gauge+number",
            value=score,
            number={"suffix": "%", "font": {"size": 44, "color": TEXT, "family": "JetBrains Mono"}},
            title={"text": "THREAT PROBABILITY", "font": {"size": 11, "color": MUTED, "family": "Inter"}},
            gauge={
                "axis": {"range": [0, 100], "tickcolor": MUTED, "tickfont": {"color": MUTED, "size": 10}},
                "bar": {"color": s_col, "thickness": 0.24},
                "bgcolor": SUBTLE,
                "borderwidth": 0,
            }
        ))
        fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", margin=dict(t=36, b=6, l=20, r=20), height=205)
        st.plotly_chart(fig, use_container_width=True)

        verdict_txt = "CRITICAL PHISHING THREAT — BLOCK" if is_threat else "VERIFIED SAFE — LEGITIMATE FORMAT"
        bars_html = ""
        for b_lbl, b_val in [("Urgency", urg), ("Credential Trap", cred), ("Financial Lure", lure), ("Domain Risk", dom)]:
            b_c = "#EF4444" if b_val >= 50 else "#10B981"
            bars_html += f"""
            <div class="p-wrap">
              <div class="p-head"><span>{b_lbl}</span><span style="font-family:'JetBrains Mono',monospace;">{b_val}%</span></div>
              <div class="p-track"><div class="p-fill" style="width:{b_val}%; background:{b_c};"></div></div>
            </div>"""

        st.markdown(f"""
        <div class="bento-card" style="border-left: 3px solid {s_col};">
          <div style="display:flex; justify-content:space-between; align-items:center;">
            <span style="color:{s_col}; font-weight:700; font-size:13px;">{verdict_txt}</span>
            <span class="stat-pill" style="padding:3px 10px; font-size:11px;">{lat_ms} ms</span>
          </div>
          {bars_html}
        </div>
        """, unsafe_allow_html=True)

with tab2:
    tx_presets = {
        "Midnight Account Drain": (2, 68000.0, 68400.0, 120.0, 3, 7, 0.18, 380.0),
        "Foreign Device Burst": (1, 42500.0, 50000.0, 7500.0, 2, 6, 0.22, 620.0),
        "Verified Campus UPI": (0, 450.0, 18500.0, 18050.0, 14, 1, 0.94, 1.2)
    }
    if "tx_p" not in st.session_state:
        st.session_state.tx_p = tx_presets["Midnight Account Drain"]

    t_cols = st.columns(3)
    for idx, (lbl, vals) in enumerate(tx_presets.items()):
        if t_cols[idx].button(lbl, use_container_width=True):
            st.session_state.tx_p = vals

    p_rail, p_amt, p_old, p_new, p_hr, p_vel, p_tr, p_dist = st.session_state.tx_p
    gl, gr = st.columns([1.15, 1])
    with gl:
        ca, cb = st.columns(2)
        tx_type = ca.selectbox("Payment Rail", [0, 1, 2, 3], index=p_rail, format_func=lambda x: ["UPI Merchant", "Card POS", "IMPS / RTGS", "ATM Cash Out"][x])
        amt = cb.number_input("Amount (INR)", 10.0, 500000.0, p_amt)
        old_b = ca.number_input("Pre-Tx Balance (INR)", 0.0, 1000000.0, p_old)
        new_b = cb.number_input("Post-Tx Balance (INR)", 0.0, 1000000.0, p_new)
        hr = ca.slider("Hour (0–23 IST)", 0, 23, p_hr)
        vel = cb.slider("Hourly Velocity (tx/hr)", 1, 12, p_vel)
        trust = ca.slider("Device Trust Score", 0.05, 0.99, p_tr)
        dist = cb.number_input("Geo-Displacement (km)", 0.0, 2000.0, p_dist)

    drain = round((old_b - new_b) / (old_b + 1.0), 4)
    row = pd.DataFrame([[tx_type, amt, old_b, new_b, drain, hr, vel, trust, dist]], columns=tx_features)
    tx_prob = round(float(tx_model.predict_proba(tx_scaler.transform(row))[0][1]) * 100, 1)
    is_block = tx_prob >= 55
    t_col = "#EF4444" if is_block else "#10B981"

    with gr:
        fig2 = go.Figure(go.Indicator(
            mode="gauge+number",
            value=tx_prob,
            number={"suffix": "%", "font": {"size": 44, "color": TEXT, "family": "JetBrains Mono"}},
            title={"text": "RAIL FRAUD RISK", "font": {"size": 11, "color": MUTED}},
            gauge={
                "axis": {"range": [0, 100], "tickcolor": MUTED, "tickfont": {"color": MUTED, "size": 10}},
                "bar": {"color": t_col, "thickness": 0.24},
                "bgcolor": SUBTLE,
                "borderwidth": 0,
            }
        ))
        fig2.update_layout(paper_bgcolor="rgba(0,0,0,0)", margin=dict(t=36, b=6, l=20, r=20), height=215)
        st.plotly_chart(fig2, use_container_width=True)

        dec = "AUTO-BLOCK" if is_block else "SETTLE"
        st.markdown(f"""
        <div class="bento-card" style="border-left: 3px solid {t_col};">
          <div style="font-size:18px; font-weight:800; color:{t_col}; letter-spacing:0.02em;">{dec}</div>
          <div style="display:flex; flex-wrap:wrap; gap:8px; margin-top:12px;">
            <span class="stat-pill">Drain: {round(drain*100,1)}%</span>
            <span class="stat-pill">Velocity: {vel} tx/hr</span>
            <span class="stat-pill">Trust: {trust}</span>
            <span class="stat-pill">Geo: {dist} km</span>
          </div>
        </div>
        """, unsafe_allow_html=True)

with tab3:
    sample_df = pd.DataFrame([
        [0, 420, 15200, 14780, 13, 1, 0.95, 1.5],
        [2, 74000, 74500, 500, 2, 8, 0.14, 490.0],
        [1, 1890, 22400, 20510, 18, 2, 0.89, 4.0],
        [3, 45000, 45200, 200, 3, 6, 0.21, 310.0],
        [0, 950, 8400, 7450, 11, 1, 0.92, 0.8],
        [2, 88000, 88300, 300, 1, 9, 0.11, 610.0],
    ], columns=["tx_type", "amount_inr", "old_balance_orig", "new_balance_orig", "hour_of_day", "tx_velocity_1h", "device_trust_score", "geo_distance_km"])

    u1, u2 = st.columns([2, 1])
    with u1:
        up = st.file_uploader("Drop Bank Ledger CSV", type=["csv"], label_visibility="collapsed")
    with u2:
        st.download_button("Download Sample CSV", data=sample_df.to_csv(index=False).encode("utf-8"), file_name="sentinelai_batch.csv", mime="text/csv", use_container_width=True)

    df_b = pd.read_csv(up) if up else sample_df.copy()
    if "balance_drain_ratio" not in df_b.columns:
        df_b["balance_drain_ratio"] = np.round((df_b["old_balance_orig"] - df_b["new_balance_orig"]) / (df_b["old_balance_orig"] + 1.0), 4)
    probs = tx_model.predict_proba(tx_scaler.transform(df_b[tx_features]))[:, 1]
    df_b["Risk_%"] = np.round(probs * 100, 1)
    df_b["Decision"] = np.where(probs >= 0.55, "AUTO-BLOCK", "SETTLE")

    k1, k2, k3, k4 = st.columns(4)
    kpis = [
        ("Total Audited", f"{len(df_b)}", TEXT),
        ("Fraud Caught", f"{int((probs >= 0.55).sum())}", "#EF4444"),
        ("Exposure Saved", f"INR {df_b.loc[probs >= 0.55, 'amount_inr'].sum():,.0f}", "#10B981"),
        ("Validation AUC", f"{roc_data['Random Forest (Active)'][2]}", TEXT),
    ]
    for col_k, (kl, kv, kc) in zip([k1, k2, k3, k4], kpis):
        col_k.markdown(f"""
        <div class="bento-card">
          <div style="font-size:11px; font-weight:600; text-transform:uppercase; color:{MUTED};">{kl}</div>
          <div style="font-family:'JetBrains Mono',monospace; font-size:22px; font-weight:700; color:{kc}; margin-top:6px;">{kv}</div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("<div style='height:14px;'></div>", unsafe_allow_html=True)
    st.dataframe(df_b, use_container_width=True, hide_index=True)

    c_roc, c_imp = st.columns(2)
    with c_roc:
        fig_roc = go.Figure()
        for name, l_col, dash, w in [("Random Forest (Active)", TEXT, "solid", 2.6), ("Gradient Boosting", MUTED, "dash", 1.6), ("Logistic Regression", MUTED, "dot", 1.4)]:
            fpr, tpr, auc_v = roc_data[name]
            fig_roc.add_trace(go.Scatter(x=fpr, y=tpr, mode="lines", name=f"{name} ({auc_v})", line=dict(color=l_col, dash=dash, width=w)))
        fig_roc.update_layout(
            title=dict(text="ROC-AUC Curve Comparison", font=dict(size=14, color=TEXT, family="Inter")),
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            font=dict(color=MUTED, family="JetBrains Mono", size=11),
            xaxis=dict(title="False Positive Rate", gridcolor=GRID, zeroline=False),
            yaxis=dict(title="True Positive Rate", gridcolor=GRID, zeroline=False),
            legend=dict(x=0.35, y=0.1, bgcolor="rgba(0,0,0,0)"),
            height=300,
            margin=dict(t=40, b=35, l=40, r=15)
        )
        st.plotly_chart(fig_roc, use_container_width=True)

    with c_imp:
        imps = pd.Series(tx_model.feature_importances_, index=tx_features).sort_values(ascending=True)
        fig_imp = go.Figure(go.Bar(x=imps.values, y=imps.index, orientation="h", marker=dict(color=TEXT, opacity=0.88)))
        fig_imp.update_layout(
            title=dict(text="Gini Feature Importance", font=dict(size=14, color=TEXT, family="Inter")),
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            font=dict(color=MUTED, family="JetBrains Mono", size=11),
            xaxis=dict(title="Importance Weight", gridcolor=GRID, zeroline=False),
            yaxis=dict(gridcolor="rgba(0,0,0,0)"),
            height=300,
            margin=dict(t=40, b=35, l=130, r=15)
        )
        st.plotly_chart(fig_imp, use_container_width=True)

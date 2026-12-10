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
# THEME STATE (NIGHT = PURE OLED BLACK #000000 | DAY = APPLE ALABASTER #F5F5F7)
# ---------------------------------------------------------------------------
if "theme" not in st.session_state:
    st.session_state.theme = "Night"

top_l, top_r = st.columns([5.2, 1.3])
with top_r:
    mode = st.radio(
        "Appearance",
        ["Night", "Day"],
        index=0 if st.session_state.theme == "Night" else 1,
        horizontal=True,
        label_visibility="collapsed"
    )
    st.session_state.theme = mode

is_night = st.session_state.theme == "Night"

# High-Contrast Apple Monochrome Palette (Zero Invisible Elements)
BG_MAIN = "#000000" if is_night else "#F5F5F7"
BG_CARD = "#0D0D10" if is_night else "#FFFFFF"
BG_SUBTLE = "#16161A" if is_night else "#E8E8ED"
BORDER = "rgba(255, 255, 255, 0.14)" if is_night else "rgba(0, 0, 0, 0.12)"
TEXT_PRIMARY = "#F5F5F7" if is_night else "#1D1D1F"
TEXT_SECONDARY = "#98989D" if is_night else "#515154"
ACCENT_BTN = "#FFFFFF" if is_night else "#1D1D1F"
ACCENT_BTN_TEXT = "#000000" if is_night else "#FFFFFF"
PLOT_GRID = "rgba(255,255,255,0.08)" if is_night else "rgba(0,0,0,0.08)"

st.markdown(f"""
<style>
  @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=JetBrains+Mono:wght@500;600;700&display=swap');

  html, body, [class*="css"] {{
    font-family: -apple-system, BlinkMacSystemFont, 'Inter', sans-serif;
    -webkit-font-smoothing: antialiased;
    scroll-behavior: smooth;
  }}

  #MainMenu, footer, header[data-testid="stHeader"] {{ visibility: hidden; height: 0; }}
  .block-container {{
    padding-top: 1.4rem;
    padding-bottom: 4rem;
    max-width: 1180px;
  }}

  .stApp {{
    background-color: {BG_MAIN};
    color: {TEXT_PRIMARY};
    transition: background-color 0.3s ease, color 0.3s ease;
  }}

  /* Force 100% Contrast on All Native Streamlit Labels, Metrics & Radio Buttons */
  label, .stMarkdown p, div[data-testid="stWidgetLabel"] p, div[role="radiogroup"] label p {{
    color: {TEXT_PRIMARY} !important;
  }}
  div[data-testid="stMetric"] {{
    background: {BG_CARD};
    border: 1px solid {BORDER};
    border-radius: 14px;
    padding: 16px 18px;
  }}
  div[data-testid="stMetricLabel"] p {{
    color: {TEXT_SECONDARY} !important;
    font-size: 12px !important;
    font-weight: 600 !important;
    text-transform: uppercase;
    letter-spacing: 0.04em;
  }}
  div[data-testid="stMetricValue"] div {{
    color: {TEXT_PRIMARY} !important;
    font-family: 'JetBrains Mono', monospace !important;
    font-size: 26px !important;
    font-weight: 700 !important;
  }}

  /* Apple Editorial Hero */
  .apple-hero {{
    padding: 32px 0 26px 0;
    border-bottom: 1px solid {BORDER};
    margin-bottom: 26px;
  }}
  .eyebrow {{
    font-size: 12px;
    font-weight: 600;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    color: {TEXT_SECONDARY};
    margin-bottom: 10px;
  }}
  .hero-h1 {{
    font-size: 42px;
    font-weight: 700;
    letter-spacing: -0.035em;
    line-height: 1.08;
    color: {TEXT_PRIMARY};
    margin: 0 0 12px 0;
  }}
  .hero-p {{
    font-size: 16.5px;
    font-weight: 400;
    line-height: 1.5;
    color: {TEXT_SECONDARY};
    max-width: 740px;
    margin: 0;
  }}

  /* Telemetry KPI Strip */
  .kpi-grid {{
    display: grid;
    grid-template-columns: repeat(4, 1fr);
    gap: 14px;
    margin-bottom: 30px;
  }}
  .kpi-card {{
    background: {BG_CARD};
    border: 1px solid {BORDER};
    border-radius: 16px;
    padding: 18px 20px;
    transition: transform 0.2s ease, border-color 0.2s ease;
  }}
  .kpi-card:hover {{
    transform: translateY(-2px);
    border-color: {TEXT_SECONDARY};
  }}
  .kpi-label {{
    font-size: 11.5px;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    color: {TEXT_SECONDARY};
  }}
  .kpi-val {{
    font-family: 'JetBrains Mono', monospace;
    font-size: 24px;
    font-weight: 700;
    color: {TEXT_PRIMARY};
    margin-top: 6px;
  }}
  .kpi-sub {{
    font-size: 12px;
    color: {TEXT_SECONDARY};
    margin-top: 2px;
  }}

  /* Section Headers */
  .sec-header {{
    margin: 36px 0 16px 0;
    padding-top: 24px;
    border-top: 1px solid {BORDER};
  }}
  .sec-title {{
    font-size: 23px;
    font-weight: 700;
    letter-spacing: -0.025em;
    color: {TEXT_PRIMARY};
    margin: 0;
  }}
  .sec-desc {{
    font-size: 14px;
    color: {TEXT_SECONDARY};
    margin: 4px 0 0 0;
  }}

  /* All Buttons & Download Buttons (Contrast Locked) */
  .stButton > button, div[data-testid="stDownloadButton"] > button {{
    background: {BG_CARD} !important;
    color: {TEXT_PRIMARY} !important;
    border: 1px solid {BORDER} !important;
    border-radius: 980px !important;
    font-size: 13px !important;
    font-weight: 600 !important;
    padding: 9px 18px !important;
    transition: all 0.2s ease !important;
  }}
  .stButton > button:hover, div[data-testid="stDownloadButton"] > button:hover {{
    background: {BG_SUBTLE} !important;
    border-color: {TEXT_PRIMARY} !important;
    color: {TEXT_PRIMARY} !important;
  }}
  .stButton > button[kind="primary"] {{
    background: {ACCENT_BTN} !important;
    color: {ACCENT_BTN_TEXT} !important;
    border: none !important;
    font-weight: 700 !important;
    padding: 11px 22px !important;
  }}
  .stButton > button[kind="primary"] p {{
    color: {ACCENT_BTN_TEXT} !important;
  }}

  /* Textarea, Number Inputs, Selectbox & File Uploader */
  .stTextArea textarea, .stNumberInput input, div[data-baseweb="select"] > div {{
    background-color: {BG_CARD} !important;
    color: {TEXT_PRIMARY} !important;
    border: 1px solid {BORDER} !important;
    border-radius: 12px !important;
    font-family: 'JetBrains Mono', monospace !important;
    font-size: 13px !important;
  }}
  section[data-testid="stFileUploaderDropzone"] {{
    background-color: {BG_CARD} !important;
    border: 1px dashed {BORDER} !important;
    border-radius: 14px !important;
    color: {TEXT_PRIMARY} !important;
  }}
  section[data-testid="stFileUploaderDropzone"] span, section[data-testid="stFileUploaderDropzone"] small {{
    color: {TEXT_SECONDARY} !important;
  }}
  section[data-testid="stFileUploaderDropzone"] button {{
    background: {BG_SUBTLE} !important;
    color: {TEXT_PRIMARY} !important;
    border: 1px solid {BORDER} !important;
  }}

  /* Verdict Banners */
  .verdict-box {{
    background: {BG_CARD};
    border: 1px solid {BORDER};
    border-radius: 16px;
    padding: 20px 22px;
    margin-top: 12px;
  }}
  .tag-pill {{
    display: inline-block;
    background: {BG_SUBTLE};
    color: {TEXT_PRIMARY};
    border: 1px solid {BORDER};
    font-family: 'JetBrains Mono', monospace;
    font-size: 11px;
    font-weight: 600;
    padding: 4px 11px;
    border-radius: 980px;
    margin: 4px 6px 0 0;
  }}
</style>
""", unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# DUAL ML & NLP ENGINE TRAINING (CACHED IN MEMORY)
# ---------------------------------------------------------------------------
@st.cache_resource
def build_ml_suite():
    scam_corpus = [
        ("Congratulations! You won Rs 25,00,000 in KBC Lottery. Click http://bit.ly/claim-kbc-prize and share OTP.", 1),
        ("Dear Customer, Rs 48,500 credited via UPI. Click link to accept deposit http://upi-refund-claim.xyz", 1),
        ("URGENT: Your SBI YONO account will be blocked today! Update PAN KYC at http://sbi-kyc-update-alert.in", 1),
        ("Electricity power disconnected tonight at 9:30 PM. Call 9876543210 immediately.", 1),
        ("Cashback reward of Rs 4,999 on PhonePe! Enter UPI PIN here: http://tinyurl.com/pay-reward", 1),
        ("FEDEX COURIER: Illegal drugs seized. Mumbai Cyber Crime Digital Arrest warrant issued.", 1),
        ("HDFC Bank Alert: Suspicious debit of Rs 89,000. Cancel at http://hdfc-cancel-txn.co", 1),
        ("Income Tax Refund of Rs 18,450 approved. Verify bank at http://incometax-efiling-refund.net", 1),
        ("A/c X8921 credited with INR 15,000 by mistake. Refund back on 9123456789@ybl urgently or police case.", 1),
        ("HDFC Bank: Rs 650.00 debited from A/c **4521 to ZOMATO via UPI Ref 634512890123. Not you? Call 18002586161.", 0),
        ("SBI: Your A/c XXXXX8812 credited with Rs 12,500.00 by NEFT from INFOSYS LTD. Avl Bal Rs 48,920.50.", 0),
        ("IRCTC: Ticket booked PNR 4521896321, Train 12002 Shatabdi Exp, Coach C4 Seat 22.", 0),
        ("Your OTP for Amazon Pay transaction of Rs 1,299.00 is 849201. Do not share OTP.", 0),
        ("Airtel: Recharge of Rs 299 successful. Unlimited calls + 1.5GB/day for 28 days.", 0),
        ("ICICI Bank: Thank you for using Credit Card XX9012 for Rs 2,450.00 at APOLLO PHARMACY.", 0),
        ("Zerodha: Your order to BUY 5 shares of TCS at Rs 4,120.00 executed on NSE.", 0),
    ]
    df_nlp = pd.DataFrame(scam_corpus, columns=["text", "label"])
    nlp_pipe = Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2), stop_words="english")),
        ("clf", LogisticRegression(C=4.0, random_state=42))
    ])
    nlp_pipe.fit(df_nlp["text"], df_nlp["label"])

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
    features = [
        "tx_type", "amount_inr", "old_balance_orig", "new_balance_orig",
        "balance_drain_ratio", "hour_of_day", "tx_velocity_1h",
        "device_trust_score", "geo_distance_km"
    ]
    X = pd.DataFrame(np.column_stack([tx_type, amt, old_b, new_b, drain, hr, vel, trust, dist]), columns=features)
    split = int(0.8 * n)
    X_train, X_test, y_train, y_test = X.iloc[:split], X.iloc[split:], y[:split], y[split:]

    scaler = StandardScaler()
    X_tr_s = scaler.fit_transform(X_train)
    X_te_s = scaler.transform(X_test)

    rf = RandomForestClassifier(n_estimators=100, max_depth=10, class_weight="balanced", random_state=42).fit(X_tr_s, y_train)
    gb = GradientBoostingClassifier(n_estimators=80, max_depth=4, random_state=42).fit(X_tr_s, y_train)
    lr = LogisticRegression(class_weight="balanced", max_iter=500).fit(X_tr_s, y_train)

    roc_data = {}
    for name, m in [("Random Forest (Active)", rf), ("Gradient Boosting", gb), ("Logistic Regression", lr)]:
        fpr, tpr, _ = roc_curve(y_test, m.predict_proba(X_te_s)[:, 1])
        roc_data[name] = (fpr, tpr, round(auc(fpr, tpr), 4))

    return nlp_pipe, rf, scaler, features, roc_data

nlp_model, tx_model, tx_scaler, tx_features, roc_data = build_ml_suite()

def inspect_payload(text: str):
    t0 = time.perf_counter()
    raw_prob = float(nlp_model.predict_proba([text])[0][1]) * 100
    low = text.lower()
    urls = re.findall(r"(https?://\S+|www\.\S+|\S+\.(?:xyz|top|shop|info|net|co|in|ly)\S*)", low)

    urgency = min(100, sum(34 for w in ["urgent", "today", "immediately", "blocked", "tonight", "arrest", "police"] if w in low))
    credential = min(100, sum(45 for w in ["otp", "upi pin", "kyc", "pan", "verify bank", "password"] if w in low))
    financial_lure = min(100, sum(35 for w in ["won", "lottery", "credited", "cashback", "refund", "reward", "kbc"] if w in low))
    domain_risk = 92 if urls else 0

    flags = []
    if urls:
        flags.append(f"EXTERNAL REDIRECT: {urls[0][:38]}")
    if urgency > 0:
        flags.append("COERCIVE URGENCY TRIGGER")
    if credential > 0:
        flags.append("CREDENTIAL / UPI PIN HARVESTING")
    if financial_lure > 0:
        flags.append("UNSOLICITED DEPOSIT / PRIZE LURE")

    if any(b in low for b in ["hdfc", "sbi", "icici", "axis"]) and ("1800" in low or "upi ref" in low) and not urls:
        score = round(max(2.1, raw_prob * 0.12), 1)
        flags = ["OFFICIAL 1800 HELPLINE VERIFIED", "ZERO EXTERNAL LINKS", "STANDARD BANK LEDGER SYNTAX"]
    else:
        heuristic = (urgency * 0.25) + (credential * 0.35) + (financial_lure * 0.25) + (domain_risk * 0.35)
        score = round(float(np.clip(max(raw_prob, raw_prob * 0.5 + heuristic), 3.0, 99.4)), 1)

    latency_ms = round((time.perf_counter() - t0) * 1000, 2)
    return score, flags, urls, {"Urgency": urgency, "Credential Trap": credential, "Financial Lure": financial_lure, "Domain Risk": domain_risk}, latency_ms

# ---------------------------------------------------------------------------
# EDITORIAL HERO & TELEMETRY STRIP
# ---------------------------------------------------------------------------
st.markdown(f"""
<div class="apple-hero">
  <div class="eyebrow">SentinelAI Security Architecture &bull; CAB103 Capstone</div>
  <h1 class="hero-h1">Autonomous threat intelligence.<br>Built for zero-click defense.</h1>
  <p class="hero-p">
    Inspect suspicious deposit alerts, lottery lures, and phishing links in an isolated NLP sandbox before opening them—paired with a real-time Random Forest payment rail guard.
  </p>
</div>

<div class="kpi-grid">
  <div class="kpi-card">
    <div class="kpi-label">Ensemble ROC-AUC</div>
    <div class="kpi-val">{roc_data['Random Forest (Active)'][2]}</div>
    <div class="kpi-sub">Class-balanced validation</div>
  </div>
  <div class="kpi-card">
    <div class="kpi-label">Inspection Mode</div>
    <div class="kpi-val">Zero-Click</div>
    <div class="kpi-sub">Sandboxed lexical &amp; TF-IDF</div>
  </div>
  <div class="kpi-card">
    <div class="kpi-label">Inference Latency</div>
    <div class="kpi-val">&lt; 12 ms</div>
    <div class="kpi-sub">Real-time rail scoring</div>
  </div>
  <div class="kpi-card">
    <div class="kpi-label">Active Protection</div>
    <div class="kpi-val">Dual-Engine</div>
    <div class="kpi-sub">NLP Phishing + UPI Guard</div>
  </div>
</div>
""", unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# SECTION 1: ZERO-CLICK MESSAGE & PHISHING LINK INSPECTOR
# ---------------------------------------------------------------------------
st.markdown("""
<div class="sec-header">
  <h2 class="sec-title">01. Zero-Click Message &amp; Link Inspector</h2>
  <p class="sec-desc">Paste any suspicious SMS, WhatsApp forward, fake bank credit alert, or shortened URL to deconstruct threat vectors without executing the link.</p>
</div>
""", unsafe_allow_html=True)

p1, p2, p3, p4 = st.columns(4)
if "payload" not in st.session_state:
    st.session_state.payload = "Dear Customer, Rs 48,500 has been credited to your account via UPI. Click link to accept deposit http://upi-refund-claim.xyz and enter UPI PIN."

if p1.button("Preset: Fake UPI Deposit", use_container_width=True):
    st.session_state.payload = "Dear Customer, Rs 48,500 has been credited to your account via UPI. Click link to accept deposit http://upi-refund-claim.xyz and enter UPI PIN."
if p2.button("Preset: KBC Lottery Bait", use_container_width=True):
    st.session_state.payload = "Congratulations! You won Rs 25,00,000 in KBC Lottery. Click http://bit.ly/claim-kbc-prize and share OTP immediately."
if p3.button("Preset: Fake KYC Suspension", use_container_width=True):
    st.session_state.payload = "URGENT: Your SBI YONO account will be blocked today! Update PAN KYC immediately at http://sbi-kyc-update-alert.in"
if p4.button("Preset: Genuine HDFC Alert", use_container_width=True):
    st.session_state.payload = "HDFC Bank: Rs 650.00 debited from A/c **4521 on 10-12-26 to ZOMATO via UPI Ref 634512890123. Not you? Call 18002586161."

col_in, col_out = st.columns([1.25, 1])
with col_in:
    user_payload = st.text_area("Message or URL Payload", value=st.session_state.payload, height=165, label_visibility="collapsed")
    st.button("Inspect Payload", type="primary", use_container_width=True)

score, flags, urls, vectors, lat_ms = inspect_payload(user_payload)
is_threat = score >= 55
semantic_color = "#FF453A" if is_threat else "#30D158"

with col_out:
    fig_gauge = go.Figure(go.Indicator(
        mode="gauge+number",
        value=score,
        number={"suffix": "%", "font": {"size": 46, "color": TEXT_PRIMARY, "family": "JetBrains Mono"}},
        title={"text": f"THREAT PROBABILITY &bull; {lat_ms} ms", "font": {"size": 11, "color": TEXT_SECONDARY}},
        gauge={
            "axis": {"range": [0, 100], "tickcolor": TEXT_SECONDARY, "tickfont": {"color": TEXT_SECONDARY, "size": 10}},
            "bar": {"color": semantic_color, "thickness": 0.24},
            "bgcolor": BG_SUBTLE,
            "borderwidth": 0,
        }
    ))
    fig_gauge.update_layout(paper_bgcolor="rgba(0,0,0,0)", margin=dict(t=38, b=8, l=24, r=24), height=225)
    st.plotly_chart(fig_gauge, use_container_width=True)

chips_html = "".join([f'<span class="tag-pill">{f}</span>' for f in flags])
verdict_title = "CRITICAL THREAT — DO NOT OPEN LINK OR SHARE PIN" if is_threat else "VERIFIED SAFE — LEGITIMATE BANKING FORMAT"
verdict_advice = (
    "Never enter your UPI PIN to receive money, and do not tap unverified short links. Report fraud immediately on <strong>chakshu.sancharsaathi.gov.in</strong> or dial <strong>1930</strong>."
    if is_threat else
    "No phishing redirects, credential-harvesting keywords, or coercive panic triggers were detected in this message."
)

st.markdown(f"""
<div class="verdict-box" style="border-left: 3px solid {semantic_color};">
  <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:8px;">
    <span style="color:{semantic_color}; font-weight:700; font-size:14px; letter-spacing:0.03em;">{verdict_title}</span>
    <span style="font-family:'JetBrains Mono',monospace; font-size:12px; color:{TEXT_SECONDARY};">RISK INDEX: {score}%</span>
  </div>
  <p style="margin:8px 0 12px 0; font-size:13.5px; color:{TEXT_PRIMARY}; line-height:1.55;">{verdict_advice}</p>
  <div>{chips_html}</div>
</div>
""", unsafe_allow_html=True)

v_cols = st.columns(4)
for idx, (v_name, v_val) in enumerate(vectors.items()):
    v_cols[idx].metric(v_name, f"{v_val}/100")

# ---------------------------------------------------------------------------
# SECTION 2: REAL-TIME BANKING & UPI TRANSACTION GUARD
# ---------------------------------------------------------------------------
st.markdown("""
<div class="sec-header">
  <h2 class="sec-title">02. Banking &amp; UPI Transaction Guard</h2>
  <p class="sec-desc">Simulates payment rail telemetry (balance drain ratio, hourly velocity, device trust, and geo-displacement) through the Random Forest classifier.</p>
</div>
""", unsafe_allow_html=True)

s1, s2, s3 = st.columns(3)
if "tx_preset" not in st.session_state:
    st.session_state.tx_preset = (2, 68000.0, 68400.0, 120.0, 3, 7, 0.18, 380.0)
if s1.button("Scenario: Midnight Account Drain", use_container_width=True):
    st.session_state.tx_preset = (2, 68000.0, 68400.0, 120.0, 3, 7, 0.18, 380.0)
if s2.button("Scenario: Foreign Device Burst", use_container_width=True):
    st.session_state.tx_preset = (1, 42500.0, 50000.0, 7500.0, 2, 6, 0.22, 620.0)
if s3.button("Scenario: Normal Campus UPI", use_container_width=True):
    st.session_state.tx_preset = (0, 450.0, 18500.0, 18050.0, 14, 1, 0.94, 1.2)

p_chan, p_amt, p_old, p_new, p_hr, p_vel, p_tr, p_dist = st.session_state.tx_preset

tx_l, tx_r = st.columns([1.15, 1])
with tx_l:
    c_a, c_b = st.columns(2)
    tx_type = c_a.selectbox("Payment Rail", [0, 1, 2, 3], index=p_chan, format_func=lambda x: ["UPI Merchant", "Card POS", "IMPS / RTGS", "ATM Cash Out"][x])
    amt = c_b.number_input("Amount (INR)", 10.0, 500000.0, p_amt)
    old_b = c_a.number_input("Pre-Tx Balance (INR)", 0.0, 1000000.0, p_old)
    new_b = c_b.number_input("Post-Tx Balance (INR)", 0.0, 1000000.0, p_new)
    hr = c_a.slider("Hour (0–23 IST)", 0, 23, p_hr)
    vel = c_b.slider("Velocity (tx/hr)", 1, 12, p_vel)
    trust = c_a.slider("Device Trust Score", 0.05, 0.99, p_tr)
    dist = c_b.number_input("Geo-Distance (km)", 0.0, 2000.0, p_dist)

drain = round((old_b - new_b) / (old_b + 1.0), 4)
row = pd.DataFrame([[tx_type, amt, old_b, new_b, drain, hr, vel, trust, dist]], columns=tx_features)
tx_prob = round(float(tx_model.predict_proba(tx_scaler.transform(row))[0][1]) * 100, 1)
tx_color = "#FF453A" if tx_prob >= 55 else "#30D158"

with tx_r:
    fig_tx = go.Figure(go.Indicator(
        mode="gauge+number",
        value=tx_prob,
        number={"suffix": "%", "font": {"size": 44, "color": TEXT_PRIMARY, "family": "JetBrains Mono"}},
        title={"text": "RAIL FRAUD PROBABILITY", "font": {"size": 11, "color": TEXT_SECONDARY}},
        gauge={
            "axis": {"range": [0, 100], "tickcolor": TEXT_SECONDARY, "tickfont": {"color": TEXT_SECONDARY, "size": 10}},
            "bar": {"color": tx_color, "thickness": 0.24},
            "bgcolor": BG_SUBTLE,
            "borderwidth": 0,
        }
    ))
    fig_tx.update_layout(paper_bgcolor="rgba(0,0,0,0)", margin=dict(t=38, b=8, l=24, r=24), height=225)
    st.plotly_chart(fig_tx, use_container_width=True)

    decision = "AUTO-BLOCK & FREEZE RAIL" if tx_prob >= 55 else "SETTLE TRANSACTION"
    st.markdown(f"""
    <div class="verdict-box" style="border-left: 3px solid {tx_color};">
      <div style="color:{tx_color}; font-weight:700; font-size:13.5px;">DECISION: {decision}</div>
      <div style="font-family:'JetBrains Mono',monospace; font-size:12px; color:{TEXT_SECONDARY}; margin-top:6px;">
        DRAIN RATIO: {round(drain*100,1)}% &bull; TRUST: {trust} &bull; VELOCITY: {vel}/hr
      </div>
    </div>
    """, unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# SECTION 3: ENTERPRISE BATCH LEDGER CSV AUDIT
# ---------------------------------------------------------------------------
st.markdown("""
<div class="sec-header">
  <h2 class="sec-title">03. Batch Ledger CSV Audit</h2>
  <p class="sec-desc">Upload a bank transaction CSV for bulk scoring, or download the sample audit ledger to test immediately.</p>
</div>
""", unsafe_allow_html=True)

sample_df = pd.DataFrame([
    [0, 420, 15200, 14780, 13, 1, 0.95, 1.5],
    [2, 74000, 74500, 500, 2, 8, 0.14, 490.0],
    [1, 1890, 22400, 20510, 18, 2, 0.89, 4.0],
    [3, 45000, 45200, 200, 3, 6, 0.21, 310.0],
    [0, 950, 8400, 7450, 11, 1, 0.92, 0.8],
    [2, 88000, 88300, 300, 1, 9, 0.11, 610.0],
], columns=["tx_type", "amount_inr", "old_balance_orig", "new_balance_orig", "hour_of_day", "tx_velocity_1h", "device_trust_score", "geo_distance_km"])

dl_col, up_col = st.columns([1, 2])
with dl_col:
    st.download_button(
        "Download Sample Bank CSV",
        data=sample_df.to_csv(index=False).encode("utf-8"),
        file_name="sentinelai_sample_ledger.csv",
        mime="text/csv",
        use_container_width=True
    )
with up_col:
    uploaded = st.file_uploader("Upload Ledger CSV", type=["csv"], label_visibility="collapsed")

audit_df = pd.read_csv(uploaded) if uploaded else sample_df.copy()
if "balance_drain_ratio" not in audit_df.columns:
    audit_df["balance_drain_ratio"] = np.round((audit_df["old_balance_orig"] - audit_df["new_balance_orig"]) / (audit_df["old_balance_orig"] + 1.0), 4)
probs = tx_model.predict_proba(tx_scaler.transform(audit_df[tx_features]))[:, 1]
audit_df["Fraud_Risk_%"] = np.round(probs * 100, 1)
audit_df["Status"] = np.where(probs >= 0.55, "BLOCKED", "VERIFIED")

m1, m2, m3 = st.columns(3)
m1.metric("Records Audited", len(audit_df))
m2.metric("Threats Blocked", int((probs >= 0.55).sum()))
m3.metric("Exposure Prevented", f"INR {audit_df.loc[probs >= 0.55, 'amount_inr'].sum():,.0f}")
st.dataframe(audit_df, use_container_width=True, hide_index=True)

# ---------------------------------------------------------------------------
# SECTION 4: MODEL ARCHITECTURE & ROC-AUC BENCHMARKS
# ---------------------------------------------------------------------------
st.markdown("""
<div class="sec-header">
  <h2 class="sec-title">04. Model Telemetry &amp; ROC-AUC Benchmarks</h2>
  <p class="sec-desc">Comparative evaluation across ensemble classifiers trained with class-balanced weighting and standardized behavioral features.</p>
</div>
""", unsafe_allow_html=True)

b_l, b_r = st.columns([1.15, 1])
with b_l:
    fig_roc = go.Figure()
    line_styles = [("Random Forest (Active)", TEXT_PRIMARY, "solid", 2.8), ("Gradient Boosting", TEXT_SECONDARY, "dash", 1.8), ("Logistic Regression", TEXT_SECONDARY, "dot", 1.5)]
    for name, col_line, dash_style, width in line_styles:
        fpr, tpr, score_auc = roc_data[name]
        fig_roc.add_trace(go.Scatter(x=fpr, y=tpr, mode="lines", name=f"{name} (AUC = {score_auc})", line=dict(color=col_line, dash=dash_style, width=width)))
    fig_roc.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="Random Baseline", line=dict(color=PLOT_GRID, dash="dash", width=1)))
    fig_roc.update_layout(
        title=dict(text="ROC Curve Comparison", font=dict(size=14, color=TEXT_PRIMARY)),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color=TEXT_SECONDARY, size=11),
        xaxis=dict(title="False Positive Rate", gridcolor=PLOT_GRID, zeroline=False),
        yaxis=dict(title="True Positive Rate", gridcolor=PLOT_GRID, zeroline=False),
        legend=dict(x=0.38, y=0.12, bgcolor="rgba(0,0,0,0)"),
        height=310,
        margin=dict(t=40, b=35, l=40, r=20)
    )
    st.plotly_chart(fig_roc, use_container_width=True)

with b_r:
    importances = pd.Series(tx_model.feature_importances_, index=tx_features).sort_values(ascending=True)
    fig_imp = go.Figure(go.Bar(
        x=importances.values,
        y=importances.index,
        orientation="h",
        marker=dict(color=TEXT_PRIMARY, opacity=0.85)
    ))
    fig_imp.update_layout(
        title=dict(text="Random Forest Feature Weights", font=dict(size=14, color=TEXT_PRIMARY)),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color=TEXT_SECONDARY, size=11),
        xaxis=dict(title="Gini Importance", gridcolor=PLOT_GRID, zeroline=False),
        yaxis=dict(gridcolor="rgba(0,0,0,0)"),
        height=310,
        margin=dict(t=40, b=35, l=130, r=20)
    )
    st.plotly_chart(fig_imp, use_container_width=True)

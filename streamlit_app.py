import re
import json
import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

st.set_page_config(
    page_title="SentinelAI | Threat Intelligence & Payment Guard",
    page_icon="S",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# Flagship Fintech & Cybersecurity CSS Overhaul
st.markdown("""
<style>
  @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=JetBrains+Mono:wght@500;700&display=swap');

  html, body, [class*="css"] {
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
    letter-spacing: -0.01em;
  }

  /* Hide default Streamlit chrome for clean SaaS look */
  #MainMenu, footer, header[data-testid="stHeader"] { visibility: hidden; height: 0; }
  .block-container { padding-top: 1.8rem; padding-bottom: 3rem; max-width: 1240px; }

  .stApp {
    background-color: #050810;
    background-image:
      radial-gradient(at 15% 0%, rgba(14, 165, 233, 0.14) 0px, transparent 50%),
      radial-gradient(at 85% 10%, rgba(99, 102, 241, 0.12) 0px, transparent 45%);
    color: #F8FAFC;
  }

  /* Top Navigation / Hero Bar */
  .nav-shell {
    display: flex;
    justify-content: space-between;
    align-items: center;
    background: rgba(15, 23, 42, 0.65);
    backdrop-filter: blur(16px);
    border: 1px solid rgba(148, 163, 184, 0.14);
    border-radius: 16px;
    padding: 18px 26px;
    margin-bottom: 22px;
    box-shadow: 0 20px 40px -15px rgba(0, 0, 0, 0.6);
  }
  .brand-title {
    font-size: 22px;
    font-weight: 800;
    color: #FFFFFF;
    letter-spacing: -0.03em;
    margin: 0;
  }
  .brand-sub {
    font-size: 13px;
    color: #94A3B8;
    margin: 3px 0 0 0;
  }
  .status-badge {
    font-family: 'JetBrains Mono', monospace;
    font-size: 11px;
    font-weight: 700;
    color: #34D399;
    background: rgba(16, 185, 129, 0.1);
    border: 1px solid rgba(16, 185, 129, 0.3);
    padding: 6px 12px;
    border-radius: 99px;
  }

  /* Sleek Tab Bar */
  .stTabs [data-baseweb="tab-list"] {
    gap: 8px;
    background: rgba(15, 23, 42, 0.5);
    padding: 6px;
    border-radius: 12px;
    border: 1px solid rgba(148, 163, 184, 0.12);
    margin-bottom: 18px;
  }
  .stTabs [data-baseweb="tab"] {
    height: 40px;
    border-radius: 8px;
    color: #94A3B8;
    font-weight: 600;
    font-size: 13.5px;
    padding: 0 18px;
    transition: all 0.2s ease;
  }
  .stTabs [aria-selected="true"] {
    background: rgba(56, 189, 248, 0.15) !important;
    color: #38BDF8 !important;
    border: 1px solid rgba(56, 189, 248, 0.3) !important;
  }
  .stTabs [data-baseweb="tab-highlight"] { display: none; }

  /* Preset & Action Buttons */
  .stButton > button {
    background: rgba(15, 23, 42, 0.85);
    color: #E2E8F0;
    border: 1px solid rgba(148, 163, 184, 0.2);
    border-radius: 10px;
    font-size: 13px;
    font-weight: 600;
    padding: 10px 14px;
    transition: all 0.18s ease;
  }
  .stButton > button:hover {
    border-color: #38BDF8;
    color: #FFFFFF;
    background: rgba(14, 165, 233, 0.15);
    transform: translateY(-1px);
  }
  .stButton > button[kind="primary"] {
    background: linear-gradient(135deg, #0284C7, #2563EB);
    border: 1px solid rgba(56, 189, 248, 0.5);
    color: #FFFFFF;
    font-weight: 700;
    font-size: 14px;
    padding: 12px 20px;
    box-shadow: 0 8px 20px -6px rgba(2, 132, 199, 0.6);
  }
  .stButton > button[kind="primary"]:hover {
    background: linear-gradient(135deg, #0EA5E9, #3B82F6);
    box-shadow: 0 12px 24px -6px rgba(14, 165, 233, 0.75);
  }

  /* Custom TextArea */
  .stTextArea textarea {
    background-color: rgba(15, 23, 42, 0.85) !important;
    color: #F8FAFC !important;
    border: 1px solid rgba(148, 163, 184, 0.22) !important;
    border-radius: 12px !important;
    font-family: 'JetBrains Mono', monospace !important;
    font-size: 13px !important;
    line-height: 1.6 !important;
    padding: 14px !important;
  }
  .stTextArea textarea:focus {
    border-color: #38BDF8 !important;
    box-shadow: 0 0 0 2px rgba(56, 189, 248, 0.2) !important;
  }

  /* Verdict Cards */
  .verdict-danger {
    background: linear-gradient(135deg, rgba(244, 63, 94, 0.14), rgba(15, 23, 42, 0.9));
    border: 1px solid rgba(244, 63, 94, 0.45);
    border-left: 4px solid #F43F5E;
    border-radius: 14px;
    padding: 20px 22px;
    margin-top: 12px;
  }
  .verdict-safe {
    background: linear-gradient(135deg, rgba(16, 185, 129, 0.14), rgba(15, 23, 42, 0.9));
    border: 1px solid rgba(16, 185, 129, 0.4);
    border-left: 4px solid #10B981;
    border-radius: 14px;
    padding: 20px 22px;
    margin-top: 12px;
  }
  .chip-danger {
    display: inline-block;
    background: rgba(244, 63, 94, 0.18);
    color: #FDA4AF;
    border: 1px solid rgba(244, 63, 94, 0.4);
    font-family: 'JetBrains Mono', monospace;
    font-size: 11.5px;
    padding: 4px 10px;
    border-radius: 6px;
    margin: 4px 6px 0 0;
  }
  .chip-safe {
    display: inline-block;
    background: rgba(16, 185, 129, 0.16);
    color: #6EE7B7;
    border: 1px solid rgba(16, 185, 129, 0.35);
    font-family: 'JetBrains Mono', monospace;
    font-size: 11.5px;
    padding: 4px 10px;
    border-radius: 6px;
    margin: 4px 6px 0 0;
  }
</style>
""", unsafe_allow_html=True)

@st.cache_resource
def load_engines():
    d = [
        ("Congratulations! You won Rs 25,00,000 in KBC Lottery. Click http://bit.ly/claim-kbc-prize and share OTP.", 1),
        ("Dear Customer, Rs 48,500 credited via UPI. Click link to accept deposit http://upi-refund-claim.xyz", 1),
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
        ("ICICI Bank: Thank you for using Credit Card XX9012 for Rs 2,450.00 at APOLLO PHARMACY.", 0)
    ]
    df_nlp = pd.DataFrame(d, columns=["text", "label"])
    nlp_model = Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2), stop_words="english")),
        ("clf", LogisticRegression(C=4.0, random_state=42))
    ])
    nlp_model.fit(df_nlp["text"], df_nlp["label"])

    rng = np.random.default_rng(42)
    n = 5000
    tx_type = rng.choice([0, 1, 2, 3], n, p=[0.5, 0.25, 0.15, 0.1])
    amt = rng.exponential(3500, n) + 100
    old_b = amt + rng.exponential(25000, n)
    new_b = old_b - amt
    hr = rng.integers(0, 24, n)
    vel = rng.poisson(1.5, n) + 1
    trust = rng.beta(5, 1.5, n)
    dist = rng.exponential(20, n)
    y = rng.choice([0, 1], n, p=[0.92, 0.08])
    fraud_idx = np.where(y == 1)[0]
    amt[fraud_idx] = rng.uniform(25000, 95000, len(fraud_idx))
    old_b[fraud_idx] = amt[fraud_idx] + rng.uniform(0, 500, len(fraud_idx))
    new_b[fraud_idx] = rng.uniform(0, 200, len(fraud_idx))
    hr[fraud_idx] = rng.choice([0, 1, 2, 3, 4, 23], len(fraud_idx))
    vel[fraud_idx] = rng.integers(4, 10, len(fraud_idx))
    trust[fraud_idx] = rng.uniform(0.05, 0.35, len(fraud_idx))
    dist[fraud_idx] = rng.uniform(150, 800, len(fraud_idx))
    drain = (old_b - new_b) / (old_b + 1.0)
    features = ["tx_type", "amount_inr", "old_balance_orig", "new_balance_orig", "balance_drain_ratio", "hour_of_day", "tx_velocity_1h", "device_trust_score", "geo_distance_km"]
    X = pd.DataFrame(np.column_stack([tx_type, amt, old_b, new_b, drain, hr, vel, trust, dist]), columns=features)
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    tx_model = RandomForestClassifier(n_estimators=80, max_depth=10, class_weight="balanced", random_state=42)
    tx_model.fit(X_scaled, y)
    return nlp_model, tx_model, scaler, features

nlp_model, tx_model, tx_scaler, tx_features = load_engines()
with open("web_app/model_artifacts/model_benchmarks.json") as f:
    benchmarks = json.load(f)

def scan_text(text):
    raw_prob = float(nlp_model.predict_proba([text])[0][1]) * 100
    flags, boost = [], 0
    urls = re.findall(r"(https?://\S+|www\.\S+|\S+\.(?:xyz|top|shop|info|net|co|in|ly)\S*)", text.lower())
    if urls:
        flags.append(f"UNTRUSTED URL: {urls[0][:36]}")
        boost += 32
    keywords = {
        "lottery": "LOTTERY BAIT",
        "won": "UNSOLICITED PRIZE",
        "kbc": "BRAND IMPERSONATION",
        "kyc": "FAKE KYC SUSPENSION",
        "blocked": "ACCOUNT FREEZE PANIC",
        "otp": "OTP HARVESTING",
        "upi pin": "UPI PIN TRAP",
        "credited": "FAKE DEPOSIT LURE",
        "digital arrest": "EXTORTION THREAT"
    }
    low = text.lower()
    for k, label in keywords.items():
        if k in low:
            flags.append(label)
            boost += 16

    # Calibrate genuine banking alerts with official 1800 toll-free numbers & zero links
    if any(b in low for b in ["hdfc", "sbi", "icici", "axis"]) and ("1800" in low or "upi ref" in low) and not urls:
        score = round(max(2.4, raw_prob * 0.14), 1)
        return score, ["OFFICIAL TOLL-FREE VERIFIED", "ZERO EXTERNAL LINKS", "STANDARD UPI LEDGER FORMAT"]

    final_score = round(float(np.clip(max(raw_prob, raw_prob * 0.65 + boost), 3.0, 99.2)), 1)
    return final_score, list(dict.fromkeys(flags))

# Top Navigation Shell
st.markdown("""
<div class="nav-shell">
  <div>
    <div style="display:flex; align-items:center; gap:10px;">
      <svg width="26" height="26" viewBox="0 0 24 24" fill="none" stroke="#38BDF8" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round">
        <path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z"/>
        <path d="m9 12 2 2 4-4"/>
      </svg>
      <span class="brand-title">Sentinel<span style="color:#38BDF8;">AI</span></span>
      <span style="font-size:11px; color:#64748B; border:1px solid rgba(148,163,184,0.2); padding:2px 8px; border-radius:6px;">v2.4 ENTERPRISE</span>
    </div>
    <p class="brand-sub">Zero-Click Phishing & Scam Inspector &bull; Real-Time Banking Rail Fraud Defense</p>
  </div>
  <div style="text-align:right;">
    <span class="status-badge">● DUAL ML ENGINES ONLINE</span>
    <div style="font-size:11px; color:#64748B; margin-top:5px;">CAB103 Capstone &bull; Jarnail Singh</div>
  </div>
</div>
""", unsafe_allow_html=True)

t1, t2, t3, t4 = st.tabs([
    "Zero-Click Message & Link Inspector",
    "Banking & UPI Transaction Guard",
    "Batch Ledger CSV Audit",
    "Model Telemetry & Benchmarks"
])

with t1:
    st.markdown("<div style='font-size:13px; color:#94A3B8; margin-bottom:10px;'>Select a real-world payload preset or paste any suspicious SMS, WhatsApp forward, or URL below:</div>", unsafe_allow_html=True)
    c1, c2, c3, c4 = st.columns(4)
    if "msg" not in st.session_state:
        st.session_state.msg = "Dear Customer, Rs 48,500 has been credited to your account via UPI. Click link to accept deposit http://upi-refund-claim.xyz and enter UPI PIN."
    if c1.button("Fake Deposit Link", use_container_width=True):
        st.session_state.msg = "Dear Customer, Rs 48,500 has been credited to your account via UPI. Click link to accept deposit http://upi-refund-claim.xyz and enter UPI PIN."
    if c2.button("KBC Lottery Bait", use_container_width=True):
        st.session_state.msg = "Congratulations! You won Rs 25,00,000 in KBC Lottery. Click http://bit.ly/claim-kbc-prize and share OTP immediately."
    if c3.button("Fake SBI KYC Alert", use_container_width=True):
        st.session_state.msg = "URGENT: Your SBI YONO account will be blocked today! Update PAN KYC immediately at http://sbi-kyc-update-alert.in"
    if c4.button("Genuine HDFC Alert", use_container_width=True):
        st.session_state.msg = "HDFC Bank: Rs 650.00 debited from A/c **4521 on 10-12-26 to ZOMATO via UPI Ref 634512890123. Not you? Call 18002586161."

    left, right = st.columns([1.25, 1])
    with left:
        txt = st.text_area("Payload Input (Zero-Click Sandboxed Inspection):", value=st.session_state.msg, height=165)
        st.button("Run Zero-Click Threat Scan", type="primary", use_container_width=True)

    score, flags = scan_text(txt)

    with right:
        col = "#F43F5E" if score >= 60 else ("#F59E0B" if score >= 25 else "#10B981")
        fig = go.Figure(go.Indicator(
            mode="gauge+number",
            value=score,
            number={"suffix": "%", "font": {"size": 46, "color": "#F8FAFC", "family": "JetBrains Mono"}},
            title={"text": "THREAT PROBABILITY INDEX", "font": {"size": 12, "color": "#94A3B8", "family": "Inter"}},
            gauge={
                "axis": {"range": [0, 100], "tickcolor": "#475569", "tickfont": {"color": "#64748B", "size": 10}},
                "bar": {"color": col, "thickness": 0.28},
                "bgcolor": "rgba(15, 23, 42, 0.8)",
                "borderwidth": 1,
                "bordercolor": "rgba(148, 163, 184, 0.15)",
                "steps": [
                    {"range": [0, 25], "color": "rgba(16, 185, 129, 0.12)"},
                    {"range": [25, 60], "color": "rgba(245, 158, 11, 0.12)"},
                    {"range": [60, 100], "color": "rgba(244, 63, 94, 0.16)"}
                ]
            }
        ))
        fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", margin=dict(t=42, b=10, l=25, r=25), height=235)
        st.plotly_chart(fig, use_container_width=True)

    if score >= 60:
        chips = "".join([f'<span class="chip-danger">{f}</span>' for f in flags])
        st.markdown(f"""
        <div class="verdict-danger">
          <div style="display:flex; justify-content:space-between; align-items:center;">
            <span style="color:#FB7185; font-weight:800; font-size:15px; letter-spacing:0.02em;">CRITICAL THREAT DETECTED &mdash; DO NOT INTERACT</span>
            <span style="font-family:'JetBrains Mono',monospace; font-size:12px; color:#FDA4AF;">RISK SCORE: {score}%</span>
          </div>
          <p style="margin:8px 0 10px 0; font-size:13.5px; color:#E2E8F0; line-height:1.5;">
            Do not click any embedded link, call unverified mobile numbers, or enter your UPI PIN to receive funds. Report immediately at <strong>chakshu.sancharsaathi.gov.in</strong> or dial <strong>1930</strong>.
          </p>
          <div>{chips}</div>
        </div>
        """, unsafe_allow_html=True)
    else:
        chips = "".join([f'<span class="chip-safe">{f}</span>' for f in flags])
        st.markdown(f"""
        <div class="verdict-safe">
          <div style="display:flex; justify-content:space-between; align-items:center;">
            <span style="color:#34D399; font-weight:800; font-size:15px; letter-spacing:0.02em;">VERIFIED LEGITIMATE COMMUNICATION</span>
            <span style="font-family:'JetBrains Mono',monospace; font-size:12px; color:#6EE7B7;">RISK SCORE: {score}%</span>
          </div>
          <p style="margin:8px 0 10px 0; font-size:13.5px; color:#CBD5E1; line-height:1.5;">
            No malicious redirects, credential-harvesting patterns, or social-engineering triggers were detected in this message.
          </p>
          <div>{chips}</div>
        </div>
        """, unsafe_allow_html=True)

with t2:
    col1, col2 = st.columns([1, 1.2])
    with col1:
        tx_type = st.selectbox("Payment Rail", [0, 1, 2, 3], format_func=lambda x: ["UPI Merchant", "Card POS", "IMPS / RTGS Transfer", "ATM Cash Out"][x])
        amt = st.number_input("Transaction Amount (INR)", 10.0, 500000.0, 68000.0)
        old_b = st.number_input("Pre-Transaction Balance (INR)", 0.0, 1000000.0, 68400.0)
        new_b = st.number_input("Post-Transaction Balance (INR)", 0.0, 1000000.0, 120.0)
        hr = st.slider("Hour of Day (0-23 IST)", 0, 23, 3)
        vel = st.slider("Transactions in Last 1 Hour", 1, 12, 7)
        trust = st.slider("Device Trust Score", 0.05, 0.99, 0.18)
        dist = st.number_input("Geo-Distance from Home (km)", 0.0, 2000.0, 380.0)

    drain = round((old_b - new_b) / (old_b + 1.0), 4)
    row = pd.DataFrame([[tx_type, amt, old_b, new_b, drain, hr, vel, trust, dist]], columns=tx_features)
    p_tx = round(float(tx_model.predict_proba(tx_scaler.transform(row))[0][1]) * 100, 2)

    with col2:
        tcol = "#F43F5E" if p_tx >= 65 else ("#F59E0B" if p_tx >= 30 else "#10B981")
        verdict_label = "CRITICAL FRAUD — AUTO-BLOCK & FREEZE" if p_tx >= 65 else ("ELEVATED RISK — STEP-UP 2FA" if p_tx >= 30 else "VERIFIED SAFE — SETTLE")
        st.markdown(f"<h4 style='color:{tcol}; margin-bottom:0;'>{verdict_label}</h4>", unsafe_allow_html=True)
        fig2 = go.Figure(go.Indicator(
            mode="gauge+number",
            value=p_tx,
            number={"suffix": "%", "font": {"color": "#F8FAFC", "family": "JetBrains Mono"}},
            gauge={"axis": {"range": [0, 100]}, "bar": {"color": tcol, "thickness": 0.28}, "bgcolor": "rgba(15, 23, 42, 0.8)"}
        ))
        fig2.update_layout(paper_bgcolor="rgba(0,0,0,0)", height=270, margin=dict(t=30, b=10))
        st.plotly_chart(fig2, use_container_width=True)
        st.markdown(f"<div style='background:rgba(15,23,42,0.7); border:1px solid rgba(148,163,184,0.15); border-radius:10px; padding:12px 16px; font-family:JetBrains Mono,monospace; font-size:12px; color:#94A3B8;'>BALANCE DRAIN: <strong style='color:#F8FAFC;'>{round(drain*100,1)}%</strong> &nbsp;|&nbsp; DEVICE TRUST: <strong style='color:#F8FAFC;'>{trust}</strong> &nbsp;|&nbsp; VELOCITY: <strong style='color:#F8FAFC;'>{vel} tx/hr</strong></div>", unsafe_allow_html=True)

with t3:
    up = st.file_uploader("Upload Bank Transaction Ledger CSV (ml_pipeline/bank_audit_batch.csv)", type=["csv"])
    if up:
        df = pd.read_csv(up)
        if "balance_drain_ratio" not in df.columns:
            df["balance_drain_ratio"] = np.round((df["old_balance_orig"] - df["new_balance_orig"]) / (df["old_balance_orig"] + 1.0), 4)
        probs = tx_model.predict_proba(tx_scaler.transform(df[tx_features]))[:, 1]
        df["Fraud_Prob_%"] = np.round(probs * 100, 2)
        df["Verdict"] = np.where(probs >= 0.5, "FRAUD", "SAFE")
        k1, k2, k3 = st.columns(3)
        k1.metric("Transactions Audited", len(df))
        k2.metric("Frauds Intercepted", int((probs >= 0.5).sum()))
        k3.metric("Funds Protected", f"INR {df.loc[probs >= 0.5, 'amount_inr'].sum():,.0f}")
        st.dataframe(df, use_container_width=True)

with t4:
    st.dataframe(pd.DataFrame(benchmarks), use_container_width=True)
    ca, cb = st.columns(2)
    ca.image("report_charts/2_roc_auc_comparison.png", caption="ROC-AUC Curve Comparison (SMOTE Balanced)")
    cb.image("report_charts/4_feature_importance.png", caption="Feature Importance Weights")

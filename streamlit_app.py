import re, json, joblib
import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go

st.set_page_config(page_title="SentinelAI Shield", page_icon="SHIELD", layout="wide")

st.markdown("""<style>
.stApp { background: radial-gradient(circle at 80% 0%, #0C1E3E 0%, #040711 55%); color: #F1F5F9; }
.hero { background: linear-gradient(135deg, rgba(14,165,233,0.15), rgba(99,102,241,0.12)); border: 1px solid rgba(56,189,248,0.28); border-radius: 18px; padding: 22px; margin-bottom: 18px; }
.danger-card { background: rgba(244,63,94,0.12); border: 1px solid rgba(244,63,94,0.5); border-radius: 14px; padding: 16px; }
.safe-card { background: rgba(16,185,129,0.12); border: 1px solid rgba(16,185,129,0.45); border-radius: 14px; padding: 16px; }
</style>""", unsafe_allow_html=True)

nlp_model = joblib.load("web_app/model_artifacts/nlp_scam_model.pkl")
tx_model = joblib.load("web_app/model_artifacts/fraud_model.pkl")
tx_scaler = joblib.load("web_app/model_artifacts/scaler.pkl")
tx_features = joblib.load("web_app/model_artifacts/feature_names.pkl")
with open("web_app/model_artifacts/model_benchmarks.json") as f:
    benchmarks = json.load(f)

def scan_text(text):
    prob = float(nlp_model.predict_proba([text])[0][1]) * 100
    flags, boost = [], 0
    urls = re.findall(r"(https?://\S+|www\.\S+|\S+\.(?:xyz|top|shop|info|net|co|in|ly)\S+)", text.lower())
    if urls:
        flags.append(f"Embedded Link Detected: { urls[0][:35] }")
        boost += 25
    keywords = {"lottery": "Fake Lottery Bait", "won": "Unsolicited Prize Claim", "kbc": "KBC Scam Impersonation", "kyc": "Fake KYC Suspension", "blocked": "Account Freeze Panic", "otp": "OTP Theft Attempt", "upi pin": "UPI PIN Harvest Trap", "credited": "Fake Deposit Lure", "digital arrest": "Fake Cyber Arrest Threat"}
    low = text.lower()
    for k, label in keywords.items():
        if k in low:
            flags.append(label)
            boost += 15
    if any(b in low for b in ["hdfc", "sbi", "icici"]) and "1800" in low and not urls:
        boost -= 25
    return round(float(np.clip(max(prob, prob * 0.6 + boost), 2.0, 99.4)), 1), list(dict.fromkeys(flags))

st.markdown(f"""<div class="hero"><h2 style="margin:0;color:white;">Sentinel<span style="color:#38BDF8;">AI</span> Fraud Defense Suite</h2><p style="margin:4px 0 0 0;color:#94A3B8;font-size:13px;">Zero-Click Scam Message & Phishing Link Inspector + Real-Time Banking Transaction Guard</p></div>""", unsafe_allow_html=True)

t1, t2, t3, t4 = st.tabs(["Scam Message & Link Inspector", "Banking Transaction Guard", "Bank CSV Audit", "ML Benchmarks"])

with t1:
    c1, c2, c3, c4 = st.columns(4)
    if "msg" not in st.session_state:
        st.session_state.msg = "Dear Customer, Rs 48,500 has been credited to your account via UPI. Click link to accept deposit http://upi-refund-claim.xyz and enter UPI PIN."
    if c1.button("Fake Deposit Link", use_container_width=True):
        st.session_state.msg = "Dear Customer, Rs 48,500 has been credited to your account via UPI. Click link to accept deposit http://upi-refund-claim.xyz and enter UPI PIN."
    if c2.button("KBC Lottery Scam", use_container_width=True):
        st.session_state.msg = "Congratulations! You won Rs 25,00,000 in KBC Lottery. Click http://bit.ly/claim-kbc-prize and share OTP immediately."
    if c3.button("Fake SBI KYC Block", use_container_width=True):
        st.session_state.msg = "URGENT: Your SBI YONO account will be blocked today! Update PAN KYC immediately at http://sbi-kyc-update-alert.in"
    if c4.button("Genuine HDFC Alert", use_container_width=True):
        st.session_state.msg = "HDFC Bank: Rs 650.00 debited from A/c **4521 on 10-12-26 to ZOMATO via UPI Ref 634512890123. Not you? Call 18002586161."
    left, right = st.columns([1.2, 1])
    with left:
        txt = st.text_area("Paste suspicious SMS, WhatsApp forward, or URL (Zero-Click Safe Scan):", value=st.session_state.msg, height=160)
        st.button("Scan Payload Safely", type="primary", use_container_width=True)
    score, flags = scan_text(txt)
    with right:
        col = "#F43F5E" if score >= 60 else ("#F59E0B" if score >= 30 else "#10B981")
        fig = go.Figure(go.Indicator(mode="gauge+number", value=score, number={"suffix": "%", "font": {"color": "white"}}, title={"text": "Scam / Phishing Risk", "font": {"size": 14, "color": "#94A3B8"}}, gauge={"axis": {"range": [0, 100]}, "bar": {"color": col}, "bgcolor": "#0F172A"}))
        fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", margin=dict(t=35, b=10, l=20, r=20), height=220)
        st.plotly_chart(fig, use_container_width=True)
    if score >= 60:
        st.markdown(f"""<div class="danger-card"><h4 style="color:#FB7185;margin:0 0 6px 0;">CRITICAL SCAM DETECTED ({score}% Risk)</h4><p style="margin:0;font-size:13px;">Do NOT open links or enter UPI PIN. Flags: <b>{', '.join(flags)}</b></p></div>""", unsafe_allow_html=True)
    else:
        st.markdown(f"""<div class="safe-card"><h4 style="color:#34D399;margin:0 0 6px 0;">GENUINE ALERT ({score}% Risk)</h4><p style="margin:0;font-size:13px;">No phishing URLs or scam triggers detected.</p></div>""", unsafe_allow_html=True)

with t2:
    col1, col2 = st.columns([1, 1.2])
    with col1:
        tx_type = st.selectbox("Channel", [0, 1, 2, 3], format_func=lambda x: ["UPI Merchant", "Card POS", "IMPS Transfer", "ATM Cash Out"][x])
        amt = st.number_input("Amount (INR)", 10.0, 500000.0, 68000.0)
        old_b = st.number_input("Pre-Tx Balance (INR)", 0.0, 1000000.0, 68400.0)
        new_b = st.number_input("Post-Tx Balance (INR)", 0.0, 1000000.0, 120.0)
        hr = st.slider("Hour (0-23 IST)", 0, 23, 3)
        vel = st.slider("Velocity (tx/hr)", 1, 12, 7)
        trust = st.slider("Device Trust", 0.05, 0.99, 0.18)
        dist = st.number_input("Distance (km)", 0.0, 2000.0, 380.0)
    drain = round((old_b - new_b) / (old_b + 1.0), 4)
    row = pd.DataFrame([[tx_type, amt, old_b, new_b, drain, hr, vel, trust, dist]], columns=tx_features)
    p_tx = round(float(tx_model.predict_proba(tx_scaler.transform(row))[0][1]) * 100, 2)
    with col2:
        tcol = "#F43F5E" if p_tx >= 65 else ("#F59E0B" if p_tx >= 30 else "#10B981")
        st.subheader("CRITICAL FRAUD - BLOCK" if p_tx >= 65 else "VERIFIED SAFE")
        fig2 = go.Figure(go.Indicator(mode="gauge+number", value=p_tx, number={"suffix": "%", "font": {"color": "white"}}, gauge={"axis": {"range": [0, 100]}, "bar": {"color": tcol}, "bgcolor": "#0F172A"}))
        fig2.update_layout(paper_bgcolor="rgba(0,0,0,0)", height=260)
        st.plotly_chart(fig2, use_container_width=True)

with t3:
    up = st.file_uploader("Upload Bank CSV (ml_pipeline/bank_audit_batch.csv)", type=["csv"])
    if up:
        df = pd.read_csv(up)
        if "balance_drain_ratio" not in df.columns:
            df["balance_drain_ratio"] = np.round((df["old_balance_orig"] - df["new_balance_orig"]) / (df["old_balance_orig"] + 1.0), 4)
        probs = tx_model.predict_proba(tx_scaler.transform(df[tx_features ]))[:, 1]
        df["Fraud_Prob_%"] = np.round(probs * 100, 2)
        df["Verdict"] = np.where(probs >= 0.5, "FRAUD", "SAFE")
        st.dataframe(df, use_container_width=True)

with t4:
    st.dataframe(pd.DataFrame(benchmarks), use_container_width=True)
    ca, cb = st.columns(2)
    ca.image("report_charts/2_roc_auc_comparison.png")
    cb.image("report_charts/4_feature_importance.png")

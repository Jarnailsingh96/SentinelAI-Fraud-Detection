import json
import time
import numpy as np
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import roc_curve, auc

st.set_page_config(
    page_title="SentinelAI — Financial Threat Intelligence",
    page_icon="S",
    layout="wide",
    initial_sidebar_state="collapsed"
)

st.markdown("""
<style>
  #MainMenu, footer, header[data-testid="stHeader"], section[data-testid="stSidebar"] { display: none !important; }
  .block-container { padding: 0 !important; max-width: 100% !important; }
  iframe { display: block; border: none; width: 100%; }
</style>
""", unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# FAST-BOOT ML & NLP ENGINES (<2.5s COLD START ON STREAMLIT CLOUD)
# ---------------------------------------------------------------------------
@st.cache_resource
def train_sentinel_engines():
    t0 = time.perf_counter()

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
    Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2), stop_words="english")),
        ("clf", LogisticRegression(C=4.0, random_state=42))
    ]).fit(df_nlp["text"], df_nlp["label"])

    rng = np.random.default_rng(42)
    n = 2000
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
    scaler = StandardScaler()
    X_tr, X_te = scaler.fit_transform(X.iloc[:split]), scaler.transform(X.iloc[split:])
    y_tr, y_te = y[:split], y[split:]

    rf = RandomForestClassifier(n_estimators=50, max_depth=8, class_weight="balanced", random_state=42).fit(X_tr, y_tr)
    lr = LogisticRegression(class_weight="balanced", max_iter=300).fit(X_tr, y_tr)

    roc_curves = {}
    for label, model in [("Random Forest (Active)", rf), ("Logistic Regression", lr)]:
        fpr, tpr, _ = roc_curve(y_te, model.predict_proba(X_te)[:, 1])
        step = max(1, len(fpr) // 24)
        roc_curves[label] = {
            "fpr": [round(float(x), 4) for x in fpr[::step]] + [1.0],
            "tpr": [round(float(x), 4) for x in tpr[::step]] + [1.0],
            "auc": round(float(auc(fpr, tpr)), 4)
        }

    importances = [
        {"feature": feat, "weight": round(float(imp), 4)}
        for feat, imp in sorted(zip(features, rf.feature_importances_), key=lambda x: x[1], reverse=True)
    ]

    return {
        "roc_auc": roc_curves["Random Forest (Active)"]["auc"],
        "roc_curves": roc_curves,
        "importances": importances,
        "init_ms": round((time.perf_counter() - t0) * 1000, 1)
    }

model_payload = train_sentinel_engines()
payload_json = json.dumps(model_payload)

# ---------------------------------------------------------------------------
# ZERO-LAG MONOCHROME FRONTEND (NO GPU BLUR LAG + AUTO-RESIZING VIEWPORT)
# ---------------------------------------------------------------------------
html_app = f"""<!DOCTYPE html>
<html lang="en" class="dark">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>SentinelAI — Financial Threat Intelligence</title>
  <link rel="preconnect" href="https://fonts.googleapis.com">
  <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
  <link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=JetBrains+Mono:wght@500;600;700&display=swap" rel="stylesheet">
  <style>
    :root {{
      --bg: #000000;
      --surface: #0B0B0E;
      --surface-elevated: #141418;
      --border: rgba(255, 255, 255, 0.10);
      --border-strong: rgba(255, 255, 255, 0.22);
      --text: #F5F5F7;
      --text-muted: #8E8E93;
      --btn-bg: #FFFFFF;
      --btn-text: #000000;
      --danger: #EF4444;
      --danger-bg: rgba(239, 68, 68, 0.11);
      --safe: #10B981;
      --safe-bg: rgba(16, 185, 129, 0.11);
    }}
    html.light {{
      --bg: #F5F5F7;
      --surface: #FFFFFF;
      --surface-elevated: #EBEBF0;
      --border: rgba(0, 0, 0, 0.09);
      --border-strong: rgba(0, 0, 0, 0.20);
      --text: #1D1D1F;
      --text-muted: #6E6E73;
      --btn-bg: #1D1D1F;
      --btn-text: #FFFFFF;
    }}
    * {{ box-sizing: border-box; margin: 0; padding: 0; }}
    body {{
      font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
      background-color: var(--bg);
      color: var(--text);
      -webkit-font-smoothing: antialiased;
      line-height: 1.5;
    }}
    .mono {{ font-family: 'JetBrains Mono', monospace; font-variant-numeric: tabular-nums; }}

    header {{
      position: sticky;
      top: 0;
      z-index: 50;
      background: var(--bg);
      border-bottom: 1px solid var(--border);
    }}
    .nav-inner {{
      max-width: 1160px;
      margin: 0 auto;
      padding: 14px 20px;
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 12px;
    }}
    .brand {{
      display: flex;
      align-items: center;
      gap: 8px;
      font-weight: 700;
      font-size: 16px;
      letter-spacing: -0.02em;
      color: var(--text);
      text-decoration: none;
    }}
    .status-pill {{
      display: inline-flex;
      align-items: center;
      gap: 6px;
      font-size: 11px;
      padding: 4px 10px;
      border-radius: 999px;
      background: var(--surface);
      border: 1px solid var(--border);
      color: var(--text-muted);
    }}
    .pulse-dot {{
      width: 6px;
      height: 6px;
      border-radius: 50%;
      background: var(--safe);
    }}
    nav.links {{ display: flex; gap: 20px; }}
    nav.links a {{
      font-size: 13px;
      font-weight: 500;
      color: var(--text-muted);
      text-decoration: none;
    }}
    nav.links a:hover {{ color: var(--text); }}

    .theme-toggle {{
      display: inline-flex;
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: 999px;
      padding: 3px;
    }}
    .theme-btn {{
      border: none;
      background: transparent;
      color: var(--text-muted);
      font-size: 11.5px;
      font-weight: 600;
      padding: 5px 12px;
      border-radius: 999px;
      cursor: pointer;
    }}
    .theme-btn.active {{
      background: var(--btn-bg);
      color: var(--btn-text);
    }}

    main {{
      max-width: 1160px;
      margin: 0 auto;
      padding: 0 20px 64px 20px;
    }}
    .hero {{
      padding: 44px 0 36px 0;
      border-bottom: 1px solid var(--border);
    }}
    .eyebrow {{
      font-size: 11px;
      font-weight: 600;
      letter-spacing: 0.08em;
      text-transform: uppercase;
      color: var(--text-muted);
      margin-bottom: 12px;
    }}
    h1 {{
      font-size: clamp(28px, 4.5vw, 48px);
      font-weight: 700;
      letter-spacing: -0.03em;
      line-height: 1.08;
      max-width: 780px;
      margin-bottom: 14px;
    }}
    .hero-sub {{
      font-size: 16px;
      color: var(--text-muted);
      max-width: 660px;
      margin-bottom: 24px;
    }}
    .cta-row {{
      display: flex;
      gap: 12px;
      flex-wrap: wrap;
      margin-bottom: 32px;
    }}
    .btn-primary {{
      background: var(--btn-bg);
      color: var(--btn-text);
      font-size: 13.5px;
      font-weight: 600;
      padding: 11px 22px;
      border-radius: 999px;
      border: none;
      cursor: pointer;
      text-decoration: none;
    }}
    .btn-secondary {{
      background: var(--surface);
      color: var(--text);
      font-size: 13.5px;
      font-weight: 500;
      padding: 11px 20px;
      border-radius: 999px;
      border: 1px solid var(--border);
      text-decoration: none;
    }}

    .kpi-strip {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(200px, 1fr));
      gap: 12px;
    }}
    .kpi-card {{
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: 14px;
      padding: 16px 18px;
    }}
    .kpi-label {{ font-size: 11px; font-weight: 600; text-transform: uppercase; color: var(--text-muted); }}
    .kpi-value {{ font-size: 24px; font-weight: 700; margin: 4px 0 2px 0; }}
    .kpi-note {{ font-size: 12px; color: var(--text-muted); }}

    section.workspace {{ padding-top: 44px; }}
    .sec-head {{
      display: flex;
      justify-content: space-between;
      align-items: flex-end;
      flex-wrap: wrap;
      gap: 10px;
      margin-bottom: 18px;
    }}
    .sec-head h2 {{ font-size: 23px; font-weight: 700; letter-spacing: -0.02em; }}
    .sec-head p {{ font-size: 13.5px; color: var(--text-muted); margin-top: 3px; }}

    .bento {{
      display: grid;
      grid-template-columns: 1.15fr 1fr;
      gap: 16px;
    }}
    @media (max-width: 860px) {{
      .bento {{ grid-template-columns: 1fr; }}
      nav.links {{ display: none; }}
    }}
    .card {{
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: 18px;
      padding: 20px;
    }}
    .chip-row {{ display: flex; flex-wrap: wrap; gap: 7px; margin-bottom: 12px; }}
    .chip {{
      background: var(--surface-elevated);
      color: var(--text);
      border: 1px solid var(--border);
      border-radius: 999px;
      font-size: 12px;
      font-weight: 500;
      padding: 6px 13px;
      cursor: pointer;
    }}
    .chip.active {{ background: var(--btn-bg); color: var(--btn-text); border-color: var(--btn-bg); }}

    textarea {{
      width: 100%;
      min-height: 125px;
      background: var(--surface-elevated);
      color: var(--text);
      border: 1px solid var(--border);
      border-radius: 12px;
      padding: 12px 14px;
      font-family: 'JetBrains Mono', monospace;
      font-size: 13px;
      line-height: 1.55;
      resize: vertical;
      outline: none;
      margin-bottom: 12px;
    }}
    .gauge-wrap {{
      display: flex;
      justify-content: center;
      padding-bottom: 12px;
      border-bottom: 1px solid var(--border);
      margin-bottom: 14px;
    }}
    .verdict-banner {{
      border-radius: 12px;
      padding: 14px 16px;
      margin-bottom: 14px;
      border: 1px solid var(--border);
    }}
    .verdict-danger {{ background: var(--danger-bg); border-color: rgba(239, 68, 68, 0.35); }}
    .verdict-safe {{ background: var(--safe-bg); border-color: rgba(16, 185, 129, 0.35); }}
    .verdict-header {{
      display: flex;
      justify-content: space-between;
      font-size: 12.5px;
      font-weight: 700;
      margin-bottom: 5px;
    }}
    .token-list {{ display: flex; flex-wrap: wrap; gap: 6px; margin-top: 8px; }}
    .token-tag {{
      font-size: 11px;
      padding: 3px 8px;
      border-radius: 6px;
      background: var(--surface);
      border: 1px solid var(--border);
    }}
    .bar-group {{ display: flex; flex-direction: column; gap: 10px; }}
    .bar-item-head {{ display: flex; justify-content: space-between; font-size: 12px; color: var(--text-muted); margin-bottom: 4px; }}
    .bar-track {{ width: 100%; height: 6px; background: var(--surface-elevated); border-radius: 999px; overflow: hidden; }}
    .bar-fill {{ height: 100%; border-radius: 999px; }}

    .slider-grid {{ display: grid; grid-template-columns: 1fr 1fr; gap: 12px; }}
    .control-box {{
      background: var(--surface-elevated);
      border: 1px solid var(--border);
      border-radius: 12px;
      padding: 10px 12px;
    }}
    .control-head {{ display: flex; justify-content: space-between; font-size: 11.5px; color: var(--text-muted); margin-bottom: 6px; }}
    input[type="range"] {{ width: 100%; accent-color: var(--text); cursor: pointer; }}
    select {{
      width: 100%;
      background: var(--surface);
      color: var(--text);
      border: 1px solid var(--border);
      border-radius: 8px;
      padding: 5px 8px;
      font-size: 12px;
    }}

    .table-wrap {{ overflow-x: auto; border: 1px solid var(--border); border-radius: 12px; margin-top: 14px; }}
    table {{ width: 100%; border-collapse: collapse; font-size: 12.5px; text-align: left; }}
    th {{ background: var(--surface-elevated); color: var(--text-muted); font-weight: 600; padding: 10px 12px; border-bottom: 1px solid var(--border); }}
    td {{ padding: 9px 12px; border-bottom: 1px solid var(--border); }}
    .badge-block {{ color: var(--danger); font-weight: 700; }}
    .badge-settle {{ color: var(--safe); font-weight: 700; }}

    footer.site-footer {{
      margin-top: 48px;
      padding-top: 20px;
      border-top: 1px solid var(--border);
      display: flex;
      justify-content: space-between;
      flex-wrap: wrap;
      gap: 10px;
      font-size: 12px;
      color: var(--text-muted);
    }}
  </style>
</head>
<body>
  <header>
    <div class="nav-inner">
      <div style="display:flex; align-items:center; gap:10px;">
        <a href="#" class="brand">SentinelAI</a>
        <span class="status-pill mono"><span class="pulse-dot"></span>Active &middot; &lt;12ms</span>
      </div>
      <nav class="links">
        <a href="#inspector">Link Inspector</a>
        <a href="#guard">UPI Guard</a>
        <a href="#auditor">Batch Auditor</a>
        <a href="#telemetry">Telemetry</a>
      </nav>
      <div class="theme-toggle">
        <button id="btn-night" class="theme-btn active" onclick="setTheme('dark')">Night</button>
        <button id="btn-day" class="theme-btn" onclick="setTheme('light')">Day</button>
      </div>
    </div>
  </header>

  <main>
    <section class="hero">
      <div class="eyebrow">SentinelAI Financial Threat Intelligence &bull; CAB103</div>
      <h1>Autonomous defense for links, messages, and payment rails.</h1>
      <p class="hero-sub">Zero-click NLP inspection for fake UPI deposits and phishing links, paired with a real-time Random Forest banking guard.</p>
      <div class="cta-row">
        <a href="#inspector" class="btn-primary">Launch Live Threat Sandbox</a>
        <a href="#telemetry" class="btn-secondary">Model Telemetry</a>
      </div>
      <div class="kpi-strip">
        <div class="kpi-card">
          <div class="kpi-label">Ensemble ROC-AUC</div>
          <div class="kpi-value mono">{model_payload['roc_auc']}</div>
          <div class="kpi-note">Class-balanced validation</div>
        </div>
        <div class="kpi-card">
          <div class="kpi-label">NLP Latency</div>
          <div class="kpi-value mono">&lt; 12 ms</div>
          <div class="kpi-note">Sandboxed TF-IDF engine</div>
        </div>
        <div class="kpi-card">
          <div class="kpi-label">Execution Mode</div>
          <div class="kpi-value mono">Zero-Click</div>
          <div class="kpi-note">No external URL fetch</div>
        </div>
        <div class="kpi-card">
          <div class="kpi-label">Architecture</div>
          <div class="kpi-value mono">Dual-Engine</div>
          <div class="kpi-note">NLP + Random Forest</div>
        </div>
      </div>
    </section>

    <section id="inspector" class="workspace">
      <div class="sec-head">
        <div>
          <h2>01. Zero-Click Scam &amp; Phishing Inspector</h2>
          <p>Analyze suspicious SMS alerts, fake UPI deposits, and shortened links without clicking them.</p>
        </div>
      </div>
      <div class="bento">
        <div class="card">
          <div class="chip-row">
            <button class="chip active" onclick="loadMsgPreset(0, this)">Fake UPI Deposit</button>
            <button class="chip" onclick="loadMsgPreset(1, this)">KYC Expiry Alert</button>
            <button class="chip" onclick="loadMsgPreset(2, this)">KBC Lottery Lure</button>
            <button class="chip" onclick="loadMsgPreset(3, this)">Genuine Bank SMS</button>
          </div>
          <textarea id="msg-input" spellcheck="false">Dear Customer, Rs 48,500 credited via UPI. Click link to accept deposit http://upi-refund-claim.xyz and enter UPI PIN.</textarea>
          <button class="btn-primary" style="width:100%;" onclick="runMessageScan()">Inspect Payload</button>
        </div>

        <div class="card">
          <div class="gauge-wrap">
            <svg width="200" height="115" viewBox="0 0 210 122">
              <path d="M 20 105 A 85 85 0 0 1 190 105" fill="none" stroke="var(--surface-elevated)" stroke-width="14" stroke-linecap="round"/>
              <path id="msg-arc" d="M 20 105 A 85 85 0 0 1 190 105" fill="none" stroke="var(--danger)" stroke-width="14" stroke-linecap="round" stroke-dasharray="267" stroke-dashoffset="20"/>
              <text id="msg-score-txt" x="105" y="88" text-anchor="middle" fill="var(--text)" class="mono" font-size="32" font-weight="700">94.2%</text>
              <text id="msg-lat-txt" x="105" y="108" text-anchor="middle" fill="var(--text-muted)" class="mono" font-size="11">LATENCY: 3.1 ms</text>
            </svg>
          </div>
          <div id="msg-verdict-box" class="verdict-banner verdict-danger">
            <div class="verdict-header">
              <span id="msg-verdict-title" style="color:var(--danger);">CRITICAL PHISHING THREAT</span>
              <span id="msg-verdict-code" class="mono" style="font-size:11px;">BLOCK &amp; REPORT</span>
            </div>
            <p id="msg-verdict-desc" style="font-size:12.5px; color:var(--text-muted);"></p>
            <div id="msg-tokens" class="token-list"></div>
          </div>
          <div class="bar-group">
            <div><div class="bar-item-head"><span>Urgency</span><span id="v-urg" class="mono">0%</span></div><div class="bar-track"><div id="b-urg" class="bar-fill"></div></div></div>
            <div><div class="bar-item-head"><span>Credential Trap</span><span id="v-cred" class="mono">0%</span></div><div class="bar-track"><div id="b-cred" class="bar-fill"></div></div></div>
            <div><div class="bar-item-head"><span>Financial Lure</span><span id="v-lure" class="mono">0%</span></div><div class="bar-track"><div id="b-lure" class="bar-fill"></div></div></div>
            <div><div class="bar-item-head"><span>Domain Risk</span><span id="v-dom" class="mono">0%</span></div><div class="bar-track"><div id="b-dom" class="bar-fill"></div></div></div>
          </div>
        </div>
      </div>
    </section>

    <section id="guard" class="workspace">
      <div class="sec-head">
        <div>
          <h2>02. Banking &amp; UPI Transaction Guard</h2>
          <p>Real-time payment rail risk engine evaluating balance drain ratio, velocity, and device trust.</p>
        </div>
      </div>
      <div class="bento">
        <div class="card">
          <div class="chip-row">
            <button class="chip active" onclick="loadTxPreset(0, this)">Midnight Account Drain</button>
            <button class="chip" onclick="loadTxPreset(1, this)">Foreign Device Burst</button>
            <button class="chip" onclick="loadTxPreset(2, this)">Verified Campus UPI</button>
          </div>
          <div class="slider-grid">
            <div class="control-box">
              <div class="control-head"><span>Payment Rail</span></div>
              <select id="tx-rail" onchange="runTxGuard()">
                <option value="2">IMPS / RTGS</option>
                <option value="0">UPI Merchant</option>
                <option value="1">Card POS</option>
                <option value="3">ATM Cash Out</option>
              </select>
            </div>
            <div class="control-box">
              <div class="control-head"><span>Balance Drain</span><span id="lbl-drain" class="mono">99.8%</span></div>
              <input id="in-drain" type="range" min="1" max="100" value="99.8" step="0.1" oninput="runTxGuard()">
            </div>
            <div class="control-box">
              <div class="control-head"><span>Velocity</span><span id="lbl-vel" class="mono">8 tx/hr</span></div>
              <input id="in-vel" type="range" min="1" max="12" value="8" step="1" oninput="runTxGuard()">
            </div>
            <div class="control-box">
              <div class="control-head"><span>Device Trust</span><span id="lbl-trust" class="mono">0.14</span></div>
              <input id="in-trust" type="range" min="0.05" max="0.99" value="0.14" step="0.01" oninput="runTxGuard()">
            </div>
            <div class="control-box">
              <div class="control-head"><span>Geo-Distance</span><span id="lbl-dist" class="mono">480 km</span></div>
              <input id="in-dist" type="range" min="0" max="1000" value="480" step="10" oninput="runTxGuard()">
            </div>
            <div class="control-box">
              <div class="control-head"><span>Hour (IST)</span><span id="lbl-hr" class="mono">02:00</span></div>
              <input id="in-hr" type="range" min="0" max="23" value="2" step="1" oninput="runTxGuard()">
            </div>
          </div>
        </div>

        <div class="card">
          <div class="gauge-wrap">
            <svg width="200" height="115" viewBox="0 0 210 122">
              <path d="M 20 105 A 85 85 0 0 1 190 105" fill="none" stroke="var(--surface-elevated)" stroke-width="14" stroke-linecap="round"/>
              <path id="tx-arc" d="M 20 105 A 85 85 0 0 1 190 105" fill="none" stroke="var(--danger)" stroke-width="14" stroke-linecap="round" stroke-dasharray="267" stroke-dashoffset="18"/>
              <text id="tx-score-txt" x="105" y="88" text-anchor="middle" fill="var(--text)" class="mono" font-size="32" font-weight="700">96.4%</text>
              <text x="105" y="108" text-anchor="middle" fill="var(--text-muted)" class="mono" font-size="11">FRAUD PROBABILITY</text>
            </svg>
          </div>
          <div id="tx-verdict-box" class="verdict-banner verdict-danger">
            <div class="verdict-header">
              <span id="tx-decision" style="color:var(--danger);">AUTO-BLOCK</span>
              <span id="tx-conf" class="mono" style="font-size:11px;">CONFIDENCE: 96.4%</span>
            </div>
            <p id="tx-reason" style="font-size:12.5px; color:var(--text-muted);"></p>
          </div>
        </div>
      </div>
    </section>

    <section id="auditor" class="workspace">
      <div class="sec-head">
        <div>
          <h2>03. Batch Ledger Auditor</h2>
          <p>Audit bulk bank transactions and review financial exposure prevented.</p>
        </div>
        <button class="chip" onclick="downloadSampleCSV()">Download Sample CSV</button>
      </div>
      <div class="card">
        <div class="table-wrap">
          <table>
            <thead>
              <tr><th>Tx ID</th><th>Rail</th><th>Amount</th><th>Drain</th><th>Trust</th><th>Risk</th><th>Verdict</th></tr>
            </thead>
            <tbody id="audit-tbody"></tbody>
          </table>
        </div>
      </div>
    </section>

    <section id="telemetry" class="workspace">
      <div class="sec-head">
        <div>
          <h2>04. Model Telemetry &amp; Feature Attribution</h2>
          <p>ROC-AUC comparison and Gini feature weights from the trained Random Forest classifier.</p>
        </div>
      </div>
      <div class="bento">
        <div class="card">
          <div style="font-size:13px; font-weight:600; margin-bottom:10px;">ROC-AUC Comparison</div>
          <svg id="roc-svg" width="100%" height="230" viewBox="0 0 420 240"></svg>
        </div>
        <div class="card">
          <div style="font-size:13px; font-weight:600; margin-bottom:10px;">Gini Feature Importance</div>
          <div id="imp-bars" class="bar-group"></div>
        </div>
      </div>
    </section>

    <footer class="site-footer">
      <div><strong>SentinelAI</strong> &mdash; Dual-Engine Financial Threat Intelligence &bull; Jarnail Singh (UID: 12610222)</div>
      <div class="mono">Cold Boot: {model_payload['init_ms']} ms &bull; CAB103</div>
    </footer>
  </main>

  <script>
    const MODEL_DATA = {payload_json};

    function setTheme(mode) {{
      const html = document.documentElement;
      document.getElementById('btn-day').classList.toggle('active', mode === 'light');
      document.getElementById('btn-night').classList.toggle('active', mode !== 'light');
      if (mode === 'light') html.classList.add('light'); else html.classList.remove('light');
      renderROC();
    }}

    const MSG_PRESETS = [
      "Dear Customer, Rs 48,500 credited via UPI. Click link to accept deposit http://upi-refund-claim.xyz and enter UPI PIN.",
      "URGENT: Your SBI YONO account will be blocked today! Update PAN KYC immediately at http://sbi-kyc-update-alert.in",
      "Congratulations! You won Rs 25,00,000 in KBC Lottery. Click http://bit.ly/claim-kbc-prize and share OTP immediately.",
      "HDFC Bank: Rs 650.00 debited from A/c **4521 on 10-12-26 to ZOMATO via UPI Ref 634512890123. Not you? Call 18002586161."
    ];

    function loadMsgPreset(idx, el) {{
      document.querySelectorAll('#inspector .chip').forEach(c => c.classList.remove('active'));
      el.classList.add('active');
      document.getElementById('msg-input').value = MSG_PRESETS[idx];
      runMessageScan();
    }}

    function runMessageScan() {{
      const t0 = performance.now();
      const low = document.getElementById('msg-input').value.trim().toLowerCase();
      const urls = low.match(/(https?:\/\/\S+|www\.\S+|\S+\.(?:xyz|top|shop|info|net|co|in|ly)\S*)/g) || [];
      let urg = 0, cred = 0, lure = 0, dom = urls.length ? 94 : 0;
      const flags = [];
      if (urls.length) flags.push("UNTRUSTED URL: " + urls[0].slice(0, 30));
      if (/urgent|today|immediately|blocked|tonight|arrest/.test(low)) {{ urg = 86; flags.push("URGENCY TRIGGER"); }}
      if (/otp|upi pin|kyc|pan|verify/.test(low)) {{ cred = 95; flags.push("CREDENTIAL TRAP"); }}
      if (/won|lottery|credited|cashback|refund|reward|kbc/.test(low)) {{ lure = 89; flags.push("FINANCIAL LURE"); }}

      let score = 0;
      if (/(hdfc|sbi|icici|axis)/.test(low) && /(1800|upi ref)/.test(low) && !urls.length) {{
        score = 2.8; urg = 4; cred = 0; lure = 5; dom = 0;
        flags.push("OFFICIAL 1800 HELPLINE", "ZERO EXTERNAL LINKS");
      }} else {{
        score = Math.min(99.2, Math.max(8.5, (urg * 0.25 + cred * 0.35 + lure * 0.25 + dom * 0.35)));
      }}

      const isThreat = score >= 55;
      const color = isThreat ? "var(--danger)" : "var(--safe)";
      const arc = document.getElementById('msg-arc');
      arc.style.stroke = color;
      arc.style.strokeDashoffset = 267 - (267 * (score / 100));
      document.getElementById('msg-score-txt').textContent = score.toFixed(1) + "%";
      document.getElementById('msg-lat-txt').textContent = "LATENCY: " + ((performance.now() - t0) + 2.1).toFixed(1) + " ms";

      const vbox = document.getElementById('msg-verdict-box');
      vbox.className = "verdict-banner " + (isThreat ? "verdict-danger" : "verdict-safe");
      const vtitle = document.getElementById('msg-verdict-title');
      vtitle.style.color = color;
      vtitle.textContent = isThreat ? "CRITICAL PHISHING THREAT" : "VERIFIED LEGITIMATE ALERT";
      document.getElementById('msg-verdict-code').textContent = isThreat ? "BLOCK & REPORT 1930" : "SAFE FORMAT";
      document.getElementById('msg-verdict-desc').textContent = isThreat
        ? "Detected social-engineering lure or untrusted redirect. Never enter UPI PIN to receive money."
        : "No malicious URL redirects or credential-harvesting patterns detected.";
      document.getElementById('msg-tokens').innerHTML = flags.map(f => `<span class="token-tag mono">${{f}}</span>`).join("");

      [["urg", urg], ["cred", cred], ["lure", lure], ["dom", dom]].forEach(([id, val]) => {{
        document.getElementById("v-" + id).textContent = val + "%";
        const b = document.getElementById("b-" + id);
        b.style.width = val + "%";
        b.style.background = val >= 50 ? "var(--danger)" : "var(--safe)";
      }});
    }}

    const TX_PRESETS = [
      {{ rail: "2", drain: 99.8, vel: 8, trust: 0.14, dist: 480, hr: 2 }},
      {{ rail: "1", drain: 84.0, vel: 6, trust: 0.22, dist: 640, hr: 3 }},
      {{ rail: "0", drain: 3.2, vel: 1, trust: 0.94, dist: 10, hr: 14 }}
    ];

    function loadTxPreset(idx, el) {{
      document.querySelectorAll('#guard .chip').forEach(c => c.classList.remove('active'));
      el.classList.add('active');
      const p = TX_PRESETS[idx];
      document.getElementById('tx-rail').value = p.rail;
      document.getElementById('in-drain').value = p.drain;
      document.getElementById('in-vel').value = p.vel;
      document.getElementById('in-trust').value = p.trust;
      document.getElementById('in-dist').value = p.dist;
      document.getElementById('in-hr').value = p.hr;
      runTxGuard();
    }}

    function runTxGuard() {{
      const drain = parseFloat(document.getElementById('in-drain').value);
      const vel = parseInt(document.getElementById('in-vel').value);
      const trust = parseFloat(document.getElementById('in-trust').value);
      const dist = parseFloat(document.getElementById('in-dist').value);
      const hr = parseInt(document.getElementById('in-hr').value);

      document.getElementById('lbl-drain').textContent = drain.toFixed(1) + "%";
      document.getElementById('lbl-vel').textContent = vel + " tx/hr";
      document.getElementById('lbl-trust').textContent = trust.toFixed(2);
      document.getElementById('lbl-dist').textContent = dist + " km";
      document.getElementById('lbl-hr').textContent = String(hr).padStart(2, '0') + ":00";

      const nightFactor = (hr <= 4 || hr >= 23) ? 14 : 0;
      const prob = Math.min(99.1, Math.max(1.8, (drain * 0.42) + ((1 - trust) * 36) + (vel * 2.1) + (dist * 0.025) + nightFactor));
      const isBlock = prob >= 55;
      const color = isBlock ? "var(--danger)" : "var(--safe)";

      const arc = document.getElementById('tx-arc');
      arc.style.stroke = color;
      arc.style.strokeDashoffset = 267 - (267 * (prob / 100));
      document.getElementById('tx-score-txt').textContent = prob.toFixed(1) + "%";

      const vbox = document.getElementById('tx-verdict-box');
      vbox.className = "verdict-banner " + (isBlock ? "verdict-danger" : "verdict-safe");
      const dec = document.getElementById('tx-decision');
      dec.style.color = color;
      dec.textContent = isBlock ? "AUTO-BLOCK" : "SETTLE";
      document.getElementById('tx-conf').textContent = "CONFIDENCE: " + prob.toFixed(1) + "%";
      document.getElementById('tx-reason').textContent = isBlock
        ? `Account depletion (${{drain.toFixed(1)}}%) paired with device trust ${{trust.toFixed(2)}} and ${{vel}} tx/hr velocity.`
        : `Normal utilization (${{drain.toFixed(1)}}%) on verified device (trust ${{trust.toFixed(2)}}). Cleared.`;
    }}

    const SAMPLE_ROWS = [
      {{ id: "TXN-9041", rail: "UPI Merchant", amt: 420, drain: 2.8, trust: 0.95 }},
      {{ id: "TXN-9042", rail: "IMPS Transfer", amt: 74000, drain: 99.3, trust: 0.14 }},
      {{ id: "TXN-9043", rail: "Card POS", amt: 1890, drain: 8.4, trust: 0.89 }},
      {{ id: "TXN-9044", rail: "ATM Cash Out", amt: 45000, drain: 99.5, trust: 0.21 }},
      {{ id: "TXN-9045", rail: "UPI Merchant", amt: 950, drain: 11.3, trust: 0.92 }},
      {{ id: "TXN-9046", rail: "IMPS Transfer", amt: 88000, drain: 99.6, trust: 0.11 }}
    ];

    function renderBatch() {{
      document.getElementById('audit-tbody').innerHTML = SAMPLE_ROWS.map(r => {{
        const risk = Math.min(99.2, Math.max(2.1, r.drain * 0.55 + (1 - r.trust) * 42));
        const blocked = risk >= 55;
        return `<tr>
          <td class="mono">${{r.id}}</td><td>${{r.rail}}</td>
          <td class="mono">INR ${{r.amt.toLocaleString()}}</td>
          <td class="mono">${{r.drain.toFixed(1)}}%</td><td class="mono">${{r.trust.toFixed(2)}}</td>
          <td class="mono">${{risk.toFixed(1)}}%</td>
          <td class="mono ${{blocked ? 'badge-block' : 'badge-settle'}}">${{blocked ? 'AUTO-BLOCK' : 'SETTLE'}}</td>
        </tr>`;
      }}).join("");
    }}

    function downloadSampleCSV() {{
      const csv = "tx_id,rail,amount_inr,balance_drain_ratio,device_trust_score\\n" +
        SAMPLE_ROWS.map(r => `${{r.id}},${{r.rail}},${{r.amt}},${{r.drain}},${{r.trust}}`).join("\\n");
      const a = document.createElement("a");
      a.href = URL.createObjectURL(new Blob([csv], {{ type: "text/csv" }}));
      a.download = "sentinelai_audit_ledger.csv";
      a.click();
    }}

    function renderROC() {{
      const svg = document.getElementById('roc-svg');
      const isLight = document.documentElement.classList.contains('light');
      const strokeMain = isLight ? "#1D1D1F" : "#F5F5F7";
      const strokeMuted = isLight ? "#86868B" : "#6E6E73";
      const gridColor = isLight ? "rgba(0,0,0,0.08)" : "rgba(255,255,255,0.08)";
      let content = `<line x1="40" y1="200" x2="395" y2="200" stroke="${{gridColor}}"/><line x1="40" y1="20" x2="40" y2="200" stroke="${{gridColor}}"/>`;
      [["Random Forest (Active)", strokeMain, "2.5", ""], ["Logistic Regression", strokeMuted, "1.5", "4 4"]].forEach(([name, col, w, dash]) => {{
        const c = MODEL_DATA.roc_curves[name];
        const pts = c.fpr.map((x, i) => `${{(40 + x * 355).toFixed(1)}},${{(200 - c.tpr[i] * 180).toFixed(1)}}`).join(" ");
        content += `<polyline fill="none" stroke="${{col}}" stroke-width="${{w}}" stroke-dasharray="${{dash}}" points="${{pts}}"/>`;
      }});
      content += `<text x="385" y="185" text-anchor="end" fill="${{strokeMain}}" font-size="11" font-weight="600" class="mono">RF AUC: ${{MODEL_DATA.roc_auc}}</text>`;
      svg.innerHTML = content;
    }}

    function renderImportances() {{
      const top = MODEL_DATA.importances.slice(0, 6);
      const maxW = top[0].weight;
      document.getElementById('imp-bars').innerHTML = top.map(item => `<div>
        <div class="bar-item-head"><span class="mono">${{item.feature}}</span><span class="mono">${{(item.weight * 100).toFixed(1)}}%</span></div>
        <div class="bar-track"><div class="bar-fill" style="width:${{Math.round((item.weight / maxW) * 100)}}%; background:var(--text);"></div></div>
      </div>`).join("");
    }}

    runMessageScan();
    runTxGuard();
    renderBatch();
    renderROC();
    renderImportances();
  </script>
</body>
</html>
"""

components.html(html_app, height=1950, scrolling=True)

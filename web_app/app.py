import io
import json
import time
import random
import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, UploadFile, File
from fastapi.responses import HTMLResponse
from pydantic import BaseModel

app = FastAPI(title="SentinelAI | Real-Time Payment Fraud Shield")

model = joblib.load("web_app/model_artifacts/fraud_model.pkl")
scaler = joblib.load("web_app/model_artifacts/scaler.pkl")
feature_names = joblib.load("web_app/model_artifacts/feature_names.pkl")

with open("web_app/model_artifacts/model_benchmarks.json", "r") as f:
    benchmarks = json.load(f)

TX_LABELS = {0: "UPI MERCHANT", 1: "CARD POS", 2: "IMPS TRANSFER", 3: "CASH OUT / ATM"}
CITIES = ["Mumbai", "Bengaluru", "Delhi NCR", "Hyderabad", "Chandigarh", "Pune", "Jaipur", "Jalandhar"]
MERCHANTS = ["Zomato Pay", "Amazon India", "IRCTC Rail", "HDFC IMPS Desk", "Flipkart UPI", "Apollo Pharmacy", "CryptoEx P2P", "Intl Wire Gateway"]

class LiveTxInput(BaseModel):
    tx_type: int
    amount_inr: float
    old_balance_orig: float
    new_balance_orig: float
    hour_of_day: int
    tx_velocity_1h: int
    device_trust_score: float
    geo_distance_km: float

def score_transaction(tx: dict):
    t0 = time.perf_counter()
    drain_ratio = round((tx["old_balance_orig"] - tx["new_balance_orig"]) / (tx["old_balance_orig"] + 1.0), 4)
    row = {
        "tx_type": tx["tx_type"],
        "amount_inr": tx["amount_inr"],
        "old_balance_orig": tx["old_balance_orig"],
        "new_balance_orig": tx["new_balance_orig"],
        "balance_drain_ratio": drain_ratio,
        "hour_of_day": tx["hour_of_day"],
        "tx_velocity_1h": tx["tx_velocity_1h"],
        "device_trust_score": tx["device_trust_score"],
        "geo_distance_km": tx["geo_distance_km"],
    }
    df_in = pd.DataFrame([row])[feature_names]
    scaled = scaler.transform(df_in)
    prob = float(model.predict_proba(scaled)[0][1])
    pct = round(prob * 100, 2)
    latency_ms = round((time.perf_counter() - t0) * 1000, 2)

    reasons = []
    if drain_ratio > 0.85:
        reasons.append({"factor": f"Account Balance Drain ({round(drain_ratio*100,1)}% wiped)", "impact": 38})
    if tx["tx_type"] >= 2 and tx["amount_inr"] > 18000:
        reasons.append({"factor": f"High-Value {TX_LABELS[tx['tx_type']]} (₹{tx['amount_inr']:,.0f})", "impact": 31})
    if tx["device_trust_score"] < 0.35:
        reasons.append({"factor": f"Unrecognized / Rooted Device (Trust: {tx['device_trust_score']})", "impact": 27})
    if tx["tx_velocity_1h"] >= 4:
        reasons.append({"factor": f"Burst Velocity ({tx['tx_velocity_1h']} tx in 60 mins)", "impact": 24})
    if 0 <= tx["hour_of_day"] <= 4:
        reasons.append({"factor": f"Nocturnal Anomaly Window ({tx['hour_of_day']}:00 IST)", "impact": 19})
    if tx["geo_distance_km"] > 65:
        reasons.append({"factor": f"Impossible Travel Delta ({tx['geo_distance_km']} km)", "impact": 22})
    if not reasons:
        reasons.append({"factor": "Verified Device & Normal Account Balance Delta", "impact": 6})

    if pct >= 65:
        tier, action = "CRITICAL FRAUD", "AUTO-BLOCK & FREEZE UPI/CARD"
    elif pct >= 30:
        tier, action = "ELEVATED RISK", "TRIGGER BIOMETRIC / 2FA OTP"
    else:
        tier, action = "VERIFIED SAFE", "SETTLE INSTANTLY"

    return {
        "fraud_probability": pct,
        "risk_tier": tier,
        "recommended_action": action,
        "latency_ms": latency_ms,
        "drain_ratio_pct": round(drain_ratio * 100, 1),
        "explanations": reasons[:4],
    }

@app.get("/", response_class=HTMLResponse)
async def serve_dashboard():
    with open("web_app/static/index.html", "r", encoding="utf-8") as f:
        return f.read()

@app.get("/api/metrics")
async def get_metrics():
    return {"benchmarks": benchmarks, "features": feature_names}

@app.post("/api/predict")
async def predict_single(tx: LiveTxInput):
    return score_transaction(tx.model_dump())

@app.get("/api/live-tick")
async def live_tick(attack_mode: bool = False):
    is_attack = attack_mode or (random.random() < 0.26)
    if is_attack:
        tx_type = random.choice([2, 3])
        amount = round(random.uniform(22000, 95000), 2)
        old_bal = round(amount + random.uniform(50, 800), 2)
        new_bal = round(random.uniform(0, 120), 2)
        tx = {
            "tx_type": tx_type,
            "amount_inr": amount,
            "old_balance_orig": old_bal,
            "new_balance_orig": new_bal,
            "hour_of_day": random.randint(0, 4),
            "tx_velocity_1h": random.randint(4, 9),
            "device_trust_score": round(random.uniform(0.10, 0.34), 2),
            "geo_distance_km": round(random.uniform(85, 650), 1),
        }
    else:
        tx_type = random.choice([0, 1])
        amount = round(random.uniform(180, 4800), 2)
        old_bal = round(amount + random.uniform(12000, 85000), 2)
        new_bal = round(old_bal - amount, 2)
        tx = {
            "tx_type": tx_type,
            "amount_inr": amount,
            "old_balance_orig": old_bal,
            "new_balance_orig": new_bal,
            "hour_of_day": random.randint(8, 22),
            "tx_velocity_1h": random.randint(1, 2),
            "device_trust_score": round(random.uniform(0.75, 0.99), 2),
            "geo_distance_km": round(random.uniform(0.5, 14), 1),
        }

    scored = score_transaction(tx)
    return {
        "tx_id": f"TXN-{random.randint(100000, 999999)}",
        "channel": TX_LABELS[tx["tx_type"]],
        "city": random.choice(CITIES),
        "merchant": random.choice(MERCHANTS),
        "amount_inr": tx["amount_inr"],
        "old_balance_orig": tx["old_balance_orig"],
        "new_balance_orig": tx["new_balance_orig"],
        "device_trust": tx["device_trust_score"],
        **scored,
    }

@app.post("/api/predict-batch")
async def predict_batch(file: UploadFile = File(...)):
    contents = await file.read()
    df = pd.read_csv(io.BytesIO(contents))
    if "balance_drain_ratio" not in df.columns:
        df["balance_drain_ratio"] = np.round((df["old_balance_orig"] - df["new_balance_orig"]) / (df["old_balance_orig"] + 1.0), 4)
    X_batch = df[feature_names]
    scaled = scaler.transform(X_batch)
    probs = model.predict_proba(scaled)[:, 1]
    preds = (probs >= 0.5).astype(int)

    df["fraud_probability_%"] = np.round(probs * 100, 2)
    df["prediction"] = np.where(preds == 1, "FRAUD", "SAFE")

    return {
        "summary": {
            "total_scanned": len(df),
            "frauds_detected": int(preds.sum()),
            "safe_count": int(len(df) - preds.sum()),
            "blocked_volume": round(float(df.loc[preds == 1, "amount_inr"].sum()), 2),
        },
        "records": df.head(100).to_dict(orient="records"),
    }

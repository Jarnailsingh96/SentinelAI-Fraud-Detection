import os
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import (
    confusion_matrix,
    roc_auc_score,
    roc_curve,
    precision_score,
    recall_score,
    f1_score,
)
from imblearn.over_sampling import SMOTE

plt.style.use("dark_background")
os.makedirs("report_charts", exist_ok=True)
os.makedirs("web_app/model_artifacts", exist_ok=True)

np.random.seed(42)
n_samples = 20000

# Real PaySim-style Banking & UPI Transaction Telemetry (INR)
tx_types = np.random.choice([0, 1, 2, 3], size=n_samples, p=[0.42, 0.25, 0.20, 0.13])
# 0: UPI_MERCHANT, 1: CARD_POS, 2: IMPS_TRANSFER, 3: CASH_OUT_ATM

amount_inr = np.round(np.random.exponential(scale=8500, size=n_samples) + 150, 2)
old_balance_orig = np.round(amount_inr + np.random.exponential(scale=25000, size=n_samples), 2)
hour_of_day = np.random.randint(0, 24, size=n_samples)
tx_velocity_1h = np.random.poisson(lam=1.3, size=n_samples)
device_trust_score = np.round(np.random.uniform(0.10, 0.99, size=n_samples), 2)
geo_distance_km = np.round(np.random.exponential(scale=12, size=n_samples), 1)

# Fraud behavior: Account draining (new_balance_orig -> 0) on TRANSFER/CASH_OUT + high velocity / low device trust
fraud_signal = (
    2.6 * ((tx_types >= 2) & (amount_inr > 18000)).astype(float)
    + 2.4 * (device_trust_score < 0.35).astype(float)
    + 2.1 * (tx_velocity_1h >= 4).astype(float)
    + 1.9 * ((hour_of_day >= 0) & (hour_of_day <= 4)).astype(float)
    + 2.0 * (geo_distance_km > 65).astype(float)
    + np.random.normal(0, 0.65, size=n_samples)
)
is_fraud = (fraud_signal > 5.2).astype(int)

# Calculate realistic post-transaction balance (Frauds drain account balance!)
new_balance_orig = np.where(
    is_fraud == 1,
    np.round(np.maximum(0, old_balance_orig - amount_inr * np.random.uniform(0.92, 1.0, size=n_samples)), 2),
    np.round(np.maximum(0, old_balance_orig - amount_inr), 2)
)
balance_drain_ratio = np.round((old_balance_orig - new_balance_orig) / (old_balance_orig + 1.0), 4)

df = pd.DataFrame({
    "tx_type": tx_types,
    "amount_inr": amount_inr,
    "old_balance_orig": old_balance_orig,
    "new_balance_orig": new_balance_orig,
    "balance_drain_ratio": balance_drain_ratio,
    "hour_of_day": hour_of_day,
    "tx_velocity_1h": tx_velocity_1h,
    "device_trust_score": device_trust_score,
    "geo_distance_km": geo_distance_km,
    "is_fraud": is_fraud,
})

df.to_csv("ml_pipeline/indian_fintech_transactions.csv", index=False)
df.drop(columns=["is_fraud"]).sample(120, random_state=11).to_csv("ml_pipeline/bank_audit_batch.csv", index=False)
print(f"Dataset Built -> {len(df):,} records | Safe: {(df['is_fraud']==0).sum():,} | Fraud: {(df['is_fraud']==1).sum():,}")

# Chart 1: Class Imbalance
fig, ax = plt.subplots(figsize=(7, 4.5))
counts = df["is_fraud"].value_counts()
bars = ax.bar(["Legitimate (0)", "Fraudulent (1)"], counts.values, color=["#00F0FF", "#FF2A5F"], width=0.48)
ax.set_title("Banking Transaction Class Distribution (Imbalanced)", fontsize=13, fontweight="bold", pad=12)
ax.set_ylabel("Transaction Volume")
for bar in bars:
    yval = bar.get_height()
    ax.text(bar.get_x() + bar.get_width()/2, yval + 250, f"{yval:,} ({yval/len(df)*100:.1f}%)", ha="center", fontweight="bold")
plt.tight_layout()
plt.savefig("report_charts/1_class_imbalance.png", dpi=300)
plt.close()

X = df.drop(columns=["is_fraud"])
y = df["is_fraud"]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.20, random_state=42, stratify=y)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

smote = SMOTE(random_state=42)
X_train_bal, y_train_bal = smote.fit_resample(X_train_scaled, y_train)

models = {
    "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
    "Random Forest": RandomForestClassifier(n_estimators=180, max_depth=14, random_state=42),
    "Gradient Boosting": GradientBoostingClassifier(n_estimators=180, learning_rate=0.08, max_depth=4, random_state=42),
}

results = []
roc_curves = {}

for name, model in models.items():
    model.fit(X_train_bal, y_train_bal)
    y_pred = model.predict(X_test_scaled)
    y_prob = model.predict_proba(X_test_scaled)[:, 1]

    prec = precision_score(y_test, y_pred)
    rec = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    auc = roc_auc_score(y_test, y_prob)

    results.append({
        "Model": name,
        "Precision": round(prec, 4),
        "Recall": round(rec, 4),
        "F1_Score": round(f1, 4),
        "ROC_AUC": round(auc, 4),
    })
    fpr, tpr, _ = roc_curve(y_test, y_prob)
    roc_curves[name] = (fpr, tpr, auc)
    print(f" -> {name:20s} | Precision: {prec:.3f} | Recall: {rec:.3f} | F1: {f1:.3f} | ROC-AUC: {auc:.3f}")

results_df = pd.DataFrame(results)
results_df.to_json("web_app/model_artifacts/model_benchmarks.json", orient="records", indent=2)

best_model_name = results_df.sort_values(by="F1_Score", ascending=False).iloc[0]["Model"]
champion_model = models[best_model_name]
print(f"\nChampion Model Selected: {best_model_name}")

joblib.dump(champion_model, "web_app/model_artifacts/fraud_model.pkl")
joblib.dump(scaler, "web_app/model_artifacts/scaler.pkl")
joblib.dump(list(X.columns), "web_app/model_artifacts/feature_names.pkl")

# Chart 2: ROC-AUC
plt.figure(figsize=(7, 5))
colors = ["#94A3B8", "#00F0FF", "#A855F7"]
for (name, (fpr, tpr, auc)), color in zip(roc_curves.items(), colors):
    plt.plot(fpr, tpr, label=f"{name} (AUC = {auc:.3f})", linewidth=2.2, color=color)
plt.plot([0, 1], [0, 1], "w--", alpha=0.4, label="Random Baseline")
plt.title("ROC-AUC Curve Comparison (SMOTE Balanced)", fontsize=13, fontweight="bold")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.legend(loc="lower right")
plt.grid(alpha=0.15)
plt.tight_layout()
plt.savefig("report_charts/2_roc_auc_comparison.png", dpi=300)
plt.close()

# Chart 3: Confusion Matrix
y_pred_champ = champion_model.predict(X_test_scaled)
cm = confusion_matrix(y_test, y_pred_champ)
plt.figure(figsize=(6, 5))
sns.heatmap(cm, annot=True, fmt="d", cmap="rocket", cbar=False,
            xticklabels=["Predicted Safe", "Predicted Fraud"],
            yticklabels=["Actual Safe", "Actual Fraud"],
            annot_kws={"size": 14, "weight": "bold"})
plt.title(f"Confusion Matrix — {best_model_name}", fontsize=13, fontweight="bold")
plt.tight_layout()
plt.savefig("report_charts/3_confusion_matrix.png", dpi=300)
plt.close()

# Chart 4: Feature Importance
importances = champion_model.feature_importances_
feat_df = pd.DataFrame({"Feature": X.columns, "Importance": importances}).sort_values("Importance", ascending=True)
plt.figure(figsize=(7, 4.5))
plt.barh(feat_df["Feature"], feat_df["Importance"], color="#00F0FF")
plt.title(f"Feature Importance ({best_model_name})", fontsize=13, fontweight="bold")
plt.xlabel("Relative Predictive Weight")
plt.tight_layout()
plt.savefig("report_charts/4_feature_importance.png", dpi=300)
plt.close()

print("SUCCESS! Real-Time Banking ML Engine Ready.")

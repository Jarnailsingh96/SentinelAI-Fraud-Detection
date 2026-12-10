# SentinelAI — Dual-Engine Financial Threat & Fraud Defense Suite

[![Live Demo](https://img.shields.io/badge/Live_Demo-Streamlit_Cloud-0EA5E9?style=for-the-badge&logo=streamlit)](https://sentinelai-fraud-detection-lxxb4ejzm4my5aage56yfi.streamlit.app)
[![Python](https://img.shields.io/badge/Python-3.11+-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://python.org)
[![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-ML_Pipeline-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white)](https://scikit-learn.org)

**SentinelAI** is an end-to-end Machine Learning & NLP cybersecurity suite built to protect everyday users and banking rails from modern financial fraud.

### Key Capabilities
1. **Zero-Click Scam Message & Phishing Link Inspector (NLP + Lexical Heuristics)**
   - Inspects suspicious SMS alerts, fake UPI deposit traps, lottery baits, KYC block threats, and shortened URLs without clicking or opening malicious links.
   - Combines TF-IDF n-gram vectorization + Logistic Regression with URL/domain lexical pattern detection.
2. **Real-Time Banking & UPI Transaction Guard (Random Forest + SMOTE)**
   - Evaluates account balance-drain ratios, transaction velocity, device trust scores, and geo-distance anomalies in real time.
3. **Enterprise Batch Ledger CSV Auditor**
   - Scans bulk bank transaction logs and flags high-risk transfers with automated INR exposure metrics.

### Architecture & Tech Stack
- **Machine Learning & NLP:** Scikit-learn (`RandomForestClassifier`, `LogisticRegression`, `TfidfVectorizer`, `StandardScaler`), `imbalanced-learn` (SMOTE)
- **Interactive Frontend & Visualization:** Streamlit, Plotly, Custom CSS Glassmorphism
- **Deployment:** GitHub CI/CD $\rightarrow$ Streamlit Community Cloud

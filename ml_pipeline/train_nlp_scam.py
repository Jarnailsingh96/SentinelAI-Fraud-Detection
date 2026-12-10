import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

data = [
    ("Congratulations! You have won Rs 25,00,000 in KBC Lottery. Click http://bit.ly/claim-kbc-prize and share OTP to claim.", 1),
    ("Dear Customer, Rs 48,500 has been credited to your account via UPI. Click link to accept deposit http://upi-refund-claim.xyz", 1),
    ("URGENT: Your SBI YONO account will be blocked today! Update PAN KYC immediately at http://sbi-kyc-update-alert.in", 1),
    ("Your electricity power will be disconnected tonight at 9:30 PM because previous bill not updated. Call 9876543210 immediately.", 1),
    ("You received a cashback reward of Rs 4,999 on PhonePe! Enter your UPI PIN here to deposit into bank: http://tinyurl.com/pay-reward", 1),
    ("FEDEX COURIER: Parcel with illegal drugs seized in your name. Mumbai Cyber Crime Digital Arrest warrant issued. Call now.", 1),
    ("HDFC Bank Alert: Suspicious debit of Rs 89,000 initiated. If not done by you, cancel immediately at http://hdfc-cancel-txn.co", 1),
    ("Work from home part time job! Earn Rs 5000 daily liking YouTube videos. Join Telegram link http://t.me/earn-fast-cash", 1),
    ("FREE iPhone 16 Pro lucky draw winner! Pay Rs 499 shipping fee at http://apple-india-gift.shop to receive your prize.", 1),
    ("Income Tax Refund of Rs 18,450 approved. Verify bank account details at http://incometax-efiling-refund.net within 24 hrs.", 1),
    ("HDFC Bank: Rs 650.00 debited from A/c **4521 on 10-12-26 to ZOMATO via UPI Ref 634512890123. Not you? Call 18002586161.", 0),
    ("SBI: Your A/c XXXXX8812 is credited with Rs 12,500.00 on 10Dec26 by NEFT from INFOSYS LTD. Avl Bal Rs 48,920.50.", 0),
    ("IRCTC: Ticket booked PNR 4521896321, Train 12002 Shatabdi Exp, 15-Dec, Coach C4 Seat 22. Have a safe journey.", 0),
    ("Your OTP for Amazon Pay transaction of Rs 1,299.00 is 849201. Do not share this OTP with anyone. Valid for 10 mins.", 0),
    ("Airtel: Recharge of Rs 299 is successful for 98765XXXXX. Unlimited calls + 1.5GB/day valid for 28 days.", 0),
    ("ICICI Bank: Thank you for using your Credit Card XX9012 for Rs 2,450.00 at APOLLO PHARMACY on 10-12-2026.", 0),
    ("Zerodha: Your order to BUY 5 shares of TCS at Rs 4,120.00 has been executed on NSE. Order ID 26121000491.", 0),
    ("Lovely Professional University: End-Term Practical examination schedule for CAB103 has been uploaded on UMS portal.", 0),
]

df = pd.DataFrame(data, columns=["text", "label"])
pipeline = Pipeline([
    ("tfidf", TfidfVectorizer(ngram_range=(1, 2), stop_words="english")),
    ("clf", LogisticRegression(C=2.5, random_state=42))
])
pipeline.fit(df["text"], df["label"])
joblib.dump(pipeline, "web_app/model_artifacts/nlp_scam_model.pkl")
print("NLP Scam & Phishing Model saved!")

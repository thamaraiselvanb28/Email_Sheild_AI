import re
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer


# -----------------------------------------------------------------------------
# Page configuration
# -----------------------------------------------------------------------------
st.set_page_config(
    page_title="MailShield AI | Email Spam Detector",
    page_icon="📧",
    layout="wide",
    initial_sidebar_state="expanded",
)


# -----------------------------------------------------------------------------
# Styling
# -----------------------------------------------------------------------------
def inject_custom_css() -> None:
    st.markdown(
        """
        <style>
            .stApp {
                background: linear-gradient(135deg, #0f172a 0%, #111827 45%, #1e293b 100%);
                color: #e5eefc;
            }
            .main .block-container {
                padding-top: 1.5rem;
                padding-bottom: 2rem;
                max-width: 1250px;
            }
            .hero-card {
                background: linear-gradient(135deg, rgba(14,165,233,0.18), rgba(99,102,241,0.16));
                border: 1px solid rgba(148, 163, 184, 0.22);
                border-radius: 24px;
                padding: 1.5rem;
                box-shadow: 0 10px 30px rgba(0, 0, 0, 0.25);
            }
            .glass {
                background: rgba(15, 23, 42, 0.72);
                border: 1px solid rgba(148, 163, 184, 0.20);
                border-radius: 22px;
                padding: 1.1rem;
                box-shadow: 0 8px 24px rgba(0,0,0,0.22);
            }
            .metric-card {
                background: rgba(30, 41, 59, 0.82);
                border: 1px solid rgba(148, 163, 184, 0.16);
                border-radius: 18px;
                padding: 1rem;
                text-align: center;
            }
            .caption-box {
                background: rgba(15, 23, 42, 0.58);
                border-left: 4px solid #38bdf8;
                border-radius: 12px;
                padding: 0.9rem 1rem;
                margin: 0.75rem 0;
            }
            .small-note {
                color: #cbd5e1;
                font-size: 0.95rem;
            }
        </style>
        """,
        unsafe_allow_html=True,
    )


inject_custom_css()


# -----------------------------------------------------------------------------
# Utility functions
# -----------------------------------------------------------------------------
def clean_text(text: str) -> str:
    """Normalize email content before vectorization."""
    text = str(text).lower()
    text = re.sub(r"http\S+|www\S+", " urltoken ", text)
    text = re.sub(r"\S+@\S+", " emailtoken ", text)
    text = re.sub(r"\d+", " numbertoken ", text)
    text = re.sub(r"[^a-z\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def handcrafted_features(text_series: pd.Series) -> pd.DataFrame:
    """Generate manually engineered features useful for spam detection."""
    data = pd.DataFrame()
    data["char_count"] = text_series.astype(str).str.len()
    data["word_count"] = text_series.astype(str).str.split().str.len()
    data["digit_count"] = text_series.astype(str).str.count(r"\d")
    data["exclamation_count"] = text_series.astype(str).str.count(r"!")
    data["uppercase_ratio"] = text_series.astype(str).apply(
        lambda x: sum(1 for ch in str(x) if ch.isupper()) / max(len(str(x)), 1)
    )
    return data.fillna(0.0)


def build_demo_dataset() -> pd.DataFrame:
    """Create a balanced demo dataset for portfolio and interview use."""
    ham_samples = [
        # Work / professional
        "Hi team, please find the updated sprint report attached for review.",
        "Can we reschedule the client meeting to tomorrow at 11 AM?",
        "Reminder: submit your internship documents before Friday.",
        "Let's discuss the feature engineering pipeline in today's standup.",
        "The assignment deadline is extended by two days.",
        "Please review the pull request and share your comments.",
        "Attached is the invoice for March consulting work.",
        "The board approved the quarterly budget. Full details in the deck.",
        "Your leave request for next week has been approved.",
        "Please fill in the employee feedback form by end of day.",
        "The server maintenance window is scheduled for Sunday 2 AM.",
        "I've updated the shared doc with the latest design specifications.",
        "We need three more reviewers for the security audit report.",
        "Your expense reimbursement of 4500 has been processed.",
        "The new onboarding checklist is now live on the portal.",
        # Shopping / transactional (legitimate)
        "Your order has been shipped and will reach you by Tuesday.",
        "Your Amazon delivery is out for delivery today.",
        "Your Flipkart order #4821 has been confirmed. Expected by Friday.",
        "You have successfully subscribed to the annual plan.",
        "Your payment of 999 for the premium plan was received.",
        "Your booking for Hotel Grand is confirmed for 14 March.",
        "Receipt for your Swiggy order: Butter Paneer, Naan. Total: 340.",
        "Your Zomato order is on its way. Estimated 25 minutes.",
        "Your flight booking PNR is confirmed. Check-in opens 24h before.",
        "Thank you for renewing your subscription.",
        # Personal / casual
        "Dinner at 8 tonight? Confirm once you leave office.",
        "Your interview is confirmed for Monday. Best wishes.",
        "Happy birthday! Hope you have a great day.",
        "Are you free this weekend? Planning a trek to the hills.",
        "Mom asked if you're coming home for Diwali.",
        "Congrats on the promotion! You totally deserved it.",
        "Can you send me the notes from yesterday's lecture?",
        "Movie at 7? Let me know if you want me to book tickets.",
        "Hey, just checking in. How are you feeling?",
        "I'll be late by 20 minutes. Stuck in traffic.",
        # Notifications / alerts (legitimate)
        "Your OTP for login is 847263. Do not share it with anyone.",
        "Your password was successfully changed.",
        "A new device signed in to your account from Chrome on Windows.",
        "Your monthly bank statement for February is now available.",
        "Your credit card bill of 12400 is due on 15th March.",
        "Reminder: your driving license renewal is due next month.",
        "Your mutual fund SIP of 5000 was debited successfully.",
        "Your electricity bill payment of 1350 was processed.",
        "Your health insurance premium is due on 20th April.",
        "Low balance alert: your account balance is below 500.",
        # Formal / multi-line meeting reminder style
        "Hi team, this is a reminder that we have a meeting tomorrow at 10 AM. Please prepare your updates. Thanks.",
        "Dear all, please join the project review call at 2 PM. Kindly bring your presentation slides.",
        "Hi John, please prepare the progress report before the standup tomorrow morning.",
        "Hello team, our quarterly review is scheduled for Friday at 11 AM in the main hall.",
        "This is a reminder to complete the performance review form before the deadline.",
        "Hi, just a heads-up that the conference room is booked for our sprint demo tomorrow.",
        "Please be present at the project sync meeting at 3 PM. Agenda is attached.",
        "Reminder: client presentation is tomorrow at 10 AM. Please finalize your slides tonight.",
        "Good morning team, we have our weekly standup at 9 AM. Please update your tickets beforehand.",
        "Hi all, the release review meeting is moved to 4 PM today. Kindly adjust your schedules.",
        "This is a reminder about the team meeting scheduled for tomorrow at 10 AM in the conference room. Please prepare your progress updates and slides.",
        "Hi, please note that the project review is tomorrow at 10 in room 3. Bring your status updates. Thanks, John.",
        "Dear team, kindly prepare presentation slides for the review session tomorrow morning. Regards.",
        "Just a reminder that we have our weekly sync tomorrow at 10 AM. Please come prepared with updates.",
        "Hi all, our project review meeting is confirmed for tomorrow at 10 AM. See you in the conference room.",
    ]

    spam_samples = [
        # Classic prize / lottery
        "Congratulations! You won a free iPhone. Click now to claim reward.",
        "You have been selected for a cash prize of 50000. Call now.",
        "WIN big today! Send your account number to receive the jackpot.",
        "Free vacation package waiting for you. Act now before it expires.",
        "Final notice: pay processing fee to unlock your lottery amount.",
        "You are our lucky winner this month. Claim your gift card now.",
        "You won 1 crore in the online lucky draw. Contact us immediately.",
        "Exclusive prize waiting for you. No purchase necessary. Claim today.",
        # Phishing / urgency
        "Urgent! Your bank account is blocked. Verify details immediately.",
        "Claim your crypto bonus by confirming wallet credentials today.",
        "Your account will be deactivated in 24 hours. Click to verify.",
        "IMPORTANT: Your KYC is incomplete. Update now to avoid suspension.",
        "Alert: suspicious login detected. Confirm your password immediately.",
        "Your Netflix account is on hold. Update payment info now.",
        "Your HDFC credit card is temporarily locked. Verify OTP to unlock.",
        "Dear customer, your SBI account is compromised. Click here now.",
        # Get rich / investment scam
        "Earn money fast from home with zero investment. Join today.",
        "Lowest loan rates available now. Apply instantly and get approved.",
        "Invest 10000 and earn 1 lakh per month guaranteed. No risk.",
        "Work from home and earn 50000 per month. No experience needed.",
        "Double your Bitcoin in 48 hours with our proven algorithm.",
        "Secret trading signal made our members 300% profit this week.",
        "Quit your job and earn passive income from this simple system.",
        "Get approved for a 5 lakh personal loan in 10 minutes.",
        # Bulk offer spam
        "Exclusive offer!!! Buy one get three free. Limited time only.",
        "Lowest loan rates available now. Apply instantly and get approved.",
        "Flash sale: 90% off on all electronics. Only 3 hours left!!!",
        "MEGA DEAL: All medicines at 80% off. Order before midnight.",
        "Cheap replica watches, bags, shoes — free shipping worldwide.",
        "Hot singles near you are waiting. Sign up free now.",
        "Enlarge naturally in 2 weeks with our FDA-approved formula.",
        "Buy cheap Rx meds without prescription. Overnight delivery.",
        # Malware / click-bait
        "Your PC is infected! Download our free scanner to remove viruses.",
        "You have 3 unread messages waiting. Click here to read them.",
        "Someone shared a secret video of you. View before it's deleted.",
        "Click the link to see who viewed your profile this week.",
        "Verify your WhatsApp account or it will be permanently deleted.",
        "Your parcel could not be delivered. Click to reschedule.",
        "Claim your free data recharge by clicking the link below.",
        "Congratulations, you are the 1 millionth visitor. Claim prize now.",
    ]

    rows = []
    # Use varied augmentation to prevent exact-duplicate memorization
    suffixes_ham = ["", " thanks", " regards", " - forwarded",
                    " (auto-generated)", " - do not reply"]
    suffixes_spam = ["", " ACT NOW", " LIMITED TIME",
                     " CLICK HERE", " - URGENT", " reply to claim"]
    for i, text in enumerate(ham_samples):
        for j, sfx in enumerate(suffixes_ham):
            rows.append({"text": text + sfx, "label": 0})
    for i, text in enumerate(spam_samples):
        for j, sfx in enumerate(suffixes_spam):
            rows.append({"text": text + sfx, "label": 1})

    df = pd.DataFrame(rows)
    return df.sample(frac=1, random_state=42).reset_index(drop=True)


@st.cache_resource(show_spinner=False)
def train_model():
    """Train and cache the spam classifier pipeline."""
    df = build_demo_dataset()
    df["clean_text"] = df["text"].apply(clean_text)

    X_train, X_test, y_train, y_test = train_test_split(
        df[["text", "clean_text"]],
        df["label"],
        test_size=0.2,
        random_state=42,
        stratify=df["label"],
    )

    tfidf = TfidfVectorizer(ngram_range=(1, 2), min_df=1, max_features=6000)
    X_train_tfidf = tfidf.fit_transform(X_train["clean_text"])
    X_test_tfidf = tfidf.transform(X_test["clean_text"])

    X_train_manual = handcrafted_features(X_train["text"])
    X_test_manual = handcrafted_features(X_test["text"])

    X_train_final = hstack([X_train_tfidf, X_train_manual.values])
    X_test_final = hstack([X_test_tfidf, X_test_manual.values])

    model = LogisticRegression(max_iter=1500, C=1.0)
    model.fit(X_train_final, y_train)

    y_pred = model.predict(X_test_final)
    y_proba = model.predict_proba(X_test_final)[:, 1]

    precision, recall, f1, _ = precision_recall_fscore_support(
        y_test, y_pred, average="binary"
    )
    metrics = {
        "accuracy": accuracy_score(y_test, y_pred),
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "roc_auc": roc_auc_score(y_test, y_proba),
    }

    artifacts = {
        "vectorizer": tfidf,
        "model": model,
        "metrics": metrics,
        "confusion_matrix": confusion_matrix(y_test, y_pred),
        "report": classification_report(y_test, y_pred, output_dict=True),
        "dataset": df,
    }
    return artifacts


def predict_email(text: str, vectorizer, model):
    """Run inference on a single email."""
    cleaned = clean_text(text)
    tfidf_features = vectorizer.transform([cleaned])
    manual_features = handcrafted_features(pd.Series([text]))
    final_features = hstack([tfidf_features, manual_features.values])
    spam_probability = model.predict_proba(final_features)[0, 1]
    prediction = int(spam_probability >= 0.55)
    return prediction, spam_probability, cleaned, manual_features.iloc[0].to_dict()


def save_artifacts(vectorizer, model):
    """Save model files for deployment or later reuse."""
    artifacts_dir = Path("artifacts")
    artifacts_dir.mkdir(exist_ok=True)
    joblib.dump(vectorizer, artifacts_dir / "tfidf_vectorizer.pkl")
    joblib.dump(model, artifacts_dir / "spam_classifier.pkl")


# -----------------------------------------------------------------------------
# Data and model
# -----------------------------------------------------------------------------
assets = train_model()
vectorizer = assets["vectorizer"]
model = assets["model"]
save_artifacts(vectorizer, model)


# -----------------------------------------------------------------------------
# Sidebar
# -----------------------------------------------------------------------------
with st.sidebar:
    st.markdown("## ⚙️ Project Control")
    st.caption("Choose a section to review the full end-to-end ML workflow.")
    page = st.radio(
        "Navigation",
        [
            "Live Prediction",
            "Model Performance",

        ],
    )

    st.markdown("---")
    st.markdown("### 🧠 Tech Stack")
    st.write("- Streamlit")
    st.write("- Scikit-learn")
    st.write("- TF-IDF + feature engineering")
    st.write("- Logistic Regression baseline")
    st.write("- Plotly dashboards")

    st.markdown("---")
    st.markdown("### 📌 Interview Pitch")
    st.caption(
        "This project shows data cleaning, NLP preprocessing, classical ML modeling, feature engineering, evaluation, explainability, and UI deployment."
    )


# -----------------------------------------------------------------------------
# Header
# -----------------------------------------------------------------------------
st.markdown(
    """
    <div class="hero-card">
        <h1 style="margin-bottom:0.4rem;">📧 MailShield AI — End-to-End Email Spam Detection</h1>
        <p style="font-size:1.05rem; color:#dbeafe; margin-bottom:0.5rem;">
            A FAANG-style machine learning project with a polished Streamlit interface, reusable model artifacts,
            clear captions, and interview-ready structure.
        </p>
        <div class="caption-box">
            <strong>Project goal:</strong> Classify incoming email text as <em>Spam</em> or <em>Not Spam</em> using a production-friendly NLP pipeline.
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

st.write("")


if page == "Live Prediction":
    left, right = st.columns([1.4, 1])

    with left:
        st.markdown("### ✉️ Predict Email Class")
        email_text = st.text_area(
            "Paste an email message",
            height=220,
            placeholder="Example: Congratulations! You've won a free vacation voucher. Click this secure link to claim now...",
        )

        sample_cols = st.columns(3)
        if sample_cols[0].button("Load Spam Sample"):
            st.session_state["demo_text"] = "Urgent! Verify your bank details now to avoid account suspension and claim your cashback reward."
        if sample_cols[1].button("Load Ham Sample"):
            st.session_state["demo_text"] = "Hi team, the sprint retrospective is moved to 4 PM. Please review the dashboard before the call."
        if sample_cols[2].button("Clear"):
            st.session_state["demo_text"] = ""

        if "demo_text" in st.session_state:
            email_text = st.session_state["demo_text"]
            st.text_area("Loaded sample", value=email_text,
                         height=180, key="loaded_text_preview")

        if st.button("Analyze Email", type="primary", use_container_width=True):
            if not email_text.strip():
                st.warning("Please enter email text before prediction.")
            else:
                pred, proba, cleaned, manual_feats = predict_email(
                    email_text, vectorizer, model)
                label = "Spam" if pred == 1 else "Not Spam"
                color = "#f43f5e" if pred == 1 else "#22c55e"
                confidence = proba if pred == 1 else 1 - proba

                st.markdown(
                    f"""
                    <div class="glass">
                        <h3 style="margin-bottom:0.35rem; color:{color};">Prediction: {label}</h3>
                        <p style="margin-bottom:0.25rem;">Confidence score: <strong>{confidence:.2%}</strong></p>
                        <p class="small-note">Spam probability: {proba:.2%}</p>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

                chart_df = pd.DataFrame(
                    {
                        "Class": ["Not Spam", "Spam"],
                        "Probability": [1 - proba, proba],
                    }
                )
                fig = px.bar(
                    chart_df,
                    x="Class",
                    y="Probability",
                    color="Class",
                    color_discrete_map={
                        "Spam": "#f43f5e", "Not Spam": "#22c55e"},
                    title="Prediction Probability",
                    text=chart_df["Probability"].map(lambda x: f"{x:.2%}"),
                )
                fig.update_layout(template="plotly_dark", height=360)
                st.plotly_chart(fig, use_container_width=True)

                st.markdown("### 🔍 Model Input Explanation")
                feat_df = pd.DataFrame(
                    {
                        "Feature": list(manual_feats.keys()),
                        "Value": list(manual_feats.values()),
                    }
                )
                st.dataframe(feat_df, use_container_width=True)
                st.caption(
                    "Caption: These handcrafted features help the model detect patterns like excessive punctuation, length, and numeric urgency cues.")
                st.code(cleaned, language="text")
                st.caption(
                    "Caption: This is the cleaned text after normalization, URL masking, email masking, and basic preprocessing.")

    with right:
        st.markdown("### 🧾 Use Cases")
        st.markdown(
            """
            <div class="glass">
                <ul>
                    <li>Enterprise email filtering</li>
                    <li>Customer support inbox triage</li>
                    <li>Cybersecurity alert enrichment</li>
                    <li>Personal productivity mail screening</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown("### 🏗️ Pipeline Snapshot")
        st.code(
            """
Raw Email
   ↓
Text Cleaning
   ↓
TF-IDF Vectorization + Manual Features
   ↓
Logistic Regression Classifier
   ↓
Spam Probability + UI Explanation
            """.strip(),
            language="text",
        )
        st.caption(
            "Caption: The system mixes NLP embeddings with simple behavioral features for a stronger baseline model.")

        st.markdown("### 📂 Downloadable Artifacts")
        for file_name in ["artifacts/tfidf_vectorizer.pkl", "artifacts/spam_classifier.pkl"]:
            with open(file_name, "rb") as f:
                st.download_button(
                    label=f"Download {Path(file_name).name}",
                    data=f,
                    file_name=Path(file_name).name,
                    use_container_width=True,
                )
elif page == "Model Performance":
    metrics = assets["metrics"]
    metric_cols = st.columns(5)
    labels = ["Accuracy", "Precision", "Recall", "F1-score", "ROC-AUC"]
    values = [metrics["accuracy"], metrics["precision"],
              metrics["recall"], metrics["f1"], metrics["roc_auc"]]
    for col, label, value in zip(metric_cols, labels, values):
        with col:
            st.metric(label, f"{value:.3f}")

    cm = assets["confusion_matrix"]
    cm_df = pd.DataFrame(cm, index=["Actual Ham", "Actual Spam"], columns=[
                         "Pred Ham", "Pred Spam"])
    fig_cm = px.imshow(
        cm_df,
        text_auto=True,
        color_continuous_scale="Blues",
        title="Confusion Matrix",
        aspect="auto",
    )
    fig_cm.update_layout(template="plotly_dark", height=420)
    st.plotly_chart(fig_cm, use_container_width=True)
    st.caption("Caption: Precision and recall matter more than accuracy in spam detection because false negatives and false positives affect user trust differently.")

    report_df = pd.DataFrame(assets["report"]).transpose(
    ).reset_index().rename(columns={"index": "class"})
    st.dataframe(report_df, use_container_width=True)

    label_dist = assets["dataset"]["label"].map(
        {0: "Ham", 1: "Spam"}).value_counts().reset_index()
    label_dist.columns = ["Label", "Count"]
    fig_dist = px.pie(label_dist, names="Label", values="Count",
                      hole=0.55, title="Dataset Class Distribution")
    fig_dist.update_layout(template="plotly_dark", height=380)
    st.plotly_chart(fig_dist, use_container_width=True)


import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import joblib
from pathlib import Path

st.set_page_config(
    page_title="Mobile Wallet Fraud Detection",
    page_icon="🛡️",
    layout="wide"
)

BASE = Path(__file__).resolve().parent
RESULTS = BASE / "benchmark_results"
DATA = BASE / "data"
PLOTS = BASE / "EDA_Plots"

st.title("🛡️ Mobile Wallet Fraud Detection Dashboard")
st.caption("DS-505 Data Mining Semester Project")

@st.cache_data
def load_csv(path):
    if path.exists():
        return pd.read_csv(path)
    return pd.DataFrame()

# Load project files
synthetic = load_csv(DATA / "synthetic_mobile_wallet_dataset.csv")
decisions = load_csv(RESULTS / "final_decisions.csv")
reasons = load_csv(RESULTS / "final_decisions_with_reasons.csv")
importance = load_csv(RESULTS / "feature_importance.csv")
fairness = load_csv(RESULTS / "fairness_results.csv")
explained = load_csv(RESULTS / "five_explained_transactions.csv")
comparison = load_csv(RESULTS / "model_comparison.csv")

# Navigation
page = st.sidebar.radio(
    "Dashboard Menu",
    [
        "Overview",
        "EDA Analysis",
        "Model Performance",
        "Fraud Decisions",
        "Explainability & Fairness",
        "New Transaction Prediction"
    ]
)

# --------------------------------------------------
# OVERVIEW
# --------------------------------------------------
if page == "Overview":

    st.header("Project Overview")

    st.write(
        "This project detects suspicious mobile wallet transactions "
        "using Machine Learning and business-rule indicators."
    )

    total = len(synthetic) if not synthetic.empty else len(decisions)

    fraud = 0
    if not synthetic.empty and "is_fraud" in synthetic.columns:
        fraud = int(synthetic["is_fraud"].sum())
    elif not decisions.empty and "isFraud" in decisions.columns:
        fraud = int(decisions["isFraud"].sum())

    c1, c2, c3 = st.columns(3)

    c1.metric("Total Transactions", f"{total:,}")
    c2.metric("Fraud Transactions", f"{fraud:,}")
    c3.metric(
        "Fraud Percentage",
        f"{fraud / total * 100:.2f}%" if total else "N/A"
    )

    st.subheader("Project Features")

    st.markdown("""
    - Synthetic transaction dataset
    - PaySim benchmark dataset
    - Exploratory Data Analysis
    - Logistic Regression
    - Random Forest
    - Isolation Forest
    - Six business-rule indicators
    - Fraud decision analysis
    - Feature importance
    - Fairness analysis
    """)

    st.info(
        "Historical batch decisions include Approve, Review and Block. "
        "The new CSV prediction tool currently produces Approve and Review."
    )

# --------------------------------------------------
# EDA ANALYSIS
# --------------------------------------------------
elif page == "EDA Analysis":

    st.header("Exploratory Data Analysis")

    plots = [
        ("plot1_class_balance.png", "Class Balance"),
        ("plot2_transaction_types.png", "Transaction Types"),
        ("plot3_amount_distribution.png", "Amount Distribution"),
        ("plot4_fraud_by_type.png", "Fraud by Transaction Type")
    ]

    for filename, caption in plots:
        path = PLOTS / filename
        if path.exists():
            st.subheader(caption)
            st.image(str(path), use_container_width=True)
        else:
            st.warning(f"Missing plot: {filename}")

    if not synthetic.empty:
        st.subheader("Dataset Preview")
        st.dataframe(synthetic.head(10), use_container_width=True)
        st.write("Dataset Shape:", synthetic.shape)

# --------------------------------------------------
# MODEL PERFORMANCE
# --------------------------------------------------
elif page == "Model Performance":

    st.header("Model Performance")

    st.caption("Recorded final PaySim test evaluation at threshold 0.20.")

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("Precision", "0.31")
    c2.metric("Recall", "0.32")
    c3.metric("F1 Score", "0.31")
    c4.metric("PR-AUC", "0.3242")

    st.write(
        "These metrics belong to the recorded final test evaluation. "
        "They are not mixed with results from other experiments."
    )

    if not comparison.empty:
        st.subheader("Model Comparison")
        st.dataframe(comparison, use_container_width=True)

# --------------------------------------------------
# FRAUD DECISIONS
# --------------------------------------------------
elif page == "Fraud Decisions":

    st.header("Fraud Decision Analysis")

    if not decisions.empty and "decision" in decisions.columns:

        counts = (
            decisions["decision"]
            .value_counts()
            .reset_index()
        )
        counts.columns = ["Decision", "Transactions"]

        col1, col2 = st.columns(2)

        with col1:
            fig = px.pie(
                counts,
                names="Decision",
                values="Transactions",
                hole=0.4,
                title="Decision Distribution"
            )
            st.plotly_chart(fig, use_container_width=True)

        with col2:
            fig = px.bar(
                counts,
                x="Decision",
                y="Transactions",
                color="Decision",
                title="Transaction Decisions"
            )
            st.plotly_chart(fig, use_container_width=True)

        if "isFraud" in decisions.columns:
            st.subheader("Actual Fraud vs Decisions")
            result = pd.crosstab(
                decisions["decision"],
                decisions["isFraud"]
            )
            st.dataframe(result, use_container_width=True)

        st.subheader("Historical Decision Records")
        st.dataframe(decisions.head(30), use_container_width=True)

    else:
        st.warning("final_decisions.csv not found.")

    if not reasons.empty:
        st.subheader("Decision Reasons")
        st.dataframe(reasons.head(20), use_container_width=True)

        st.caption(
            "Triggered rules are indicators for investigation, not proof of fraud."
        )

# --------------------------------------------------
# EXPLAINABILITY AND FAIRNESS
# --------------------------------------------------
elif page == "Explainability & Fairness":

    st.header("Explainability Analysis")

    if not importance.empty:
        st.subheader("Feature Importance")

        feature_col = next(
            (c for c in ["feature", "Feature", "feature_name"]
             if c in importance.columns), None
        )
        value_col = next(
            (c for c in ["importance", "Importance", "value"]
             if c in importance.columns), None
        )

        if feature_col and value_col:
            plot_df = importance.copy()
            plot_df[value_col] = pd.to_numeric(
                plot_df[value_col], errors="coerce"
            )
            fig = px.bar(
                plot_df.sort_values(value_col),
                x=value_col,
                y=feature_col,
                orientation="h",
                title="Important Fraud Detection Features"
            )
            st.plotly_chart(fig, use_container_width=True)

        st.dataframe(importance, use_container_width=True)

    st.divider()

    st.subheader("Five Explained Fraud Transactions")

    if not explained.empty:
        st.dataframe(explained, use_container_width=True)
        st.caption(
            "These five examples are CASH_OUT fraud cases and are illustrative, "
            "not representative of every fraud pattern."
        )
    else:
        st.warning("Explained transactions file not found.")

    st.divider()

    st.subheader("Fairness Analysis")

    if not fairness.empty:
        st.dataframe(fairness, use_container_width=True)

        if "type" in fairness.columns and "FNR" in fairness.columns:
            fig = px.bar(
                fairness,
                x="type",
                y="FNR",
                title="False Negative Rate by Transaction Type"
            )
            st.plotly_chart(fig, use_container_width=True)

        st.warning(
            "Transaction groups without fraud examples cannot be reliably "
            "evaluated for fairness using this test sample."
        )
    else:
        st.warning("Fairness results not found.")

# --------------------------------------------------
# NEW TRANSACTION PREDICTION
# --------------------------------------------------
elif page == "New Transaction Prediction":

    st.header("Analyze New Transactions")

    st.write(
        "Upload a PaySim-format CSV containing step, amount and type."
    )

    uploaded = st.file_uploader(
        "Upload CSV File",
        type=["csv"]
    )

    if uploaded is not None:

        df = pd.read_csv(uploaded)

        required = ["step", "amount", "type"]
        missing = [c for c in required if c not in df.columns]

        if missing:
            st.error("Missing columns: " + ", ".join(missing))

        elif (pd.to_numeric(df["amount"], errors="coerce") < 0).any():
            st.error("Transaction amount cannot be negative.")

        else:

            model_path = RESULTS / "final_benchmark_model.pkl"
            prep_path = RESULTS / "benchmark_preprocessor.pkl"

            if not model_path.exists() or not prep_path.exists():
                st.error("Saved model or preprocessor file is missing.")

            else:
                try:
                    model = joblib.load(model_path)
                    preprocessor = joblib.load(prep_path)

                    df["step"] = pd.to_numeric(
                        df["step"], errors="coerce"
                    )
                    df["amount"] = pd.to_numeric(
                        df["amount"], errors="coerce"
                    )
                    df = df.dropna(
                        subset=["step", "amount", "type"]
                    ).copy()

                    if df.empty:
                        st.error("No valid transaction rows found.")
                    else:
                        df["amount_log"] = np.log1p(df["amount"])

                        X = df[["step", "amount_log", "type"]]
                        transformed = preprocessor.transform(X)

                        scores = model.predict_proba(transformed)[:, 1]

                        df["fraud_score"] = scores
                        df["prediction"] = (
                            scores >= 0.20
                        ).astype(int)

                        df["decision"] = np.where(
                            df["prediction"] == 1,
                            "Review",
                            "Approve"
                        )

                        df["decision_reason"] = np.where(
                            df["prediction"] == 1,
                            "Fraud score at or above 0.20; manual review recommended",
                            "Fraud score below 0.20; model recommends approval"
                        )

                        st.success("Prediction completed!")

                        a, b, c = st.columns(3)

                        a.metric("Analyzed", len(df))
                        b.metric(
                            "Review",
                            int((df["decision"] == "Review").sum())
                        )
                        c.metric(
                            "Approve",
                            int((df["decision"] == "Approve").sum())
                        )

                        st.subheader("Prediction Results")
                        st.dataframe(df, use_container_width=True)

                        st.download_button(
                            "Download Results",
                            df.to_csv(index=False).encode("utf-8"),
                            "mobile_wallet_predictions.csv",
                            "text/csv"
                        )

                        st.info(
                            "This saved-model prediction section produces "
                            "Approve or Review only. It does not apply the "
                            "separate historical Block decision logic."
                        )

                except Exception as e:
                    st.error(f"Prediction error: {e}")

st.divider()
st.caption("DS-505 Mobile Wallet Fraud Detection | Educational Project")

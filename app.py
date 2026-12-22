
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import plotly.express as px
from pathlib import Path

# -----------------------------------------
# 1. PAGE CONFIGURATION
# -----------------------------------------
st.set_page_config(
    page_title="Mobile Wallet Fraud Detection",
    page_icon="💳",
    layout="wide"
)

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
RESULTS_DIR = BASE_DIR / "benchmark_results"
PLOTS_DIR = BASE_DIR / "EDA_Plots"

MODEL_PATH = RESULTS_DIR / "final_benchmark_model.pkl"
PREPROCESSOR_PATH = RESULTS_DIR / "benchmark_preprocessor.pkl"

st.title("💳 Mobile Wallet Fraud Detection System")
st.caption("AI-powered transaction analysis using Machine Learning")

# -----------------------------------------
# 2. HELPER FUNCTIONS
# -----------------------------------------
def load_csv(path):
    if path.exists():
        try:
            return pd.read_csv(path)
        except Exception:
            return None
    return None


def show_table(df):
    if df is not None and not df.empty:
        st.dataframe(df, use_container_width=True)
    else:
        st.info("This result file is not available in the repository.")


@st.cache_resource
def load_model_files():
    model = joblib.load(MODEL_PATH)
    preprocessor = joblib.load(PREPROCESSOR_PATH)
    return model, preprocessor


# -----------------------------------------
# 3. LOAD AVAILABLE PROJECT FILES
# -----------------------------------------
synthetic_df = load_csv(DATA_DIR / "synthetic_mobile_wallet_dataset.csv")
model_results = load_csv(RESULTS_DIR / "model_results.csv")
model_comparison = load_csv(RESULTS_DIR / "model_comparison.csv")
final_predictions = load_csv(RESULTS_DIR / "final_test_predictions.csv")
final_decisions = load_csv(RESULTS_DIR / "final_decisions.csv")
decisions_reasons = load_csv(RESULTS_DIR / "final_decisions_with_reasons.csv")
feature_importance = load_csv(RESULTS_DIR / "feature_importance.csv")
fairness_results = load_csv(RESULTS_DIR / "fairness_results.csv")
explained_cases = load_csv(RESULTS_DIR / "five_explained_transactions.csv")
cost_analysis = load_csv(RESULTS_DIR / "cost_analysis.csv")

# -----------------------------------------
# 4. SIDEBAR
# -----------------------------------------
st.sidebar.title("Navigation")
st.sidebar.write("Mobile Wallet Fraud Detection")
st.sidebar.info(
    "This dashboard analyzes mobile wallet transactions "
    "and helps identify potentially suspicious activity."
)

# -----------------------------------------
# 5. DASHBOARD TABS
# -----------------------------------------
tabs = st.tabs([
    "Overview",
    "EDA",
    "Model Performance",
    "Fraud Decisions",
    "Explainability & Fairness",
    "Analyze New CSV"
])

# =========================================
# TAB 1: OVERVIEW
# =========================================
with tabs[0]:
    st.header("Project Overview")

    st.write(
        "This project uses Machine Learning to identify potentially "
        "fraudulent mobile wallet transactions. It uses the PaySim "
        "benchmark dataset and a synthetic transaction dataset."
    )

    if synthetic_df is not None:
        total_transactions = len(synthetic_df)
        st.subheader("Synthetic Dataset Summary")
        c1, c2, c3 = st.columns(3)

        c1.metric("Total Transactions", f"{total_transactions:,}")

        if "is_fraud" in synthetic_df.columns:
            fraud_col = "is_fraud"
        elif "isFraud" in synthetic_df.columns:
            fraud_col = "isFraud"
        else:
            fraud_col = None

        if fraud_col:
            fraud_count = int(synthetic_df[fraud_col].sum())
            c2.metric("Fraud Transactions", f"{fraud_count:,}")
            c3.metric(
                "Fraud Percentage",
                f"{fraud_count / total_transactions * 100:.2f}%"
            )
        else:
            c2.metric("Dataset Columns", len(synthetic_df.columns))
            c3.metric("Dataset Rows", f"{total_transactions:,}")

        st.write("Dataset Preview")
        st.dataframe(synthetic_df.head(10), use_container_width=True)
    else:
        st.warning("Synthetic dataset was not found in the data folder.")

    st.subheader("Project Objectives")
    st.markdown("""
    - Detect suspicious mobile wallet transactions.
    - Apply machine learning for fraud prediction.
    - Analyze transaction patterns.
    - Support risk-based transaction decisions.
    - Explain model predictions and limitations.
    """)

    st.subheader("Technology Used")
    st.write("Python | Pandas | Scikit-learn | Random Forest | Streamlit | Plotly")

# =========================================
# TAB 2: EDA
# =========================================
with tabs[1]:
    st.header("Exploratory Data Analysis")
    st.write("Visual analysis of the PaySim benchmark dataset.")

    plot_files = [
        ("plot1_class_balance.png", "1. Fraud vs Genuine Transactions"),
        ("plot2_transaction_types.png", "2. Transaction Type Distribution"),
        ("plot3_amount_distribution.png", "3. Transaction Amount Distribution"),
        ("plot4_fraud_by_type.png", "4. Fraud Transactions by Type")
    ]

    for filename, title in plot_files:
        plot_path = PLOTS_DIR / filename
        st.subheader(title)

        if plot_path.exists():
            st.image(str(plot_path), use_container_width=True)
        else:
            st.warning(f"Plot not found: {filename}")

# =========================================
# TAB 3: MODEL PERFORMANCE
# =========================================
with tabs[2]:
    st.header("Model Performance")

    st.write(
        "The following evaluation is based on the saved test predictions "
        "when that file is available."
    )

    if final_predictions is not None:
        required = {"actual_fraud", "fraud_score"}
        if required.issubset(final_predictions.columns):
            from sklearn.metrics import (
                precision_score, recall_score, f1_score,
                average_precision_score, confusion_matrix
            )

            y_true = final_predictions["actual_fraud"].astype(int)
            scores = final_predictions["fraud_score"].astype(float)
            y_pred = (scores >= 0.20).astype(int)

            precision = precision_score(y_true, y_pred, zero_division=0)
            recall = recall_score(y_true, y_pred, zero_division=0)
            f1 = f1_score(y_true, y_pred, zero_division=0)
            pr_auc = average_precision_score(y_true, scores)

            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Precision", f"{precision:.3f}")
            c2.metric("Recall", f"{recall:.3f}")
            c3.metric("F1 Score", f"{f1:.3f}")
            c4.metric("PR-AUC", f"{pr_auc:.3f}")

            st.caption("Metrics calculated from saved test predictions at threshold 0.20.")

            cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
            cm_df = pd.DataFrame(
                cm,
                index=["Actual Genuine", "Actual Fraud"],
                columns=["Predicted Genuine", "Predicted Fraud"]
            )
            st.subheader("Confusion Matrix")
            st.dataframe(cm_df, use_container_width=True)
        else:
            st.warning(
                "The saved prediction file does not contain the expected "
                "actual_fraud and fraud_score columns."
            )
    else:
        st.warning("final_test_predictions.csv was not found.")

    st.subheader("Model Comparison")
    if model_comparison is not None:
        show_table(model_comparison)
    elif model_results is not None:
        show_table(model_results)
    else:
        st.info("Model comparison CSV is not available.")

# =========================================
# TAB 4: FRAUD DECISIONS
# =========================================
with tabs[3]:
    st.header("Fraud Decisions")

    if final_decisions is not None:
        st.subheader("Historical Decision Results")
        show_table(final_decisions.head(1000))

        if "decision" in final_decisions.columns:
            counts = final_decisions["decision"].value_counts().reset_index()
            counts.columns = ["Decision", "Transactions"]

            fig = px.pie(
                counts,
                names="Decision",
                values="Transactions",
                title="Distribution of Historical Decisions"
            )
            st.plotly_chart(fig, use_container_width=True)

    elif decisions_reasons is not None:
        st.subheader("Decision Results with Reasons")
        show_table(decisions_reasons.head(1000))
    else:
        st.warning("Historical decision files are not available.")

    if cost_analysis is not None:
        st.subheader("Cost Analysis")
        show_table(cost_analysis)

    st.info(
        "Historical decision results may contain Approve, Review and Block. "
        "The new CSV prediction feature below currently returns Approve or Review."
    )

# =========================================
# TAB 5: EXPLAINABILITY & FAIRNESS
# =========================================
with tabs[4]:
    st.header("Explainability and Fairness")

    st.subheader("Feature Importance")
    if feature_importance is not None:
        show_table(feature_importance)

        possible_feature_cols = [
            c for c in feature_importance.columns
            if "feature" in c.lower() or "name" in c.lower()
        ]
        possible_value_cols = [
            c for c in feature_importance.columns
            if "importance" in c.lower() or "value" in c.lower()
        ]

        if possible_feature_cols and possible_value_cols:
            fig = px.bar(
                feature_importance,
                x=possible_value_cols[0],
                y=possible_feature_cols[0],
                orientation="h",
                title="Feature Importance"
            )
            st.plotly_chart(fig, use_container_width=True)
    else:
        st.warning("feature_importance.csv was not found.")

    st.subheader("Fairness Analysis")
    show_table(fairness_results)

    st.subheader("Five Explained Transactions")
    show_table(explained_cases)

    st.caption(
        "Fairness results should be interpreted carefully. Groups with no "
        "fraud examples cannot provide a reliable false-negative comparison."
    )

# =========================================
# TAB 6: ANALYZE NEW CSV
# =========================================
with tabs[5]:
    st.header("Analyze New Transactions")
    st.write(
        "Upload a PaySim-format CSV containing step, amount and type columns. "
        "The trained model will calculate a fraud score."
    )

    uploaded_file = st.file_uploader(
        "Upload transaction CSV",
        type=["csv"]
    )

    if uploaded_file is not None:
        try:
            new_df = pd.read_csv(uploaded_file)

            required_columns = ["step", "amount", "type"]
            missing = [
                col for col in required_columns
                if col not in new_df.columns
            ]

            if missing:
                st.error("Missing required columns: " + ", ".join(missing))
            else:
                st.subheader("Uploaded Data Preview")
                st.dataframe(new_df.head(10), use_container_width=True)

                if st.button("Analyze Transactions", type="primary"):
                    if not MODEL_PATH.exists():
                        st.error("Model file missing: benchmark_results/final_benchmark_model.pkl")
                    elif not PREPROCESSOR_PATH.exists():
                        st.error("Preprocessor file missing: benchmark_results/benchmark_preprocessor.pkl")
                    else:
                        with st.spinner("Analyzing transactions..."):
                            model, preprocessor = load_model_files()

                            clean_df = new_df.copy()
                            clean_df["amount"] = pd.to_numeric(
                                clean_df["amount"], errors="coerce"
                            )
                            clean_df["step"] = pd.to_numeric(
                                clean_df["step"], errors="coerce"
                            )

                            if clean_df[["amount", "step"]].isnull().any().any():
                                st.error("Some step or amount values are missing or invalid.")
                            elif (clean_df["amount"] < 0).any():
                                st.error("Transaction amount cannot be negative.")
                            else:
                                clean_df["amount_log"] = np.log1p(clean_df["amount"])

                                features = clean_df[
                                    ["step", "amount_log", "type"]
                                ]

                                processed = preprocessor.transform(features)
                                fraud_scores = model.predict_proba(processed)[:, 1]

                                output = new_df.copy()
                                output["fraud_score"] = fraud_scores
                                output["prediction"] = (
                                    fraud_scores >= 0.20
                                ).astype(int)
                                output["decision"] = np.where(
                                    fraud_scores >= 0.20,
                                    "Review",
                                    "Approve"
                                )

                                st.success("Transaction analysis completed!")

                                a, b = st.columns(2)
                                a.metric(
                                    "Transactions Analyzed",
                                    f"{len(output):,}"
                                )
                                b.metric(
                                    "Transactions Marked for Review",
                                    f"{(output['decision'] == 'Review').sum():,}"
                                )

                                st.subheader("Prediction Results")
                                st.dataframe(output, use_container_width=True)

                                csv_data = output.to_csv(index=False).encode("utf-8")
                                st.download_button(
                                    "Download Prediction Results",
                                    data=csv_data,
                                    file_name="mobile_wallet_predictions.csv",
                                    mime="text/csv"
                                )

        except Exception as e:
            st.error(f"Unable to process the uploaded CSV: {e}")

# -----------------------------------------
# FOOTER
# -----------------------------------------
st.divider()
st.caption(
    "Academic project: Mobile Wallet Fraud and Suspicious Transaction Detection. "
    "Predictions are decision-support outputs, not proof of fraud."
)


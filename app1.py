import streamlit as st
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score
)

from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.ensemble import AdaBoostClassifier
from xgboost import XGBClassifier

import warnings
warnings.filterwarnings("ignore")

# ---------------------------------------------------
# PAGE CONFIG
# ---------------------------------------------------
st.set_page_config(
    page_title="Best model classifier",
    page_icon="🟥",
    layout="wide"
)

# ---------------------------------------------------
# CUSTOM THEME (YELLOW–BLACK)
# ---------------------------------------------------
st.markdown("""
<style>

/* Main app — bright white surface */
.stApp {
    background-color: #FFFFFF;
    color: #0B0B0B;   /* near-black text */
}

/* Sidebar — dark panel contrast on white UI */
[data-testid="stSidebar"] {
    background-color: #111111;
    color: #EDEDED;
}

/* Sidebar text */
[data-testid="stSidebar"] * {
    color: #EDEDED !important;
}

/* Headings — strong black */
h1, h2, h3, h4 {
    color: #0B0B0B;
    font-weight: 800;
}

/* Primary Buttons — solid dark theme */
.stButton > button {
    background-color: #0F0F0F;   /* deep black */
    color: #FFFFFF;
    border-radius: 8px;
    font-weight: 700;
    border: 1px solid #000000;
}

/* Button hover — metallic graphite */
.stButton > button:hover {
    background-color: #1A1A1A;
    color: #FFFFFF;
}

/* Metric Cards — bold dark accent on white */
[data-testid="metric-container"] {
    background-color: #FFFFFF;
    border-left: 6px solid #0F0F0F;   /* strong dark bar */
    padding: 12px 14px;
    border-radius: 10px;
    box-shadow: 0 6px 14px rgba(0,0,0,0.12);
}

/* Metric label */
[data-testid="metric-container"] > div > div > label {
    color: #2B2B2B;
    font-weight: 700;
}

/* Metric value */
[data-testid="metric-container"] > div > div > span {
    color: #000000;
    font-weight: 900;
}

</style>
""", unsafe_allow_html=True)
# ---------------------------------------------------
# EVALUATION FUNCTION
# ---------------------------------------------------
def evaluate(y_true, y_pred, y_prob):
    return {
        "Accuracy": accuracy_score(y_true, y_pred),
        "Precision": precision_score(y_true, y_pred),
        "Recall": recall_score(y_true, y_pred),
        "F1-score": f1_score(y_true, y_pred),
        "ROC-AUC": roc_auc_score(y_true, y_prob)
    }

# ---------------------------------------------------
# MODELS
# ---------------------------------------------------
MODELS = {
    "SVM": SVC(probability=True, random_state=42),
    "KNN": KNeighborsClassifier(),
    "Naive Bayes": GaussianNB(),
    "AdaBoost": AdaBoostClassifier(random_state=42),
    "XGBoost": XGBClassifier(
        random_state=42,
        eval_metric="logloss",
        use_label_encoder=False
    )
}

# ---------------------------------------------------
# PARAMETER GRIDS
# ---------------------------------------------------
PARAM_GRIDS = {
    "SVM": {
        "C": [0.1, 1, 10],
        "kernel": ["linear", "rbf"]
    },
    "KNN": {
        "n_neighbors": [3, 5, 7],
        "weights": ["uniform", "distance"]
    },
    "Naive Bayes": {
        "var_smoothing": np.logspace(0, -9, 5)
    },
    "AdaBoost": {
        "n_estimators": [50, 100],
        "learning_rate": [0.05, 0.1]
    },
    "XGBoost": {
        "n_estimators": [100, 200],
        "learning_rate": [0.05, 0.1],
        "max_depth": [3, 4]
    }
}

# ---------------------------------------------------
# HELPERS
# ---------------------------------------------------
def needs_scaling(model_name):
    return model_name in ["SVM", "KNN"]

# ---------------------------------------------------
# UI
# ---------------------------------------------------
st.title("🟥Best Model Classifier")

st.markdown("""
Upload a **financial dataset** to identify best model.

**Must Required columns:**  
`DSRI`, `GMI`, `AQI`, `SGI`, `DEPI`, `SGAI`, `ACCR`, `LEVI`, `Manipulator`
""")

uploaded_file = st.file_uploader("📁 Upload Excel File", type=["xlsx"])

if uploaded_file:
    try:
        df = pd.read_excel(uploaded_file)

        required_cols = [
            "DSRI", "GMI", "AQI", "SGI", "DEPI",
            "SGAI", "ACCR", "LEVI", "Manipulator"
        ]

        if not all(col in df.columns for col in required_cols):
            st.error("❌ Missing required columns")
            st.stop()

        X = df[required_cols[:-1]]
        y = df["Manipulator"].map({"No": 0, "Yes": 1})

        if y.isnull().any():
            st.error("❌ Manipulator column must contain only Yes / No")
            st.stop()

        # Sidebar
        st.sidebar.header("Settings")
        test_size = st.sidebar.slider("Test Size", 0.1, 0.5, 0.25, step=0.05)
        use_tuning = st.sidebar.checkbox("Enable Hyperparameter Tuning")
        run = st.sidebar.button("Run All Models")

        if run:
            X_train, X_test, y_train, y_test = train_test_split(
                X, y,
                test_size=test_size,
                random_state=42,
                stratify=y
            )

            results = []

            with st.spinner("Training models..."):
                for model_name, model in MODELS.items():

                    X_tr, X_te = X_train, X_test

                    if needs_scaling(model_name):
                        scaler = StandardScaler()
                        X_tr = scaler.fit_transform(X_train)
                        X_te = scaler.transform(X_test)

                    if use_tuning:
                        grid = GridSearchCV(
                            model,
                            PARAM_GRIDS[model_name],
                            cv=5,
                            scoring="roc_auc",
                            n_jobs=-1
                        )
                        grid.fit(X_tr, y_train)
                        model = grid.best_estimator_
                    else:
                        model.fit(X_tr, y_train)

                    y_pred = model.predict(X_te)
                    y_prob = model.predict_proba(X_te)[:, 1]

                    metrics = evaluate(y_test, y_pred, y_prob)

                    results.append({
                        "Model": model_name,
                        **metrics
                    })

            # Results table
            results_df = pd.DataFrame(results).round(4)

            st.subheader("✨Model Comparison Results")
            st.dataframe(results_df)

            # Best model selection
            best_model = results_df.sort_values(
                by="ROC-AUC", ascending=False
            ).iloc[0]

            st.success(
                f"""
 **Best Performing Algorithm**

• **Model:** {best_model['Model']}  
• **ROC-AUC:** {best_model['ROC-AUC']}  
• **F1-score:** {best_model['F1-score']}  
• **Recall:** {best_model['Recall']}
"""
            )

            # Beneish baseline
            st.markdown("---")
            st.subheader("📉 Beneish M-Score Baseline")
            st.dataframe(pd.DataFrame([{
                "Accuracy": 0.8364,
                "Precision": 0.5556,
                "Recall": 0.5000,
                "F1-score": 0.5263,
                "ROC-AUC": 0.9044
            }]).round(4))

    except Exception as e:
        st.error(f"❌ Error: {e}")

else:
    st.info("👆 Upload an Excel file to start analysis.")

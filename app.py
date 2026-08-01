"""
app.py
-------
Interactive Credit Scoring predictor (Streamlit).

Run with:
    streamlit run app.py

Loads the trained pipeline from models/credit_scoring_pipeline.joblib,
lets you enter an applicant's details in the browser, and returns a
live good/bad credit risk verdict with probability.
"""

import pathlib
import joblib
import pandas as pd
import streamlit as st

from feature_engineering import engineer_features, CATEGORICAL_OPTIONS, RAW_COLUMNS

ROOT = pathlib.Path(__file__).parent
MODEL_PATH = ROOT / "models" / "credit_scoring_pipeline.joblib"
OUT = ROOT / "outputs"

st.set_page_config(page_title="Credit Risk Predictor — Wareesha Khan", page_icon="\U0001F4B3", layout="wide")

# ---------------------------------------------------------------------------
# Theme (matches Credit_Risk_Report.html — dossier / ledger palette)
# ---------------------------------------------------------------------------
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Source+Serif+4:wght@600;700&family=IBM+Plex+Mono:wght@400;500;600&family=Inter:wght@400;500;600&display=swap');

html, body, [class*="css"]  { font-family: 'Inter', sans-serif; }
.stApp { background-color: #10151b; color: #e9e6dc; }
h1, h2, h3 { font-family: 'Source Serif 4', serif !important; color: #e9e6dc !important; }
[data-testid="stSidebar"] { background-color: #161d25; }
.case-tag {
  font-family: 'IBM Plex Mono', monospace; font-size: 12px; letter-spacing: 0.12em;
  color: #7c8794; text-transform: uppercase; margin-bottom: 2px;
}
.verdict-good, .verdict-bad {
  border-radius: 6px; padding: 22px 26px; margin-top: 10px; font-family: 'Inter', sans-serif;
}
.verdict-good { background: rgba(76,154,130,0.10); border-left: 4px solid #4c9a82; }
.verdict-bad  { background: rgba(181,86,60,0.12);  border-left: 4px solid #b5563c; }
.verdict-title { font-family: 'Source Serif 4', serif; font-size: 24px; font-weight: 700; margin-bottom: 4px; }
.verdict-good .verdict-title { color: #6fc2a6; }
.verdict-bad  .verdict-title { color: #d98468; }
.metric-mono { font-family: 'IBM Plex Mono', monospace; }
hr { border-color: rgba(232,230,222,0.10) !important; }
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


pipeline = load_model()

st.markdown('<div class="case-tag">CodeAlpha Internship &middot; Task 1 &middot; Live Predictor &middot; by Wareesha Khan</div>', unsafe_allow_html=True)
st.title("Credit Risk Predictor")
st.caption("Enter an applicant's details below. The model returns a live good / bad credit risk verdict, trained on the Statlog German Credit Data.")

tab_predict, tab_insights = st.tabs(["\U0001F50E  Predict", "\U0001F4CA  Model Insights"])

# ---------------------------------------------------------------------------
# TAB 1 — Predict
# ---------------------------------------------------------------------------
with tab_predict:
    with st.form("applicant_form"):
        st.subheader("Applicant Profile")
        c1, c2, c3 = st.columns(3)
        age = c1.number_input("Age", min_value=18, max_value=100, value=35)
        personal_status_sex = c2.selectbox("Personal status / sex", CATEGORICAL_OPTIONS["personal_status_sex"])
        job = c3.selectbox("Job type", CATEGORICAL_OPTIONS["job"])

        c4, c5, c6 = st.columns(3)
        housing = c4.selectbox("Housing", CATEGORICAL_OPTIONS["housing"])
        present_residence_since = c5.number_input("Years at present residence", min_value=0, max_value=50, value=3)
        people_liable = c6.number_input("People financially liable for", min_value=1, max_value=10, value=1)

        st.subheader("Loan Details")
        c7, c8, c9 = st.columns(3)
        purpose = c7.selectbox("Loan purpose", CATEGORICAL_OPTIONS["purpose"])
        credit_amount = c8.number_input("Credit amount (DM)", min_value=100, max_value=100000, value=3000, step=100)
        duration_months = c9.number_input("Duration (months)", min_value=1, max_value=120, value=24)

        c10, c11, c12 = st.columns(3)
        installment_rate_pct = c10.slider("Installment rate (% of disposable income)", 1, 4, 2)
        existing_credits_count = c11.number_input("Existing credits at this bank", min_value=0, max_value=10, value=1)
        other_installment_plans = c12.selectbox("Other installment plans", CATEGORICAL_OPTIONS["other_installment_plans"])

        st.subheader("Financial History")
        c13, c14, c15 = st.columns(3)
        checking_account_status = c13.selectbox("Checking account status", CATEGORICAL_OPTIONS["checking_account_status"])
        savings_account = c14.selectbox("Savings account", CATEGORICAL_OPTIONS["savings_account"])
        employment_since = c15.selectbox("Employed since", CATEGORICAL_OPTIONS["employment_since"])

        c16, c17, c18 = st.columns(3)
        credit_history = c16.selectbox("Credit history", CATEGORICAL_OPTIONS["credit_history"])
        other_debtors_guarantors = c17.selectbox("Other debtors / guarantors", CATEGORICAL_OPTIONS["other_debtors_guarantors"])
        property_ = c18.selectbox("Property", CATEGORICAL_OPTIONS["property"])

        c19, c20 = st.columns(2)
        telephone = c19.selectbox("Registered telephone", CATEGORICAL_OPTIONS["telephone"])
        foreign_worker = c20.selectbox("Foreign worker", CATEGORICAL_OPTIONS["foreign_worker"])

        submitted = st.form_submit_button("Run credit check", use_container_width=True)

    if submitted:
        row = {
            "checking_account_status": checking_account_status,
            "duration_months": duration_months,
            "credit_history": credit_history,
            "purpose": purpose,
            "credit_amount": credit_amount,
            "savings_account": savings_account,
            "employment_since": employment_since,
            "installment_rate_pct": installment_rate_pct,
            "personal_status_sex": personal_status_sex,
            "other_debtors_guarantors": other_debtors_guarantors,
            "present_residence_since": present_residence_since,
            "property": property_,
            "age": age,
            "other_installment_plans": other_installment_plans,
            "housing": housing,
            "existing_credits_count": existing_credits_count,
            "job": job,
            "people_liable": people_liable,
            "telephone": telephone,
            "foreign_worker": foreign_worker,
        }
        input_df = pd.DataFrame([row])[RAW_COLUMNS]
        input_df = engineer_features(input_df)

        proba_bad = pipeline.predict_proba(input_df)[0, 1]
        pred = pipeline.predict(input_df)[0]

        st.markdown("---")
        colA, colB = st.columns([2, 1])
        with colA:
            if pred == 0:
                st.markdown(f"""
                <div class="verdict-good">
                  <div class="verdict-title">&#10003; Good Credit Risk</div>
                  <div>This applicant profile resembles historically reliable borrowers. Estimated probability of default: <b>{proba_bad:.1%}</b></div>
                </div>""", unsafe_allow_html=True)
            else:
                st.markdown(f"""
                <div class="verdict-bad">
                  <div class="verdict-title">&#9888; Bad Credit Risk</div>
                  <div>This applicant profile resembles historically risky borrowers. Estimated probability of default: <b>{proba_bad:.1%}</b></div>
                </div>""", unsafe_allow_html=True)
        with colB:
            st.metric("Default probability", f"{proba_bad:.1%}")
            st.progress(min(max(proba_bad, 0.0), 1.0))

        st.caption("This is a model estimate for a student/internship project trained on 1,000 historical records — not a real credit decision.")

# ---------------------------------------------------------------------------
# TAB 2 — Model Insights
# ---------------------------------------------------------------------------
with tab_insights:
    st.subheader("Model Comparison")
    try:
        comp = pd.read_csv(OUT / "model_comparison.csv", index_col=0).sort_values("ROC-AUC", ascending=False)
        st.dataframe(comp.style.format("{:.3f}").highlight_max(subset=["ROC-AUC"], color="#2a3a33"), use_container_width=True)
    except FileNotFoundError:
        st.info("Run credit_scoring_model.py first to generate outputs/model_comparison.csv.")

    st.subheader("Charts")
    img_cols = st.columns(2)
    captions_and_files = [
        ("Class distribution", "class_distribution.png"),
        ("ROC curves", "roc_curves.png"),
        ("Confusion matrix", "confusion_matrix.png"),
        ("Feature importance", "feature_importance.png"),
    ]
    for i, (caption, fname) in enumerate(captions_and_files):
        fpath = OUT / fname
        if fpath.exists():
            img_cols[i % 2].image(str(fpath), caption=caption, use_container_width=True)

st.markdown("---")
st.caption("Built by **Wareesha Khan** &middot; CodeAlpha Machine Learning Internship &middot; Task 1: Credit Scoring Model", unsafe_allow_html=True)
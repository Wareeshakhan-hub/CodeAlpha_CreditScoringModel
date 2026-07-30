# CodeAlpha_CreditScoringModel

**CodeAlpha Machine Learning Internship — Task 1: Credit Scoring Model**

Predicts whether a loan applicant is a **good** or **bad** credit risk using past financial data, comparing Logistic Regression, Decision Tree, and Random Forest classifiers. Includes both a shareable static HTML report and a live interactive web predictor — see [How to Run](#️-how-to-run) below.

## 📊 Dataset

[Statlog (German Credit Data)](https://archive.ics.uci.edu/dataset/144/statlog+german+credit+data) — UCI Machine Learning Repository (Hofmann, 1994). 1,000 loan applicants, 20 attributes (income proxies, savings, checking account status, employment history, loan purpose, etc.), labeled good/bad credit risk.

## 🧠 Approach

1. **Data cleaning** — decode the dataset's coded categorical attributes (e.g. `A11`, `A34`) into readable labels.
2. **Feature engineering** — derive `credit_per_month` (repayment burden), `financial_cushion` (combined savings + checking strength), and `age_group`.
3. **Preprocessing** — `StandardScaler` for numeric features, `OneHotEncoder` for categorical features, wrapped in a single `ColumnTransformer` + `Pipeline` (no data leakage).
4. **Modeling** — train Logistic Regression, Decision Tree, and Random Forest with class-balanced weighting (dataset is 70/30 good/bad).
5. **Evaluation** — Precision, Recall, F1-Score, ROC-AUC, confusion matrix.
6. **Tuning** — `GridSearchCV` (5-fold CV) on the best baseline model.
7. **Persistence** — the final pipeline is saved with `joblib` for reuse on new applicants.

## 📈 Results

| Model | Precision | Recall | F1-Score | ROC-AUC |
|---|---|---|---|---|
| Random Forest | 0.64 | 0.65 | 0.64 | **0.81** |
| Logistic Regression | 0.55 | 0.80 | 0.65 | 0.80 |
| Decision Tree | 0.39 | 0.60 | 0.47 | 0.63 |

Random Forest gives the best overall ranking ability (ROC-AUC), while Logistic Regression catches more of the truly risky applicants (higher recall on "bad") — a useful trade-off to discuss depending on how costly a missed default is versus rejecting a safe borrower.

## 📁 Project Structure

```
CodeAlpha_CreditScoringModel/
├── data/
│   ├── german_credit_raw.csv       # original coded dataset
│   └── german_credit_clean.csv     # decoded, human-readable version
├── models/
│   └── credit_scoring_pipeline.joblib
├── outputs/
│   ├── class_distribution.png
│   ├── roc_curves.png
│   ├── confusion_matrix.png
│   ├── feature_importance.png
│   └── model_comparison.csv
├── feature_engineering.py          # shared feature logic (training + report + app)
├── prepare_data.py                 # cleans & decodes the raw dataset
├── credit_scoring_model.py         # full pipeline as a plain script
├── Credit_Scoring_Model.ipynb      # full pipeline as a notebook (with outputs)
├── generate_report.py              # builds Credit_Risk_Report.html
├── Credit_Risk_Report.html         # ⬅ static analysis report — just open in a browser
├── app.py                          # ⬅ interactive web predictor (Streamlit)
├── requirements.txt
└── README.md
```

## ▶️ How to Run

```bash
pip install -r requirements.txt
python prepare_data.py          # produces data/german_credit_clean.csv
python credit_scoring_model.py  # trains models, prints metrics, saves outputs/ and models/
```

Or open `Credit_Scoring_Model.ipynb` in Jupyter to see the full walkthrough with explanations and charts already run.

### 📄 Option A — Static report (no server, just a file)
```bash
python generate_report.py
```
This creates **`Credit_Risk_Report.html`** — double-click it (or open it in any browser). All charts are embedded, so it works completely offline and can be emailed or shared as-is. Re-run it any time after retraining to refresh the numbers.

### 🌐 Option B — Interactive predictor (live web app)
```bash
streamlit run app.py
```
This opens a page in your browser automatically (usually `http://localhost:8501`). Fill in an applicant's details in the **Predict** tab and get a live good/bad credit risk verdict with a default probability, generated using the saved model. The **Model Insights** tab shows the same comparison table and charts as the static report. Press `Ctrl+C` in the terminal to stop the server.

## ✅ CodeAlpha Submission Checklist

- [ ] Push this project to GitHub in a repo named exactly `CodeAlpha_CreditScoringModel`
- [ ] Record a short video walking through the project and post it on LinkedIn, tagging **@CodeAlpha**, with the GitHub repo link
- [ ] Submit the completed task via the Submission Form shared in your CodeAlpha WhatsApp group
- [ ] Complete 2–3 total tasks from the task list to be eligible for the completion certificate

## 📚 Citation

Hofmann, H. (1994). *Statlog (German Credit Data)* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5NC77

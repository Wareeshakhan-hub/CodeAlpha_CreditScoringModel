# CodeAlpha_CreditScoringModel

**CodeAlpha Machine Learning Internship — Task 1: Credit Scoring Model**
*by Wareesha Khan*

## 👋 Overview

This is my submission for Task 1 of the CodeAlpha ML internship. The goal was to predict whether a loan applicant is a **good** or **bad** credit risk from their financial history. I went a bit beyond the base requirement — on top of the core Logistic Regression / Decision Tree / Random Forest comparison, I engineered three of my own features, added XGBoost as a fourth model, re-tuned the hyperparameter search, and built two extra ways to actually *use* the model instead of just reading metrics off a terminal: a shareable static report and a live interactive predictor.

## 📊 Dataset

[Statlog (German Credit Data)](https://archive.ics.uci.edu/dataset/144/statlog+german+credit+data) — UCI Machine Learning Repository (Hofmann, 1994). 1,000 loan applicants, 20 attributes (income proxies, savings, checking account status, employment history, loan purpose, etc.), labeled good/bad credit risk. I kept this dataset rather than swapping in a Kaggle one because it's a well-documented, standard benchmark for credit scoring specifically — every column has a real financial meaning, which made feature engineering meaningful instead of arbitrary. See **[Swapping in a Different Dataset](#-swapping-in-a-different-dataset)** below if you want to point this project at something else, like Kaggle's "Give Me Some Credit."

## 🧠 My Approach

1. **Data cleaning** (`prepare_data.py`) — decode the dataset's coded categorical attributes (e.g. `A11`, `A34`) into readable labels.
2. **Feature engineering** (`feature_engineering.py`) — six engineered signals, three from the original build and three I added afterward (details below).
3. **Preprocessing** — `StandardScaler` for numeric features, `OneHotEncoder` for categorical features, wrapped in a single `ColumnTransformer` + `Pipeline` so there's no data leakage between train and test.
4. **Modeling** — train Logistic Regression, Decision Tree, Random Forest, **and XGBoost**, all with class-balanced handling (the dataset is 70/30 good/bad, so this matters).
5. **Evaluation** — Precision, Recall, F1-Score, ROC-AUC, confusion matrix.
6. **Tuning** — `GridSearchCV` (5-fold CV) on whichever baseline model wins, with a dedicated search grid per model type (including one for XGBoost's `n_estimators` / `max_depth` / `learning_rate`).
7. **Persistence** — the final pipeline is saved with `joblib` so `app.py` and `generate_report.py` can reuse it without retraining.

## 🛠 Feature Engineering — What I Added

The base version had `credit_per_month`, `financial_cushion`, and `age_group`. I added three more:

| Feature | What it captures | Why I built it this way |
|---|---|---|
| `debt_to_income_ratio` | Monthly credit burden scaled by installment-rate bracket | The dataset has no raw income column, so I couldn't compute a textbook DTI ratio. `installment_rate_pct` is already coded as "installment as % of disposable income" (1=lowest bracket to 4=highest), so I used it as an income proxy: `credit_per_month * installment_rate_pct / 100`. I'm upfront about this being an approximation, not a real DTI. |
| `credit_history_score` | Ordinal 0–4 quality of past credit history | `credit_history` is categorical (e.g. "critical account", "delay in past", "all credits paid duly"). One-hot encoding already lets the model use it, but collapsing it into a single ordinal number gives tree models an easy monotonic signal to split on directly. |
| `stability_score` | Years in current job + years at current residence | Two separate columns (`employment_since`, `present_residence_since`) both hint at the same underlying thing — how "settled" an applicant is — so I combined them into one score. |

The boxplots in `outputs/engineered_features_boxplot.png` (and in the HTML report) show these actually separate good vs. bad applicants reasonably well — `credit_history_score` in particular has a clean, consistent gap between the two classes.

## 📈 Results

| Model | Precision | Recall | F1-Score | ROC-AUC |
|---|---|---|---|---|
| Random Forest | 0.67 | 0.65 | 0.66 | **0.82** |
| Logistic Regression | 0.55 | 0.80 | 0.65 | 0.81 |
| XGBoost | 0.57 | 0.63 | 0.60 | 0.78 |
| Decision Tree | 0.43 | 0.67 | 0.53 | 0.66 |

**Random Forest** came out on top by ROC-AUC and stayed on top after tuning (0.81 ROC-AUC tuned, params: `max_depth=10, min_samples_leaf=5, n_estimators=200`). Honestly, I expected XGBoost to beat it — it didn't here, most likely because 1,000 rows is a small dataset for boosting to show its usual edge, and Random Forest's variance-reduction through averaging works well at this scale. **Logistic Regression** is the one I'd actually recommend pairing alongside Random Forest in a real setting: it catches 80% of truly bad applicants (recall), which matters more than raw ranking quality when a missed default is expensive.

One thing that surprised me while testing the live predictor: applicants coded as `"no checking account"` are historically *less* risky in this dataset than applicants with an overdrawn (`< 0 DM`) checking account — counter-intuitive at first glance, but it's a well-known quirk of this specific dataset (people without a checking account here skew toward a different, often more stable, applicant profile). Worth mentioning if you're presenting this project.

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
│   ├── correlation_heatmap.png             # new
│   ├── engineered_features_boxplot.png     # new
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
python credit_scoring_model.py  # trains all 4 models, prints metrics, saves outputs/ and models/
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

## 🔄 Swapping in a Different Dataset

The pipeline expects a cleaned CSV with these raw columns plus a `default` target (0=good, 1=bad) — see `RAW_COLUMNS` in `feature_engineering.py` for the exact list. To point this at a different dataset (e.g. a Kaggle credit dataset):

1. Download the new raw CSV yourself (I don't have internet access to Kaggle from this environment, so this step is manual).
2. Update `prepare_data.py` to map that dataset's raw columns/codes onto the same `RAW_COLUMNS` names and categories used here (or adjust `feature_engineering.py`'s `CATEGORICAL_OPTIONS` / rank dictionaries to match the new dataset's categories).
3. Everything downstream — training, tuning, the report, and the app — works unchanged, since they all read from `data/german_credit_clean.csv` and the shared `engineer_features()` function.

## ✅ CodeAlpha Submission Checklist

- [ ] Push this project to GitHub in a repo named exactly `CodeAlpha_CreditScoringModel`
- [ ] Record a short video walking through the project and post it on LinkedIn, tagging **@CodeAlpha**, with the GitHub repo link
- [ ] Submit the completed task via the Submission Form shared in your CodeAlpha WhatsApp group
- [ ] Complete 2–3 total tasks from the task list to be eligible for the completion certificate

## 📚 Citation

Hofmann, H. (1994). *Statlog (German Credit Data)* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5NC77

---
*Built by Wareesha Khan for the CodeAlpha Machine Learning Internship.*

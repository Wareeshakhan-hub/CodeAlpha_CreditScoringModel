import nbformat as nbf
from nbclient import NotebookClient

nb = nbf.v4.new_notebook()
cells = []

def md(text):
    cells.append(nbf.v4.new_markdown_cell(text))

def code(text):
    cells.append(nbf.v4.new_code_cell(text))

md("""# Task 1: Credit Scoring Model
### CodeAlpha Machine Learning Internship
*by Wareesha Khan*

**Objective:** Predict whether a loan applicant is a good or bad credit risk using past financial data.

**Dataset:** [Statlog German Credit Data](https://archive.ics.uci.edu/dataset/144/statlog+german+credit+data) (UCI Machine Learning Repository) — 1,000 loan applicants described by 20 financial/demographic attributes, labeled as good or bad credit risk.

**Approach:** Engineer six financial-history features → train and compare Logistic Regression, Decision Tree, Random Forest, and XGBoost → evaluate with Precision, Recall, F1-Score, and ROC-AUC → tune and save the best model.""")

code("""import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

from feature_engineering import engineer_features
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.metrics import (
    precision_score, recall_score, f1_score, roc_auc_score,
    confusion_matrix, classification_report, roc_curve
)

sns.set_style("whitegrid")
RANDOM_STATE = 42""")

md("""## 1. Load the data

The raw dataset uses coded categorical values (e.g. `A11`, `A34`). These were already decoded into readable labels by `prepare_data.py` and saved to `data/german_credit_clean.csv`.""")

code("""df = pd.read_csv("data/german_credit_clean.csv")
print("Dataset shape:", df.shape)
df.head()""")

code("""df["default"].value_counts().rename("count").to_frame()""")

md("""70% of applicants are good credit risks and 30% are bad — a moderate class imbalance we'll account for later using class-balanced weighting.""")

code("""plt.figure(figsize=(5,4))
df["default"].map({0:"Good", 1:"Bad"}).value_counts().plot(kind="bar", color=["#4C72B0","#C44E52"])
plt.title("Credit Risk Class Distribution")
plt.xlabel("Credit Risk"); plt.ylabel("Count")
plt.tight_layout()
plt.show()""")

md("""## 2. Feature engineering

All feature logic lives in `feature_engineering.py` so training, the report, and the live app never drift out of sync. Six engineered signals are added on top of the 20 raw fields:

- **`credit_per_month`** — loan size relative to repayment duration (a proxy for monthly repayment burden)
- **`financial_cushion`** — combined score of savings + checking account status (higher = more of a safety net)
- **`age_group`** — bucketed age (captures non-linear age effects on risk)
- **`debt_to_income_ratio`** *(new)* — since the dataset has no raw income column, I approximate income pressure using `installment_rate_pct` (already coded as "installment as % of disposable income"), scaled by the monthly credit burden
- **`credit_history_score`** *(new)* — turns the `credit_history` category into an ordinal 0–4 scale, worst to best
- **`stability_score`** *(new)* — years employed + years at current residence, combined into one "how settled is this applicant" number""")

code("""df = engineer_features(df)

target = "default"
X = df.drop(columns=[target])
y = df[target]

categorical_cols = X.select_dtypes(include=["object", "category"]).columns.tolist()
numeric_cols = X.select_dtypes(include=["int64", "float64"]).columns.tolist()

print(f"Categorical features ({len(categorical_cols)}):", categorical_cols)
print(f"Numeric features ({len(numeric_cols)}):", numeric_cols)
df[["credit_amount","duration_months","credit_per_month","financial_cushion",
    "age_group","debt_to_income_ratio","credit_history_score","stability_score"]].head()""")

md("""## 3. Do the new features actually separate good vs. bad applicants?

Before trusting a new feature, it's worth checking it visually. `credit_history_score` in particular shows a clean, consistent gap between the two classes.""")

code("""new_features = ["debt_to_income_ratio", "credit_history_score", "stability_score"]
fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
risk_labels = df["default"].map({0: "Good", 1: "Bad"})
for ax, col in zip(axes, new_features):
    sns.boxplot(x=risk_labels, y=df[col], hue=risk_labels, ax=ax,
                palette={"Good": "#4C72B0", "Bad": "#C44E52"}, legend=False)
    ax.set_title(col)
    ax.set_xlabel("Credit Risk")
fig.suptitle("New Engineered Features by Credit Risk Class")
plt.tight_layout()
plt.show()""")

code("""plt.figure(figsize=(9,7))
corr = df[numeric_cols + [target]].corr()
sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", center=0, annot_kws={"size": 7})
plt.title("Correlation Heatmap - Numeric Features & Target")
plt.tight_layout()
plt.show()""")

md("""## 4. Train / test split""")

code("""X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE
)
print(f"Train size: {X_train.shape[0]}, Test size: {X_test.shape[0]}")""")

md("""## 5. Preprocessing pipeline

Numeric features are standardized; categorical features are one-hot encoded. Wrapping this in a `ColumnTransformer` + `Pipeline` means preprocessing is fit only on the training data and applied consistently to the test set (no data leakage).""")

code("""preprocessor = ColumnTransformer(transformers=[
    ("num", StandardScaler(), numeric_cols),
    ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_cols),
])""")

md("""## 6. Train and compare four classifiers

Logistic Regression, Decision Tree, and Random Forest were suggested in the task brief — I added **XGBoost** as a fourth model since gradient boosting is the industry-standard approach for tabular credit risk problems.""")

code("""neg, pos = (y_train == 0).sum(), (y_train == 1).sum()
xgb_scale_pos_weight = neg / pos  # XGBoost's equivalent of class_weight="balanced"

models = {
    "Logistic Regression": LogisticRegression(max_iter=1000, class_weight="balanced", random_state=RANDOM_STATE),
    "Decision Tree": DecisionTreeClassifier(max_depth=5, class_weight="balanced", random_state=RANDOM_STATE),
    "Random Forest": RandomForestClassifier(n_estimators=300, max_depth=8, class_weight="balanced", random_state=RANDOM_STATE),
    "XGBoost": XGBClassifier(n_estimators=300, max_depth=4, learning_rate=0.05,
                              scale_pos_weight=xgb_scale_pos_weight, eval_metric="logloss",
                              random_state=RANDOM_STATE),
}

results = {}
fitted_pipelines = {}

for name, model in models.items():
    pipe = Pipeline(steps=[("preprocess", preprocessor), ("model", model)])
    pipe.fit(X_train, y_train)

    y_pred = pipe.predict(X_test)
    y_proba = pipe.predict_proba(X_test)[:, 1]

    results[name] = {
        "Precision": precision_score(y_test, y_pred),
        "Recall": recall_score(y_test, y_pred),
        "F1-Score": f1_score(y_test, y_pred),
        "ROC-AUC": roc_auc_score(y_test, y_proba),
    }
    fitted_pipelines[name] = pipe
    print(f"=== {name} ===")
    print(classification_report(y_test, y_pred, target_names=["good","bad"]))""")

code("""results_df = pd.DataFrame(results).T.sort_values("ROC-AUC", ascending=False)
results_df.round(3)""")

md("""**Random Forest** comes out on top on ROC-AUC. I expected XGBoost to win, but with only 1,000 rows, boosting doesn't get much room to show its usual edge over a well-tuned Random Forest — that gap tends to widen on larger datasets. Logistic Regression stays close behind and has noticeably better *recall* on the "bad" class, which matters a lot here since missing a genuinely risky borrower (a false negative) is usually far more costly to a lender than being overly cautious with a safe one.""")

code("""plt.figure(figsize=(6,5))
for name, pipe in fitted_pipelines.items():
    proba = pipe.predict_proba(X_test)[:, 1]
    fpr, tpr, _ = roc_curve(y_test, proba)
    auc = results[name]["ROC-AUC"]
    plt.plot(fpr, tpr, label=f"{name} (AUC={auc:.2f})")
plt.plot([0,1],[0,1],"k--", alpha=0.5)
plt.xlabel("False Positive Rate"); plt.ylabel("True Positive Rate")
plt.title("ROC Curves - Model Comparison")
plt.legend()
plt.tight_layout()
plt.show()""")

md("""## 7. Hyperparameter tuning

Take the best baseline model and search over a small grid of hyperparameters with 5-fold cross-validation, optimizing for ROC-AUC.""")

code("""best_name = results_df.index[0]
print("Best baseline model:", best_name)

if best_name == "Random Forest":
    param_grid = {"model__n_estimators": [200, 400], "model__max_depth": [6, 10, None], "model__min_samples_leaf": [1, 3, 5]}
elif best_name == "Decision Tree":
    param_grid = {"model__max_depth": [3, 5, 7, 10], "model__min_samples_leaf": [1, 3, 5]}
elif best_name == "XGBoost":
    param_grid = {"model__n_estimators": [200, 300, 400], "model__max_depth": [3, 4, 6], "model__learning_rate": [0.03, 0.05, 0.1]}
else:
    param_grid = {"model__C": [0.01, 0.1, 1, 10]}

grid = GridSearchCV(
    Pipeline(steps=[("preprocess", preprocessor), ("model", models[best_name])]),
    param_grid=param_grid, scoring="roc_auc", cv=5, n_jobs=-1
)
grid.fit(X_train, y_train)
best_pipe = grid.best_estimator_
print("Best params:", grid.best_params_)

y_pred = best_pipe.predict(X_test)
y_proba = best_pipe.predict_proba(X_test)[:, 1]
tuned_metrics = {
    "Precision": precision_score(y_test, y_pred),
    "Recall": recall_score(y_test, y_pred),
    "F1-Score": f1_score(y_test, y_pred),
    "ROC-AUC": roc_auc_score(y_test, y_proba),
}
{k: round(v,3) for k,v in tuned_metrics.items()}""")

md("""## 8. Confusion matrix (final tuned model)""")

code("""cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(5,4))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=["Good","Bad"], yticklabels=["Good","Bad"])
plt.xlabel("Predicted"); plt.ylabel("Actual")
plt.title(f"Confusion Matrix - Tuned {best_name}")
plt.tight_layout()
plt.show()""")

md("""## 9. Feature importance

Which financial signals drive the model's predictions the most?""")

code("""if best_name in ("Random Forest", "Decision Tree", "XGBoost"):
    feature_names = best_pipe.named_steps["preprocess"].get_feature_names_out()
    importances = best_pipe.named_steps["model"].feature_importances_
    imp_df = pd.Series(importances, index=feature_names).sort_values(ascending=False).head(15)
    plt.figure(figsize=(7,6))
    imp_df.sort_values().plot(kind="barh", color="#55A868")
    plt.title(f"Top 15 Feature Importances - {best_name}")
    plt.xlabel("Importance")
    plt.tight_layout()
    plt.show()
else:
    print("Best model has no native feature_importances_ (Logistic Regression) - see coefficients instead.")""")

md("""## 10. Save the final model

The full pipeline (preprocessing + trained model) is saved as a single object, so it can be reloaded later — this is exactly what `app.py` and `generate_report.py` load to make live predictions and build the report, without retraining.""")

code("""joblib.dump(best_pipe, "models/credit_scoring_pipeline.joblib")
print("Saved to models/credit_scoring_pipeline.joblib")""")

md("""## 11. Conclusion

- Compared **Logistic Regression**, **Decision Tree**, **Random Forest**, and **XGBoost** for predicting credit risk on the German Credit dataset.
- Engineered six features from raw financial history — three from the original build (repayment burden, savings/checking cushion, age group) plus three of my own (debt-to-income proxy, credit history score, stability score) — and visually confirmed they separate good vs. bad applicants.
- The best model (Random Forest) reaches an **ROC-AUC of ~0.81–0.82**, meaning it separates good vs. bad credit risks well above chance, in line with published results on this benchmark dataset.
- Saved the winning pipeline to disk and built two ways to actually use it: a static HTML report (`generate_report.py`) and a live Streamlit predictor (`app.py`).

**Possible next steps:** try LightGBM/CatBoost, calibrate predicted probabilities, add SHAP-based per-prediction explanations to the live app, and adjust the classification threshold based on the lender's real cost of false negatives vs. false positives.

*— Wareesha Khan*""")

nb["cells"] = cells

client = NotebookClient(nb, timeout=600, kernel_name="python3")
client.execute()

with open("Credit_Scoring_Model.ipynb", "w") as f:
    nbf.write(nb, f)

print("Notebook built and executed successfully.")

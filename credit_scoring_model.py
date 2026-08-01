"""
credit_scoring_model.py
------------------------
CodeAlpha Machine Learning Internship - Task 1: Credit Scoring Model
By Wareesha Khan

Predicts whether a loan applicant is a good or bad credit risk using the
Statlog German Credit Data. Trains and compares Logistic Regression,
Decision Tree, Random Forest, and XGBoost classifiers, then evaluates each
with Precision, Recall, F1-Score, and ROC-AUC.

Engineered features (see feature_engineering.py): credit_per_month,
financial_cushion, age_group, debt_to_income_ratio, credit_history_score,
and stability_score.
"""

import warnings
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
RANDOM_STATE = 42

# ---------------------------------------------------------------------------
# 1. Load data
# ---------------------------------------------------------------------------
df = pd.read_csv("data/german_credit_clean.csv")
print("Dataset shape:", df.shape)
print(df["default"].value_counts())

# ---------------------------------------------------------------------------
# 2. Feature engineering (shared with app.py / generate_report.py via
#    feature_engineering.py so training and prediction never drift apart)
# ---------------------------------------------------------------------------
df = engineer_features(df)

target = "default"
X = df.drop(columns=[target])
y = df[target]

categorical_cols = X.select_dtypes(include=["object", "category"]).columns.tolist()
numeric_cols = X.select_dtypes(include=["int64", "float64"]).columns.tolist()
print("\nCategorical features:", categorical_cols)
print("Numeric features:", numeric_cols)

# ---------------------------------------------------------------------------
# 3. Train / test split
# ---------------------------------------------------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE
)
print(f"\nTrain size: {X_train.shape[0]}, Test size: {X_test.shape[0]}")

# ---------------------------------------------------------------------------
# 4. Preprocessing pipeline
# ---------------------------------------------------------------------------
preprocessor = ColumnTransformer(transformers=[
    ("num", StandardScaler(), numeric_cols),
    ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_cols),
])

# ---------------------------------------------------------------------------
# 5. Define models
# ---------------------------------------------------------------------------
# XGBoost has no built-in class_weight="balanced" option like sklearn models,
# so we compute the equivalent imbalance ratio by hand for scale_pos_weight.
neg, pos = (y_train == 0).sum(), (y_train == 1).sum()
xgb_scale_pos_weight = neg / pos

models = {
    "Logistic Regression": LogisticRegression(max_iter=1000, class_weight="balanced", random_state=RANDOM_STATE),
    "Decision Tree": DecisionTreeClassifier(max_depth=5, class_weight="balanced", random_state=RANDOM_STATE),
    "Random Forest": RandomForestClassifier(n_estimators=300, max_depth=8, class_weight="balanced", random_state=RANDOM_STATE),
    "XGBoost": XGBClassifier(
        n_estimators=300, max_depth=4, learning_rate=0.05,
        scale_pos_weight=xgb_scale_pos_weight, eval_metric="logloss",
        random_state=RANDOM_STATE,
    ),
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

    print(f"\n=== {name} ===")
    print(classification_report(y_test, y_pred, target_names=["good", "bad"]))

results_df = pd.DataFrame(results).T.sort_values("ROC-AUC", ascending=False)
print("\n=== Model Comparison ===")
print(results_df.round(3))
results_df.to_csv("outputs/model_comparison.csv")

# ---------------------------------------------------------------------------
# 6. Pick best model (by ROC-AUC) and tune it a bit further
# ---------------------------------------------------------------------------
best_name = results_df.index[0]
print(f"\nBest baseline model: {best_name}")

if best_name == "Random Forest":
    param_grid = {
        "model__n_estimators": [200, 400],
        "model__max_depth": [6, 10, None],
        "model__min_samples_leaf": [1, 3, 5],
    }
elif best_name == "Decision Tree":
    param_grid = {
        "model__max_depth": [3, 5, 7, 10],
        "model__min_samples_leaf": [1, 3, 5],
    }
elif best_name == "XGBoost":
    param_grid = {
        "model__n_estimators": [200, 300, 400],
        "model__max_depth": [3, 4, 6],
        "model__learning_rate": [0.03, 0.05, 0.1],
    }
else:
    param_grid = {
        "model__C": [0.01, 0.1, 1, 10],
    }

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
print("Tuned model metrics:", {k: round(v, 3) for k, v in tuned_metrics.items()})

# ---------------------------------------------------------------------------
# 7. Save the best model
# ---------------------------------------------------------------------------
joblib.dump(best_pipe, "models/credit_scoring_pipeline.joblib")
print("\nSaved best model to models/credit_scoring_pipeline.joblib")

# ---------------------------------------------------------------------------
# 8. Visualizations
# ---------------------------------------------------------------------------
# 8a. Class balance
plt.figure(figsize=(5, 4))
df["default"].map({0: "Good", 1: "Bad"}).value_counts().plot(kind="bar", color=["#4C72B0", "#C44E52"])
plt.title("Credit Risk Class Distribution")
plt.xlabel("Credit Risk")
plt.ylabel("Count")
plt.tight_layout()
plt.savefig("outputs/class_distribution.png", dpi=120)
plt.close()

# 8b. ROC curves for all baseline models
plt.figure(figsize=(6, 5))
for name, pipe in fitted_pipelines.items():
    proba = pipe.predict_proba(X_test)[:, 1]
    fpr, tpr, _ = roc_curve(y_test, proba)
    auc = results[name]["ROC-AUC"]
    plt.plot(fpr, tpr, label=f"{name} (AUC={auc:.2f})")
plt.plot([0, 1], [0, 1], "k--", alpha=0.5)
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curves - Model Comparison")
plt.legend()
plt.tight_layout()
plt.savefig("outputs/roc_curves.png", dpi=120)
plt.close()

# 8c. Confusion matrix for best (tuned) model
cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(5, 4))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=["Good", "Bad"], yticklabels=["Good", "Bad"])
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title(f"Confusion Matrix - Tuned {best_name}")
plt.tight_layout()
plt.savefig("outputs/confusion_matrix.png", dpi=120)
plt.close()

# 8d. Feature importance (tree-based models only)
if best_name in ("Random Forest", "Decision Tree", "XGBoost"):
    feature_names = best_pipe.named_steps["preprocess"].get_feature_names_out()
    importances = best_pipe.named_steps["model"].feature_importances_
    imp_df = pd.Series(importances, index=feature_names).sort_values(ascending=False).head(15)
    plt.figure(figsize=(7, 6))
    imp_df.sort_values().plot(kind="barh", color="#55A868")
    plt.title(f"Top 15 Feature Importances - {best_name}")
    plt.xlabel("Importance")
    plt.tight_layout()
    plt.savefig("outputs/feature_importance.png", dpi=120)
    plt.close()

print("\nAll plots saved to outputs/")

# ---------------------------------------------------------------------------
# 9. Extra visualizations (Wareesha's additions)
# ---------------------------------------------------------------------------
# 9a. Correlation heatmap — how the numeric features (incl. new engineered
#     ones) relate to each other and to the target
plt.figure(figsize=(9, 7))
corr = df[numeric_cols + [target]].corr()
sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", center=0, annot_kws={"size": 7})
plt.title("Correlation Heatmap - Numeric Features & Target")
plt.tight_layout()
plt.savefig("outputs/correlation_heatmap.png", dpi=120)
plt.close()

# 9b. How well the new engineered features separate good vs bad applicants
new_features = ["debt_to_income_ratio", "credit_history_score", "stability_score"]
fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
risk_labels = df["default"].map({0: "Good", 1: "Bad"})
for ax, col in zip(axes, new_features):
    sns.boxplot(x=risk_labels, y=df[col], hue=risk_labels, ax=ax,
                palette={"Good": "#4C72B0", "Bad": "#C44E52"}, legend=False)
    ax.set_title(col)
    ax.set_xlabel("Credit Risk")
fig.suptitle("New Engineered Features by Credit Risk Class")
plt.tight_layout()
plt.savefig("outputs/engineered_features_boxplot.png", dpi=120)
plt.close()

print("Extra plots (correlation heatmap, engineered feature boxplots) saved to outputs/")
print("Done.")

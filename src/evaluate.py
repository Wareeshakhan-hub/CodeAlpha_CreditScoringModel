"""
evaluate.py
-------------
Evaluates trained models using the metrics required by Task 1:
    - Precision
    - Recall
    - F1-Score
    - ROC-AUC

Also produces:
    - A confusion matrix plot for each model
    - A combined ROC curve comparison plot
    - A feature importance plot for the Random Forest model
    - A CSV summary of all metrics (outputs/model_comparison.csv)
"""

import matplotlib
matplotlib.use("Agg")  # no display needed, just save files
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    roc_curve,
    confusion_matrix,
    accuracy_score,
    classification_report,
)


def evaluate_model(model, X_test, y_test, model_name: str) -> dict:
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]

    metrics = {
        "model": model_name,
        "accuracy": accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred),
        "recall": recall_score(y_test, y_pred),
        "f1_score": f1_score(y_test, y_pred),
        "roc_auc": roc_auc_score(y_test, y_proba),
    }

    print(f"\n===== {model_name} =====")
    print(classification_report(y_test, y_pred, target_names=["Not Creditworthy", "Creditworthy"]))
    print(f"ROC-AUC: {metrics['roc_auc']:.4f}")

    return metrics


def plot_confusion_matrix(model, X_test, y_test, model_name: str, out_dir: str = "outputs"):
    y_pred = model.predict(X_test)
    cm = confusion_matrix(y_test, y_pred)

    plt.figure(figsize=(5, 4))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["Not Creditworthy", "Creditworthy"],
        yticklabels=["Not Creditworthy", "Creditworthy"],
    )
    plt.title(f"Confusion Matrix - {model_name}")
    plt.ylabel("Actual")
    plt.xlabel("Predicted")
    plt.tight_layout()
    plt.savefig(f"{out_dir}/confusion_matrix_{model_name}.png", dpi=150)
    plt.close()


def plot_roc_comparison(models: dict, X_test, y_test, out_dir: str = "outputs"):
    plt.figure(figsize=(6, 5))
    for name, model in models.items():
        y_proba = model.predict_proba(X_test)[:, 1]
        fpr, tpr, _ = roc_curve(y_test, y_proba)
        auc_val = roc_auc_score(y_test, y_proba)
        plt.plot(fpr, tpr, label=f"{name} (AUC = {auc_val:.3f})")

    plt.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Random Guess")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curve Comparison")
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(f"{out_dir}/roc_curve_comparison.png", dpi=150)
    plt.close()


def plot_feature_importance(model, feature_names, model_name: str, out_dir: str = "outputs"):
    clf = model.named_steps["clf"]
    if not hasattr(clf, "feature_importances_"):
        return
    importances = pd.Series(clf.feature_importances_, index=feature_names).sort_values(ascending=False).head(12)

    plt.figure(figsize=(7, 5))
    sns.barplot(x=importances.values, y=importances.index, color="#4C72B0")
    plt.title(f"Top Feature Importances - {model_name}")
    plt.xlabel("Importance")
    plt.tight_layout()
    plt.savefig(f"{out_dir}/feature_importance_{model_name}.png", dpi=150)
    plt.close()


def run_full_evaluation(trained_models: dict, X_test, y_test, out_dir: str = "outputs"):
    all_metrics = []
    for name, model in trained_models.items():
        metrics = evaluate_model(model, X_test, y_test, name)
        all_metrics.append(metrics)
        plot_confusion_matrix(model, X_test, y_test, name, out_dir)

    plot_roc_comparison(trained_models, X_test, y_test, out_dir)

    if "random_forest" in trained_models:
        plot_feature_importance(trained_models["random_forest"], X_test.columns, "random_forest", out_dir)

    results_df = pd.DataFrame(all_metrics).sort_values("roc_auc", ascending=False)
    results_df.to_csv(f"{out_dir}/model_comparison.csv", index=False)
    print("\n===== Model Comparison Summary =====")
    print(results_df.to_string(index=False))
    return results_df


if __name__ == "__main__":
    import sys

    sys.path.insert(0, ".")
    from src.data_preprocessing import load_data, clean_data, split_data
    from src.feature_engineering import engineer_features
    from src.train_models import train_all_models

    df = load_data("data/credit_data.csv")
    df = clean_data(df)
    df = engineer_features(df)
    X_train, X_test, y_train, y_test = split_data(df)

    trained = train_all_models(X_train, y_train)
    run_full_evaluation(trained, X_test, y_test)

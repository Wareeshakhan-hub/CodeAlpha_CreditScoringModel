"""
train_models.py
------------------
Trains three classification models required by Task 1:
    1. Logistic Regression
    2. Decision Tree
    3. Random Forest

Scales numeric features for Logistic Regression (trees don't need scaling,
but we keep a consistent pipeline for simplicity and reproducibility).
"""

import joblib
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline


def build_models() -> dict:
    """Returns a dict of {model_name: sklearn Pipeline} ready to be trained."""

    models = {
        "logistic_regression": Pipeline(
            steps=[
                ("scaler", StandardScaler()),
                ("clf", LogisticRegression(max_iter=1000, random_state=42)),
            ]
        ),
        "decision_tree": Pipeline(
            steps=[
                ("clf", DecisionTreeClassifier(max_depth=6, min_samples_leaf=20, random_state=42)),
            ]
        ),
        "random_forest": Pipeline(
            steps=[
                (
                    "clf",
                    RandomForestClassifier(
                        n_estimators=300,
                        max_depth=10,
                        min_samples_leaf=5,
                        random_state=42,
                        n_jobs=-1,
                    ),
                ),
            ]
        ),
    }
    return models


def train_all_models(X_train, y_train) -> dict:
    models = build_models()
    trained = {}
    for name, pipeline in models.items():
        pipeline.fit(X_train, y_train)
        trained[name] = pipeline
    return trained


def save_models(trained_models: dict, out_dir: str = "models") -> None:
    for name, model in trained_models.items():
        joblib.dump(model, f"{out_dir}/{name}.pkl")
        print(f"Saved {out_dir}/{name}.pkl")


if __name__ == "__main__":
    import sys

    sys.path.insert(0, ".")
    from src.data_preprocessing import load_data, clean_data, split_data
    from src.feature_engineering import engineer_features

    df = load_data("data/credit_data.csv")
    df = clean_data(df)
    df = engineer_features(df)
    X_train, X_test, y_train, y_test = split_data(df)

    trained = train_all_models(X_train, y_train)
    save_models(trained)

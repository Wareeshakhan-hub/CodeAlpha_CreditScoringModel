"""
main.py
---------
CodeAlpha Machine Learning Internship - Task 1: Credit Scoring Model

Runs the full pipeline end-to-end:
    1. Generate dataset (only if it doesn't already exist)
    2. Load + clean data
    3. Feature engineering
    4. Train/test split
    5. Train Logistic Regression, Decision Tree, Random Forest
    6. Evaluate with Precision, Recall, F1-Score, ROC-AUC
    7. Save trained models + evaluation plots to disk

Usage:
    python main.py
"""

import os
import sys

sys.path.insert(0, os.path.dirname(__file__))

from src.data_preprocessing import load_data, clean_data, split_data
from src.feature_engineering import engineer_features
from src.train_models import train_all_models, save_models
from src.evaluate import run_full_evaluation
from src.generate_dataset import generate_credit_data


DATA_PATH = "data/credit_data.csv"


def main():
    # Step 1: Make sure the dataset exists
    if not os.path.exists(DATA_PATH):
        print("Dataset not found. Generating synthetic dataset...")
        os.makedirs("data", exist_ok=True)
        df_raw = generate_credit_data()
        df_raw.to_csv(DATA_PATH, index=False)
    print(f"Loading dataset from {DATA_PATH} ...")
    df = load_data(DATA_PATH)
    print("Raw dataset shape:", df.shape)

    # Step 2: Clean data
    df = clean_data(df)
    print("Cleaned dataset shape:", df.shape)

    # Step 3: Feature engineering
    df = engineer_features(df)
    print("Dataset shape after feature engineering:", df.shape)

    # Step 4: Train/test split
    X_train, X_test, y_train, y_test = split_data(df)
    print(f"Train size: {X_train.shape[0]}, Test size: {X_test.shape[0]}")

    # Step 5: Train models
    os.makedirs("models", exist_ok=True)
    os.makedirs("outputs", exist_ok=True)
    print("\nTraining models: Logistic Regression, Decision Tree, Random Forest ...")
    trained_models = train_all_models(X_train, y_train)
    save_models(trained_models)

    # Step 6 & 7: Evaluate + save plots
    print("\nEvaluating models ...")
    results_df = run_full_evaluation(trained_models, X_test, y_test)

    print("\nAll done! Trained models are in 'models/', plots & metrics are in 'outputs/'.")
    return results_df


if __name__ == "__main__":
    main()

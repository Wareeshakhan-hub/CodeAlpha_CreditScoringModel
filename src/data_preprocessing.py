"""
data_preprocessing.py
----------------------
Handles loading the raw dataset and cleaning it:
    - Load CSV
    - Handle missing values (imputation)
    - Basic sanity checks / clipping of impossible values
    - Train / test split
"""

import pandas as pd
from sklearn.model_selection import train_test_split

TARGET_COL = "creditworthy"


def load_data(path: str = "data/credit_data.csv") -> pd.DataFrame:
    df = pd.read_csv(path)
    return df


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    # --- Handle missing values (median imputation for numeric columns) ---
    numeric_cols = df.select_dtypes(include="number").columns.drop(TARGET_COL)
    for col in numeric_cols:
        if df[col].isna().any():
            median_val = df[col].median()
            df[col] = df[col].fillna(median_val)

    # --- Sanity clipping (guard against impossible / corrupted values) ---
    if "credit_utilization_ratio" in df.columns:
        df["credit_utilization_ratio"] = df["credit_utilization_ratio"].clip(0, 1)
    if "age" in df.columns:
        df["age"] = df["age"].clip(18, 100)

    # --- Drop exact duplicate rows if any ---
    df = df.drop_duplicates().reset_index(drop=True)

    return df


def split_data(df: pd.DataFrame, test_size: float = 0.2, random_state: int = 42):
    X = df.drop(columns=[TARGET_COL])
    y = df[TARGET_COL]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )
    return X_train, X_test, y_train, y_test


if __name__ == "__main__":
    df = load_data()
    print("Raw shape:", df.shape)
    print("Missing values before cleaning:\n", df.isna().sum())
    df_clean = clean_data(df)
    print("\nMissing values after cleaning:\n", df_clean.isna().sum())
    print("\nShape after cleaning:", df_clean.shape)

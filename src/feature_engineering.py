"""
feature_engineering.py
------------------------
Creates new, more informative features out of the raw financial columns.
This is the "Feature engineering from financial history" requirement of
Task 1.
"""

import numpy as np
import pandas as pd


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    # Debt-to-Income ratio: a classic, heavily-used credit risk feature
    df["debt_to_income_ratio"] = df["existing_debt"] / df["annual_income"].replace(0, np.nan)
    df["debt_to_income_ratio"] = df["debt_to_income_ratio"].fillna(df["debt_to_income_ratio"].median())

    # Loan amount requested relative to annual income
    df["loan_to_income_ratio"] = df["loan_amount_requested"] / df["annual_income"].replace(0, np.nan)
    df["loan_to_income_ratio"] = df["loan_to_income_ratio"].fillna(df["loan_to_income_ratio"].median())

    # A simple composite "payment reliability" score (0-100)
    df["payment_reliability_score"] = (
        100
        - (df["late_payments_2yrs"] * 8)
        - (df["prior_default"] * 20)
        - (df["credit_inquiries_last_year"] * 3)
    ).clip(0, 100)

    # Average credit line age proxy: credit history length / number of lines
    df["avg_credit_line_age"] = df["credit_history_length"] / (df["num_credit_lines"] + 1)

    # Income per year of employment (proxy for income stability / growth)
    df["income_per_employment_year"] = df["annual_income"] / (df["employment_years"] + 1)

    # Binned age groups (captures non-linear age effects for tree models,
    # and works as a categorical signal for linear models after encoding)
    df["age_group"] = pd.cut(
        df["age"],
        bins=[0, 25, 35, 45, 55, 100],
        labels=["18-25", "26-35", "36-45", "46-55", "56+"],
    )
    df = pd.get_dummies(df, columns=["age_group"], drop_first=True)

    return df


if __name__ == "__main__":
    from data_preprocessing import load_data, clean_data

    df = load_data("data/credit_data.csv")
    df = clean_data(df)
    df_fe = engineer_features(df)
    print("Shape after feature engineering:", df_fe.shape)
    print("New columns:", [c for c in df_fe.columns if c not in df.columns])

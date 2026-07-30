"""
feature_engineering.py
------------------------
Shared feature engineering logic for the Credit Scoring Model project.
Used by credit_scoring_model.py (training), generate_report.py (report),
and app.py (interactive predictor) so all three stay in sync with the
exact same transformations the saved model expects.
"""

import pandas as pd

RAW_COLUMNS = [
    "checking_account_status", "duration_months", "credit_history", "purpose",
    "credit_amount", "savings_account", "employment_since", "installment_rate_pct",
    "personal_status_sex", "other_debtors_guarantors", "present_residence_since",
    "property", "age", "other_installment_plans", "housing", "existing_credits_count",
    "job", "people_liable", "telephone", "foreign_worker",
]

# Human-readable option lists for each categorical field (used to build form dropdowns)
CATEGORICAL_OPTIONS = {
    "checking_account_status": ["< 0 DM", "0-200 DM", ">= 200 DM", "no checking account"],
    "credit_history": [
        "no credits taken", "all credits paid duly (this bank)",
        "existing credits paid duly", "delay in past",
        "critical account / other credits elsewhere",
    ],
    "purpose": [
        "car (new)", "car (used)", "furniture/equipment", "radio/television",
        "domestic appliances", "repairs", "education", "vacation",
        "retraining", "business", "other",
    ],
    "savings_account": ["< 100 DM", "100-500 DM", "500-1000 DM", ">= 1000 DM", "unknown/none"],
    "employment_since": ["unemployed", "< 1 year", "1-4 years", "4-7 years", ">= 7 years"],
    "personal_status_sex": [
        "male: divorced/separated", "female: divorced/separated/married",
        "male: single", "male: married/widowed", "female: single",
    ],
    "other_debtors_guarantors": ["none", "co-applicant", "guarantor"],
    "property": [
        "real estate", "building society savings/life insurance",
        "car or other", "unknown/none",
    ],
    "other_installment_plans": ["bank", "stores", "none"],
    "housing": ["rent", "own", "for free"],
    "job": [
        "unemployed/unskilled non-resident", "unskilled resident",
        "skilled employee/official", "management/self-employed/highly qualified",
    ],
    "telephone": ["none", "yes"],
    "foreign_worker": ["yes", "no"],
}

SAVINGS_RANK = {"unknown/none": 0, "< 100 DM": 1, "100-500 DM": 2, "500-1000 DM": 3, ">= 1000 DM": 4}
CHECKING_RANK = {"no checking account": 0, "< 0 DM": 1, "0-200 DM": 2, ">= 200 DM": 3}


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Adds credit_per_month, financial_cushion, and age_group to a raw dataframe.
    Must be applied identically at training time and at prediction time."""
    df = df.copy()

    df["credit_per_month"] = df["credit_amount"] / df["duration_months"]

    df["savings_score"] = df["savings_account"].map(SAVINGS_RANK)
    df["checking_score"] = df["checking_account_status"].map(CHECKING_RANK)
    df["financial_cushion"] = df["savings_score"] + df["checking_score"]

    df["age_group"] = pd.cut(
        df["age"], bins=[18, 25, 35, 45, 60, 100],
        labels=["18-25", "26-35", "36-45", "46-60", "60+"],
    )

    df = df.drop(columns=["savings_score", "checking_score"])
    return df

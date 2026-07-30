"""
prepare_data.py
----------------
Loads the raw Statlog German Credit Data (UCI Machine Learning Repository,
mirrored on GitHub) and decodes the coded categorical attributes (A11, A34, ...)
into human-readable labels, then saves a clean CSV to data/german_credit_clean.csv.

Source: Hofmann, H. (1994). Statlog (German Credit Data) [Dataset].
UCI Machine Learning Repository. https://doi.org/10.24432/C5NC77
"""

import pandas as pd

COLUMN_NAMES = [
    "checking_account_status", "duration_months", "credit_history", "purpose",
    "credit_amount", "savings_account", "employment_since", "installment_rate_pct",
    "personal_status_sex", "other_debtors_guarantors", "present_residence_since",
    "property", "age", "other_installment_plans", "housing", "existing_credits_count",
    "job", "people_liable", "telephone", "foreign_worker", "credit_risk"
]

DECODE_MAPS = {
    "checking_account_status": {
        "A11": "< 0 DM", "A12": "0-200 DM", "A13": ">= 200 DM", "A14": "no checking account"
    },
    "credit_history": {
        "A30": "no credits taken", "A31": "all credits paid duly (this bank)",
        "A32": "existing credits paid duly", "A33": "delay in past",
        "A34": "critical account / other credits elsewhere"
    },
    "purpose": {
        "A40": "car (new)", "A41": "car (used)", "A42": "furniture/equipment",
        "A43": "radio/television", "A44": "domestic appliances", "A45": "repairs",
        "A46": "education", "A47": "vacation", "A48": "retraining", "A49": "business",
        "A410": "other"
    },
    "savings_account": {
        "A61": "< 100 DM", "A62": "100-500 DM", "A63": "500-1000 DM",
        "A64": ">= 1000 DM", "A65": "unknown/none"
    },
    "employment_since": {
        "A71": "unemployed", "A72": "< 1 year", "A73": "1-4 years",
        "A74": "4-7 years", "A75": ">= 7 years"
    },
    "personal_status_sex": {
        "A91": "male: divorced/separated", "A92": "female: divorced/separated/married",
        "A93": "male: single", "A94": "male: married/widowed", "A95": "female: single"
    },
    "other_debtors_guarantors": {
        "A101": "none", "A102": "co-applicant", "A103": "guarantor"
    },
    "property": {
        "A121": "real estate", "A122": "building society savings/life insurance",
        "A123": "car or other", "A124": "unknown/none"
    },
    "other_installment_plans": {
        "A141": "bank", "A142": "stores", "A143": "none"
    },
    "housing": {
        "A151": "rent", "A152": "own", "A153": "for free"
    },
    "job": {
        "A171": "unemployed/unskilled non-resident", "A172": "unskilled resident",
        "A173": "skilled employee/official", "A174": "management/self-employed/highly qualified"
    },
    "telephone": {
        "A191": "none", "A192": "yes"
    },
    "foreign_worker": {
        "A201": "yes", "A202": "no"
    },
    "credit_risk": {
        1: "good", 2: "bad"
    }
}


def load_and_clean(raw_path="data/german_credit_raw.csv", out_path="data/german_credit_clean.csv"):
    df = pd.read_csv(raw_path, header=None, names=COLUMN_NAMES)

    for col, mapping in DECODE_MAPS.items():
        df[col] = df[col].map(mapping)

    # Target: 1 = default/bad credit risk, 0 = good credit risk
    # (Flipped so that "1" = the risk event we want to predict/catch)
    df["default"] = (df["credit_risk"] == "bad").astype(int)
    df = df.drop(columns=["credit_risk"])

    df.to_csv(out_path, index=False)
    print(f"Saved cleaned dataset with shape {df.shape} to {out_path}")
    print(df["default"].value_counts(normalize=True).rename("proportion"))
    return df


if __name__ == "__main__":
    load_and_clean()

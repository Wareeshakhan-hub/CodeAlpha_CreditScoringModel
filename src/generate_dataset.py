"""
generate_dataset.py
--------------------
Generates a realistic, synthetic "Credit Scoring" dataset and saves it to
data/credit_data.csv

Why synthetic data?
Public credit datasets (like the UCI German Credit Data or Kaggle's
"Give Me Some Credit") are commonly used for this task, but they require an
internet download and account sign-in (Kaggle). To keep this project fully
self-contained and reproducible for anyone (no downloads needed), we generate
a synthetic dataset that mimics the statistical structure of real financial /
credit-bureau data.

If you want to use a REAL dataset instead, just replace the file
data/credit_data.csv with your own CSV that has the same column names
(or update src/data_preprocessing.py to match your columns) and everything
else in the pipeline will keep working.
"""

import numpy as np
import pandas as pd

RANDOM_SEED = 42
N_SAMPLES = 3000


def generate_credit_data(n_samples: int = N_SAMPLES, seed: int = RANDOM_SEED) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    # ---- Raw / "financial history" features -----------------------------
    age = rng.integers(21, 66, size=n_samples)

    # Annual income in USD (right-skewed, like real income data)
    income = rng.lognormal(mean=10.6, sigma=0.45, size=n_samples)
    income = np.clip(income, 12000, 300000)

    employment_years = rng.integers(0, 35, size=n_samples)

    # Existing total debt (credit cards, loans, etc.)
    debt_ratio_raw = rng.beta(2, 5, size=n_samples)  # skewed towards lower debt
    existing_debt = debt_ratio_raw * income * rng.uniform(0.3, 1.4, size=n_samples)

    # Number of currently open credit lines / accounts
    num_credit_lines = rng.integers(0, 12, size=n_samples)

    # Credit utilization ratio (0 = uses none of available credit, 1 = maxed out)
    credit_utilization = np.clip(rng.beta(2, 3, size=n_samples), 0, 1)

    # Late payments in the last 2 years (payment history indicator)
    late_payments_2yrs = rng.poisson(lam=0.8, size=n_samples)
    late_payments_2yrs = np.clip(late_payments_2yrs, 0, 12)

    # Number of hard credit inquiries in the last year
    credit_inquiries_last_year = rng.poisson(lam=1.2, size=n_samples)

    # Requested loan amount
    loan_amount_requested = rng.uniform(1000, 50000, size=n_samples)

    # Length of credit history in years
    credit_history_length = np.clip(age - rng.integers(18, 25, size=n_samples), 0, None)

    # Whether the person has ever defaulted on a loan before
    prior_default = rng.binomial(1, 0.12, size=n_samples)

    # ---- Feature engineering used to build the (latent) target ----------
    debt_to_income = existing_debt / income
    payment_history_score = 100 - (late_payments_2yrs * 8) - (prior_default * 20)
    payment_history_score = np.clip(payment_history_score, 0, 100)

    # ---- Build a latent "creditworthiness" score (logistic model) -------
    # Positive coefficients => increases creditworthiness
    # Negative coefficients => decreases creditworthiness
    z = (
        -2.10
        + 0.000012 * income
        + 0.045 * employment_years
        + 0.030 * payment_history_score
        - 2.60 * debt_to_income
        - 1.35 * credit_utilization
        - 0.28 * late_payments_2yrs
        - 0.85 * prior_default
        - 0.12 * credit_inquiries_last_year
        + 0.02 * credit_history_length
        - 0.000006 * loan_amount_requested
    )

    prob_creditworthy = 1 / (1 + np.exp(-z))
    noise = rng.normal(0, 0.06, size=n_samples)
    prob_creditworthy = np.clip(prob_creditworthy + noise, 0.01, 0.99)

    creditworthy = rng.binomial(1, prob_creditworthy)

    df = pd.DataFrame(
        {
            "age": age,
            "annual_income": income.round(2),
            "employment_years": employment_years,
            "existing_debt": existing_debt.round(2),
            "num_credit_lines": num_credit_lines,
            "credit_utilization_ratio": credit_utilization.round(3),
            "late_payments_2yrs": late_payments_2yrs,
            "credit_inquiries_last_year": credit_inquiries_last_year,
            "loan_amount_requested": loan_amount_requested.round(2),
            "credit_history_length": credit_history_length,
            "prior_default": prior_default,
            "creditworthy": creditworthy,  # target: 1 = good credit risk, 0 = bad credit risk
        }
    )

    # Introduce a small amount of realistic missing data (real-world datasets are messy)
    for col in ["annual_income", "employment_years", "credit_utilization_ratio"]:
        missing_idx = rng.choice(df.index, size=int(0.02 * n_samples), replace=False)
        df.loc[missing_idx, col] = np.nan

    return df


if __name__ == "__main__":
    dataset = generate_credit_data()
    dataset.to_csv("data/credit_data.csv", index=False)
    print(f"Saved dataset with shape {dataset.shape} to data/credit_data.csv")
    print(dataset["creditworthy"].value_counts(normalize=True))

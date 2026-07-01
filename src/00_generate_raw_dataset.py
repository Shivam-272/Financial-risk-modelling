"""
00_generate_raw_dataset.py
---------------------------------------------------
Generates a synthetic (dummy) "raw" loan applicant dataset that mimics
data you would find in a bank / NBFC credit risk system (similar in spirit
to the well-known Lending Club style datasets on Kaggle).

Each row is one loan application with financial and credit-bureau style
attributes. The probability of default is simulated as a function of
credit score, debt-to-income ratio, revolving utilization, delinquency
history, and loan amount relative to income - so the downstream
classification model has genuine, learnable signal.

The dataset is generated with deliberate real-world data quality issues
(missing values, duplicate rows, inconsistent text casing, stray whitespace,
and a few impossible values) so that the cleaning step (01_data_cleaning.py)
has real work to do.

Output: dataset/raw_loan_data.csv
---------------------------------------------------
"""

import numpy as np
import pandas as pd
from datetime import datetime, timedelta

np.random.seed(42)
N = 6000  # number of loan applications

# ---------------------------------------------------------
# 1. Core applicant / loan attributes
# ---------------------------------------------------------
application_id = np.arange(100001, 100001 + N)

start_date = datetime(2023, 1, 1)
application_date = [start_date + timedelta(days=int(d)) for d in np.random.uniform(0, 730, N)]

age = np.random.randint(21, 70, N)

# Annual income - lognormal for realistic right-skew
annual_income = np.round(np.random.lognormal(mean=10.9, sigma=0.45, size=N), 0)
annual_income = np.clip(annual_income, 15000, 500000)

employment_length_years = np.random.choice(
    [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
    size=N,
    p=[0.06, 0.09, 0.09, 0.09, 0.08, 0.08, 0.08, 0.08, 0.08, 0.08, 0.19]
)

home_ownership = np.random.choice(["Rent", "Mortgage", "Own"], size=N, p=[0.42, 0.44, 0.14])

loan_purpose = np.random.choice(
    ["Debt Consolidation", "Credit Card", "Home Improvement", "Medical",
     "Small Business", "Auto", "Education", "Other"],
    size=N,
    p=[0.30, 0.22, 0.12, 0.08, 0.08, 0.10, 0.06, 0.04]
)

# Credit score - roughly normal, clipped to FICO-like range
credit_score = np.round(np.random.normal(680, 75, N)).astype(int)
credit_score = np.clip(credit_score, 300, 850)

# Loan amount - related loosely to income
loan_amount = np.round(np.random.uniform(0.05, 0.35, N) * annual_income / 100) * 100
loan_amount = np.clip(loan_amount, 1000, 45000)

loan_term_months = np.random.choice([36, 60], size=N, p=[0.7, 0.3])

# Debt-to-income ratio (%) - higher for riskier profiles
debt_to_income = np.round(np.random.normal(22, 10, N), 1)
debt_to_income = np.clip(debt_to_income, 0, 65)

num_open_accounts = np.random.poisson(8, N)
num_open_accounts = np.clip(num_open_accounts, 1, 30)

num_delinquencies_2yrs = np.random.poisson(0.35, N)
num_delinquencies_2yrs = np.clip(num_delinquencies_2yrs, 0, 8)

revolving_utilization = np.round(np.clip(np.random.beta(2, 3, N) * 100, 0, 100), 1)

previous_defaults = np.random.choice([0, 1, 2], size=N, p=[0.86, 0.11, 0.03])

# Interest rate - driven mainly by credit score & loan grade (inverse relationship)
base_rate = 22 - (credit_score - 300) / (850 - 300) * 16  # roughly 6% (great score) to 22% (poor score)
interest_rate = np.round(np.clip(base_rate + np.random.normal(0, 1.2, N), 5.0, 28.0), 2)

country_state = np.random.choice(
    ["Maharashtra", "Delhi", "Karnataka", "Tamil Nadu", "Uttar Pradesh",
     "Gujarat", "West Bengal", "Telangana"],
    size=N,
    p=[0.20, 0.14, 0.16, 0.12, 0.12, 0.10, 0.09, 0.07]
)

# ---------------------------------------------------------
# 2. Loan grade derived from credit score (A = best, G = worst)
# ---------------------------------------------------------
def grade_from_score(score):
    if score >= 780:
        return "A"
    elif score >= 720:
        return "B"
    elif score >= 660:
        return "C"
    elif score >= 620:
        return "D"
    elif score >= 580:
        return "E"
    elif score >= 500:
        return "F"
    else:
        return "G"

loan_grade = np.array([grade_from_score(s) for s in credit_score])

# ---------------------------------------------------------
# 3. Simulate probability of default as a function of risk drivers
#    (this creates genuine, learnable signal for the ML models)
# ---------------------------------------------------------
credit_score_risk = (750 - credit_score) / 450          # higher when score is low
dti_risk = debt_to_income / 65
util_risk = revolving_utilization / 100
delinq_risk = np.clip(num_delinquencies_2yrs / 4, 0, 1)
prevdef_risk = np.clip(previous_defaults / 2, 0, 1)
loan_to_income_risk = np.clip((loan_amount / annual_income) / 0.35, 0, 1)

risk_logit = (
    -5.35
    + 4.6 * credit_score_risk
    + 2.4 * dti_risk
    + 1.9 * util_risk
    + 2.1 * delinq_risk
    + 2.4 * prevdef_risk
    + 1.2 * loan_to_income_risk
    + np.random.normal(0, 0.22, N)
)
default_prob = 1 / (1 + np.exp(-risk_logit))
default = (np.random.random(N) < default_prob).astype(int)

# A continuous "risk_score" (0-100, higher = riskier) for the regression model,
# loosely derived from the same drivers plus noise
risk_score = np.round(np.clip(default_prob * 100 + np.random.normal(0, 6, N), 1, 99), 1)

df = pd.DataFrame({
    "application_id": application_id,
    "application_date": [d.strftime("%Y-%m-%d") for d in application_date],
    "age": age,
    "annual_income": annual_income,
    "employment_length_years": employment_length_years,
    "home_ownership": home_ownership,
    "loan_purpose": loan_purpose,
    "state": country_state,
    "credit_score": credit_score,
    "loan_grade": loan_grade,
    "loan_amount": loan_amount,
    "loan_term_months": loan_term_months,
    "interest_rate": interest_rate,
    "debt_to_income": debt_to_income,
    "num_open_accounts": num_open_accounts,
    "num_delinquencies_2yrs": num_delinquencies_2yrs,
    "revolving_utilization": revolving_utilization,
    "previous_defaults": previous_defaults,
    "risk_score": risk_score,
    "default": default,
})

# ---------------------------------------------------------
# 4. Deliberately inject realistic data-quality issues
# ---------------------------------------------------------
n = len(df)
rng = np.random.default_rng(7)

# a) Inconsistent text casing / stray whitespace
idx = rng.choice(n, size=int(n * 0.06), replace=False)
df.loc[idx, "home_ownership"] = df.loc[idx, "home_ownership"].str.upper()

idx2 = rng.choice(n, size=int(n * 0.05), replace=False)
df.loc[idx2, "loan_purpose"] = df.loc[idx2, "loan_purpose"].str.lower() + "  "

idx3 = rng.choice(n, size=int(n * 0.04), replace=False)
df.loc[idx3, "state"] = " " + df.loc[idx3, "state"]

# b) Missing values sprinkled across several columns
for col, frac in [("annual_income", 0.03), ("credit_score", 0.02), ("debt_to_income", 0.025),
                   ("employment_length_years", 0.02), ("home_ownership", 0.01)]:
    idx = rng.choice(n, size=int(n * frac), replace=False)
    df.loc[idx, col] = np.nan

# c) A handful of duplicate rows (system re-submission glitch)
dup_rows = df.sample(n=int(n * 0.012), random_state=1)
df = pd.concat([df, dup_rows], ignore_index=True)

# d) A few impossible / out-of-range values (data entry errors)
bad_idx = rng.choice(len(df), size=14, replace=False)
df.loc[bad_idx[:7], "age"] = df.loc[bad_idx[:7], "age"] * -1          # negative age, impossible
df.loc[bad_idx[7:], "credit_score"] = df.loc[bad_idx[7:], "credit_score"] + 900  # >850, impossible

# e) Shuffle rows and save
df = df.sample(frac=1, random_state=99).reset_index(drop=True)

output_path = "/home/claude/Financial-Risk-Modelling-Analytics/dataset/raw_loan_data.csv"
df.to_csv(output_path, index=False)

print(f"Raw dataset generated: {output_path}")
print(f"Shape: {df.shape}")
print(f"Default rate: {df['default'].mean():.3f}")
print(f"Missing values per column:\n{df.isna().sum()}")
print(f"Duplicate rows: {df.duplicated().sum()}")

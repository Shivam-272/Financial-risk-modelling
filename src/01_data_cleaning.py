"""
01_data_cleaning.py
---------------------------------------------------
Cleans the raw loan applicant dataset exported from the (simulated)
credit risk system.

Cleaning steps performed:
    1. Standardize text columns (strip whitespace, fix casing)
    2. Parse the application_date column into a proper datetime type
    3. Remove exact duplicate rows
    4. Fix impossible values (negative age, credit score > 850)
    5. Handle missing values with sensible imputation strategies
    6. Add helpful derived columns (loan-to-income ratio, income bracket)
    7. Save the cleaned dataset for analysis / modeling

Input : dataset/raw_loan_data.csv
Output: dataset/cleaned_loan_data.csv
---------------------------------------------------
"""

import pandas as pd
import numpy as np

RAW_PATH = "/home/claude/Financial-Risk-Modelling-Analytics/dataset/raw_loan_data.csv"
CLEAN_PATH = "/home/claude/Financial-Risk-Modelling-Analytics/dataset/cleaned_loan_data.csv"
LOG_PATH = "/home/claude/Financial-Risk-Modelling-Analytics/output/data_cleaning_report.txt"

log_lines = []


def log(msg):
    print(msg)
    log_lines.append(str(msg))


# ---------------------------------------------------------
# 1. Load the raw data
# ---------------------------------------------------------
df = pd.read_csv(RAW_PATH)
log(f"Loaded raw dataset: {df.shape[0]} rows, {df.shape[1]} columns")

# ---------------------------------------------------------
# 2. Standardize text / categorical columns
# ---------------------------------------------------------
text_cols = ["home_ownership", "loan_purpose", "state", "loan_grade"]
for col in text_cols:
    df[col] = df[col].astype(str).str.strip().str.title()
    df[col] = df[col].replace("Nan", np.nan)

log(f"Standardized text formatting for columns: {text_cols}")

# ---------------------------------------------------------
# 3. Parse the date column properly
# ---------------------------------------------------------
df["application_date"] = pd.to_datetime(df["application_date"], errors="coerce")
bad_dates = df["application_date"].isna().sum()
log(f"Rows with unparseable dates dropped: {bad_dates}")
df = df.dropna(subset=["application_date"])

# ---------------------------------------------------------
# 4. Remove exact duplicate rows
# ---------------------------------------------------------
before = len(df)
df = df.drop_duplicates()
log(f"Removed {before - len(df)} exact duplicate rows")

before = len(df)
df = df.drop_duplicates(subset=["application_id"])
log(f"Removed {before - len(df)} duplicate rows on business key (application_id)")

# ---------------------------------------------------------
# 5. Fix impossible / out-of-range values
# ---------------------------------------------------------
neg_age = (df["age"] < 0).sum()
df.loc[df["age"] < 0, "age"] = df.loc[df["age"] < 0, "age"].abs()
log(f"Fixed {neg_age} negative 'age' values by taking absolute value")

bad_score = (df["credit_score"] > 850).sum()
df.loc[df["credit_score"] > 850, "credit_score"] = np.nan  # treat as missing, re-impute below
log(f"Flagged {bad_score} impossible credit_score values (>850) as missing for re-imputation")

# ---------------------------------------------------------
# 6. Handle missing values
#    Strategy:
#      - Numeric metrics -> impute using the median FOR THAT LOAN GRADE
#        (credit risk profiles differ significantly by grade)
#      - home_ownership -> impute with the overall mode
# ---------------------------------------------------------
numeric_impute_cols = ["annual_income", "credit_score", "debt_to_income", "employment_length_years"]

missing_before = df[numeric_impute_cols].isna().sum().sum()
for col in numeric_impute_cols:
    df[col] = df.groupby("loan_grade")[col].transform(lambda s: s.fillna(s.median()))
    df[col] = df[col].fillna(df[col].median())
missing_after = df[numeric_impute_cols].isna().sum().sum()
log(f"Imputed {missing_before - missing_after} missing numeric values using per-loan-grade median")

mode_home = df["home_ownership"].mode()[0]
missing_home = df["home_ownership"].isna().sum()
df["home_ownership"] = df["home_ownership"].fillna(mode_home)
log(f"Imputed {missing_home} missing home_ownership values with mode ('{mode_home}')")

# ---------------------------------------------------------
# 7. Add derived / helper columns for analysis
# ---------------------------------------------------------
df["credit_score"] = df["credit_score"].round(0).astype(int)
df["application_year"] = df["application_date"].dt.year
df["application_month"] = df["application_date"].dt.to_period("M").astype(str)
df["loan_to_income_ratio"] = (df["loan_amount"] / df["annual_income"]).round(3)

income_bins = [0, 40000, 75000, 120000, np.inf]
income_labels = ["Low (<40K)", "Lower-Mid (40K-75K)", "Upper-Mid (75K-120K)", "High (>120K)"]
df["income_bracket"] = pd.cut(df["annual_income"], bins=income_bins, labels=income_labels)

# Round monetary/ratio columns for cleanliness
df["annual_income"] = df["annual_income"].round(0).astype(int)
df["debt_to_income"] = df["debt_to_income"].round(1)
df["employment_length_years"] = df["employment_length_years"].round(0).astype(int)

df = df.reset_index(drop=True)

# ---------------------------------------------------------
# 8. Final sanity check + save
# ---------------------------------------------------------
log(f"\nFinal cleaned dataset shape: {df.shape}")
log(f"Remaining missing values total: {df.isna().sum().sum()}")
log(f"Date range: {df['application_date'].min().date()} to {df['application_date'].max().date()}")
log(f"Default rate: {df['default'].mean():.3f}")
log(f"Unique loan grades: {sorted(df['loan_grade'].unique().tolist())}")

df.to_csv(CLEAN_PATH, index=False)
log(f"\nCleaned dataset saved to: {CLEAN_PATH}")

with open(LOG_PATH, "w") as f:
    f.write("\n".join(log_lines))
print(f"\nCleaning report saved to: {LOG_PATH}")

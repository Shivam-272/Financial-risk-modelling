# Project Documentation — Financial Risk Modelling Analytics

## 1. Objective

To analyze a portfolio of loan applications and build a credit risk model
that helps a lender:
- Understand which borrower/loan attributes drive default risk
- Segment applicants by risk level (loan grade, income bracket, purpose)
- Predict the probability that a given applicant will default
- Estimate a continuous risk score for risk-based pricing
- Present findings through an interactive dashboard

## 2. Dataset

Since this is a demonstration / internship project, a **synthetic (dummy)
dataset** was generated to closely resemble a real bank/NBFC loan
application export (in the spirit of the well-known Lending Club style
datasets available on Kaggle). The generation logic lives in
`src/00_generate_raw_dataset.py`.

The probability of default for each simulated applicant is a function of
credit score, debt-to-income ratio, revolving utilization, delinquency
history, prior defaults, and loan-to-income ratio — so the relationships
in the data are realistic and genuinely learnable by a model, not random.

To make the "Data Cleaning" step meaningful, the raw dataset was
deliberately seeded with common real-world data issues:
- Missing values in `annual_income`, `credit_score`, `debt_to_income`, `employment_length_years`, `home_ownership`
- ~72 duplicate rows (simulating a system re-submission glitch)
- Inconsistent text casing/whitespace (`"MORTGAGE"`, `" own"`, `"medical  "`)
- A handful of impossible values (negative age, credit score > 850)

### Schema (cleaned dataset — `dataset/cleaned_loan_data.csv`)

| Column | Description |
|---|---|
| `application_id` | Unique loan application identifier |
| `application_date` | Date the application was submitted |
| `age` | Applicant age |
| `annual_income` | Applicant's annual income ($) |
| `employment_length_years` | Years in current employment |
| `home_ownership` | Rent / Mortgage / Own |
| `loan_purpose` | Debt Consolidation, Credit Card, Medical, etc. |
| `state` | Applicant's state |
| `credit_score` | FICO-style credit score (300–850) |
| `loan_grade` | Risk grade A (best) to G (worst), derived from credit score |
| `loan_amount` | Requested loan amount ($) |
| `loan_term_months` | 36 or 60 months |
| `interest_rate` | Assigned interest rate (%) |
| `debt_to_income` | Debt-to-income ratio (%) |
| `num_open_accounts` | Number of open credit accounts |
| `num_delinquencies_2yrs` | Delinquencies in the last 2 years |
| `revolving_utilization` | Revolving credit utilization (%) |
| `previous_defaults` | Count of prior loan defaults |
| `loan_to_income_ratio` | `loan_amount / annual_income` |
| `income_bracket` | Binned income category |
| `risk_score` | Continuous risk score (0–100, regression target) |
| `default` | 1 = defaulted, 0 = repaid (classification target) |

Rows: **6,000** (after cleaning) &nbsp;|&nbsp; Period: **Jan 2023 – Dec 2024** &nbsp;|&nbsp; Overall default rate: **16.9%**

## 3. Methodology

### Step 1 — Data Cleaning (`src/01_data_cleaning.py`)
- Standardized text formatting across categorical columns
- Parsed and validated the application date column
- Removed exact and business-key (application_id) duplicate rows
- Corrected impossible values (negative age, credit score > 850)
- Imputed missing numeric values using **per-loan-grade median** (risk
  profiles differ significantly by grade, so this is more accurate than a
  single global median)
- Engineered helper columns: `loan_to_income_ratio`, `income_bracket`, `application_month`

Full cleaning log: `output/data_cleaning_report.txt`

### Step 2 — Exploratory Data Analysis (`src/02_eda_visualization.py`)
Eight charts were produced covering: default rate by loan grade, credit
score distribution by default status, default rate by loan purpose,
debt-to-income vs default, income vs loan amount scatter, metric
correlations, default rate by home ownership, and utilization distribution.
See `visuals/`.

### Step 3 — Prediction Models (`src/03_prediction_model.py`)

**Model 1 — Random Forest Classifier** (Loan Default Prediction)
Predicts whether an applicant will default, using class-balanced weighting
to handle the ~17% minority default class.

| Metric | Score |
|---|---|
| Accuracy | 0.763 |
| Precision (Defaulted) | 0.370 |
| Recall (Defaulted) | 0.567 |
| F1-score (Defaulted) | 0.448 |
| ROC-AUC | 0.775 |

**Model 2 — Random Forest Regressor** (Risk Score Prediction)
Predicts a continuous 0–100 risk score from the same feature set.

| Metric | Score |
|---|---|
| MAE | 5.84 risk points |
| RMSE | 7.47 risk points |
| R² | 0.777 |

> **Note on Precision/Recall:** Real-world credit-risk datasets are
> imbalanced (most borrowers repay), so precision on the minority
> "Defaulted" class is naturally lower than overall accuracy. This is
> expected and realistic — in a production setting the model's
> probability output (`ROC-AUC = 0.775`) is what drives risk-based
> decisions, not the hard 0/1 classification alone.

Full report: `output/model_performance_report.txt`

### Step 4 — Dashboard (`src/04_build_dashboard.py`)
A self-contained interactive HTML dashboard (Plotly, no server required)
was built combining 6 KPI cards and 6 interactive charts. Open
`dashboard/risk_dashboard.html` directly in any browser.

## 4. Key Findings

1. **Loan grade is the single strongest risk signal** — default rate rises
   sharply and near-monotonically from Grade A to Grade G, confirming the
   underlying credit score captures most of the risk on its own.
2. **Debt-to-income ratio and revolving utilization** correlate positively
   with default — borrowers already stretched thin on obligations are more
   likely to miss payments on a new loan.
3. **Small Business and Medical loans** show higher default rates than Auto
   or Education loans, reflecting less predictable cash-flow needs.
4. **Renters default more often than homeowners**, likely reflecting lower
   collateral / financial stability among non-homeowners.
5. **Prior delinquencies and previous defaults** are strong individual
   predictors — past repayment behavior predicts future repayment behavior.

## 5. Recommendations

- Anchor underwriting policy on loan grade, debt-to-income ratio, revolving
  utilization, and delinquency history — the four strongest risk drivers.
- Apply tighter scrutiny or risk-based pricing adjustments for Small
  Business and Medical loan purposes.
- Consider additional income/employment verification steps for renter
  applicants as a segment.
- Use the classifier's probability output (not just the 0/1 label) to set
  risk-based interest rate tiers, and the regressor's risk score for
  portfolio-level risk monitoring.

## 6. Tools & Libraries Used

Python, Pandas, NumPy, Matplotlib, Seaborn, Scikit-learn (RandomForestClassifier,
RandomForestRegressor, ROC-AUC), Plotly (interactive dashboard), Jupyter Notebook.

## 7. Folder Structure

```
Financial-Risk-Modelling-Analytics/
├── README.md
├── dataset/
│   ├── raw_loan_data.csv
│   └── cleaned_loan_data.csv
├── notebook/
│   └── Financial_Risk_Modelling_Analysis.ipynb
├── src/
│   ├── 00_generate_raw_dataset.py
│   ├── 01_data_cleaning.py
│   ├── 02_eda_visualization.py
│   ├── 03_prediction_model.py
│   ├── 04_build_dashboard.py
│   └── build_notebook.py
├── visuals/            (13 charts, .png)
├── dashboard/
│   └── risk_dashboard.html
├── screenshots/         (dashboard + notebook screenshots)
├── output/               (cleaning & model reports, .txt)
└── documentation/
    └── Project_Documentation.md
```

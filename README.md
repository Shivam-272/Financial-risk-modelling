# 💳 Financial Risk Modelling — Data Analytics Project

An end-to-end data analytics project analyzing a loan applicant portfolio to
model credit risk — covering data cleaning, exploratory analysis,
visualization, machine learning prediction models, and an interactive
dashboard.

> ⚠️ **Before submitting:** replace the placeholders in the table below with
> your actual details.

| Field | Details |
|---|---|
| **Intern ID** | `[Your Intern ID]` |
| **Full Name** | `[Your Full Name]` |
| **No. of Weeks** | `[Number of Weeks]` |
| **Project Name** | Financial Risk Modelling — Data Analytics |
| **Project Scope** | Analyze loan applicant data to uncover the key drivers of credit default risk, clean and prepare the dataset, visualize risk patterns across borrower segments, build prediction models for default classification and risk scoring, and present findings via an interactive dashboard. |

---

## 🎯 Project Overview

Lenders need to assess how likely a borrower is to repay before approving a
loan. This project analyzes two years of (synthetic) loan application data
to answer:

- Which borrower and loan attributes drive default risk?
- How does default rate vary by loan grade, purpose, and home ownership?
- Can we **predict** whether an applicant will default?
- Can we **score** applicants on a continuous risk scale for pricing?

## 🗂️ Repository Structure

```
Financial-Risk-Modelling-Analytics/
├── README.md                                      # This file
├── dataset/
│   ├── raw_loan_data.csv                          # Raw (uncleaned) synthetic dataset
│   └── cleaned_loan_data.csv                      # Cleaned, analysis-ready dataset
├── notebook/
│   └── Financial_Risk_Modelling_Analysis.ipynb    # Full executed analysis notebook
├── src/                                            # Standalone, commented Python scripts
│   ├── 00_generate_raw_dataset.py                 # Generates the synthetic raw dataset
│   ├── 01_data_cleaning.py                        # Cleans & prepares the data
│   ├── 02_eda_visualization.py                    # Generates all EDA charts
│   ├── 03_prediction_model.py                     # Trains classification + regression models
│   ├── 04_build_dashboard.py                      # Builds the interactive HTML dashboard
│   └── build_notebook.py                          # Programmatically builds/executes the .ipynb
├── visuals/                                        # 13 exported charts (.png)
├── dashboard/
│   └── risk_dashboard.html                        # Interactive Plotly dashboard (open in browser)
├── screenshots/                                    # Screenshots of dashboard & notebook output
├── output/                                         # Text reports (cleaning log, model metrics)
└── documentation/
    └── Project_Documentation.md                    # Full write-up: methodology & findings
```

## 🧹 1. Data Cleaning

The raw dataset was deliberately generated with realistic issues — missing
values, duplicate rows, inconsistent text casing, and a few invalid values
(negative age, credit score > 850) — then cleaned in
`src/01_data_cleaning.py`:

- Standardized text formatting across all categorical columns
- Parsed and validated the application date
- Removed duplicate rows
- Fixed invalid/out-of-range values
- Imputed missing values using **per-loan-grade medians**
- Added derived columns (`loan_to_income_ratio`, `income_bracket`, `application_month`)

📄 Full cleaning log: [`output/data_cleaning_report.txt`](output/data_cleaning_report.txt)

## 📈 2. Visualization & Analysis

| Chart | Insight |
|---|---|
| Default Rate by Loan Grade | Risk climbs sharply from Grade A to Grade G |
| Credit Score Distribution | Defaulters skew toward lower credit scores |
| Default Rate by Loan Purpose | Small Business & Medical loans riskiest |
| Debt-to-Income vs Default | Higher DTI strongly associated with default |
| Income vs Loan Amount | Larger loans relative to income carry more risk |
| Correlation Heatmap | Loan grade & credit score most correlated with default |
| Default Rate by Home Ownership | Renters default more than homeowners |
| Utilization Distribution | High revolving utilization linked to default |

All charts: [`visuals/`](visuals/)

## 🤖 3. Prediction Models

| Model | Type | Purpose | Key Metric |
|---|---|---|---|
| Random Forest Classifier | Classification | Predict loan default | **ROC-AUC: 0.775**, Accuracy: 76.3% |
| Random Forest Regressor | Regression | Predict continuous risk score (0–100) | **R²: 0.777**, MAE: 5.84 pts |

📄 Full metrics report: [`output/model_performance_report.txt`](output/model_performance_report.txt)

## 📊 4. Interactive Dashboard

`dashboard/risk_dashboard.html` is a **self-contained** file (Plotly.js
embedded) — just download and open it in any browser, no server required.
It includes 6 KPI cards and 6 interactive charts (default rate by grade,
monthly application/default trend, default rate by purpose, purpose
distribution, default rate by home ownership, and default rate by income bracket).

**Preview:**

![Dashboard Screenshot](screenshots/dashboard_screenshot.png)

## 🖼️ Screenshots

| Dashboard | Notebook Output |
|---|---|
| ![Dashboard](screenshots/dashboard_top_view.png) | ![Notebook](screenshots/notebook_output_preview.png) |

## 🛠️ How to Run This Project

```bash
# 1. Clone the repository
git clone <your-repo-url>
cd Financial-Risk-Modelling-Analytics

# 2. Install dependencies
pip install pandas numpy matplotlib seaborn scikit-learn plotly jupyter

# 3. Run the pipeline (in order)
python src/00_generate_raw_dataset.py   # generates dataset/raw_loan_data.csv
python src/01_data_cleaning.py          # generates dataset/cleaned_loan_data.csv
python src/02_eda_visualization.py      # generates visuals/*.png
python src/03_prediction_model.py       # trains models, generates model reports & plots
python src/04_build_dashboard.py        # generates dashboard/risk_dashboard.html

# 4. Or explore everything interactively:
jupyter notebook notebook/Financial_Risk_Modelling_Analysis.ipynb

# 5. Open the dashboard
# Simply double-click dashboard/risk_dashboard.html or open it in a browser
```

## 🧰 Tools & Technologies

- **Python** — Pandas, NumPy
- **Visualization** — Matplotlib, Seaborn, Plotly
- **Machine Learning** — Scikit-learn (Random Forest Classifier & Regressor, ROC-AUC)
- **Notebook** — Jupyter
- **Dashboard** — Plotly (self-contained interactive HTML)

## 📄 Deliverables Checklist

- [x] Source Code (`src/`, `notebook/`)
- [x] README File (this file)
- [x] Screenshots (`screenshots/`)
- [x] Output Images / Graphs & Charts (`visuals/`)
- [x] Documentation (`documentation/Project_Documentation.md`)
- [x] Dataset Files (`dataset/`)
- [x] Dashboard (`dashboard/risk_dashboard.html`)

## 📚 Full Documentation

See [`documentation/Project_Documentation.md`](documentation/Project_Documentation.md)
for the complete methodology write-up, dataset schema, key findings, and
recommendations.

---

*This project uses a synthetically generated dataset designed to realistically
mimic bank/NBFC loan application exports, built for demonstration/learning purposes.*

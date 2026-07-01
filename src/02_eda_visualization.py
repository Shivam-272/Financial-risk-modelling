"""
02_eda_visualization.py
---------------------------------------------------
Performs exploratory data analysis (EDA) on the cleaned loan/credit risk
dataset and saves a set of publication-ready charts to the visuals/ folder.

Charts produced:
    01_default_rate_by_grade.png          - Default rate across loan grades (A-G)
    02_credit_score_distribution.png      - Credit score distribution by default status
    03_default_rate_by_purpose.png        - Default rate by loan purpose
    04_dti_vs_default.png                 - Debt-to-income ratio vs default status
    05_income_vs_loan_amount.png          - Income vs loan amount scatter, colored by default
    06_correlation_heatmap.png            - Correlation between numeric risk factors
    07_default_rate_by_home_ownership.png - Default rate by home ownership type
    08_utilization_distribution.png       - Revolving utilization distribution by default
---------------------------------------------------
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

DATA_PATH = "/home/claude/Financial-Risk-Modelling-Analytics/dataset/cleaned_loan_data.csv"
VISUALS_DIR = "/home/claude/Financial-Risk-Modelling-Analytics/visuals"

sns.set_theme(style="whitegrid", palette="viridis")
plt.rcParams["figure.dpi"] = 110
plt.rcParams["savefig.bbox"] = "tight"

df = pd.read_csv(DATA_PATH, parse_dates=["application_date"])

# ---------------------------------------------------------
# Chart 1: Default rate by loan grade
# ---------------------------------------------------------
grade_order = ["A", "B", "C", "D", "E", "F", "G"]
default_by_grade = df.groupby("loan_grade")["default"].mean().reindex(grade_order) * 100

plt.figure(figsize=(9, 6))
bars = plt.bar(default_by_grade.index, default_by_grade.values,
                color=sns.color_palette("rocket", len(default_by_grade)))
plt.title("Default Rate (%) by Loan Grade", fontsize=14, fontweight="bold")
plt.xlabel("Loan Grade (A = Best, G = Worst)")
plt.ylabel("Default Rate (%)")
for bar in bars:
    h = bar.get_height()
    plt.text(bar.get_x() + bar.get_width() / 2, h, f"{h:.1f}%", ha="center", va="bottom", fontsize=9)
plt.tight_layout()
plt.savefig(f"{VISUALS_DIR}/01_default_rate_by_grade.png")
plt.close()

# ---------------------------------------------------------
# Chart 2: Credit score distribution by default status
# ---------------------------------------------------------
plt.figure(figsize=(10, 6))
sns.kdeplot(data=df, x="credit_score", hue="default", fill=True, common_norm=False,
            palette={0: "#20C997", 1: "#FF6B6B"}, alpha=0.5, linewidth=1.5)
plt.title("Credit Score Distribution by Default Status", fontsize=14, fontweight="bold")
plt.xlabel("Credit Score")
plt.legend(title="Default", labels=["Defaulted", "Repaid"])
plt.tight_layout()
plt.savefig(f"{VISUALS_DIR}/02_credit_score_distribution.png")
plt.close()

# ---------------------------------------------------------
# Chart 3: Default rate by loan purpose
# ---------------------------------------------------------
default_by_purpose = (df.groupby("loan_purpose")["default"].mean() * 100).sort_values(ascending=False)

plt.figure(figsize=(10, 6))
bars = plt.barh(default_by_purpose.index[::-1], default_by_purpose.values[::-1],
                 color=sns.color_palette("flare", len(default_by_purpose)))
plt.title("Default Rate (%) by Loan Purpose", fontsize=14, fontweight="bold")
plt.xlabel("Default Rate (%)")
for bar in bars:
    w = bar.get_width()
    plt.text(w, bar.get_y() + bar.get_height() / 2, f"{w:.1f}%", va="center", fontsize=8)
plt.tight_layout()
plt.savefig(f"{VISUALS_DIR}/03_default_rate_by_purpose.png")
plt.close()

# ---------------------------------------------------------
# Chart 4: Debt-to-income ratio vs default status
# ---------------------------------------------------------
plt.figure(figsize=(8, 6))
sns.boxplot(data=df, x="default", y="debt_to_income", hue="default",
            palette={0: "#20C997", 1: "#FF6B6B"}, legend=False)
plt.title("Debt-to-Income Ratio by Default Status", fontsize=14, fontweight="bold")
plt.xlabel("Default (0 = Repaid, 1 = Defaulted)")
plt.ylabel("Debt-to-Income Ratio (%)")
plt.tight_layout()
plt.savefig(f"{VISUALS_DIR}/04_dti_vs_default.png")
plt.close()

# ---------------------------------------------------------
# Chart 5: Income vs loan amount scatter, colored by default
# ---------------------------------------------------------
sample = df.sample(n=min(1500, len(df)), random_state=1)  # sample for readability
plt.figure(figsize=(9, 7))
colors = sample["default"].map({0: "#20C997", 1: "#FF6B6B"})
plt.scatter(sample["annual_income"], sample["loan_amount"], c=colors, alpha=0.5, s=18)
plt.title("Annual Income vs Loan Amount (colored by Default Status)", fontsize=14, fontweight="bold")
plt.xlabel("Annual Income ($)")
plt.ylabel("Loan Amount ($)")
plt.xlim(0, sample["annual_income"].quantile(0.98))
handles = [plt.Line2D([0], [0], marker="o", color="w", markerfacecolor=c, markersize=8, label=l)
           for c, l in zip(["#20C997", "#FF6B6B"], ["Repaid", "Defaulted"])]
plt.legend(handles=handles)
plt.tight_layout()
plt.savefig(f"{VISUALS_DIR}/05_income_vs_loan_amount.png")
plt.close()

# ---------------------------------------------------------
# Chart 6: Correlation heatmap of numeric risk factors
# ---------------------------------------------------------
numeric_cols = ["age", "annual_income", "credit_score", "loan_amount", "interest_rate",
                "debt_to_income", "num_open_accounts", "num_delinquencies_2yrs",
                "revolving_utilization", "previous_defaults", "loan_to_income_ratio",
                "risk_score", "default"]
corr = df[numeric_cols].corr()

plt.figure(figsize=(12, 9))
sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", center=0, linewidths=0.5,
            cbar_kws={"label": "Correlation Coefficient"})
plt.title("Correlation Heatmap of Credit Risk Factors", fontsize=14, fontweight="bold")
plt.tight_layout()
plt.savefig(f"{VISUALS_DIR}/06_correlation_heatmap.png")
plt.close()

# ---------------------------------------------------------
# Chart 7: Default rate by home ownership
# ---------------------------------------------------------
default_by_home = (df.groupby("home_ownership")["default"].mean() * 100).sort_values(ascending=False)

plt.figure(figsize=(8, 6))
bars = plt.bar(default_by_home.index, default_by_home.values,
                color=sns.color_palette("mako", len(default_by_home)))
plt.title("Default Rate (%) by Home Ownership", fontsize=14, fontweight="bold")
plt.ylabel("Default Rate (%)")
for bar in bars:
    h = bar.get_height()
    plt.text(bar.get_x() + bar.get_width() / 2, h, f"{h:.1f}%", ha="center", va="bottom", fontsize=9)
plt.tight_layout()
plt.savefig(f"{VISUALS_DIR}/07_default_rate_by_home_ownership.png")
plt.close()

# ---------------------------------------------------------
# Chart 8: Revolving utilization distribution by default
# ---------------------------------------------------------
plt.figure(figsize=(10, 6))
sns.histplot(data=df, x="revolving_utilization", hue="default", element="step",
             stat="density", common_norm=False, palette={0: "#20C997", 1: "#FF6B6B"}, bins=30)
plt.title("Revolving Credit Utilization by Default Status", fontsize=14, fontweight="bold")
plt.xlabel("Revolving Utilization (%)")
plt.tight_layout()
plt.savefig(f"{VISUALS_DIR}/08_utilization_distribution.png")
plt.close()

print("All 8 visualizations saved to:", VISUALS_DIR)
for f in sorted(pd.io.common.os.listdir(VISUALS_DIR)):
    print(" -", f)

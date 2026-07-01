"""
03_prediction_model.py
---------------------------------------------------
Builds two machine learning models on top of the cleaned loan/credit risk
dataset:

    MODEL 1 (Classification): Random Forest Classifier
        Predicts whether a loan applicant will DEFAULT (1) or REPAY (0)
        based on credit bureau and financial attributes. This is the core
        "financial risk model" a lender would use to approve/reject or
        price a loan application.

    MODEL 2 (Regression): Random Forest Regressor
        Predicts a continuous RISK SCORE (0-100, higher = riskier) for
        each applicant - useful for risk-based pricing and portfolio
        segmentation beyond a simple binary decision.

Outputs:
    - output/model_performance_report.txt
    - visuals/09_feature_importance_classification.png
    - visuals/10_roc_curve.png
    - visuals/11_confusion_matrix.png
    - visuals/12_feature_importance_regression.png
    - visuals/13_actual_vs_predicted_risk_score.png
---------------------------------------------------
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, roc_curve,
    confusion_matrix, classification_report,
    mean_absolute_error, mean_squared_error, r2_score
)

DATA_PATH = "/home/claude/Financial-Risk-Modelling-Analytics/dataset/cleaned_loan_data.csv"
VISUALS_DIR = "/home/claude/Financial-Risk-Modelling-Analytics/visuals"
REPORT_PATH = "/home/claude/Financial-Risk-Modelling-Analytics/output/model_performance_report.txt"

sns.set_theme(style="whitegrid")
report_lines = []


def log(msg=""):
    print(msg)
    report_lines.append(str(msg))


df = pd.read_csv(DATA_PATH, parse_dates=["application_date"])

# ===========================================================
# Feature engineering (shared by both models)
# ===========================================================
feature_df = df.copy()

cat_cols = ["home_ownership", "loan_purpose", "state", "loan_grade"]
for col in cat_cols:
    le = LabelEncoder()
    feature_df[col + "_enc"] = le.fit_transform(feature_df[col])

FEATURES = [
    "age", "annual_income", "employment_length_years", "home_ownership_enc",
    "loan_purpose_enc", "state_enc", "credit_score", "loan_grade_enc",
    "loan_amount", "loan_term_months", "interest_rate", "debt_to_income",
    "num_open_accounts", "num_delinquencies_2yrs", "revolving_utilization",
    "previous_defaults", "loan_to_income_ratio"
]

log("=" * 70)
log("FINANCIAL RISK MODELLING - MODEL PERFORMANCE REPORT")
log("=" * 70)
log(f"Dataset size: {len(feature_df)} rows")
log(f"Overall default rate: {feature_df['default'].mean():.3f}")
log(f"Features used: {FEATURES}")

# ===========================================================
# MODEL 1: Classification -> Loan Default Prediction
# ===========================================================
log("\n" + "-" * 70)
log("MODEL 1: Random Forest Classifier - Loan Default Prediction")
log("-" * 70)

X = feature_df[FEATURES]
y = feature_df["default"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

clf = RandomForestClassifier(
    n_estimators=300, max_depth=8, min_samples_leaf=15,
    class_weight="balanced", random_state=42, n_jobs=-1
)
clf.fit(X_train, y_train)
y_pred = clf.predict(X_test)
y_proba = clf.predict_proba(X_test)[:, 1]

acc = accuracy_score(y_test, y_pred)
prec = precision_score(y_test, y_pred)
rec = recall_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred)
auc = roc_auc_score(y_test, y_proba)

log(f"\nAccuracy      : {acc:.4f}")
log(f"Precision      : {prec:.4f}")
log(f"Recall         : {rec:.4f}")
log(f"F1-score       : {f1:.4f}")
log(f"ROC-AUC        : {auc:.4f}")
log("\nClassification Report:")
log(classification_report(y_test, y_pred, target_names=["Repaid", "Defaulted"]))

# Confusion matrix plot
cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(6, 5))
sns.heatmap(cm, annot=True, fmt="d", cmap="Reds",
            xticklabels=["Repaid", "Defaulted"], yticklabels=["Repaid", "Defaulted"])
plt.title("Confusion Matrix - Loan Default Classifier", fontsize=12, fontweight="bold")
plt.ylabel("Actual")
plt.xlabel("Predicted")
plt.tight_layout()
plt.savefig(f"{VISUALS_DIR}/11_confusion_matrix.png")
plt.close()

# ROC curve
fpr, tpr, _ = roc_curve(y_test, y_proba)
plt.figure(figsize=(7, 6))
plt.plot(fpr, tpr, color="#FF6B6B", linewidth=2.5, label=f"ROC Curve (AUC = {auc:.3f})")
plt.plot([0, 1], [0, 1], "k--", linewidth=1, label="Random Classifier")
plt.title("ROC Curve - Loan Default Classifier", fontsize=13, fontweight="bold")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.legend()
plt.tight_layout()
plt.savefig(f"{VISUALS_DIR}/10_roc_curve.png")
plt.close()

# Feature importance plot
importances = pd.Series(clf.feature_importances_, index=FEATURES).sort_values(ascending=True)
plt.figure(figsize=(9, 8))
plt.barh(importances.index, importances.values, color=sns.color_palette("rocket", len(importances)))
plt.title("Feature Importance - Loan Default Classifier", fontsize=13, fontweight="bold")
plt.xlabel("Importance")
plt.tight_layout()
plt.savefig(f"{VISUALS_DIR}/09_feature_importance_classification.png")
plt.close()

# ===========================================================
# MODEL 2: Regression -> Continuous Risk Score Prediction
# ===========================================================
log("\n" + "-" * 70)
log("MODEL 2: Random Forest Regressor - Risk Score Prediction")
log("-" * 70)

REG_FEATURES = FEATURES  # same driver features, predicting the continuous risk_score
Xr = feature_df[REG_FEATURES]
yr = feature_df["risk_score"]

Xr_train, Xr_test, yr_train, yr_test = train_test_split(
    Xr, yr, test_size=0.2, random_state=42
)

reg = RandomForestRegressor(n_estimators=300, max_depth=10, random_state=42, n_jobs=-1)
reg.fit(Xr_train, yr_train)
yr_pred = reg.predict(Xr_test)

mae = mean_absolute_error(yr_test, yr_pred)
rmse = np.sqrt(mean_squared_error(yr_test, yr_pred))
r2 = r2_score(yr_test, yr_pred)

log(f"\nMean Absolute Error (MAE) : {mae:.2f} risk points")
log(f"Root Mean Squared Error   : {rmse:.2f} risk points")
log(f"R-squared (R2 Score)      : {r2:.4f}")

# Actual vs predicted plot
plt.figure(figsize=(8, 7))
plt.scatter(yr_test, yr_pred, alpha=0.4, s=20, color="#845EF7")
lims = [0, max(yr_test.max(), yr_pred.max())]
plt.plot(lims, lims, "r--", linewidth=2, label="Perfect Prediction Line")
plt.title(f"Actual vs Predicted Risk Score (R² = {r2:.3f})", fontsize=13, fontweight="bold")
plt.xlabel("Actual Risk Score")
plt.ylabel("Predicted Risk Score")
plt.legend()
plt.tight_layout()
plt.savefig(f"{VISUALS_DIR}/13_actual_vs_predicted_risk_score.png")
plt.close()

# Feature importance plot for regression
reg_importances = pd.Series(reg.feature_importances_, index=REG_FEATURES).sort_values(ascending=True)
plt.figure(figsize=(9, 8))
plt.barh(reg_importances.index, reg_importances.values, color=sns.color_palette("crest", len(reg_importances)))
plt.title("Feature Importance - Risk Score Regression Model", fontsize=13, fontweight="bold")
plt.xlabel("Importance")
plt.tight_layout()
plt.savefig(f"{VISUALS_DIR}/12_feature_importance_regression.png")
plt.close()

log("\n" + "=" * 70)
log("All model artifacts (plots) saved to visuals/ folder.")
log("=" * 70)

with open(REPORT_PATH, "w") as f:
    f.write("\n".join(report_lines))

print(f"\nFull report saved to: {REPORT_PATH}")

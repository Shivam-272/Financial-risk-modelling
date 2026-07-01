"""
04_build_dashboard.py
---------------------------------------------------
Builds a single, self-contained, interactive HTML dashboard (using Plotly)
summarizing the financial risk / loan default dataset.

Plotly.js is embedded directly in the file (not loaded from a CDN) so the
dashboard works fully offline - just double-click it to open in any browser.

Output: dashboard/risk_dashboard.html
---------------------------------------------------
"""

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import plotly.io as pio

DATA_PATH = "/home/claude/Financial-Risk-Modelling-Analytics/dataset/cleaned_loan_data.csv"
OUT_PATH = "/home/claude/Financial-Risk-Modelling-Analytics/dashboard/risk_dashboard.html"

df = pd.read_csv(DATA_PATH, parse_dates=["application_date"])

# ---------------------------------------------------------
# Pre-aggregate the data needed for each panel
# ---------------------------------------------------------
kpi_total_loans = len(df)
kpi_total_amount = df["loan_amount"].sum()
kpi_default_rate = df["default"].mean() * 100
kpi_avg_credit_score = df["credit_score"].mean()
kpi_avg_dti = df["debt_to_income"].mean()
kpi_avg_interest = df["interest_rate"].mean()

grade_order = ["A", "B", "C", "D", "E", "F", "G"]
default_by_grade = (df.groupby("loan_grade")["default"].mean() * 100).reindex(grade_order)
loans_by_grade = df.groupby("loan_grade").size().reindex(grade_order)

default_by_purpose = (df.groupby("loan_purpose")["default"].mean() * 100).sort_values(ascending=False)
default_by_home = (df.groupby("home_ownership")["default"].mean() * 100).sort_values(ascending=False)

income_bracket_order = ["Low (<40K)", "Lower-Mid (40K-75K)", "Upper-Mid (75K-120K)", "High (>120K)"]
default_by_income = (df.groupby("income_bracket", observed=True)["default"].mean() * 100).reindex(income_bracket_order)

purpose_counts = df["loan_purpose"].value_counts()

monthly = df.groupby("application_month").agg(
    applications=("application_id", "count"),
    default_rate=("default", "mean")
).reset_index().sort_values("application_month")
monthly["default_rate"] *= 100

# ---------------------------------------------------------
# Build the subplot grid
# ---------------------------------------------------------
fig = make_subplots(
    rows=3, cols=2,
    subplot_titles=(
        "Default Rate (%) by Loan Grade", "Monthly Applications & Default Rate Trend",
        "Default Rate (%) by Loan Purpose", "Loan Purpose Distribution",
        "Default Rate (%) by Home Ownership", "Default Rate (%) by Income Bracket"
    ),
    specs=[
        [{"type": "bar"}, {"secondary_y": True}],
        [{"type": "bar"}, {"type": "domain"}],
        [{"type": "bar"}, {"type": "bar"}],
    ],
    vertical_spacing=0.11,
    horizontal_spacing=0.10,
)

palette = ["#4C6EF5", "#22B8CF", "#20C997", "#94D82D", "#FCC419",
           "#FF922B", "#FF6B6B", "#CC5DE8", "#845EF7", "#5C7CFA"]

# Panel 1: Default rate by grade
fig.add_trace(go.Bar(x=default_by_grade.index, y=default_by_grade.values,
                      marker_color=["#20C997", "#51CF66", "#94D82D", "#FCC419", "#FF922B", "#FF6B6B", "#C92A2A"],
                      name="Default Rate", showlegend=False,
                      hovertemplate="Grade %{x}<br>Default Rate: %{y:.1f}%<extra></extra>"),
              row=1, col=1)

# Panel 2: Monthly applications (bar) + default rate trend (line, secondary y)
fig.add_trace(go.Bar(x=monthly["application_month"], y=monthly["applications"],
                      marker_color="#4C6EF5", name="Applications", opacity=0.7,
                      hovertemplate="%{x}<br>Applications: %{y}<extra></extra>"),
              row=1, col=2, secondary_y=False)
fig.add_trace(go.Scatter(x=monthly["application_month"], y=monthly["default_rate"],
                          mode="lines+markers", name="Default Rate (%)",
                          line=dict(color="#FF6B6B", width=2.5),
                          hovertemplate="%{x}<br>Default Rate: %{y:.1f}%<extra></extra>"),
              row=1, col=2, secondary_y=True)

# Panel 3: Default rate by purpose
fig.add_trace(go.Bar(x=default_by_purpose.values, y=default_by_purpose.index, orientation="h",
                      marker_color="#FF922B", showlegend=False,
                      hovertemplate="%{y}<br>Default Rate: %{x:.1f}%<extra></extra>"),
              row=2, col=1)

# Panel 4: Loan purpose distribution (pie)
fig.add_trace(go.Pie(labels=purpose_counts.index, values=purpose_counts.values,
                      marker=dict(colors=palette), hole=0.45,
                      hovertemplate="%{label}<br>Applications: %{value}<br>%{percent}<extra></extra>"),
              row=2, col=2)

# Panel 5: Default rate by home ownership
fig.add_trace(go.Bar(x=default_by_home.index, y=default_by_home.values,
                      marker_color="#845EF7", showlegend=False,
                      hovertemplate="%{x}<br>Default Rate: %{y:.1f}%<extra></extra>"),
              row=3, col=1)

# Panel 6: Default rate by income bracket
fig.add_trace(go.Bar(x=default_by_income.index, y=default_by_income.values,
                      marker_color="#22B8CF", showlegend=False,
                      hovertemplate="%{x}<br>Default Rate: %{y:.1f}%<extra></extra>"),
              row=3, col=2)

fig.update_layout(
    height=1350, width=1300,
    title=dict(text="Financial Risk Modelling — Credit Risk Dashboard", x=0.5, font=dict(size=24)),
    template="plotly_white",
    legend=dict(orientation="h", yanchor="bottom", y=1.06, xanchor="center", x=0.78, font=dict(size=10)),
    margin=dict(t=120, l=60, r=60, b=60),
    font=dict(family="Segoe UI, Arial", size=12),
)
fig.update_xaxes(tickangle=-30, row=1, col=1)
fig.update_xaxes(tickangle=-45, row=1, col=2)
fig.update_yaxes(title_text="Applications", row=1, col=2, secondary_y=False)
fig.update_yaxes(title_text="Default Rate (%)", row=1, col=2, secondary_y=True)
fig.update_xaxes(tickangle=-20, row=3, col=1)
fig.update_xaxes(tickangle=-20, row=3, col=2)

# ---------------------------------------------------------
# Build the KPI header
# ---------------------------------------------------------
plot_html = pio.to_html(fig, include_plotlyjs=True, full_html=False, config={"displaylogo": False})

kpi_cards = f"""
<div class="kpi-row">
  <div class="kpi-card"><div class="kpi-value">{kpi_total_loans:,}</div><div class="kpi-label">Total Applications</div></div>
  <div class="kpi-card"><div class="kpi-value">${kpi_total_amount:,.0f}</div><div class="kpi-label">Total Loan Value</div></div>
  <div class="kpi-card danger"><div class="kpi-value">{kpi_default_rate:.1f}%</div><div class="kpi-label">Overall Default Rate</div></div>
  <div class="kpi-card"><div class="kpi-value">{kpi_avg_credit_score:.0f}</div><div class="kpi-label">Avg Credit Score</div></div>
  <div class="kpi-card"><div class="kpi-value">{kpi_avg_dti:.1f}%</div><div class="kpi-label">Avg Debt-to-Income</div></div>
  <div class="kpi-card"><div class="kpi-value">{kpi_avg_interest:.2f}%</div><div class="kpi-label">Avg Interest Rate</div></div>
</div>
"""

html_template = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<title>Financial Risk Modelling Dashboard</title>
<style>
    body {{
        font-family: 'Segoe UI', Arial, sans-serif;
        background: linear-gradient(135deg, #f5f7fb 0%, #eef1f8 100%);
        margin: 0;
        padding: 24px;
        color: #1f2430;
    }}
    .header {{
        text-align: center;
        margin-bottom: 20px;
    }}
    .header h1 {{
        margin: 0;
        font-size: 28px;
        color: #2b2f3a;
    }}
    .header p {{
        color: #6b7280;
        margin-top: 6px;
    }}
    .kpi-row {{
        display: flex;
        flex-wrap: wrap;
        gap: 16px;
        justify-content: center;
        margin-bottom: 28px;
    }}
    .kpi-card {{
        background: white;
        border-radius: 14px;
        box-shadow: 0 4px 14px rgba(0,0,0,0.06);
        padding: 18px 26px;
        min-width: 150px;
        text-align: center;
        border-top: 4px solid #4C6EF5;
    }}
    .kpi-card.danger {{
        border-top: 4px solid #FF6B6B;
    }}
    .kpi-value {{
        font-size: 24px;
        font-weight: 700;
        color: #2b2f3a;
    }}
    .kpi-label {{
        font-size: 12px;
        color: #6b7280;
        margin-top: 4px;
        text-transform: uppercase;
        letter-spacing: 0.5px;
    }}
    .chart-container {{
        background: white;
        border-radius: 16px;
        box-shadow: 0 4px 18px rgba(0,0,0,0.07);
        padding: 10px;
        max-width: 1340px;
        margin: 0 auto;
    }}
    .footer {{
        text-align: center;
        color: #9aa1ad;
        font-size: 12px;
        margin-top: 20px;
    }}
</style>
</head>
<body>
    <div class="header">
        <h1>💳 Financial Risk Modelling — Credit Risk Dashboard</h1>
        <p>Application period: {df['application_date'].min().date()} to {df['application_date'].max().date()} &nbsp;|&nbsp; Generated from cleaned_loan_data.csv</p>
    </div>
    {kpi_cards}
    <div class="chart-container">
        {plot_html}
    </div>
    <div class="footer">Financial Risk Modelling Analytics Project &copy; 2026 — Interactive dashboard built with Plotly</div>
</body>
</html>
"""

with open(OUT_PATH, "w", encoding="utf-8") as f:
    f.write(html_template)

print(f"Interactive dashboard saved to: {OUT_PATH}")

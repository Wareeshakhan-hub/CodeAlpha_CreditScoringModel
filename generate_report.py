"""
generate_report.py
--------------------
Builds a single self-contained HTML report (charts embedded as base64, no
internet or server needed) summarizing the Credit Scoring Model results.
Run this AFTER credit_scoring_model.py has produced outputs/*.png and
outputs/model_comparison.csv.

Output: Credit_Risk_Report.html (open it by double-clicking, in any browser)
"""

import base64
import pathlib
import datetime
import pandas as pd

ROOT = pathlib.Path(__file__).parent
OUT = ROOT / "outputs"


def b64(path):
    return base64.b64encode(pathlib.Path(path).read_bytes()).decode("utf-8")


def build_report():
    results = pd.read_csv(OUT / "model_comparison.csv", index_col=0).sort_values("ROC-AUC", ascending=False)
    best_name = results.index[0]
    best_auc = results.loc[best_name, "ROC-AUC"]

    rows_html = ""
    for i, (name, row) in enumerate(results.iterrows()):
        crown = ' <span class="crown">&#9733;</span>' if i == 0 else ""
        rows_html += f"""
        <tr class="{'lead-row' if i == 0 else ''}">
          <td class="model-name">{name}{crown}</td>
          <td>{row['Precision']:.3f}</td>
          <td>{row['Recall']:.3f}</td>
          <td>{row['F1-Score']:.3f}</td>
          <td class="auc-cell">{row['ROC-AUC']:.3f}</td>
        </tr>"""

    class_dist_b64 = b64(OUT / "class_distribution.png")
    roc_b64 = b64(OUT / "roc_curves.png")
    cm_b64 = b64(OUT / "confusion_matrix.png")
    feat_b64 = b64(OUT / "feature_importance.png")
    corr_b64 = b64(OUT / "correlation_heatmap.png")
    eng_box_b64 = b64(OUT / "engineered_features_boxplot.png")

    generated = datetime.datetime.now().strftime("%d %b %Y, %H:%M")
    case_no = datetime.datetime.now().strftime("CS-%Y%m%d")

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<title>Credit Risk — Analysis Dossier</title>
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<link rel="preconnect" href="https://fonts.googleapis.com">
<link href="https://fonts.googleapis.com/css2?family=Source+Serif+4:opsz,wght@8..60,400;8..60,600;8..60,700&family=IBM+Plex+Mono:wght@400;500;600&family=Inter:wght@400;500;600&display=swap" rel="stylesheet">
<style>
  :root {{
    --bg: #10151b;
    --panel: #161d25;
    --panel-raised: #1b232c;
    --hairline: rgba(232,230,222,0.10);
    --ink: #e9e6dc;
    --ink-muted: #7c8794;
    --good: #4c9a82;
    --risk: #b5563c;
    --gold: #c9a24b;
  }}
  * {{ box-sizing: border-box; }}
  body {{
    background: var(--bg);
    color: var(--ink);
    font-family: 'Inter', system-ui, sans-serif;
    margin: 0;
    padding: 48px 20px 90px;
    line-height: 1.6;
  }}
  .sheet {{
    max-width: 880px;
    margin: 0 auto;
    animation: rise 0.6s ease-out;
  }}
  @keyframes rise {{ from {{ opacity: 0; transform: translateY(8px); }} to {{ opacity: 1; transform: translateY(0); }} }}

  .masthead {{
    display: flex;
    justify-content: space-between;
    align-items: flex-start;
    border-bottom: 1px solid var(--hairline);
    padding-bottom: 28px;
    margin-bottom: 40px;
    gap: 24px;
  }}
  .masthead .case {{
    font-family: 'IBM Plex Mono', monospace;
    font-size: 12px;
    letter-spacing: 0.12em;
    color: var(--ink-muted);
    text-transform: uppercase;
  }}
  h1 {{
    font-family: 'Source Serif 4', serif;
    font-weight: 700;
    font-size: 40px;
    margin: 8px 0 6px;
    letter-spacing: -0.01em;
  }}
  .subtitle {{ color: var(--ink-muted); font-size: 15px; }}

  .stamp {{
    flex-shrink: 0;
    width: 132px; height: 132px;
    border: 2.5px solid var(--gold);
    border-radius: 50%;
    display: flex;
    align-items: center;
    justify-content: center;
    text-align: center;
    transform: rotate(-8deg);
    position: relative;
    color: var(--gold);
    font-family: 'IBM Plex Mono', monospace;
  }}
  .stamp::before {{
    content: "";
    position: absolute;
    inset: 6px;
    border: 1px dashed var(--gold);
    border-radius: 50%;
    opacity: 0.6;
  }}
  .stamp .s-label {{ font-size: 8px; letter-spacing: 0.15em; text-transform: uppercase; opacity: 0.85; }}
  .stamp .s-model {{ font-size: 13px; font-weight: 600; margin: 4px 0 2px; line-height: 1.15; }}
  .stamp .s-auc {{ font-size: 18px; font-weight: 700; }}

  .entry {{ margin-bottom: 46px; }}
  .entry-label {{
    font-family: 'IBM Plex Mono', monospace;
    font-size: 12px;
    color: var(--gold);
    letter-spacing: 0.1em;
    text-transform: uppercase;
    margin-bottom: 10px;
    display: flex;
    align-items: center;
    gap: 10px;
  }}
  .entry-label::after {{ content: ""; flex: 1; height: 1px; background: var(--hairline); }}
  .entry h2 {{ font-family: 'Source Serif 4', serif; font-weight: 600; font-size: 22px; margin: 0 0 14px; }}
  .entry p {{ color: #cfd0c9; font-size: 15px; max-width: 68ch; }}

  .kpi-row {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 14px; margin: 18px 0 6px; }}
  .kpi {{
    background: var(--panel);
    border: 1px solid var(--hairline);
    border-radius: 6px;
    padding: 16px 16px 14px;
  }}
  .kpi .k-num {{ font-family: 'IBM Plex Mono', monospace; font-size: 24px; font-weight: 600; color: var(--ink); }}
  .kpi .k-label {{ font-size: 11.5px; color: var(--ink-muted); text-transform: uppercase; letter-spacing: 0.06em; margin-top: 4px; }}

  table {{ width: 100%; border-collapse: collapse; font-family: 'IBM Plex Mono', monospace; font-size: 13.5px; }}
  th, td {{ text-align: left; padding: 11px 10px; border-bottom: 1px solid var(--hairline); }}
  th {{ color: var(--ink-muted); font-weight: 500; font-size: 11px; text-transform: uppercase; letter-spacing: 0.08em; }}
  .model-name {{ font-family: 'Inter', sans-serif; font-weight: 500; }}
  .lead-row td {{ color: var(--ink); font-weight: 600; }}
  .lead-row {{ background: rgba(201,162,75,0.06); }}
  .auc-cell {{ color: var(--gold); }}
  .crown {{ color: var(--gold); font-size: 11px; }}

  .chart-card {{
    background: var(--panel);
    border: 1px solid var(--hairline);
    border-radius: 8px;
    padding: 18px;
    margin-top: 16px;
  }}
  .chart-card img {{ width: 100%; height: auto; border-radius: 4px; display: block; }}
  .chart-grid {{ display: grid; grid-template-columns: 1fr 1fr; gap: 16px; margin-top: 16px; }}
  .cap {{ font-size: 12.5px; color: var(--ink-muted); margin-top: 10px; }}

  .verdict-box {{
    display: flex; gap: 18px; align-items: flex-start;
    background: var(--panel-raised);
    border-left: 3px solid var(--good);
    border-radius: 4px;
    padding: 18px 20px;
  }}
  .verdict-box .v-icon {{ font-size: 20px; color: var(--good); font-family: 'IBM Plex Mono', monospace; }}

  footer {{
    border-top: 1px solid var(--hairline);
    margin-top: 50px;
    padding-top: 20px;
    font-size: 12px;
    color: var(--ink-muted);
    display: flex;
    justify-content: space-between;
    flex-wrap: wrap;
    gap: 8px;
  }}

  @media (max-width: 640px) {{
    .kpi-row {{ grid-template-columns: 1fr 1fr; }}
    .chart-grid {{ grid-template-columns: 1fr; }}
    .masthead {{ flex-direction: column-reverse; }}
    h1 {{ font-size: 30px; }}
  }}
</style>
</head>
<body>
<div class="sheet">

  <div class="masthead">
    <div>
      <div class="case">Case File {case_no} &middot; CodeAlpha Internship, Task 1 &middot; by Wareesha Khan</div>
      <h1>Credit Risk<br>Analysis Dossier</h1>
      <div class="subtitle">Statlog German Credit Data &middot; 1,000 applicants &middot; generated {generated}</div>
    </div>
    <div class="stamp">
      <div>
        <div class="s-label">Top Model</div>
        <div class="s-model">{best_name}</div>
        <div class="s-auc">{best_auc:.2f}<span style="font-size:11px;"> AUC</span></div>
      </div>
    </div>
  </div>

  <div class="entry">
    <div class="entry-label">Entry 01</div>
    <h2>Portfolio Overview</h2>
    <p>1,000 loan applicants were assessed on 20 attributes spanning income proxies, savings and checking account status, employment history, and loan purpose. 70% were historically good credit risks; 30% defaulted or were flagged bad — the imbalance every model below had to work against.</p>
    <div class="kpi-row">
      <div class="kpi"><div class="k-num">1,000</div><div class="k-label">Applicants</div></div>
      <div class="kpi"><div class="k-num">20</div><div class="k-label">Raw Features</div></div>
      <div class="kpi"><div class="k-num">70/30</div><div class="k-label">Good / Bad Split</div></div>
      <div class="kpi"><div class="k-num">800 / 200</div><div class="k-label">Train / Test</div></div>
    </div>
    <div class="chart-card">
      <img src="data:image/png;base64,{class_dist_b64}" alt="Class distribution">
      <div class="cap">Fig. 1 — Class balance across the full dataset.</div>
    </div>
  </div>

  <div class="entry">
    <div class="entry-label">Entry 02</div>
    <h2>Feature Engineering</h2>
    <p>Beyond the raw attributes, six engineered signals were added: <code>credit_per_month</code>, <code>financial_cushion</code>, <code>age_group</code>, and three newer additions — <code>debt_to_income_ratio</code> (monthly credit burden scaled by installment-rate bracket, since the dataset has no raw income figure), <code>credit_history_score</code> (past credit history turned into an ordinal 0&ndash;4 scale), and <code>stability_score</code> (years employed plus years at current residence). The boxplots below show how cleanly each new feature separates good from bad applicants.</p>
    <div class="chart-card">
      <img src="data:image/png;base64,{eng_box_b64}" alt="Engineered features by risk class">
      <div class="cap">Fig. 2 — New engineered features grouped by credit risk outcome.</div>
    </div>
    <div class="chart-card" style="margin-top:16px;">
      <img src="data:image/png;base64,{corr_b64}" alt="Correlation heatmap">
      <div class="cap">Fig. 3 — Correlation heatmap across all numeric features and the target.</div>
    </div>
  </div>

  <div class="entry">
    <div class="entry-label">Entry 03</div>
    <h2>Model Comparison</h2>
    <p>Four classifiers — Logistic Regression, Decision Tree, Random Forest, and XGBoost — were trained on identical preprocessed data (scaled numerics, one-hot categoricals, class-balanced weighting) and ranked by ROC-AUC — the ability to separate good applicants from bad ones across every decision threshold.</p>
    <table>
      <thead><tr><th>Model</th><th>Precision</th><th>Recall</th><th>F1-Score</th><th>ROC-AUC</th></tr></thead>
      <tbody>{rows_html}
      </tbody>
    </table>
    <div class="chart-card" style="margin-top:20px;">
      <img src="data:image/png;base64,{roc_b64}" alt="ROC curves">
      <div class="cap">Fig. 4 — ROC curves for all four baseline models.</div>
    </div>
  </div>

  <div class="entry">
    <div class="entry-label">Entry 04</div>
    <h2>Where the Winning Model Goes Wrong</h2>
    <p>Even the best model makes mistakes — the confusion matrix below shows exactly which applicants the tuned {best_name} misclassified on the held-out test set of 200 applicants.</p>
    <div class="chart-card">
      <img src="data:image/png;base64,{cm_b64}" alt="Confusion matrix">
      <div class="cap">Fig. 5 — Confusion matrix, tuned {best_name} on the test set.</div>
    </div>
  </div>

  <div class="entry">
    <div class="entry-label">Entry 05</div>
    <h2>What Drives the Verdict</h2>
    <p>Feature importances reveal which attributes the model leans on most heavily when separating good credit risks from bad ones.</p>
    <div class="chart-card">
      <img src="data:image/png;base64,{feat_b64}" alt="Feature importance">
      <div class="cap">Fig. 6 — Top 15 feature importances, {best_name}.</div>
    </div>
  </div>

  <div class="entry">
    <div class="entry-label">Entry 06</div>
    <h2>Verdict</h2>
    <div class="verdict-box">
      <div class="v-icon">&#10003;</div>
      <div>
        <strong>{best_name}</strong> is recommended for deployment, reaching <strong>{best_auc:.2f} ROC-AUC</strong> after 5-fold cross-validated hyperparameter tuning. Logistic Regression remains a strong, more interpretable alternative when catching every risky applicant (recall) matters more than overall ranking quality.
      </div>
    </div>
  </div>

  <footer>
    <span>Dataset: Hofmann, H. (1994). Statlog (German Credit Data), UCI ML Repository.</span>
    <span>Built by Wareesha Khan &middot; CodeAlpha_CreditScoringModel</span>
  </footer>

</div>
</body>
</html>"""

    out_path = ROOT / "Credit_Risk_Report.html"
    out_path.write_text(html, encoding="utf-8")
    print(f"Report written to {out_path}")


if __name__ == "__main__":
    build_report()

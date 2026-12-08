"""
final_analysis.py
QM 640 Capstone - Final Report analysis (Kingston)

ONE script that produces every number, table, and figure for the final report.

  Part A  Data cleaning, preprocessing, SQLite database
  Part B  Exploratory data analysis (EDA)
  Part C  EDA figures (fig1-fig8)
  Part D  RQ1 logistic regression            (odds ratios, 95% CI, p, VIF)
  Part E  RQ2 chi-square test                (Cramer's V, Bonferroni pairwise)
  Part F  RQ4 Pearson correlation            (Spearman robustness)
  Part G  RQ3 data split + de-duplication + features
  Part H  RQ3 models M1, M2, M2-masked, M3 (DistilBERT, runs automatically on GPU)
  Part I  RQ3 evaluation: train vs test, equal review budget, fixed recall,
          McNemar, ROC/PR curves, confusion matrices, best model
  Part J  Deployment: saved model, predict function, example use case

Output folder: outputs/   (final_results.txt, tables/, figures/, model/)
Database:      data/cfpb.db (SQLite)

Google Colab:
  Runtime -> Change runtime type -> T4 GPU   (M3 needs it; about 30-45 min)
  !pip install -q statsmodels scikit-learn transformers joblib
  !python final_analysis.py
  !zip -qr outputs.zip outputs
"""
import math
import os
import re
import time
from itertools import combinations

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats
from scipy.sparse import csr_matrix, hstack
import statsmodels.api as sm
from statsmodels.stats.outliers_influence import variance_inflation_factor
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, f1_score, precision_score,
                             recall_score, roc_auc_score, confusion_matrix,
                             precision_recall_curve)

# ============================================================== settings
FILE = "CCDB_Export_5_September_2023_through_March_2024.csv"   # <- your file name
CHUNK = 200_000
SEED = 42
RUN_M3 = "auto"           # "auto" = run DistilBERT only if a GPU is available
M3_TRAIN_SAMPLE = 30_000  # stratified training sample for DistilBERT

EXCLUDE = "Credit reporting or other personal consumer reports"
CLOSED = ["Closed with monetary relief", "Closed with non-monetary relief",
          "Closed with explanation"]
RELIEF = "Closed with monetary relief"
RQ2_PRODUCTS = ["Money transfer, virtual currency, or money service",
                "Prepaid card", "Checking or savings account", "Credit card"]
TOP_ISSUES = 15
MIN_COMPANY = 30
LEAKAGE_COLS = ["Company public response", "Timely response?",
                "Date sent to company", "Consumer disputed?"]

REGION = {}
for _r, _s in {
    "Northeast": "CT ME MA NH RI VT NJ NY PA",
    "Midwest": "IL IN MI OH WI IA KS MN MO NE ND SD",
    "South": "DE DC FL GA MD NC SC VA WV AL KY MS TN AR LA OK TX",
    "West": "AZ CO ID MT NV NM UT WY AK CA HI OR WA",
}.items():
    for _st in _s.split():
        REGION[_st] = _r

# chart style (blue = main series, orange = comparison series)
BLUE, ORANGE, INK, MUTED, GRID = "#2a78d6", "#eb6834", "#0b0b0b", "#52514e", "#e4e3df"
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10, "axes.edgecolor": MUTED,
    "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "axes.axisbelow": True, "savefig.dpi": 300, "savefig.bbox": "tight",
})

OUT = "outputs"
for d in (OUT, f"{OUT}/tables", f"{OUT}/figures", f"{OUT}/model", "data"):
    os.makedirs(d, exist_ok=True)

lines = []


def out(text=""):
    print(text)
    lines.append(str(text))


def head(title):
    out()
    out("=" * 78)
    out(title)
    out("=" * 78)


def save_table(df, name, index=True):
    df.to_csv(f"{OUT}/tables/{name}.csv", index=index)
    out(df.to_string())


def pct(a, b):
    return 100 * a / b if b else 0.0


def cramers_v(table):
    chi2 = stats.chi2_contingency(table, correction=False)[0]
    n = table.values.sum()
    r, c = table.shape
    return math.sqrt(chi2 / (n * (min(r, c) - 1)))


def save_fig(fig, name):
    fig.savefig(f"{OUT}/figures/{name}.png")
    plt.close(fig)


t0 = time.time()

# ============================================================== Part A: read + clean
head("PART A  DATA CLEANING AND PREPROCESSING")
raw_rows = 0
missing = None
raw_cols = None
seen_ids, dup_ids = set(), 0
step_counts = {"Raw complaints": 0, "After excluding credit reporting": 0,
               "After keeping closed outcomes only": 0}
response_counts = pd.Series(dtype=float)
keep = []
for c in pd.read_csv(FILE, chunksize=CHUNK, dtype=str, low_memory=False):
    if raw_cols is None:
        raw_cols = list(c.columns)
        missing = pd.Series(0, index=raw_cols, dtype=float)
    raw_rows += len(c)
    missing += c.isna().sum()
    response_counts = response_counts.add(
        c["Company response to consumer"].fillna("MISSING").value_counts(), fill_value=0)
    for cid in c["Complaint ID"]:
        dup_ids += cid in seen_ids
        seen_ids.add(cid)
    step_counts["Raw complaints"] += len(c)
    c = c[c["Product"] != EXCLUDE]
    step_counts["After excluding credit reporting"] += len(c)
    c = c[c["Company response to consumer"].isin(CLOSED)]
    step_counts["After keeping closed outcomes only"] += len(c)
    keep.append(c.drop(columns=[x for x in LEAKAGE_COLS + ["ZIP code"] if x in c.columns]))
del seen_ids
df = pd.concat(keep, ignore_index=True)
del keep

out(f"Source file: {FILE}")
out(f"Raw rows: {raw_rows:,}   Columns: {len(raw_cols)}")
out(f"Duplicate Complaint IDs (raw): {dup_ids:,}")

out("\nA1. Scoping steps")
steps = pd.DataFrame({"Rows": step_counts})
steps["Removed"] = [0] + list(-np.diff(steps["Rows"].values))
save_table(steps, "A1_scoping_steps")

out("\nA2. Company response categories in the raw file")
rc = response_counts.sort_values(ascending=False).astype(int).to_frame("Rows")
rc["Percent"] = (100 * rc["Rows"] / raw_rows).round(2)
save_table(rc, "A2_response_categories")

out("\nA3. Missing values (% of raw rows)")
miss = (100 * missing / raw_rows).round(2).to_frame("Missing %").sort_values("Missing %", ascending=False)
save_table(miss, "A3_missing_raw")

out("\nA4. Missing values after scoping (% of scoped rows) and handling")
handling = {
    "Consumer complaint narrative": "Kept as missing; RQ3 uses only rows with text",
    "Tags": "Missing means no tag -> filled with 'None'",
    "State": "Missing -> region 'Other'",
    "Sub-product": "EDA only; filled with 'Unknown'",
    "Sub-issue": "EDA only; filled with 'Unknown'",
    "Issue": "Missing -> grouped into 'Other'",
    "Submitted via": "Missing -> 'Unknown'",
}
ms = (100 * df.isna().mean()).round(2).to_frame("Missing %")
ms["Handling"] = [handling.get(i, "No missing values" if v == 0 else "Kept as is")
                  for i, v in zip(ms.index, ms["Missing %"])]
save_table(ms.sort_values("Missing %", ascending=False), "A4_missing_scoped")

# preprocessing
df["date"] = pd.to_datetime(df["Date received"], errors="coerce", format="mixed")
df["month"] = df["date"].dt.to_period("M").astype(str)
df["relief"] = (df["Company response to consumer"] == RELIEF).astype(int)
df["Tags"] = df["Tags"].fillna("None")
df["Submitted via"] = df["Submitted via"].fillna("Unknown")
df["Issue"] = df["Issue"].fillna("Other")
for col in ("Sub-product", "Sub-issue"):
    if col in df.columns:
        df[col] = df[col].fillna("Unknown")
df["region"] = df["State"].map(REGION).fillna("Other")
top_issues = df["Issue"].value_counts().index[:TOP_ISSUES]
df["issue_g"] = df["Issue"].where(df["Issue"].isin(top_issues), "Other")
narr = df["Consumer complaint narrative"]
df["has_text"] = narr.notna().astype(int)
df["words"] = narr.fillna("").str.split().str.len()
df["xxxx"] = narr.fillna("").str.count(r"X{2,}")
# ---------------------------------------------------------------- A8. SQLite database
import sqlite3
DB = "data/cfpb.db"
if os.path.exists(DB):
    os.remove(DB)
con = sqlite3.connect(DB)
db_cols = ["Complaint ID", "Date received", "Product", "Issue", "issue_g", "Company", "State",
           "region", "Submitted via", "Tags", "Company response to consumer", "relief",
           "Consumer complaint narrative", "has_text", "words"]
df[db_cols].to_sql("complaints", con, index=False)
con.execute('CREATE INDEX idx_product ON complaints("Product")')
con.execute('CREATE INDEX idx_date ON complaints("Date received")')
con.execute('CREATE INDEX idx_company ON complaints("Company")')
con.commit()
q = pd.read_sql('SELECT "Product", COUNT(*) AS complaints, ROUND(100.0*AVG(relief),2) AS relief_pct '
                'FROM complaints GROUP BY "Product" ORDER BY relief_pct DESC', con)
n_db = con.execute("SELECT COUNT(*) FROM complaints").fetchone()[0]


out("\nA5. Duplicate checks (scoped data)")
dup_text = narr.dropna().duplicated().sum()
out(f"Duplicate Complaint IDs: {df['Complaint ID'].duplicated().sum():,}")
out(f"Duplicate narratives (identical text): {dup_text:,} "
    f"({pct(dup_text, narr.notna().sum()):.2f}% of narratives)")
out("Handling: identical texts are kept because each complaint ID is a separate "
    "case; overlap between the training and test sets is checked in Part G.")

out("\nA6. Narrative length and outliers (words, rows with text)")
w = df.loc[df["has_text"] == 1, "words"]
q1, q3 = w.quantile([.25, .75])
upper = q3 + 1.5 * (q3 - q1)
desc = w.describe(percentiles=[.25, .5, .75, .95, .99]).round(1).to_frame("Words")
save_table(desc, "A6_narrative_length")
out(f"IQR upper fence: {upper:.0f} words; above fence: {(w > upper).sum():,} "
    f"({pct((w > upper).sum(), len(w)):.1f}%)")
out(f"Very short narratives (< 5 words): {(w < 5).sum():,}")
out("Handling: long texts are kept (real complaints) and truncated to 256 tokens "
    "for DistilBERT; TF-IDF is not affected by length outliers.")
out(f"Narratives containing masked text 'XXXX': {(df.loc[df.has_text == 1, 'xxxx'] > 0).sum():,} "
    f"({pct((df.loc[df.has_text == 1, 'xxxx'] > 0).sum(), len(w)):.1f}%)")

out("\nA7. Leakage control")
out("Removed before analysis (recorded after or about the company response): "
    + ", ".join(x for x in LEAKAGE_COLS if x in raw_cols))
out("'Company response to consumer' is used ONLY to build the target 'relief'.")
out("\nA8. SQLite database")
out(f"Database file: {DB}   table: complaints   rows: {n_db:,}   indexes: Product, Date received, Company")
out("Example SQL query (relief rate by product):")
out(q.to_string(index=False))

# ============================================================== Part B: EDA
head("PART B  EXPLORATORY DATA ANALYSIS")
N = len(df)
R = int(df["relief"].sum())
out(f"Scoped rows: {N:,}   Monetary relief: {R:,} ({pct(R, N):.2f}%)   "
    f"No relief: {N - R:,} ({pct(N - R, N):.2f}%)   Imbalance ratio 1:{(N - R) / R:.1f}")


def rate_table(col, name, min_n=0):
    g = df.groupby(col)["relief"].agg(Complaints="size", Relief="sum")
    g["Relief %"] = (100 * g["Relief"] / g["Complaints"]).round(2)
    g["Share %"] = (100 * g["Complaints"] / N).round(2)
    g = g[g["Complaints"] >= min_n].sort_values("Relief %", ascending=False)
    out(f"\n{name}")
    save_table(g, name.split(".")[0].replace(" ", "_"))
    return g


by_prod = rate_table("Product", "B1. Relief by product")
by_issue = rate_table("issue_g", "B2. Relief by issue (top 15 + Other)")
by_region = rate_table("region", "B3. Relief by region")
by_channel = rate_table("Submitted via", "B4. Relief by submission channel")
by_tags = rate_table("Tags", "B5. Relief by tags")

out("\nB6. RQ2 crosstab (4 products x relief)")
rq2 = df[df["Product"].isin(RQ2_PRODUCTS)]
ct = pd.crosstab(rq2["Product"], rq2["relief"]).rename(columns={0: "No relief", 1: "Relief"})
ct["Total"] = ct.sum(axis=1)
ct["Relief %"] = (100 * ct["Relief"] / ct["Total"]).round(2)
save_table(ct.sort_values("Relief %", ascending=False), "B6_rq2_crosstab")

out("\nB7. Narratives and relief (RQ3)")
nt = df.groupby("has_text")["relief"].agg(Complaints="size", Relief="sum")
nt["Relief %"] = (100 * nt["Relief"] / nt["Complaints"]).round(2)
nt.index = nt.index.map({0: "No narrative", 1: "Has narrative"})
save_table(nt, "B7_narrative_relief")
wl = df[df.has_text == 1].groupby("relief")["words"].describe()[["mean", "25%", "50%", "75%"]].round(1)
wl.index = wl.index.map({0: "No relief", 1: "Relief"})
out("Narrative words by outcome:")
save_table(wl, "B7b_words_by_relief")
mw = stats.mannwhitneyu(df.loc[(df.has_text == 1) & (df.relief == 1), "words"],
                        df.loc[(df.has_text == 1) & (df.relief == 0), "words"])
out(f"Mann-Whitney U test (words, relief vs no relief): p = {mw.pvalue:.3g}")

out("\nB8. Monthly trend")
mt = df.groupby("month")["relief"].agg(Complaints="size", Relief="sum")
mt["Relief %"] = (100 * mt["Relief"] / mt["Complaints"]).round(2)
save_table(mt, "B8_monthly")

out("\nB9. Company level (RQ4)")
comp = df.groupby("Company")["relief"].agg(volume="size", relief_rate="mean")
out(f"Companies in scoped data: {len(comp):,}")
c30 = comp[comp["volume"] >= MIN_COMPANY].copy()
c30["log10_volume"] = np.log10(c30["volume"])
out(f"Companies with >= {MIN_COMPANY} complaints: {len(c30):,} "
    f"(covering {pct(c30['volume'].sum(), N):.1f}% of complaints)")
cd = c30[["volume", "log10_volume", "relief_rate"]].describe().round(3)
save_table(cd, "B9_company_summary")
out(f"Skewness of volume: raw = {stats.skew(c30['volume']):.2f}, "
    f"log10 = {stats.skew(c30['log10_volume']):.2f}")
top10 = c30.sort_values("volume", ascending=False).head(10).copy()
top10["relief_rate"] = (100 * top10["relief_rate"]).round(2)
out("Top 10 companies by volume:")
save_table(top10[["volume", "relief_rate"]], "B9b_top10_companies")

out("\nB10. Association between predictors (Cramer's V)")
preds = {"Product": "Product", "Issue": "issue_g", "Region": "region",
         "Channel": "Submitted via", "Tags": "Tags"}
cv = pd.DataFrame(index=preds, columns=preds, dtype=float)
for a in preds:
    for b in preds:
        cv.loc[a, b] = 1.0 if a == b else cramers_v(pd.crosstab(df[preds[a]], df[preds[b]]))
save_table(cv.round(3), "B10_cramers_v")

# ============================================================== Part C: figures
head("PART C  FIGURES")
captions = {}

# Fig 1 target balance
fig, ax = plt.subplots(figsize=(5.5, 3.2))
vals = [N - R, R]
bars = ax.bar(["No monetary relief", "Monetary relief"], vals, color=[MUTED, BLUE], width=0.55)
for b, v in zip(bars, vals):
    ax.text(b.get_x() + b.get_width() / 2, v, f"{v:,}\n({pct(v, N):.1f}%)",
            ha="center", va="bottom", fontsize=9, color=INK)
ax.set_ylabel("Number of complaints")
ax.set_ylim(0, max(vals) * 1.2)
ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda x, _: f"{x:,.0f}"))
save_fig(fig, "fig1_target_balance")
captions["fig1"] = "Distribution of the Target Variable (Monetary Relief)"

# Fig 2 relief by product
g = by_prod.sort_values("Relief %")
fig, ax = plt.subplots(figsize=(7, 0.42 * len(g) + 1))
ax.barh([p[:55] for p in g.index], g["Relief %"], color=BLUE, height=0.6)
ax.axvline(pct(R, N), color=ORANGE, lw=1.5, ls="--", label=f"Overall {pct(R, N):.1f}%")
for i, v in enumerate(g["Relief %"]):
    ax.text(v + 0.4, i, f"{v:.1f}%", va="center", fontsize=8, color=INK)
ax.set_xlabel("Monetary relief rate (%)")
ax.grid(axis="y", visible=False)
ax.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.0))
save_fig(fig, "fig2_relief_by_product")
captions["fig2"] = "Monetary Relief Rate by Product"

# Fig 3 relief by issue
g = by_issue.sort_values("Relief %")
fig, ax = plt.subplots(figsize=(7, 0.36 * len(g) + 1))
ax.barh([p[:60] for p in g.index], g["Relief %"], color=BLUE, height=0.6)
ax.axvline(pct(R, N), color=ORANGE, lw=1.5, ls="--", label=f"Overall {pct(R, N):.1f}%")
for i, v in enumerate(g["Relief %"]):
    ax.text(v + 0.3, i, f"{v:.1f}%", va="center", fontsize=8, color=INK)
ax.set_xlabel("Monetary relief rate (%)")
ax.grid(axis="y", visible=False)
ax.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.0))
save_fig(fig, "fig3_relief_by_issue")
captions["fig3"] = "Monetary Relief Rate by Issue (Top 15 Issues and Other)"

# Fig 4 RQ2 products
g = ct.sort_values("Relief %")
fig, ax = plt.subplots(figsize=(6.5, 3.2))
short = {"Money transfer, virtual currency, or money service": "Money transfer / virtual currency",
         "Checking or savings account": "Checking / savings account"}
ax.barh([short.get(p, p) for p in g.index], g["Relief %"], color=BLUE, height=0.55)
for i, (v, n) in enumerate(zip(g["Relief %"], g["Total"])):
    ax.text(v + 0.4, i, f"{v:.1f}%  (n = {n:,})", va="center", fontsize=8, color=INK)
ax.set_xlabel("Monetary relief rate (%)")
ax.set_xlim(0, g["Relief %"].max() * 1.35)
ax.grid(axis="y", visible=False)
save_fig(fig, "fig4_rq2_products")
captions["fig4"] = "Monetary Relief Rate for the Four RQ2 Products"

# Fig 5 monthly trend (two panels, one axis each - no dual axis)
fig, (a1, a2) = plt.subplots(2, 1, figsize=(6.5, 4.6), sharex=True)
a1.plot(mt.index, mt["Complaints"], color=BLUE, lw=2, marker="o", ms=4)
a1.set_ylabel("Complaints")
a1.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda x, _: f"{x:,.0f}"))
a2.plot(mt.index, mt["Relief %"], color=ORANGE, lw=2, marker="o", ms=4)
a2.set_ylabel("Relief rate (%)")
a2.set_xlabel("Month received")
a2.set_ylim(0, mt["Relief %"].max() * 1.3)
plt.setp(a2.get_xticklabels(), rotation=45, ha="right")
save_fig(fig, "fig5_monthly_trend")
captions["fig5"] = "Monthly Complaint Volume and Monetary Relief Rate"

# Fig 6 narrative length by outcome
fig, ax = plt.subplots(figsize=(6, 3.4))
data = [df.loc[(df.has_text == 1) & (df.relief == k), "words"].clip(upper=1500) for k in (0, 1)]
bp = ax.boxplot(data, vert=False, widths=0.5, patch_artist=True, showfliers=True,
                flierprops=dict(marker=".", markersize=2, alpha=0.2, color=MUTED),
                medianprops=dict(color=INK, lw=1.5))
for patch, col in zip(bp["boxes"], [MUTED, BLUE]):
    patch.set_facecolor(col)
    patch.set_alpha(0.55)
ax.set_yticks([1, 2], ["No monetary relief", "Monetary relief"])
ax.set_xlabel("Narrative length (words, capped at 1,500 for display)")
ax.grid(axis="y", visible=False)
save_fig(fig, "fig6_narrative_length")
captions["fig6"] = "Narrative Length by Monetary Relief Outcome"

# Fig 7 company volume raw vs log
fig, (a1, a2) = plt.subplots(1, 2, figsize=(7, 3))
a1.hist(c30["volume"], bins=40, color=BLUE, edgecolor="white", linewidth=0.5)
a1.set_xlabel("Complaints per company")
a1.set_ylabel("Number of companies")
a1.set_title("Raw volume", fontsize=10, color=INK)
a2.hist(c30["log10_volume"], bins=30, color=BLUE, edgecolor="white", linewidth=0.5)
a2.set_xlabel("log10(complaints per company)")
a2.set_title("Log10-transformed volume", fontsize=10, color=INK)
save_fig(fig, "fig7_company_volume")
captions["fig7"] = f"Distribution of Company Complaint Volume (Companies With at Least {MIN_COMPANY} Complaints)"

# Fig 8 scatter RQ4
fig, ax = plt.subplots(figsize=(6, 4))
ax.scatter(c30["log10_volume"], 100 * c30["relief_rate"], s=18, color=BLUE, alpha=0.6,
           edgecolor="white", linewidth=0.4)
m, b0 = np.polyfit(c30["log10_volume"], 100 * c30["relief_rate"], 1)
xs = np.linspace(c30["log10_volume"].min(), c30["log10_volume"].max(), 50)
ax.plot(xs, m * xs + b0, color=ORANGE, lw=2, label="Linear fit")
ax.set_xlabel("log10(complaints per company)")
ax.set_ylabel("Company monetary relief rate (%)")
ax.legend(frameon=False)
save_fig(fig, "fig8_rq4_scatter")
captions["fig8"] = "Company Complaint Volume and Monetary Relief Rate"

for k, v in captions.items():
    out(f"{k}: {v}")

# ============================================================== Part D: RQ1
head("PART D  RQ1 LOGISTIC REGRESSION (main effects, cluster-robust SEs by company)")
base = {"Product": by_prod["Complaints"].idxmax(), "issue_g": "Other", "region": "South",
        "Submitted via": "Web", "Tags": "None"}
X_parts = []
for col, ref in base.items():
    if ref not in df[col].unique():
        ref = df[col].value_counts().idxmax()
        base[col] = ref
    d = pd.get_dummies(df[col], prefix=col.replace(" ", "_"), dtype=float)
    d = d.drop(columns=[f"{col.replace(' ', '_')}_{ref}"])
    X_parts.append(d)
X1 = pd.concat(X_parts, axis=1)
out("Reference (baseline) categories: " + "; ".join(f"{k} = {v}" for k, v in base.items()))
out(f"Predictor columns k = {X1.shape[1]}")
groups = pd.factorize(df["Company"])[0]
Xc = sm.add_constant(X1)
logit = sm.Logit(df["relief"].values, Xc)
try:
    res = logit.fit(disp=0, maxiter=200, cov_type="cluster", cov_kwds={"groups": groups})
except Exception as e:                                   # fallback if not converged
    out(f"Newton failed ({e}); using bfgs")
    res = logit.fit(disp=0, method="bfgs", maxiter=2000, cov_type="cluster",
                    cov_kwds={"groups": groups})
ci = res.conf_int()
or_tab = pd.DataFrame({"OR": np.exp(res.params), "CI low": np.exp(ci[0]),
                       "CI high": np.exp(ci[1]), "p": res.pvalues}).drop(index="const")
or_tab = or_tab.sort_values("OR", ascending=False).round(4)
out(f"Converged: {res.mle_retvals.get('converged')}   N = {int(res.nobs):,}")
out(f"Log-likelihood: {res.llf:.1f}   Null: {res.llnull:.1f}   McFadden pseudo R2: {res.prsquared:.4f}")
lr = 2 * (res.llf - res.llnull)
out(f"Likelihood-ratio test vs null: chi2({X1.shape[1]}) = {lr:,.1f}, p = {stats.chi2.sf(lr, X1.shape[1]):.3g}")
out(f"Significant predictors (p < .05): {(or_tab['p'] < .05).sum()} of {len(or_tab)}")
save_table(or_tab, "D1_rq1_odds_ratios")
from sklearn.metrics import roc_auc_score as _auc
out(f"In-sample ROC-AUC (descriptive only): {_auc(df['relief'], res.predict(Xc)):.3f}")

out("\nVIF (sample of 20,000 rows)")
samp = Xc.sample(min(20_000, len(Xc)), random_state=SEED)
samp = samp.loc[:, samp.std() > 0]
vif = pd.Series([variance_inflation_factor(samp.values, i) for i in range(samp.shape[1])],
                index=samp.columns).drop("const", errors="ignore").round(2)
out(f"Max VIF: {vif.max():.2f} ({vif.idxmax()});  VIF > 5: {(vif > 5).sum()}")
save_table(vif.sort_values(ascending=False).to_frame("VIF"), "D2_vif")

# ============================================================== Part E: RQ2
head("PART E  RQ2 CHI-SQUARE TEST OF INDEPENDENCE")
tab = pd.crosstab(rq2["Product"], rq2["relief"])
chi2, p, dof, exp = stats.chi2_contingency(tab, correction=False)
out(f"N = {tab.values.sum():,}   chi2({dof}) = {chi2:,.2f}   p = {p:.3g}   "
    f"Cramer's V = {cramers_v(tab):.3f}")
out(f"Minimum expected cell count: {exp.min():,.1f} (assumption: >= 5)")
pairs = []
for a, b in combinations(RQ2_PRODUCTS, 2):
    t = tab.loc[[a, b]]
    c2, pp, _, _ = stats.chi2_contingency(t, correction=False)
    pairs.append({"Pair": f"{short.get(a, a)} vs {short.get(b, b)}", "chi2": round(c2, 2),
                  "p": pp, "p (Bonferroni x6)": min(pp * 6, 1.0),
                  "Cramer's V": round(cramers_v(t), 3)})
out("Pairwise comparisons (Bonferroni):")
save_table(pd.DataFrame(pairs).set_index("Pair"), "E1_rq2_pairwise")

# ============================================================== Part F: RQ4
head("PART F  RQ4 PEARSON CORRELATION (company level)")
r, p = stats.pearsonr(c30["log10_volume"], c30["relief_rate"])
z = np.arctanh(r)
se = 1 / math.sqrt(len(c30) - 3)
lo, hi = np.tanh(z - 1.96 * se), np.tanh(z + 1.96 * se)
rho, ps = stats.spearmanr(c30["volume"], c30["relief_rate"])
out(f"Companies: {len(c30):,}")
out(f"Pearson r = {r:.3f}, 95% CI [{lo:.3f}, {hi:.3f}], p = {p:.3g}, r2 = {r * r:.3f}")
out(f"Spearman rho (robustness) = {rho:.3f}, p = {ps:.3g}")
zr = np.abs(stats.zscore(c30["relief_rate"]))
out(f"Companies with |z| > 3 on relief rate (possible outliers): {(zr > 3).sum()}")
r2_, p2_ = stats.pearsonr(c30.loc[zr <= 3, "log10_volume"], c30.loc[zr <= 3, "relief_rate"])
out(f"Pearson r without those outliers = {r2_:.3f}, p = {p2_:.3g}")


# ============================================================== Part G: RQ3 split + features
head("PART G  RQ3 DATA SPLIT, DE-DUPLICATION, AND FEATURES")
t3 = df[df["has_text"] == 1].sort_values("date").reset_index(drop=True)
n3 = len(t3)
i_tr, i_va = int(.70 * n3), int(.80 * n3)
t3["split"] = ["train"] * i_tr + ["valid"] * (i_va - i_tr) + ["test"] * (n3 - i_va)
train_txt = set(t3.loc[t3["split"] == "train", "Consumer complaint narrative"])
leak = (t3["split"] != "train") & t3["Consumer complaint narrative"].isin(train_txt)
out(f"Narratives with text: {n3:,}")
out(f"Validation/test rows whose narrative is identical to a training narrative: {leak.sum():,} "
    f"-> removed to prevent leakage")
t3 = t3[~leak].reset_index(drop=True)
sp = t3.groupby("split").agg(rows=("relief", "size"), relief=("relief", "sum"),
                             start=("date", "min"), end=("date", "max"))
sp["Relief %"] = (100 * sp["relief"] / sp["rows"]).round(2)
out("Chronological 70/10/20 split after de-duplication:")
save_table(sp.loc[["train", "valid", "test"]], "G1_split")
split = t3["split"].values
tr, va, te = split == "train", split == "valid", split == "test"
y = t3["relief"].values

struct_cols = ["Product", "issue_g", "region", "Submitted via", "Tags"]
S = pd.get_dummies(t3[struct_cols].astype(str), dtype=float)
S = S.drop(columns=[f"{c}_{base[c]}" for c in struct_cols if f"{c}_{base[c]}" in S.columns])
S_sp = csr_matrix(S.values)
out(f"Structured one-hot columns: {S.shape[1]} (one baseline per variable dropped; "
    f"no scaling needed because all values are 0/1)")


def clean_text(s):
    s = s.lower()
    s = re.sub(r"x{2,}", " ", s)                  # CFPB privacy masking
    s = re.sub(r"\{\$[\d,\.]+\}", " amount ", s)  # masked money amounts
    s = re.sub(r"[^a-z\s]", " ", s)
    return re.sub(r"\s+", " ", s).strip()


GENERIC = set("""bank banks national association financial services service company companies corp
corporation inc llc ltd holdings group the and of america american first credit card cards federal
union capital trust mortgage loan loans lending home mutual savings fund funding usa us na n a fsb
co new one solutions management payments payment money technologies technology global business
consumer finance""".split())
APPS = set("""cashapp venmo zelle paypal chime netspend vanilla affirm afterpay klarna coinbase
comenity boa citi amex chase wells synchrony discover barclays mohela navient nelnet sofi
karma""".split())
name_words = set()
for nm in df["Company"].dropna().unique():
    for w in re.findall(r"[a-z]{3,}", nm.lower()):
        if w not in GENERIC:
            name_words.add(w)
mask_words = name_words | APPS
out(f"Company/app name words masked in M2-masked: {len(mask_words):,}")


def mask_names(s):
    s = s.replace("cash app", "cashapp").replace("bank of america", "boa")
    return " ".join("company" if w in mask_words else w for w in s.split())


t3["clean"] = t3["Consumer complaint narrative"].map(clean_text)
t3["clean_masked"] = t3["clean"].map(mask_names)


def tfidf_fit(col):
    v = TfidfVectorizer(ngram_range=(1, 2), min_df=5, max_features=50_000,
                        sublinear_tf=True, stop_words="english")
    v.fit(t3.loc[tr, col])                        # fit on TRAINING data only
    return v, v.transform(t3[col])


tfidf, T_all = tfidf_fit("clean")
tfidf_m, Tm_all = tfidf_fit("clean_masked")
out(f"TF-IDF vocabulary: {len(tfidf.vocabulary_):,} terms; masked: {len(tfidf_m.vocabulary_):,} terms")

# ============================================================== Part H: RQ3 models
head("PART H  RQ3 MODELS")
feats = {"M1 Structured LR": S_sp,
         "M2 TF-IDF + structured LR": hstack([T_all, S_sp]).tocsr(),
         "M2m TF-IDF (names masked) + structured LR": hstack([Tm_all, S_sp]).tocsr()}
probs, fitted = {}, {}
for name, X in feats.items():
    t_fit = time.time()
    clf = LogisticRegression(class_weight="balanced", max_iter=2000, C=1.0,
                             solver="liblinear", random_state=SEED)
    clf.fit(X[tr], y[tr])
    fitted[name] = clf
    probs[name] = clf.predict_proba(X)[:, 1]
    out(f"{name}: trained in {time.time() - t_fit:.1f} s")

run_m3 = RUN_M3
if RUN_M3 == "auto":
    try:
        import torch
        run_m3 = torch.cuda.is_available()
    except ImportError:
        run_m3 = False
if run_m3:
    try:
        import torch
        from torch.utils.data import DataLoader, Dataset
        from transformers import AutoTokenizer, AutoModelForSequenceClassification
        try:
            from transformers import get_linear_schedule_with_warmup
        except ImportError:                                   # fallback for other library versions
            def get_linear_schedule_with_warmup(opt_, warm, total):
                f = lambda s_: min((s_ + 1) / max(1, warm), max(0.0, (total - s_) / max(1, total - warm)))
                return torch.optim.lr_scheduler.LambdaLR(opt_, f)
        torch.manual_seed(SEED)
        np.random.seed(SEED)
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        out(f"M3 device: {dev} ({torch.cuda.get_device_name(0) if dev == 'cuda' else 'CPU'})")
        tok = AutoTokenizer.from_pretrained("distilbert-base-uncased")
        t3["m3_text"] = ("product: " + t3["Product"] + ". issue: " + t3["issue_g"] + ". region: "
                         + t3["region"] + ". channel: " + t3["Submitted via"] + ". tags: " + t3["Tags"]
                         + ". " + t3["Consumer complaint narrative"].astype(str))
        tr_idx = np.where(tr)[0]
        if len(tr_idx) > M3_TRAIN_SAMPLE:
            frac = M3_TRAIN_SAMPLE / len(tr_idx)
            tr_idx = (t3.iloc[tr_idx].groupby("relief", group_keys=False)
                      .apply(lambda g: g.sample(frac=frac, random_state=SEED)).index.values)
        out(f"M3 training rows (stratified sample): {len(tr_idx):,}")

        class DS(Dataset):
            def __init__(self, idx):
                self.idx = np.asarray(idx)

            def __len__(self):
                return len(self.idx)

            def __getitem__(self, i):
                j = self.idx[i]
                e = tok(t3.at[j, "m3_text"], truncation=True, max_length=256, padding="max_length",
                        return_tensors="pt")
                return {k: v[0] for k, v in e.items()}, int(y[j])

        dl_tr = DataLoader(DS(tr_idx), batch_size=16, shuffle=True)
        model = AutoModelForSequenceClassification.from_pretrained("distilbert-base-uncased",
                                                                   num_labels=2).to(dev)
        w_pos = (1 - y[tr_idx].mean()) / y[tr_idx].mean()
        loss_fn = torch.nn.CrossEntropyLoss(weight=torch.tensor([1.0, w_pos], dtype=torch.float).to(dev))
        EPOCHS = 2
        opt = torch.optim.AdamW(model.parameters(), lr=2e-5)
        sch = get_linear_schedule_with_warmup(opt, int(0.06 * EPOCHS * len(dl_tr)), EPOCHS * len(dl_tr))
        t_fit = time.time()
        for ep in range(EPOCHS):
            model.train()
            for k, (xb, yb) in enumerate(dl_tr):
                xb = {a: b.to(dev) for a, b in xb.items()}
                loss = loss_fn(model(**xb).logits, yb.to(dev))
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step(); sch.step(); opt.zero_grad()
                if k % 300 == 0:
                    print(f"M3 epoch {ep + 1} step {k}/{len(dl_tr)} loss {loss.item():.4f}")
        out(f"M3 DistilBERT: trained {EPOCHS} epochs in {(time.time() - t_fit) / 60:.1f} min")
        model.eval()
        p_all = np.zeros(len(t3))
        with torch.no_grad():
            for idx in np.array_split(np.arange(len(t3)), max(1, len(t3) // 128)):
                e = tok(list(t3["m3_text"].values[idx]), truncation=True, max_length=256,
                        padding=True, return_tensors="pt").to(dev)
                p_all[idx] = torch.softmax(model(**e).logits, -1)[:, 1].cpu().numpy()
        probs["M3 DistilBERT"] = p_all
        model.save_pretrained(f"{OUT}/model/m3_distilbert")
        tok.save_pretrained(f"{OUT}/model/m3_distilbert")
    except Exception as e:                     # never lose the CPU results because of M3
        import traceback
        traceback.print_exc()
        out(f"M3 DistilBERT FAILED: {type(e).__name__}: {e}  (all other results are still produced)")
        probs.pop("M3 DistilBERT", None)
else:
    out("M3 DistilBERT: skipped (no GPU). Use Runtime -> Change runtime type -> T4 GPU.")

pd.DataFrame({"split": split, "relief": y, **{k: np.round(v, 5) for k, v in probs.items()}}
             ).to_csv(f"{OUT}/tables/H0_predicted_probabilities.csv", index=False)

# ============================================================== Part I: RQ3 evaluation
head("PART I  RQ3 EVALUATION")
from sklearn.metrics import roc_curve


def at_threshold(p, mask, thr):
    yt, yh = y[mask], (p[mask] >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(yt, yh, labels=[0, 1]).ravel()
    return {"Recall": recall_score(yt, yh, zero_division=0),
            "Precision": precision_score(yt, yh, zero_division=0),
            "F1": f1_score(yt, yh, zero_division=0), "Flagged": int(yh.sum()),
            "TP": int(tp), "FN": int(fn), "FP": int(fp), "TN": int(tn)}


def recall_threshold(p, target):
    """Highest threshold on the VALIDATION set that still reaches the target recall."""
    pv, yv = p[va], y[va]
    thr_list = np.sort(np.unique(pv))[::-1]
    pos = yv.sum()
    for t_ in thr_list:
        if ((pv >= t_) & (yv == 1)).sum() / pos >= target:
            return float(t_)
    return float(thr_list[-1])


RECALL_TARGET = 0.70
names = list(probs)
base_name = "M1 Structured LR"
# review budget = share of validation complaints M1 flags at the recall target
thr_m1 = recall_threshold(probs[base_name], RECALL_TARGET)
budget = (probs[base_name][va] >= thr_m1).mean()
out(f"Recall target on validation: {RECALL_TARGET:.2f}")
out(f"Equal review budget: top {100 * budget:.2f}% of complaints (M1's validation flag rate at the target)")

rows_tt, rows_fix, rows_bud, preds_bud = [], [], [], {}
for nm in names:
    p = probs[nm]
    thr = recall_threshold(p, RECALL_TARGET)
    tr_m, te_m = at_threshold(p, tr, thr), at_threshold(p, te, thr)
    rows_tt.append({"Model": nm, "Threshold": round(thr, 4),
                    "Train ROC-AUC": roc_auc_score(y[tr], p[tr]), "Test ROC-AUC": roc_auc_score(y[te], p[te]),
                    "Train PR-AUC": average_precision_score(y[tr], p[tr]),
                    "Test PR-AUC": average_precision_score(y[te], p[te]),
                    "Train Recall": tr_m["Recall"], "Test Recall": te_m["Recall"],
                    "Train Precision": tr_m["Precision"], "Test Precision": te_m["Precision"],
                    "Train F1": tr_m["F1"], "Test F1": te_m["F1"]})
    rows_fix.append({"Model": nm, **te_m, "ROC-AUC": roc_auc_score(y[te], p[te]),
                     "PR-AUC": average_precision_score(y[te], p[te])})
    k = int(round(budget * te.sum()))
    order = np.argsort(-p[te])
    yh = np.zeros(te.sum(), dtype=int)
    yh[order[:k]] = 1
    preds_bud[nm] = yh
    tn, fp, fn, tp = confusion_matrix(y[te], yh, labels=[0, 1]).ravel()
    rows_bud.append({"Model": nm, "Flagged": k, "Recall": tp / (tp + fn), "Precision": tp / max(tp + fp, 1),
                     "F1": 2 * tp / max(2 * tp + fp + fn, 1), "TP": tp, "FN": fn, "FP": fp, "TN": tn})

out("\nI1. Training vs test performance (threshold set on validation for 70% recall)")
tt = pd.DataFrame(rows_tt).set_index("Model").round(3)
save_table(tt, "I1_train_vs_test")
out("\nI2. Test performance at the 70% validation-recall threshold")
fix = pd.DataFrame(rows_fix).set_index("Model").round(3)
save_table(fix, "I2_test_fixed_recall")
out("\nI3. Test performance at an EQUAL review budget (same number of complaints flagged)")
bud = pd.DataFrame(rows_bud).set_index("Model").round(3)
save_table(bud, "I3_test_equal_budget")

out("\nI4. McNemar test on recall at equal budget (relief cases only; one-sided: model > M1)")
pos = y[te] == 1
mc = []
for nm in names:
    if nm == base_name:
        continue
    a, b = preds_bud[base_name][pos] == 1, preds_bud[nm][pos] == 1
    n01, n10 = int((~a & b).sum()), int((a & ~b).sum())
    pv_ = stats.binomtest(n01, n01 + n10, 0.5, alternative="greater").pvalue if n01 + n10 else 1.0
    mc.append({"Comparison": f"{nm} vs M1", "Challenger right, baseline wrong": n01,
               "Baseline right, challenger wrong": n10, "one-sided p": pv_,
               "Decision (alpha = .05)": "Reject H0" if pv_ < .05 else "Fail to reject H0"})
if "M3 DistilBERT" in names:
    a, b = preds_bud["M2 TF-IDF + structured LR"][pos] == 1, preds_bud["M3 DistilBERT"][pos] == 1
    n01, n10 = int((~a & b).sum()), int((a & ~b).sum())
    pv_ = stats.binomtest(n01, n01 + n10, 0.5, alternative="greater").pvalue if n01 + n10 else 1.0
    mc.append({"Comparison": "M3 DistilBERT vs M2", "Challenger right, baseline wrong": n01,
               "Baseline right, challenger wrong": n10, "one-sided p": pv_,
               "Decision (alpha = .05)": "Reject H0" if pv_ < .05 else "Fail to reject H0"})
save_table(pd.DataFrame(mc).set_index("Comparison"), "I4_mcnemar")

best = bud["Recall"].idxmax()
if (bud["Recall"] == bud.loc[best, "Recall"]).sum() > 1:
    best = fix["PR-AUC"].idxmax()
out(f"\nBEST MODEL (highest recall at equal review budget; tie-break PR-AUC): {best}")
out(f"  recall {bud.loc[best, 'Recall']:.3f} vs M1 {bud.loc[base_name, 'Recall']:.3f}; "
    f"PR-AUC {fix.loc[best, 'PR-AUC']:.3f} vs M1 {fix.loc[base_name, 'PR-AUC']:.3f}")

COLS = {"M1 Structured LR": MUTED, "M2 TF-IDF + structured LR": BLUE,
        "M2m TF-IDF (names masked) + structured LR": "#1baf7a", "M3 DistilBERT": ORANGE}
short_nm = {"M1 Structured LR": "M1 Structured", "M2 TF-IDF + structured LR": "M2 TF-IDF",
            "M2m TF-IDF (names masked) + structured LR": "M2m TF-IDF masked",
            "M3 DistilBERT": "M3 DistilBERT"}

# fig10 ROC, fig11 PR
for fname, kind in (("fig10_roc_curves", "roc"), ("fig11_pr_curves", "pr")):
    fig, ax = plt.subplots(figsize=(5.6, 4.3))
    for nm in names:
        p = probs[nm][te]
        if kind == "roc":
            fx, fy, _ = roc_curve(y[te], p)
            lab = f"{short_nm[nm]} (AUC = {roc_auc_score(y[te], p):.3f})"
        else:
            fy, fx, _ = precision_recall_curve(y[te], p)
            lab = f"{short_nm[nm]} (AP = {average_precision_score(y[te], p):.3f})"
        ax.plot(fx, fy, color=COLS[nm], lw=2, label=lab)
    if kind == "roc":
        ax.plot([0, 1], [0, 1], color=GRID, lw=1.2, ls="--", label="Random (AUC = 0.5)")
        ax.set_xlabel("False positive rate")
        ax.set_ylabel("True positive rate (recall)")
    else:
        ax.axhline(y[te].mean(), color=GRID, lw=1.2, ls="--", label=f"Base rate ({y[te].mean():.3f})")
        ax.set_xlabel("Recall")
        ax.set_ylabel("Precision")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)
    ax.legend(frameon=False, fontsize=8, loc="lower right" if kind == "roc" else "upper right")
    save_fig(fig, fname)

# fig12 confusion matrices at equal budget: all models
show = names  # M1, M2, M2m and M3 (if it ran)
fig, axes = plt.subplots(2, 2, figsize=(7.8, 6.6)) if len(show) == 4 else plt.subplots(1, len(show), figsize=(3.9 * len(show), 3.3))
fig.subplots_adjust(wspace=0.55, hspace=0.45)
axes = np.atleast_1d(axes).ravel()
for ax, nm in zip(axes, show):
    r = bud.loc[nm]
    cm = np.array([[r["TN"], r["FP"]], [r["FN"], r["TP"]]]).astype(int)
    ax.imshow(cm, cmap="Blues")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{cm[i, j]:,}", ha="center", va="center", fontsize=11,
                    color="white" if cm[i, j] > cm.max() / 2 else INK)
    ax.set_xticks([0, 1], ["No relief", "Relief"])
    ax.set_yticks([0, 1], ["No relief", "Relief"])
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title(short_nm[nm], fontsize=10, color=INK)
    ax.grid(False)
save_fig(fig, "fig12_confusion_matrices")

# fig13 train vs test PR-AUC (overfitting check)
fig, ax = plt.subplots(figsize=(6, 3.2))
xk = np.arange(len(names))
ax.bar(xk - 0.18, tt["Train PR-AUC"], 0.34, color=MUTED, label="Training")
ax.bar(xk + 0.18, tt["Test PR-AUC"], 0.34, color=BLUE, label="Test")
for i, nm in enumerate(names):
    ax.text(i - 0.18, tt.loc[nm, "Train PR-AUC"] + 0.01, f"{tt.loc[nm, 'Train PR-AUC']:.2f}", ha="center", fontsize=8)
    ax.text(i + 0.18, tt.loc[nm, "Test PR-AUC"] + 0.01, f"{tt.loc[nm, 'Test PR-AUC']:.2f}", ha="center", fontsize=8)
ax.set_xticks(xk, [short_nm[n] for n in names], fontsize=8.5)
ax.set_ylabel("PR-AUC")
ax.set_ylim(0, 1.05)
ax.grid(axis="x", visible=False)
ax.legend(frameon=False, ncol=2, loc="upper center", bbox_to_anchor=(0.5, 1.15))
save_fig(fig, "fig13_train_vs_test")

out("\nI5. Top M2 text terms (towards relief / towards no relief)")
vocab = np.array(tfidf.get_feature_names_out())
c2 = fitted["M2 TF-IDF + structured LR"].coef_[0][:len(vocab)]
idx = np.argsort(c2)
save_table(pd.DataFrame({"Towards relief": vocab[idx[::-1][:15]], "Coef (+)": np.round(c2[idx[::-1][:15]], 3),
                         "Towards no relief": vocab[idx[:15]], "Coef (-)": np.round(c2[idx[:15]], 3)}),
           "I5_m2_terms", index=False)
vocab_m = np.array(tfidf_m.get_feature_names_out())
cm2 = fitted["M2m TF-IDF (names masked) + structured LR"].coef_[0][:len(vocab_m)]
idm = np.argsort(cm2)[::-1][:15]
out("Top masked-model terms towards relief: " + ", ".join(vocab_m[idm]))

# fig14 feature importance (M2m: top terms)
fig, ax = plt.subplots(figsize=(6, 4))
top = np.argsort(cm2)[::-1][:12][::-1]
ax.barh(vocab_m[top], cm2[top], color=BLUE, height=0.6)
ax.set_xlabel("Logistic regression coefficient (towards monetary relief)")
ax.grid(axis="y", visible=False)
save_fig(fig, "fig14_feature_importance")

# ============================================================== Part J: deployment
head("PART J  DEPLOYMENT ARTIFACTS AND EXAMPLE USE CASE")
import joblib
deploy_name = "M2 TF-IDF + structured LR"
deploy = {"model": fitted[deploy_name], "tfidf": tfidf, "struct_columns": list(S.columns),
          "threshold": recall_threshold(probs[deploy_name], RECALL_TARGET), "region_map": REGION,
          "top_issues": list(top_issues), "recall_target": RECALL_TARGET}
joblib.dump(deploy, f"{OUT}/model/relief_model.joblib")
out(f"Saved deployable model: {OUT}/model/relief_model.joblib ({deploy_name}; "
    f"threshold {deploy['threshold']:.3f}; size {os.path.getsize(f'{OUT}/model/relief_model.joblib') / 1e6:.1f} MB)")


def predict_relief(narrative, product, issue, state, channel="Web", tags="None", art=deploy):
    """Score one complaint: returns (probability, flag)."""
    row = pd.DataFrame([{"Product": product,
                         "issue_g": issue if issue in art["top_issues"] else "Other",
                         "region": art["region_map"].get(state, "Other"),
                         "Submitted via": channel, "Tags": tags}])
    s = pd.get_dummies(row.astype(str), dtype=float).reindex(columns=art["struct_columns"], fill_value=0.0)
    x = hstack([art["tfidf"].transform([clean_text(narrative)]), csr_matrix(s.values)]).tocsr()
    p = float(art["model"].predict_proba(x)[0, 1])
    return p, p >= art["threshold"]


t_score = time.time()
te_rows = t3[te].reset_index(drop=True)
ex = pd.concat([te_rows[te_rows.relief == 1].sample(2, random_state=SEED),
                te_rows[te_rows.relief == 0].sample(1, random_state=SEED)])
out("Example use case (three test complaints scored with predict_relief):")
for _, r in ex.iterrows():
    p, flag = predict_relief(r["Consumer complaint narrative"], r["Product"], r["Issue"], r["State"],
                             r["Submitted via"], r["Tags"])
    out(f"  [{r['Product']} | {r['Issue']}] actual relief = {r['relief']} -> probability {p:.3f}, "
        f"flag = {'REVIEW FIRST' if flag else 'standard queue'}")
    out(f"     text: {str(r['Consumer complaint narrative'])[:160].replace(chr(10), ' ')}...")
out(f"Scoring time: {(time.time() - t_score) / 3 * 1000:.0f} ms per complaint (CPU)")

out(f"\nTotal run time: {(time.time() - t0) / 60:.1f} minutes")
with open(f"{OUT}/final_results.txt", "w", encoding="utf-8") as f:
    f.write("\n".join(lines))
print(f"\nSaved: {OUT}/final_results.txt, {OUT}/tables/, {OUT}/figures/, {OUT}/model/, data/cfpb.db")

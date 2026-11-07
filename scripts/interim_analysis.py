"""
interim_analysis.py
QM 640 Capstone - Interim Report analysis (Kingston)

ONE script that produces every number, table, and figure for the interim report.

  Part A  Data cleaning and preprocessing   (missing, duplicates, outliers, leakage)
  Part B  Exploratory data analysis (EDA)    (summaries for RQ1-RQ4)
  Part C  Figures 1-8                        (saved as PNG, 300 dpi)
  Part D  RQ1 logistic regression            (odds ratios, 95% CI, p, VIF)
  Part E  RQ2 chi-square test                (Cramer's V, Bonferroni pairwise)
  Part F  RQ4 Pearson correlation            (plus Spearman as a robustness check)
  Part G  RQ3 models M1 and M2               (chronological 70/10/20, threshold
                                              tuned on validation, McNemar on recall)
  Part H  RQ3 model M3 DistilBERT            (OPTIONAL - set RUN_M3 = True, needs GPU)

Output folder: outputs/
  interim_results.txt   all numbers (send this back)
  tables/*.csv          every table
  figures/fig*.png      every chart

Google Colab setup:
  1. Upload the CFPB archive CSV (or mount Google Drive) and set FILE below.
  2. !pip install -q statsmodels scikit-learn matplotlib
  3. !python interim_analysis.py      (about 10-20 minutes without M3)
  4. !zip -r outputs.zip outputs      then download outputs.zip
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
RUN_M3 = False            # True = also fine-tune DistilBERT (needs Colab T4 GPU)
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
for d in (OUT, f"{OUT}/tables", f"{OUT}/figures"):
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

# ============================================================== Part G: RQ3 M1, M2
head("PART G  RQ3 MODELS M1 (structured) AND M2 (TF-IDF + structured)")
t3 = df[df["has_text"] == 1].sort_values("date").reset_index(drop=True)
n3 = len(t3)
i_tr, i_va = int(.70 * n3), int(.80 * n3)
split = np.array(["train"] * i_tr + ["valid"] * (i_va - i_tr) + ["test"] * (n3 - i_va))
t3["split"] = split
sp = t3.groupby("split").agg(rows=("relief", "size"), relief=("relief", "sum"),
                             start=("date", "min"), end=("date", "max"))
sp["Relief %"] = (100 * sp["relief"] / sp["rows"]).round(2)
train_txt = set(t3.loc[t3["split"] == "train", "Consumer complaint narrative"])
overlap = t3.loc[t3["split"] == "test", "Consumer complaint narrative"].isin(train_txt).sum()
out(f"Test narratives with an identical text in the training set: {overlap:,} "
    f"({pct(overlap, (t3['split'] == 'test').sum()):.2f}% of test rows)")
out("Chronological split (by Date received):")
save_table(sp.loc[["train", "valid", "test"]], "G1_split")

struct_cols = ["Product", "issue_g", "region", "Submitted via", "Tags"]
S = pd.get_dummies(t3[struct_cols].astype(str), dtype=float)
S = S.drop(columns=[f"{c}_{base[c]}" for c in struct_cols if f"{c}_{base[c]}" in S.columns])
S_sp = csr_matrix(S.values)
y = t3["relief"].values
tr, va, te = (split == "train"), (split == "valid"), (split == "test")


def clean_text(s):
    s = s.lower()
    s = re.sub(r"x{2,}", " ", s)              # CFPB masking
    s = re.sub(r"\{\$[\d,\.]+\}", " amount ", s)
    s = re.sub(r"[^a-z\s]", " ", s)
    return re.sub(r"\s+", " ", s).strip()


t3["clean"] = t3["Consumer complaint narrative"].map(clean_text)
tfidf = TfidfVectorizer(ngram_range=(1, 2), min_df=5, max_features=50_000,
                        sublinear_tf=True, stop_words="english")
T_tr = tfidf.fit_transform(t3.loc[tr, "clean"])            # fit on TRAIN only
T_all = tfidf.transform(t3["clean"])
out(f"TF-IDF vocabulary: {len(tfidf.vocabulary_):,} terms (fit on training set only)")

models = {
    "M1 Structured LR": S_sp,
    "M2 TF-IDF + structured LR": hstack([T_all, S_sp]).tocsr(),
}
results, preds_test, fitted = [], {}, {}
for name, X in models.items():
    clf = LogisticRegression(class_weight="balanced", max_iter=2000, C=1.0,
                             solver="liblinear", random_state=SEED)
    clf.fit(X[tr], y[tr])
    fitted[name] = clf
    pv = clf.predict_proba(X[va])[:, 1]
    # threshold: highest F1 on the VALIDATION set (test set is never used for tuning)
    pr, rc_, th = precision_recall_curve(y[va], pv)
    f1s = 2 * pr[:-1] * rc_[:-1] / np.maximum(pr[:-1] + rc_[:-1], 1e-12)
    thr = float(th[np.argmax(f1s)])
    pt = clf.predict_proba(X[te])[:, 1]
    yhat = (pt >= thr).astype(int)
    yhat50 = (pt >= 0.5).astype(int)
    preds_test[name] = yhat
    tn, fp, fn, tp = confusion_matrix(y[te], yhat).ravel()
    results.append({"Model": name, "Threshold": round(thr, 3),
                    "Recall": recall_score(y[te], yhat), "Precision": precision_score(y[te], yhat),
                    "F1": f1_score(y[te], yhat), "ROC-AUC": roc_auc_score(y[te], pt),
                    "PR-AUC": average_precision_score(y[te], pt),
                    "Recall @0.5": recall_score(y[te], yhat50),
                    "Precision @0.5": precision_score(y[te], yhat50, zero_division=0),
                    "TP": tp, "FN": fn, "FP": fp, "TN": tn})
res_tab = pd.DataFrame(results).set_index("Model").round(3)
out(f"Test set: {te.sum():,} complaints, {y[te].sum():,} relief cases "
    f"(base rate {pct(y[te].sum(), te.sum()):.2f}%)")
save_table(res_tab, "G2_rq3_results")


def mcnemar_recall(a, b, label):
    """One-sided McNemar (exact binomial) on TRUE relief cases: is b's recall > a's?"""
    pos = y[te] == 1
    ca, cb = preds_test[a][pos] == 1, preds_test[b][pos] == 1
    n01 = int((~ca & cb).sum())   # b right, a wrong
    n10 = int((ca & ~cb).sum())   # a right, b wrong
    pval = stats.binomtest(n01, n01 + n10, 0.5, alternative="greater").pvalue if n01 + n10 else 1.0
    out(f"{label}: {b} correct & {a} wrong = {n01}; {a} correct & {b} wrong = {n10}; "
        f"one-sided p = {pval:.3g}")
    return n01, n10, pval


out("\nMcNemar test on recall (relief cases in the test set):")
mcnemar_recall("M1 Structured LR", "M2 TF-IDF + structured LR", "M2 vs M1")

out("\nTop 15 M1 structured features (coefficients, higher = more likely relief):")
coef1 = pd.Series(fitted["M1 Structured LR"].coef_[0], index=S.columns).sort_values()
save_table(pd.concat([coef1.tail(15)[::-1], coef1.head(5)]).round(3).to_frame("Coefficient"),
           "G3_m1_top_features")
out("\nTop 20 M2 text terms pushing towards relief, and 10 towards no relief:")
vocab = np.array(tfidf.get_feature_names_out())
c2 = fitted["M2 TF-IDF + structured LR"].coef_[0][:len(vocab)]
idx = np.argsort(c2)
terms = pd.DataFrame({"Towards relief": vocab[idx[::-1][:20]],
                      "Coef (+)": np.round(c2[idx[::-1][:20]], 3)})
neg = pd.DataFrame({"Towards no relief": vocab[idx[:10]], "Coef (-)": np.round(c2[idx[:10]], 3)})
save_table(terms, "G4_m2_terms_relief", index=False)
save_table(neg, "G5_m2_terms_norelief", index=False)

# Fig 9 model comparison
fig, ax = plt.subplots(figsize=(6.5, 3.4))
metrics = ["Recall", "Precision", "F1", "ROC-AUC", "PR-AUC"]
xk = np.arange(len(metrics))
for j, (name, col) in enumerate(zip(res_tab.index, [MUTED, BLUE])):
    v = res_tab.loc[name, metrics].values.astype(float)
    bars = ax.bar(xk + (j - 0.5) * 0.36, v, 0.34, color=col, label=name)
    for bx, val in zip(bars, v):
        ax.text(bx.get_x() + bx.get_width() / 2, val + 0.01, f"{val:.2f}",
                ha="center", fontsize=7.5, color=INK)
ax.set_xticks(xk, metrics)
ax.set_ylim(0, 1.1)
ax.set_ylabel("Score on test set")
ax.grid(axis="x", visible=False)
ax.legend(frameon=False, ncol=2, loc="upper center", bbox_to_anchor=(0.5, 1.15))
save_fig(fig, "fig9_rq3_model_comparison")
out("fig9: Test-Set Performance of M1 and M2")

# ============================================================== Part H: RQ3 M3 (optional)
if RUN_M3:
    head("PART H  RQ3 MODEL M3 (fine-tuned DistilBERT)")
    import torch
    from torch.utils.data import DataLoader, Dataset
    from transformers import AutoTokenizer, AutoModelForSequenceClassification, get_linear_schedule_with_warmup

    torch.manual_seed(SEED)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    out(f"Device: {dev}")
    tok = AutoTokenizer.from_pretrained("distilbert-base-uncased")

    def m3_text(row):
        return (f"product: {row['Product']}. issue: {row['issue_g']}. region: {row['region']}. "
                f"channel: {row['Submitted via']}. tags: {row['Tags']}. "
                + str(row["Consumer complaint narrative"]))

    t3["m3_text"] = t3.apply(m3_text, axis=1)
    tr_idx = t3.index[tr]
    if len(tr_idx) > M3_TRAIN_SAMPLE:
        tr_idx = (t3.loc[tr_idx].groupby("relief", group_keys=False)
                  .apply(lambda g: g.sample(frac=M3_TRAIN_SAMPLE / len(tr_idx), random_state=SEED)).index)
    out(f"M3 training rows: {len(tr_idx):,}")

    class DS(Dataset):
        def __init__(self, idx):
            self.enc = tok(list(t3.loc[idx, "m3_text"]), truncation=True, max_length=256,
                           padding="max_length", return_tensors="pt")
            self.y = torch.tensor(t3.loc[idx, "relief"].values)

        def __len__(self):
            return len(self.y)

        def __getitem__(self, i):
            return {k: v[i] for k, v in self.enc.items()}, self.y[i]

    dl_tr = DataLoader(DS(tr_idx), batch_size=16, shuffle=True)
    dl_va = DataLoader(DS(t3.index[va]), batch_size=64)
    dl_te = DataLoader(DS(t3.index[te]), batch_size=64)
    model = AutoModelForSequenceClassification.from_pretrained("distilbert-base-uncased", num_labels=2).to(dev)
    w_pos = (1 - y[tr].mean()) / y[tr].mean()
    loss_fn = torch.nn.CrossEntropyLoss(weight=torch.tensor([1.0, w_pos], dtype=torch.float).to(dev))
    EPOCHS = 2
    opt = torch.optim.AdamW(model.parameters(), lr=2e-5)
    sch = get_linear_schedule_with_warmup(opt, 0, EPOCHS * len(dl_tr))
    for ep in range(EPOCHS):
        model.train()
        for k, (xb, yb) in enumerate(dl_tr):
            xb = {a: b.to(dev) for a, b in xb.items()}
            loss = loss_fn(model(**xb).logits, yb.to(dev))
            loss.backward()
            opt.step(); sch.step(); opt.zero_grad()
            if k % 200 == 0:
                print(f"epoch {ep + 1} step {k}/{len(dl_tr)} loss {loss.item():.4f}")

    def predict(dl):
        model.eval()
        ps = []
        with torch.no_grad():
            for xb, _ in dl:
                xb = {a: b.to(dev) for a, b in xb.items()}
                ps.append(torch.softmax(model(**xb).logits, -1)[:, 1].cpu().numpy())
        return np.concatenate(ps)

    pv, pt = predict(dl_va), predict(dl_te)
    pr, rc_, th = precision_recall_curve(y[va], pv)
    f1s = 2 * pr[:-1] * rc_[:-1] / np.maximum(pr[:-1] + rc_[:-1], 1e-12)
    thr = float(th[np.argmax(f1s)])
    yhat = (pt >= thr).astype(int)
    preds_test["M3 DistilBERT"] = yhat
    tn, fp, fn, tp = confusion_matrix(y[te], yhat).ravel()
    m3 = pd.DataFrame([{"Model": "M3 DistilBERT", "Threshold": round(thr, 3),
                        "Recall": recall_score(y[te], yhat), "Precision": precision_score(y[te], yhat),
                        "F1": f1_score(y[te], yhat), "ROC-AUC": roc_auc_score(y[te], pt),
                        "PR-AUC": average_precision_score(y[te], pt),
                        "TP": tp, "FN": fn, "FP": fp, "TN": tn}]).set_index("Model").round(3)
    save_table(pd.concat([res_tab, m3]), "H1_rq3_results_with_m3")
    mcnemar_recall("M1 Structured LR", "M3 DistilBERT", "M3 vs M1")
    mcnemar_recall("M2 TF-IDF + structured LR", "M3 DistilBERT", "M3 vs M2")
else:
    head("PART H  M3 DistilBERT not run in this draft (set RUN_M3 = True on a GPU)")

out(f"\nTotal run time: {(time.time() - t0) / 60:.1f} minutes")
with open(f"{OUT}/interim_results.txt", "w", encoding="utf-8") as f:
    f.write("\n".join(lines))
print(f"\nSaved: {OUT}/interim_results.txt, {OUT}/tables/, {OUT}/figures/")

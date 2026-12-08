# Predicting Monetary Relief in Consumer Financial Complaints

QM 640 Data Analytics Capstone, Walsh College · Kingston A · Mentor: Keya Choudhury Ganguli

A machine learning and natural language processing (NLP) study of banking and payment complaints
from the Consumer Financial Protection Bureau (CFPB) narratives archive (September 2023 – March 2024).

## Research questions

| RQ | Question | Test | Result |
|---|---|---|---|
| RQ1 | Which complaint characteristics are associated with monetary relief? | Logistic regression, company-clustered SEs | χ²(34) = 20,278.6, p < .001 — reject H₀ |
| RQ2 | Do relief rates differ across four payment products? | Chi-square, Cramér's V | χ²(3) = 1,763.38, p < .001, V = .151 — reject H₀ |
| RQ3 | Does the complaint narrative improve prediction? | McNemar exact (one-sided) | 224 vs 37, p < .001 — reject H₀ |
| RQ4 | Is company complaint volume related to relief rate? | Pearson r on log₁₀ volume | r = .297, p < .001 — reject H₀ |

Best model: **M2 (TF-IDF + logistic regression)** — recall .868 at a 25% review budget vs .729 for the baseline.

## Repository structure

```
data/                      README and scoped data (cfpb_scoped.csv.gz)
scripts/
  final_analysis.py        full final analysis: cleaning, SQLite, EDA, RQ1–RQ4, models M1–M3, deployment
  final_walkthrough.ipynb  same analysis as a step-by-step Colab notebook
  app.py                   Gradio demo that loads the saved model
  interim_*.py / .ipynb    interim-report analysis (earlier stage)
  profile_cfpb*.py, capstone_findings.py   data profiling and synopsis scripts
outputs/
  final_results.txt        all final numbers printed by final_analysis.py
  figures/                 fig1–fig14 (EDA, RQ results, ROC/PR curves, confusion matrices)
  tables/                  A*, B*, D*, E*, G*, H*, I* result tables
  model/relief_model.joblib   saved M2 model (vectorizer, columns, threshold)
```

## How to reproduce

1. Download the CFPB narratives archive CSV (`CCDB_Export_5_September_2023_through_March_2024.csv`)
   from https://www.consumerfinance.gov/data-research/consumer-complaints/.
2. Open `scripts/final_walkthrough.ipynb` in Google Colab and select **Runtime → Change runtime type → T4 GPU**.
3. Upload the CSV and run all cells (or run `python final_analysis.py`). Seed = 42.
4. Statistics and M1/M2 take about 2 minutes on a CPU; DistilBERT (M3) takes about 25 minutes on a T4 GPU.

The DistilBERT weights (about 268 MB) are not stored here because of GitHub's file-size limit;
they are re-created by step 3.

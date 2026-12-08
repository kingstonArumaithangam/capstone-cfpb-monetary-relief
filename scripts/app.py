"""
app.py - Deployment demo for the monetary relief scoring model (QM 640 Capstone, Kingston)

Loads outputs/model/relief_model.joblib (saved by final_analysis.py) and starts a small web page.
A complaint analyst pastes a narrative, chooses the structured fields, and gets:
  - the probability that the complaint will end with monetary relief
  - a "REVIEW FIRST" flag (threshold set on the validation data for 70% recall)
  - the words in the text that raised the score most

Colab:  !pip install -q gradio joblib scikit-learn
        !python app.py            (open the public link that Gradio prints)
"""
import re
import joblib
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, hstack

ART = joblib.load("outputs/model/relief_model.joblib")
VOCAB = np.array(ART["tfidf"].get_feature_names_out())
COEF = ART["model"].coef_[0][:len(VOCAB)]


def clean_text(s):
    s = s.lower()
    s = re.sub(r"x{2,}", " ", s)
    s = re.sub(r"\{\$[\d,\.]+\}", " amount ", s)
    s = re.sub(r"[^a-z\s]", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def predict_relief(narrative, product, issue, state, channel="Web", tags="None"):
    row = pd.DataFrame([{"Product": product,
                         "issue_g": issue if issue in ART["top_issues"] else "Other",
                         "region": ART["region_map"].get(state, "Other"),
                         "Submitted via": channel, "Tags": tags}])
    s = pd.get_dummies(row.astype(str), dtype=float).reindex(columns=ART["struct_columns"], fill_value=0.0)
    t = ART["tfidf"].transform([clean_text(narrative)])
    x = hstack([t, csr_matrix(s.values)]).tocsr()
    p = float(ART["model"].predict_proba(x)[0, 1])
    contrib = t.toarray()[0] * COEF
    top = [VOCAB[i] for i in np.argsort(-contrib)[:5] if contrib[i] > 0]
    return p, p >= ART["threshold"], top


PRODUCTS = ["Credit card", "Checking or savings account", "Prepaid card",
            "Money transfer, virtual currency, or money service", "Debt collection", "Mortgage",
            "Student loan", "Vehicle loan or lease", "Payday loan, title loan, personal loan, or advance loan",
            "Debt or credit management"]


def ui(narrative, product, issue, state, channel, tags):
    p, flag, top = predict_relief(narrative, product, issue, state, channel, tags)
    return (f"{p:.1%}", "REVIEW FIRST" if flag else "Standard queue",
            ", ".join(top) if top else "(no strong words)")


if __name__ == "__main__":
    import gradio as gr
    demo = gr.Interface(
        fn=ui,
        inputs=[gr.Textbox(lines=8, label="Complaint narrative"),
                gr.Dropdown(PRODUCTS, value="Credit card", label="Product"),
                gr.Dropdown(ART["top_issues"] + ["Other"], value=ART["top_issues"][0], label="Issue"),
                gr.Textbox(value="CA", label="State (2-letter code)"),
                gr.Dropdown(["Web", "Referral", "Phone", "Postal mail"], value="Web", label="Submitted via"),
                gr.Dropdown(["None", "Older American", "Servicemember", "Older American, Servicemember"],
                            value="None", label="Tags")],
        outputs=[gr.Textbox(label="Probability of monetary relief"), gr.Textbox(label="Queue decision"),
                 gr.Textbox(label="Words that raised the score")],
        title="Monetary Relief Triage (demo)",
        description="Scores a consumer complaint for its likelihood of ending in monetary relief.")
    demo.launch(share=True)
